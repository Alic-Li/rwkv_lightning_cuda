#include "rwkv/inference/json_schema_constraint.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rwkv7_server {
namespace {

[[noreturn]] void invalid(const std::string& reason) {
  throw std::invalid_argument("json_schema: " + reason);
}

std::string literal(const Json::Value& value) {
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "";
  writer["emitUTF8"] = true;
  return Json::writeString(writer, value);
}

// Decode the vocabulary once. Most grammar states only need one leading byte.
struct Vocabulary {
  int size;
  std::array<std::vector<std::pair<int, std::string>>, 256> by_first;
  Vocabulary(const TrieTokenizer& tokenizer, int vocab) : size(vocab) {
    for (int i = 1; i < vocab; ++i) {
      auto bytes = tokenizer.decode(i);
      if (!bytes.empty())
        by_first[static_cast<unsigned char>(bytes[0])].emplace_back(i, std::move(bytes));
    }
    for (const auto& entries : by_first) {
      if (std::none_of(entries.begin(), entries.end(),
                       [](const auto& e) { return e.second.size() == 1; }))
        invalid("a byte-complete tokenizer is required");
    }
  }
};

std::shared_ptr<const Vocabulary> vocabulary(
    const std::shared_ptr<TrieTokenizer>& tokenizer, int size) {
  static std::mutex mutex;
  static std::weak_ptr<TrieTokenizer> owner;
  static std::shared_ptr<const Vocabulary> cached;
  std::lock_guard lock(mutex);
  if (owner.lock() != tokenizer || !cached || cached->size != size) {
    cached = std::make_shared<Vocabulary>(*tokenizer, size);
    owner = tokenizer;
  }
  return cached;
}

// Compile a regular subset of JSON Schema into byte transitions. Each fragment
// receives its continuation so a token can cross any number of field boundaries.
class JsonConstraint final : public TokenConstraint {
  using Edges = std::array<int, 256>;
  std::vector<Edges> states_;
  std::shared_ptr<const Vocabulary> vocab_;
  std::unordered_map<int, std::vector<std::uint32_t>> masks_;
  int cursor_;
  static constexpr int done = 0;

  int state() {
    if (states_.size() >= 4096) invalid("too many grammar states");
    states_.emplace_back().fill(-1);
    return static_cast<int>(states_.size()) - 1;
  }

  int prefix(const std::string& text, int next) {
    for (auto it = text.rbegin(); it != text.rend(); ++it) {
      int start = state();
      states_[start][static_cast<unsigned char>(*it)] = next;
      next = start;
    }
    return next;
  }

  void range(int from, int low, int high, int to) {
    for (int i = low; i <= high; ++i) states_[from][i] = to;
  }

  int string_value(int next) {
    const int body = state(), escape = state();
    range(body, 32, 127, body);
    states_[body]['"'] = next;
    states_[body]['\\'] = escape;
    for (char c : std::string("\"\\/bfnrt")) states_[escape][static_cast<unsigned char>(c)] = body;
    // Accept only well-formed UTF-8, even across split token boundaries.
    const int one = state(), two = state(), three = state();
    range(one, 128, 191, body);
    range(two, 128, 191, one);
    range(three, 128, 191, two);
    range(body, 0xc2, 0xdf, one);
    range(body, 0xe1, 0xef, two);
    range(body, 0xf1, 0xf3, three);
    auto special = [&](int lead, int low, int high, int tail) {
      const int second = state();
      states_[body][lead] = second;
      range(second, low, high, tail);
    };
    special(0xe0, 0xa0, 0xbf, one);
    special(0xed, 0x80, 0x9f, one);
    special(0xf0, 0x90, 0xbf, two);
    special(0xf4, 0x80, 0x8f, two);
    return prefix("\"", body);
  }

  int number(int next, bool integer) {
    const int start = state(), sign = state(), zero = state(), digits = state();
    states_[zero] = states_[digits] = states_[next];
    states_[sign]['0'] = zero;
    range(sign, '1', '9', digits);
    range(digits, '0', '9', digits);
    states_[start] = states_[sign];
    states_[start]['-'] = sign;
    if (!integer) {
      const int dot = state(), fraction = state();
      states_[zero]['.'] = states_[digits]['.'] = dot;
      states_[fraction] = states_[next];
      range(dot, '0', '9', fraction);
      range(fraction, '0', '9', fraction);
    }
    return start;
  }

  int alternatives(const Json::Value& values, const std::string& type, int next) {
    if (!values.isArray() || values.empty()) invalid("expected nonempty enum");
    const int start = state();
    for (const auto& value : values) {
      if (value.isArray() || value.isObject() ||
          !(type.empty() || (type == "string" && value.isString()) ||
            (type == "integer" && !value.isBool() && value.isIntegral()) ||
            (type == "number" && !value.isBool() && value.isNumeric()) ||
            (type == "boolean" && value.isBool()) || (type == "null" && value.isNull())))
        invalid("enum/const must contain scalars matching type");
      int pos = start;
      for (unsigned char c : literal(value)) {
        if (states_[pos][c] < 0) states_[pos][c] = state();
        pos = states_[pos][c];
      }
      // The only possible scalar prefix overlap is numeric, e.g. 1 and 12.
      for (int c : {',', '}', ']'}) states_[pos][c] = states_[next][c];
    }
    return start;
  }

  int compile(const Json::Value& schema, int next, int depth) {
    if (!schema.isObject() || depth > 32) invalid("expected object at depth <= 32");
    if (schema.isMember("type") && (!schema["type"].isString() || schema["type"].asString().empty()))
      invalid("type must be a nonempty string");
    const auto type = schema.get("type", "").asString();
    for (const auto& key : schema.getMemberNames()) {
      if (key == "type" || key == "title" || key == "description" ||
          key == "enum" || key == "const") continue;
      if (type == "object" && (key == "properties" || key == "required" ||
                               key == "additionalProperties")) continue;
      if (type == "array" && key == "items") continue;
      invalid("unsupported keyword " + key);
    }
    if (schema.isMember("enum") && schema.isMember("const")) invalid("choose enum or const");
    if (schema.isMember("enum")) return alternatives(schema["enum"], type, next);
    if (schema.isMember("const")) {
      Json::Value values(Json::arrayValue);
      values.append(schema["const"]);
      return alternatives(values, type, next);
    }
    if (type == "object") {
      const auto& props = schema["properties"];
      if (!props.isObject()) invalid("object requires properties");
      if (schema.isMember("additionalProperties") && !schema["additionalProperties"].isBool())
        invalid("additionalProperties must be boolean");
      if (schema.isMember("required")) {
        if (!schema["required"].isArray()) invalid("required must be an array");
        for (const auto& key : schema["required"])
          if (!key.isString() || !props.isMember(key.asString())) invalid("unknown required key");
      }
      int pos = prefix("}", next);
      const auto names = props.getMemberNames();
      for (auto it = names.rbegin(); it != names.rend(); ++it) {
        if (it != names.rbegin()) pos = prefix(",", pos);
        pos = compile(props[*it], pos, depth + 1);
        pos = prefix(literal(*it) + ":", pos);
      }
      return prefix("{", pos);
    }
    if (type == "array") {
      const int after = prefix("]", next), item = state();
      states_[after][','] = item;
      const int first = compile(schema["items"], after, depth + 1);
      states_[item] = states_[first];
      states_[first][']'] = next;
      return prefix("[", first);
    }
    if (type == "string") return string_value(next);
    if (type == "integer" || type == "number") return number(next, type == "integer");
    if (type == "boolean") {
      const int start = prefix("true", next);
      const int other = prefix("false", next);
      states_[start]['f'] = states_[other]['f'];
      return start;
    }
    if (type == "null") return prefix("null", next);
    invalid("missing or unsupported type " + type);
  }

  int walk(const std::string& bytes) const {
    int pos = cursor_;
    for (unsigned char c : bytes) {
      pos = states_[pos][c];
      if (pos < 0) break;
    }
    return pos;
  }

 public:
  JsonConstraint(const std::shared_ptr<TrieTokenizer>& tokenizer,
                 int vocab_size,
                 const Json::Value& schema) {
    if (!tokenizer) invalid("tokenizer is required");
    if (vocab_size <= 0) invalid("vocab_size must be positive");
    if (!schema.isObject() || !schema.isMember("type") ||
        !schema["type"].isString() || schema["type"].asString() != "object")
      invalid("root must be an object");
    state();  // terminal with no outgoing edges
    cursor_ = compile(schema, done, 0);
    vocab_ = vocabulary(tokenizer, vocab_size);
  }

  const std::vector<std::uint32_t>& allowed_tokens() override {
    if (auto it = masks_.find(cursor_); it != masks_.end()) return it->second;
    if (masks_.size() >= 64) masks_.clear();
    auto& mask = masks_[cursor_];
    mask.resize((vocab_->size + 31) / 32);
    for (int c = 0; c < 256; ++c) {
      if (states_[cursor_][c] < 0) continue;
      for (const auto& [id, bytes] : vocab_->by_first[c])
        if (walk(bytes) >= 0) mask[id / 32] |= 1u << (id % 32);
    }
    return mask;
  }

  bool advance(const std::string& bytes) override {
    cursor_ = walk(bytes);
    if (cursor_ < 0) throw std::logic_error("token violates JSON constraint");
    return cursor_ == done;
  }
};

}  // namespace

std::shared_ptr<TokenConstraint> make_json_schema_constraint(
    std::shared_ptr<TrieTokenizer> tokenizer,
    int vocab_size,
    const Json::Value& schema) {
  return std::make_shared<JsonConstraint>(tokenizer, vocab_size, schema);
}

}  // namespace rwkv7_server
