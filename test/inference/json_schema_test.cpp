#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <json/json.h>

#include "rwkv/inference/json_schema_constraint.hpp"
#include "rwkv/inference/rwkv_tokenizer.hpp"
#include "test_common.hpp"

namespace {

constexpr int kVocabSize = 65536;

Json::Value parse_json(const std::string& raw) {
  Json::CharReaderBuilder builder;
  Json::Value out;
  std::string errs;
  std::istringstream stream(raw);
  if (!Json::parseFromStream(builder, stream, &out, &errs)) {
    throw std::runtime_error("failed to parse test JSON: " + errs);
  }
  return out;
}

bool is_allowed(const std::vector<std::uint32_t>& mask, int token_id) {
  return (mask.at(static_cast<std::size_t>(token_id) / 32) & (1u << (token_id % 32))) != 0;
}

void assert_accepts(
    const std::shared_ptr<rwkv7_server::TrieTokenizer>& tokenizer,
    const std::string& schema_json,
    const std::string& doc) {
  auto constraint = rwkv7_server::make_json_schema_constraint(
      tokenizer, kVocabSize, parse_json(schema_json));
  const auto ids = tokenizer->encode(doc);
  TEST_CHECK(!ids.empty());
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const auto& mask = constraint->allowed_tokens();
    TEST_CHECK(!is_allowed(mask, 0));
    TEST_CHECK(is_allowed(mask, ids[i]));
    const bool done = constraint->advance(tokenizer->decode(ids[i]));
    TEST_EQ(done, i + 1 == ids.size());
  }
}

void assert_rejects_doc(
    const std::shared_ptr<rwkv7_server::TrieTokenizer>& tokenizer,
    const std::string& schema_json,
    const std::string& bad_doc) {
  auto constraint = rwkv7_server::make_json_schema_constraint(
      tokenizer, kVocabSize, parse_json(schema_json));
  bool rejected = false;
  for (unsigned char c : bad_doc) {
    std::string byte(1, static_cast<char>(c));
    try {
      (void)constraint->advance(byte);
    } catch (const std::logic_error&) {
      rejected = true;
      break;
    }
  }
  TEST_CHECK(rejected);
}

void assert_invalid_schema(
    const std::shared_ptr<rwkv7_server::TrieTokenizer>& tokenizer,
    const Json::Value& schema) {
  bool threw = false;
  try {
    (void)rwkv7_server::make_json_schema_constraint(tokenizer, kVocabSize, schema);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  TEST_CHECK(threw);
}

}  // namespace

int main() {
  try {
    auto tokenizer = std::make_shared<rwkv7_server::TrieTokenizer>();
    TEST_EQ(tokenizer->load(rwkv_test::vocab_path().string()), rwkv7_server::kTokenizerSuccess);

    // Basic enum + token boundary crossing (including multi-byte token encoding).
    {
      const std::string schema = R"({
        "type": "object",
        "properties": {"city": {"type": "string", "enum": ["Paris"]}},
        "required": ["city"],
        "additionalProperties": false
      })";
      assert_accepts(tokenizer, schema, R"({"city":"Paris"})");
      assert_rejects_doc(tokenizer, schema, R"({"city":"London"})");
      assert_rejects_doc(tokenizer, schema, R"({"city":"Paris","extra":1})");
    }

    // All scalar types: escaped string, UTF-8 string, integer, number, boolean, null.
    {
      const std::string schema = R"({
        "type": "object",
        "properties": {
          "s": {"type": "string"},
          "i": {"type": "integer"},
          "n": {"type": "number"},
          "b": {"type": "boolean"},
          "z": {"type": "null"}
        }
      })";
      assert_accepts(tokenizer, schema,
                     R"({"b":true,"i":0,"n":-0.5,"s":"hi \"巴黎\"\n","z":null})");
      assert_accepts(tokenizer, schema,
                     R"({"b":false,"i":-42,"n":12,"s":"","z":null})");
      // Reject leading zero in integer.
      assert_rejects_doc(tokenizer, schema,
                         R"({"b":true,"i":01,"n":0,"s":"","z":null})");
    }

    // Numeric enum prefix overlap (1 vs 12) and const.
    {
      const std::string schema = R"({
        "type": "object",
        "properties": {
          "rank": {"type": "integer", "enum": [1, 12]},
          "tag": {"const": "ok"}
        }
      })";
      assert_accepts(tokenizer, schema, R"({"rank":1,"tag":"ok"})");
      assert_accepts(tokenizer, schema, R"({"rank":12,"tag":"ok"})");
      assert_rejects_doc(tokenizer, schema, R"({"rank":123,"tag":"ok"})");
    }

    // Empty object, nested objects, empty/non-empty/nested arrays.
    {
      const std::string empty_obj = R"({"type":"object","properties":{}})";
      assert_accepts(tokenizer, empty_obj, "{}");

      const std::string nested = R"({
        "type": "object",
        "properties": {
          "a": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
          "o": {"type": "object", "properties": {"x": {"type": "boolean"}}}
        }
      })";
      assert_accepts(tokenizer, nested, R"({"a":[],"o":{"x":false}})");
      assert_accepts(tokenizer, nested, R"({"a":[[],[1,-2]],"o":{"x":true}})");
      assert_rejects_doc(tokenizer, nested, R"({"a":[1,],"o":{"x":true}})");
    }

    // Reject boolean values inside integer/number enum/const.
    assert_invalid_schema(tokenizer, parse_json(
        R"({"type":"object","properties":{"n":{"type":"integer","enum":[true]}}})"));
    assert_invalid_schema(tokenizer, parse_json(
        R"({"type":"object","properties":{"n":{"type":"number","const":false}}})"));

    // Invalid schema shapes and unsupported keywords.
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"string"})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"type":"string","pattern":"^x$"}}})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{},"allOf":[]})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"$ref":"#/defs/a"}}})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"type":"string"}},"required":["missing"]})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"enum":["x"],"const":"x"}}})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"enum":[]}}})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"type":[]}}})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"type":""}}})"));
    assert_invalid_schema(tokenizer, parse_json(R"({"type":"object","properties":{"a":{"type":"unknown"}}})"));

    // Depth > 32 rejected.
    {
      Json::Value deep = parse_json(R"({"type":"integer"})");
      for (int i = 0; i < 34; ++i) {
        Json::Value wrap(Json::objectValue);
        wrap["type"] = "object";
        wrap["properties"]["x"] = deep;
        deep = wrap;
      }
      assert_invalid_schema(tokenizer, deep);
    }

    // State limit > 4096 rejected.
    {
      Json::Value schema = parse_json(R"({"type":"object","properties":{}})");
      for (int i = 0; i < 500; ++i) {
        schema["properties"]["field_name_" + std::to_string(i)] = parse_json(R"({"type":"string"})");
      }
      assert_invalid_schema(tokenizer, schema);
    }

    // Null tokenizer / invalid vocab_size rejected.
    {
      bool threw = false;
      try {
        (void)rwkv7_server::make_json_schema_constraint(
            nullptr, kVocabSize, parse_json(R"({"type":"object","properties":{}})"));
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      TEST_CHECK(threw);
      threw = false;
      try {
        (void)rwkv7_server::make_json_schema_constraint(
            tokenizer, 0, parse_json(R"({"type":"object","properties":{}})"));
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      TEST_CHECK(threw);
    }

    // advance() throws std::logic_error on invalid byte.
    {
      auto constraint = rwkv7_server::make_json_schema_constraint(
          tokenizer, kVocabSize, parse_json(R"({"type":"object","properties":{}})"));
      bool threw = false;
      try {
        (void)constraint->advance("[");
      } catch (const std::logic_error&) {
        threw = true;
      }
      TEST_CHECK(threw);
    }

    std::cout << "rwkv_json_schema_test passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rwkv_json_schema_test failed: " << e.what() << "\n";
    return 1;
  }
}
