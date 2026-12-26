#include "dataset.hpp"

#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace rwkv7_state_tuning {
namespace {

void append_utf8(std::string &out, std::uint32_t cp) {
  if (cp <= 0x7f) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp <= 0xffff) {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

int hex(char c) {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

std::uint32_t unicode_escape(const std::string &line, std::size_t &at) {
  if (at + 4 > line.size())
    throw std::runtime_error("truncated unicode escape");
  std::uint32_t value = 0;
  for (int i = 0; i < 4; ++i) {
    const int digit = hex(line[at++]);
    if (digit < 0)
      throw std::runtime_error("invalid unicode escape");
    value = (value << 4) | static_cast<std::uint32_t>(digit);
  }
  return value;
}

std::string json_string(const std::string &line, std::size_t &at) {
  if (at >= line.size() || line[at++] != '"')
    throw std::runtime_error("expected JSON string");
  std::string out;
  while (at < line.size()) {
    const unsigned char c = static_cast<unsigned char>(line[at++]);
    if (c == '"')
      return out;
    if (c < 0x20)
      throw std::runtime_error("control byte in JSON string");
    if (c != '\\') {
      out.push_back(static_cast<char>(c));
      continue;
    }
    if (at >= line.size())
      throw std::runtime_error("truncated JSON escape");
    const char escaped = line[at++];
    switch (escaped) {
    case '"':
    case '\\':
    case '/':
      out.push_back(escaped);
      break;
    case 'b':
      out.push_back('\b');
      break;
    case 'f':
      out.push_back('\f');
      break;
    case 'n':
      out.push_back('\n');
      break;
    case 'r':
      out.push_back('\r');
      break;
    case 't':
      out.push_back('\t');
      break;
    case 'u': {
      std::uint32_t cp = unicode_escape(line, at);
      if (cp >= 0xd800 && cp <= 0xdbff) {
        if (at + 2 > line.size() || line[at] != '\\' || line[at + 1] != 'u')
          throw std::runtime_error("missing low surrogate");
        at += 2;
        const std::uint32_t low = unicode_escape(line, at);
        if (low < 0xdc00 || low > 0xdfff)
          throw std::runtime_error("invalid low surrogate");
        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
      } else if (cp >= 0xdc00 && cp <= 0xdfff) {
        throw std::runtime_error("unexpected low surrogate");
      }
      append_utf8(out, cp);
      break;
    }
    default:
      throw std::runtime_error("unsupported JSON escape");
    }
  }
  throw std::runtime_error("unterminated JSON string");
}

void whitespace(const std::string &line, std::size_t &at) {
  while (at < line.size() && std::isspace(static_cast<unsigned char>(line[at])))
    ++at;
}

void expect(const std::string &line, std::size_t &at, char c,
            const char *error) {
  whitespace(line, at);
  if (at >= line.size() || line[at] != c)
    throw std::runtime_error(error);
  ++at;
  whitespace(line, at);
}

double json_number_d(const std::string &line, std::size_t &at) {
  whitespace(line, at);
  const std::size_t start = at;
  if (at < line.size() && line[at] == '-')
    ++at;
  if (at >= line.size())
    throw std::runtime_error("unexpected end of JSON number");
  if (line[at] == '0') {
    ++at;
  } else if (line[at] >= '1' && line[at] <= '9') {
    while (at < line.size() && line[at] >= '0' && line[at] <= '9')
      ++at;
  } else {
    throw std::runtime_error("invalid JSON number");
  }
  if (at < line.size() && line[at] == '.') {
    ++at;
    if (at >= line.size() || line[at] < '0' || line[at] > '9')
      throw std::runtime_error("invalid fractional JSON number");
    while (at < line.size() && line[at] >= '0' && line[at] <= '9')
      ++at;
  }
  if (at < line.size() && (line[at] == 'e' || line[at] == 'E')) {
    ++at;
    if (at < line.size() && (line[at] == '+' || line[at] == '-'))
      ++at;
    if (at >= line.size() || line[at] < '0' || line[at] > '9')
      throw std::runtime_error("invalid exponent in JSON number");
    while (at < line.size() && line[at] >= '0' && line[at] <= '9')
      ++at;
  }
  const std::string token = line.substr(start, at - start);
  char *end = nullptr;
  const double val = std::strtod(token.c_str(), &end);
  if (end != token.c_str() + token.size() || !std::isfinite(val))
    throw std::runtime_error("invalid finite JSON number");
  return val;
}

float json_number(const std::string &line, std::size_t &at) {
  const double val = json_number_d(line, at);
  const float fval = static_cast<float>(val);
  if (!std::isfinite(fval))
    throw std::runtime_error("invalid finite JSON number");
  return fval;
}

int json_nonneg_int(const std::string &line, std::size_t &at,
                    const char *error) {
  whitespace(line, at);
  if (at >= line.size() || line[at] < '0' || line[at] > '9')
    throw std::runtime_error(error);
  std::uint64_t val = 0;
  if (line[at] == '0') {
    ++at;
    if (at < line.size() && line[at] >= '0' && line[at] <= '9')
      throw std::runtime_error(error);
  } else {
    while (at < line.size() && line[at] >= '0' && line[at] <= '9') {
      const unsigned digit = static_cast<unsigned>(line[at++] - '0');
      if (val > (static_cast<std::uint64_t>(INT_MAX) - digit) / 10u)
        throw std::runtime_error(error);
      val = val * 10u + digit;
    }
  }
  if (at < line.size() &&
      (line[at] == '.' || line[at] == 'e' || line[at] == 'E'))
    throw std::runtime_error(error);
  return static_cast<int>(val);
}

bool json_bool(const std::string &line, std::size_t &at) {
  if (line.compare(at, 4, "true") == 0) {
    at += 4;
    return true;
  }
  if (line.compare(at, 5, "false") == 0) {
    at += 5;
    return false;
  }
  throw std::runtime_error("segment train must be true or false");
}

TextSegment parse_segment(const std::string &line, std::size_t &at) {
  expect(line, at, '{', "segment must be an object");
  bool has_text = false;
  bool has_train = false;
  bool has_end_target = false;
  bool has_weight = false;
  bool has_teacher_logp = false;
  bool has_teacher_pmi = false;
  bool has_priv_logp = false;
  bool has_blind_logp = false;
  bool has_token_class = false;
  double priv_logp = 0.0;
  double blind_logp = 0.0;
  TextSegment segment;
  while (true) {
    const std::string key = json_string(line, at);
    expect(line, at, ':', "missing ':' after segment field");
    if (key == "text" && !has_text) {
      segment.text = json_string(line, at);
      has_text = true;
    } else if (key == "train" && !has_train) {
      segment.train = json_bool(line, at);
      has_train = true;
    } else if (key == "end_target" && !has_end_target) {
      if (at >= line.size() || line[at++] != '0')
        throw std::runtime_error("end_target must be EOS token 0");
      segment.end_target = 0;
      has_end_target = true;
    } else if ((key == "weight" || key == "advantage") && !has_weight) {
      segment.weight = json_number(line, at);
      has_weight = true;
    } else if (key == "teacher_logp" && !has_teacher_logp) {
      const float lp = json_number(line, at);
      if (lp > 1.0e-4f)
        throw std::runtime_error("teacher_logp must be <= 0");
      segment.teacher_logp = lp > 0.0f ? 0.0f : lp;
      segment.has_teacher_logp = true;
      has_teacher_logp = true;
    } else if (key == "teacher_pmi" && !has_teacher_pmi) {
      segment.teacher_pmi = json_number(line, at);
      segment.has_teacher_pmi = true;
      has_teacher_pmi = true;
    } else if (key == "teacher_priv_logp" && !has_priv_logp) {
      const double lp = json_number_d(line, at);
      if (lp > 1.0e-4)
        throw std::runtime_error("teacher_priv_logp must be <= 0");
      priv_logp = lp > 0.0 ? 0.0 : lp;
      has_priv_logp = true;
    } else if (key == "teacher_blind_logp" && !has_blind_logp) {
      const double lp = json_number_d(line, at);
      if (lp > 1.0e-4)
        throw std::runtime_error("teacher_blind_logp must be <= 0");
      blind_logp = lp > 0.0 ? 0.0 : lp;
      has_blind_logp = true;
    } else if (key == "token_class" && !has_token_class) {
      segment.token_class = json_nonneg_int(
          line, at, "token_class must be a non-negative integer");
      has_token_class = true;
    } else {
      throw std::runtime_error("unknown or duplicate segment field");
    }
    whitespace(line, at);
    if (at < line.size() && line[at] == ',') {
      expect(line, at, ',', "missing ','");
      continue;
    }
    expect(line, at, '}', "missing closing segment brace");
    break;
  }
  if (!has_text || !has_train)
    throw std::runtime_error("segment requires both text and train");
  if (has_end_target && (!segment.train || segment.text.empty()))
    throw std::runtime_error("end_target requires a nonempty trained segment");
  if (has_priv_logp != has_blind_logp)
    throw std::runtime_error(
        "teacher_priv_logp and teacher_blind_logp must be provided together");
  if (has_teacher_pmi && has_priv_logp)
    throw std::runtime_error(
        "use either teacher_pmi or teacher_priv_logp+teacher_blind_logp");
  if (has_priv_logp) {
    segment.has_teacher_pmi = true;
    const float diff = static_cast<float>(priv_logp - blind_logp);
    if (!std::isfinite(diff))
      throw std::runtime_error("teacher_priv_logp - teacher_blind_logp must be finite");
    segment.teacher_pmi = diff;
  }
  if (has_teacher_logp && segment.has_teacher_pmi)
    throw std::runtime_error(
        "teacher_logp (RKL) cannot be combined with teacher_pmi (Anchor-OPD)");
  if (has_teacher_logp && has_weight && segment.weight < 0.0f)
    throw std::runtime_error(
        "teacher_logp cannot be combined with a negative weight");
  return segment;
}

void skip_json_value(const std::string &line, std::size_t &at, int depth = 0) {
  if (depth > 64)
    throw std::runtime_error("JSON metadata nesting too deep");
  whitespace(line, at);
  if (at >= line.size())
    throw std::runtime_error("unexpected end of JSON value");
  const char c = line[at];
  if (c == '"') {
    (void)json_string(line, at);
    return;
  }
  if (c == '{') {
    ++at;
    whitespace(line, at);
    if (at < line.size() && line[at] == '}') {
      ++at;
      return;
    }
    while (true) {
      whitespace(line, at);
      (void)json_string(line, at);
      expect(line, at, ':', "missing ':' in JSON metadata object");
      skip_json_value(line, at, depth + 1);
      whitespace(line, at);
      if (at < line.size() && line[at] == ',') {
        ++at;
        continue;
      }
      expect(line, at, '}', "missing '}' in JSON metadata object");
      return;
    }
  }
  if (c == '[') {
    ++at;
    whitespace(line, at);
    if (at < line.size() && line[at] == ']') {
      ++at;
      return;
    }
    while (true) {
      skip_json_value(line, at, depth + 1);
      whitespace(line, at);
      if (at < line.size() && line[at] == ',') {
        ++at;
        continue;
      }
      expect(line, at, ']', "missing ']' in JSON metadata array");
      return;
    }
  }
  if (line.compare(at, 4, "true") == 0) {
    at += 4;
    return;
  }
  if (line.compare(at, 5, "false") == 0) {
    at += 5;
    return;
  }
  if (line.compare(at, 4, "null") == 0) {
    at += 4;
    return;
  }
  (void)json_number(line, at);
}

// A row is either {"text": "..."} (every token trained) or
// {"segments": [{"text": "...", "train": bool}, ...]}. When `out_bucket` is
// non-null, an optional non-empty string `"bucket"` field is also accepted.
std::vector<TextSegment> parse_row(const std::string &line,
                                   std::string *out_bucket,
                                   bool allow_extra_fields) {
  if (out_bucket)
    out_bucket->clear();
  std::size_t at = 0;
  expect(line, at, '{', "JSONL row must be an object");
  std::vector<TextSegment> segments;
  bool has_payload = false;
  bool has_bucket = false;
  while (true) {
    const std::string key = json_string(line, at);
    expect(line, at, ':', "missing ':' after row field");
    if (key == "text" && !has_payload) {
      segments.push_back({json_string(line, at), true});
      has_payload = true;
    } else if (key == "segments" && !has_payload) {
      expect(line, at, '[', "segments must be an array");
      if (at < line.size() && line[at] == ']')
        throw std::runtime_error("segments must not be empty");
      while (true) {
        segments.push_back(parse_segment(line, at));
        whitespace(line, at);
        if (at < line.size() && line[at] == ',') {
          expect(line, at, ',', "missing ','");
          continue;
        }
        expect(line, at, ']', "missing closing segments bracket");
        break;
      }
      has_payload = true;
    } else if (out_bucket && key == "bucket" && !has_bucket) {
      *out_bucket = json_string(line, at);
      if (out_bucket->empty())
        throw std::runtime_error("bucket must not be empty");
      has_bucket = true;
    } else if (allow_extra_fields && key != "text" && key != "segments") {
      skip_json_value(line, at);
    } else if (!out_bucket && !has_payload) {
      throw std::runtime_error(
          "JSONL row must contain a text or segments field");
    } else if (!out_bucket) {
      throw std::runtime_error("JSONL row must contain exactly one field");
    } else {
      throw std::runtime_error("unknown or duplicate JSONL row field");
    }
    whitespace(line, at);
    if (at < line.size() && line[at] == ',') {
      if (!out_bucket && !allow_extra_fields)
        throw std::runtime_error("JSONL row must contain exactly one field");
      expect(line, at, ',', "missing ','");
      continue;
    }
    expect(line, at, '}', "missing closing object brace");
    break;
  }
  if (!has_payload)
    throw std::runtime_error("JSONL row must contain a text or segments field");
  if (at != line.size())
    throw std::runtime_error("trailing JSON data");
  return segments;
}

} // namespace

std::vector<TextSegment> parse_jsonl_row(const std::string &line,
                                         const std::string &path,
                                         std::size_t line_number,
                                         std::string *out_bucket,
                                         bool allow_extra_fields) {
  try {
    return parse_row(line, out_bucket, allow_extra_fields);
  } catch (const std::exception &error) {
    if (!path.empty()) {
      throw std::runtime_error(path + ":" + std::to_string(line_number) +
                               ": " + error.what());
    }
    throw;
  }
}

std::vector<JsonlRowOffset> index_jsonl_rows(const std::string &path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("failed to open dataset: " + path);
  std::vector<JsonlRowOffset> rows;
  std::string line;
  std::size_t line_no = 0;
  while (true) {
    const std::streampos pos = input.tellg();
    if (!std::getline(input, line))
      break;
    ++line_no;
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    if (static_cast<std::streamoff>(pos) < 0)
      throw std::runtime_error("failed to tell offset in dataset: " + path);
    rows.push_back(
        {static_cast<std::uint64_t>(static_cast<std::streamoff>(pos)), line_no});
  }
  return rows;
}

JsonlTextReader::JsonlTextReader(const std::string &path)
    : input_(path), path_(path) {
  if (!input_)
    throw std::runtime_error("failed to open dataset: " + path);
}

bool JsonlTextReader::next(std::vector<TextSegment> &segments,
                           std::string *out_bucket,
                           bool allow_extra_fields) {
  std::string line;
  while (std::getline(input_, line)) {
    ++line_number_;
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty())
      continue;
    segments = parse_jsonl_row(line, path_, line_number_, out_bucket,
                               allow_extra_fields);
    return true;
  }
  return false;
}

bool JsonlTextReader::next(std::string &text) {
  std::vector<TextSegment> segments;
  if (!next(segments))
    return false;
  if (segments.size() != 1 || !segments[0].train ||
      segments[0].end_target != -1 || segments[0].weight != 1.0f ||
      segments[0].has_teacher_logp)
    throw std::runtime_error(path_ + ":" + std::to_string(line_number_) +
                             ": expected a plain text row");
  text = std::move(segments[0].text);
  return true;
}

std::size_t count_jsonl_rows(const std::string &path) {
  JsonlTextReader reader(path);
  std::vector<TextSegment> segments;
  std::size_t rows = 0;
  while (reader.next(segments))
    ++rows;
  return rows;
}

} // namespace rwkv7_state_tuning
