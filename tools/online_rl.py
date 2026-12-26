#!/usr/bin/env python3
"""Rollout -> verifiable RLVR judge -> GRPO/Dr.GRPO (+ optional k3 KL / PPO) -> publish HTTP client.

Stdlib only (tqdm optional for progress bar).
Example: python3 tools/online_rl.py --help
"""
import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import http.client
import importlib
import inspect
import json
import math
from pathlib import Path
import re
import statistics
import time
import urllib.error
import urllib.request


class Client:
    def __init__(self, url, timeout=3600):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def call(self, path, body=None):
        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body, allow_nan=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"HTTP {exc.code}: {exc.read().decode()}") from exc
        except (http.client.HTTPException, urllib.error.URLError, OSError) as exc:
            raise RuntimeError(
                f"Connection failed during {path}: {exc}. Request was NOT retried. "
                "A train/publish operation may already have completed; check /health "
                "before continuing. If step > published_step, publish that step first."
            ) from exc


# ---------------------------------------------------------------------------
# Strict verifiable rewards (RLVR): binary 1.0 iff verified correct, else 0.0.
# Never uses bag-of-tokens overlap or partial credit for wrong answers.
# ---------------------------------------------------------------------------

def _reject_non_finite_json(token):
    raise ValueError(f"non-finite JSON constant: {token}")


def _reject_duplicate_json_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key: {key!r}")
        out[key] = value
    return out


def _strict_json_loads(text):
    return json.loads(
        text,
        parse_constant=_reject_non_finite_json,
        object_pairs_hook=_reject_duplicate_json_keys,
    )


def _json_equal(a, b):
    """Deep JSON equality that distinguishes bool from int/float."""
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _strip_balanced_think(text):
    """Remove <think>...</think> blocks; return None if any <think> is unclosed."""
    out = []
    pos = 0
    while True:
        open_idx = text.find("<think>", pos)
        if open_idx < 0:
            out.append(text[pos:])
            break
        out.append(text[pos:open_idx])
        close_idx = text.find("</think>", open_idx + len("<think>"))
        if close_idx < 0:
            return None
        pos = close_idx + len("</think>")
    return "".join(out)


def extract_visible_answer(text, *, prompt_text="", matched_stop=None, reference_text=None):
    """Strip reasoning blocks and return the visible answer, or None if malformed/unclosed.

    Supports both standard `<think>...</think>` blocks and RWKV continuation
    prompts ending with `<think` or `<think>`.
    """
    if text is None:
        return None
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    prompt_tail = (prompt_text or "").replace("\r\n", "\n").replace("\r", "\n").rstrip()
    prompt_opens_full = prompt_tail.endswith("<think>")
    prompt_opens_partial = (not prompt_opens_full) and prompt_tail.endswith("<think")

    if prompt_opens_partial or prompt_opens_full:
        if prompt_opens_partial and not normalized.startswith(">"):
            return None
        close_idx = normalized.find("</think>")
        if close_idx < 0:
            return None
        visible = normalized[close_idx + len("</think>"):]
        visible = _strip_balanced_think(visible)
        if visible is None:
            return None
    else:
        if "<think>" in normalized:
            visible = _strip_balanced_think(normalized)
            if visible is None:
                return None
        else:
            if "</think>" in normalized:
                return None
            visible = normalized

    # Strip a trailing turn-delimiter stop (e.g. "\n\nUser:") when it is not a
    # structural closing XML tag (like "</answer>" or "</tool_call>") and not
    # part of the reference's ending.
    if isinstance(matched_stop, str) and matched_stop and not matched_stop.startswith("</"):
        ref_norm = (
            reference_text.replace("\r\n", "\n").replace("\r", "\n")
            if isinstance(reference_text, str)
            else None
        )
        if visible.endswith(matched_stop) and not (ref_norm and ref_norm.endswith(matched_stop)):
            visible = visible[:-len(matched_stop)]

    return visible.strip()


def _extract_last_boxed(text):
    """Extract the last balanced \\boxed{...} or \\fbox{...} content.

    Returns (found, content). If a \\boxed{ opener is unclosed, returns (True, None).
    """
    found = False
    last_value = None
    for match in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        found = True
        idx = match.end()
        depth = 1
        start = idx
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "\\" and idx + 1 < len(text):
                idx += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        if depth != 0:
            return True, None
        last_value = text[start:idx - 1].strip()
    return found, last_value


def _extract_last_answer_tag(text):
    """Extract a single <answer>...</answer> block; reject unclosed or stuffed multiple tags."""
    matches = list(re.finditer(r"<answer>(.*?)</answer>", text, flags=re.DOTALL))
    if not matches:
        if "<answer>" in text or "</answer>" in text:
            return True, None
        return False, None
    if len(matches) != 1:
        return True, None
    tail = text[matches[0].end():]
    head = text[:matches[0].start()]
    if "<answer>" in tail or "</answer>" in tail or "<answer>" in head or "</answer>" in head:
        return True, None
    return True, matches[0].group(1).strip()


def _extract_last_hash_answer(text):
    """Extract the last GSM8K-style `#### <answer>` line."""
    matches = list(re.finditer(r"(?m)^\s*####\s*(.+?)\s*$", text))
    if not matches:
        return False, None
    return True, matches[-1].group(1).strip()


def _extract_tagged_answer(visible, *, preferred_kind=None):
    extractors = {
        "answer": _extract_last_answer_tag,
        "boxed": _extract_last_boxed,
        "hash": _extract_last_hash_answer,
    }
    if preferred_kind is not None:
        found, value = extractors[preferred_kind](visible)
        return (preferred_kind, value) if found else (None, None)
    for kind in ("answer", "boxed", "hash"):
        found, value = extractors[kind](visible)
        if found:
            return kind, value
    return None, None


def _read_braced_arg(text, pos):
    while pos < len(text) and text[pos].isspace():
        pos += 1
    if pos >= len(text):
        return None, pos
    if text[pos] == "{":
        idx = pos + 1
        depth = 1
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "\\" and idx + 1 < len(text):
                idx += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        if depth != 0:
            return None, pos
        return text[pos + 1:idx - 1].strip(), idx
    # Support single-character shorthand like \frac12.
    if text[pos].isalnum():
        return text[pos], pos + 1
    return None, pos


def _unwrap_outer_parens(text):
    while len(text) >= 2 and text[0] == "(" and text[-1] == ")":
        depth = 0
        wraps = True
        for idx, ch in enumerate(text):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and idx != len(text) - 1:
                    wraps = False
                    break
        if wraps and depth == 0:
            text = text[1:-1].strip()
        else:
            break
    return text


def _normalize_math_text(raw):
    s = raw.strip()
    # Strip trailing sentence period/semicolon if not part of a decimal like "1."
    while s.endswith(";") or (s.endswith(".") and not re.search(r"\d\.$", s)):
        s = s[:-1].strip()
    # Strip outer math delimiters ($...$, $$...$$, \(...\), \[...\]).
    changed = True
    while changed and s:
        changed = False
        for left, right in (("$$", "$$"), ("$", "$"), (r"\(", r"\)"), (r"\[", r"\]")):
            if s.startswith(left) and s.endswith(right) and len(s) > len(left) + len(right):
                s = s[len(left):-len(right)].strip()
                changed = True
                break
        # Unwrap outer \text{...}, \mathrm{...}, \mathbf{...} when it wraps the whole string.
        m = re.match(r"^\\(?:text|mathrm|mathbf|operatorname)\s*\{", s)
        if m:
            inner, end_pos = _read_braced_arg(s, m.end() - 1)
            if inner is not None and end_pos == len(s):
                s = inner.strip()
                changed = True
    s = s.replace("\u2212", "-").replace("\u2013", "-")
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\[,;:! ]", "", s)
    s = s.replace(r"\%", "%")
    # Remove thousands commas inside numbers only (preserves tuples like (1, 2)).
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)
    return s.strip()


def _parse_math_fraction(raw, _depth=0):
    """Parse an exact rational Fraction from numeric / LaTeX fraction / percentage text."""
    if _depth > 8 or not raw or len(raw) > 128:
        return None
    s = _unwrap_outer_parens(raw.strip())
    if not s:
        return None

    scale = Fraction(1, 1)
    if s.endswith("%"):
        s = s[:-1].strip()
        if not s:
            return None
        scale = Fraction(1, 100)

    sign = 1
    while s and s[0] in "+-":
        if s[0] == "-":
            sign = -sign
        s = s[1:].strip()
    s = _unwrap_outer_parens(s)
    if not s:
        return None

    # LaTeX \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b}
    frac_match = re.match(r"^\\(?:d|t)?frac\b", s)
    if frac_match:
        num_str, next_pos = _read_braced_arg(s, frac_match.end())
        if num_str is None:
            return None
        den_str, end_pos = _read_braced_arg(s, next_pos)
        if den_str is None or end_pos != len(s):
            return None
        num = _parse_math_fraction(num_str, _depth + 1)
        den = _parse_math_fraction(den_str, _depth + 1)
        if num is None or den is None or den == 0:
            return None
        return sign * (num / den) * scale

    # Top-level a / b fraction (outside parens and braces)
    slash_positions = []
    p_depth = b_depth = 0
    for idx, ch in enumerate(s):
        if ch == "(":
            p_depth += 1
        elif ch == ")":
            p_depth -= 1
        elif ch == "{":
            b_depth += 1
        elif ch == "}":
            b_depth -= 1
        elif ch == "/" and p_depth == 0 and b_depth == 0:
            slash_positions.append(idx)
    if len(slash_positions) == 1:
        pos = slash_positions[0]
        num = _parse_math_fraction(s[:pos], _depth + 1)
        den = _parse_math_fraction(s[pos + 1:], _depth + 1)
        if num is None or den is None or den == 0:
            return None
        return sign * (num / den) * scale

    # Plain integer / decimal / scientific notation
    if not re.fullmatch(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", s):
        return None
    try:
        dec = Decimal(s)
    except InvalidOperation:
        return None
    if not dec.is_finite() or abs(dec.adjusted()) > 1000:
        return None
    return sign * Fraction(dec) * scale


def math_equal(generated_answer, reference_answer):
    """Exact mathematical equality (rational equivalence or canonical symbolic string)."""
    gen = _normalize_math_text(generated_answer)
    ref = _normalize_math_text(reference_answer)
    if not gen or not ref:
        return False
    gen_frac = _parse_math_fraction(gen)
    ref_frac = _parse_math_fraction(ref)
    if gen_frac is not None or ref_frac is not None:
        return gen_frac is not None and ref_frac is not None and gen_frac == ref_frac
    canon = lambda x: re.sub(r"\s*([+\-*/=,()\[\]])\s*", r"\1", re.sub(r"\s+", " ", x)).strip()
    return canon(gen) == canon(ref)


def _parse_tool_calls(visible):
    """Parse all <tool_call>...</tool_call> blocks strictly.

    Returns (valid, calls) where calls is a list of {"name": str, "arguments": dict}.
    """
    calls = []
    pos = 0
    while True:
        open_idx = visible.find("<tool_call>", pos)
        close_idx = visible.find("</tool_call>", pos)
        if open_idx < 0 and close_idx < 0:
            break
        if open_idx < 0 or close_idx < 0 or close_idx < open_idx:
            return False, []
        body = visible[open_idx + len("<tool_call>"):close_idx].strip()
        if "<tool_call>" in body:
            return False, []
        try:
            obj = _strict_json_loads(body)
        except (ValueError, json.JSONDecodeError):
            return False, []
        if not isinstance(obj, dict):
            return False, []
        if "function" in obj and isinstance(obj["function"], dict):
            fn = obj["function"]
            name = fn.get("name")
            arguments = fn.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = _strict_json_loads(arguments)
                except (ValueError, json.JSONDecodeError):
                    return False, []
        else:
            name = obj.get("name")
            arguments = obj.get("arguments", {})
        if not isinstance(name, str) or not name.strip() or not isinstance(arguments, dict):
            return False, []
        calls.append({"name": name, "arguments": arguments})
        pos = close_idx + len("</tool_call>")
    return True, calls


def _extract_json_payload(visible):
    s = visible.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", s, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    return _strict_json_loads(s)


def _reference_visible(ctx):
    row = ctx.get("row") or {}
    if ctx.get("reference_answer") is not None:
        return str(ctx["reference_answer"]).replace("\r\n", "\n").replace("\r", "\n").strip()
    ref_text = ctx.get("reference_text")
    if ref_text is None:
        if ctx.get("total_turns", 1) == 1:
            for key in ("answer", "expected", "ground_truth", "reference"):
                if key in row and row[key] is not None:
                    val = row[key]
                    return (
                        json.dumps(val, ensure_ascii=False, sort_keys=True)
                        if isinstance(val, (dict, list))
                        else str(val).strip()
                    )
        return None
    ref_vis = extract_visible_answer(ref_text, prompt_text=ctx.get("prompt_text", ""))
    if ref_vis is not None:
        return ref_vis
    # Reference segment might omit prompt context and still end with </think>.
    norm = ref_text.replace("\r\n", "\n").replace("\r", "\n")
    if "</think>" in norm:
        return norm.rsplit("</think>", 1)[1].strip()
    return norm.strip()


def _common_visible_pair(ctx):
    if ctx.get("truncated") or ctx.get("finish_reason") == "length":
        return None, None
    gen_tokens = ctx.get("generated_tokens") or []
    if not gen_tokens:
        return None, None
    gen_text = ctx.get("generated_text")
    ref_vis = _reference_visible(ctx)
    if gen_text is None or ref_vis is None:
        return None, None
    gen_vis = extract_visible_answer(
        gen_text,
        prompt_text=ctx.get("prompt_text", ""),
        matched_stop=ctx.get("matched_stop"),
        reference_text=ref_vis,
    )
    if not gen_vis or not ref_vis:
        return None, None
    return gen_vis, ref_vis


def judge_exact(ctx):
    """Strict post-</think> exact match (or exact token-sequence match when text is absent)."""
    if ctx.get("truncated") or ctx.get("finish_reason") == "length":
        return 0.0
    gen_tokens = ctx.get("generated_tokens") or []
    if not gen_tokens:
        return 0.0
    if ctx.get("generated_text") is None and ctx.get("reference_text") is None:
        ref_tokens = ctx.get("reference_tokens") or []
        return 1.0 if (ref_tokens and list(gen_tokens) == list(ref_tokens)) else 0.0
    gen_vis, ref_vis = _common_visible_pair(ctx)
    if gen_vis is None:
        return 0.0
    return 1.0 if gen_vis == ref_vis else 0.0


def judge_answer(ctx):
    """Strict tagged-answer extraction (<answer>, \\boxed{}, ####) with exact/math verification."""
    gen_vis, ref_vis = _common_visible_pair(ctx)
    if gen_vis is None:
        return 0.0
    ref_kind, ref_ans = _extract_tagged_answer(ref_vis)
    if ref_kind is not None:
        if not ref_ans:
            return 0.0
        _, gen_ans = _extract_tagged_answer(gen_vis, preferred_kind=ref_kind)
        if not gen_ans:
            return 0.0
    else:
        ref_ans = ref_vis
        tag_kind, tagged_gen = _extract_tagged_answer(gen_vis)
        if tag_kind is not None:
            if not tagged_gen:
                return 0.0
            gen_ans = tagged_gen
        else:
            gen_ans = gen_vis
    if gen_ans == ref_ans:
        return 1.0
    # Allow exact mathematical rational equivalence when both parse strictly as numbers/fractions.
    gen_f = _parse_math_fraction(_normalize_math_text(gen_ans))
    ref_f = _parse_math_fraction(_normalize_math_text(ref_ans))
    if gen_f is not None and ref_f is not None:
        return 1.0 if gen_f == ref_f else 0.0
    return 0.0


def judge_math(ctx):
    """Strict mathematical equivalence on \\boxed{}, <answer>, ####, or plain final answer."""
    gen_vis, ref_vis = _common_visible_pair(ctx)
    if gen_vis is None:
        return 0.0
    ref_kind, ref_ans = _extract_tagged_answer(ref_vis)
    if ref_kind is not None:
        if not ref_ans:
            return 0.0
        _, gen_ans = _extract_tagged_answer(gen_vis, preferred_kind=ref_kind)
        if not gen_ans:
            return 0.0
    else:
        ref_ans = ref_vis
        tag_kind, tagged_gen = _extract_tagged_answer(gen_vis)
        if tag_kind is not None:
            if not tagged_gen:
                return 0.0
            gen_ans = tagged_gen
        else:
            gen_ans = gen_vis
    return 1.0 if math_equal(gen_ans, ref_ans) else 0.0


def judge_tool_call(ctx):
    """Strict structural verification of <tool_call>{JSON}</tool_call> blocks after </think>."""
    gen_vis, ref_vis = _common_visible_pair(ctx)
    if gen_vis is None:
        return 0.0
    row = ctx.get("row") or {}
    expected_calls = row.get("expected_tool_calls") if ctx.get("total_turns", 1) == 1 else None
    if expected_calls is not None:
        ref_valid, ref_calls = True, expected_calls
    else:
        ref_valid, ref_calls = _parse_tool_calls(ref_vis)
        if not ref_valid:
            return 0.0
    gen_valid, gen_calls = _parse_tool_calls(gen_vis)
    if not gen_valid:
        return 0.0
    if ref_calls:
        return 1.0 if _json_equal(gen_calls, ref_calls) else 0.0
    if gen_calls:
        return 0.0
    return judge_answer(ctx)


def judge_json(ctx):
    """Strict JSON structural verification (rejects NaN/Inf, duplicate keys, bool==int)."""
    gen_vis, ref_vis = _common_visible_pair(ctx)
    if gen_vis is None:
        return 0.0
    try:
        gen_obj = _extract_json_payload(gen_vis)
        ref_obj = _extract_json_payload(ref_vis)
    except (ValueError, json.JSONDecodeError):
        return 0.0
    return 1.0 if _json_equal(gen_obj, ref_obj) else 0.0


def judge_auto(ctx):
    """Strict default verifier: dispatches by row/reference format, never bag-of-tokens."""
    if ctx.get("truncated") or ctx.get("finish_reason") == "length":
        return 0.0
    gen_tokens = ctx.get("generated_tokens") or []
    if not gen_tokens:
        return 0.0
    if ctx.get("generated_text") is None and ctx.get("reference_text") is None:
        return judge_exact(ctx)
    row = ctx.get("row") or {}
    declared = row.get("verifier") or row.get("judge")
    if isinstance(declared, str) and declared in BUILTIN_JUDGES and declared != "auto":
        return BUILTIN_JUDGES[declared](ctx)
    if row.get("expected_tool_calls") is not None and ctx.get("total_turns", 1) == 1:
        return judge_tool_call(ctx)
    ref_vis = _reference_visible(ctx)
    if not ref_vis:
        return 0.0
    if "<tool_call>" in ref_vis:
        return judge_tool_call(ctx)
    if re.search(r"\\(?:boxed|fbox)\s*\{", ref_vis) or re.search(r"(?m)^\s*####\s*\S", ref_vis):
        return judge_math(ctx)
    if "<answer>" in ref_vis or any(k in row for k in ("answer", "expected", "ground_truth")):
        return judge_answer(ctx)
    return judge_exact(ctx)


BUILTIN_JUDGES = {
    "auto": judge_auto,
    "exact": judge_exact,
    "answer": judge_answer,
    "math": judge_math,
    "tool_call": judge_tool_call,
    "json": judge_json,
}


def resolve_judge(spec):
    """Resolve a built-in verifier name or `module:function` into a callable + arity."""
    if not spec:
        return judge_auto, "ctx", "auto"
    if spec in BUILTIN_JUDGES:
        return BUILTIN_JUDGES[spec], "ctx", spec
    if ":" not in spec:
        choices = ", ".join(BUILTIN_JUDGES)
        raise ValueError(f"unknown judge {spec!r}; choose one of ({choices}) or module:function")
    module_name, func_name = spec.rsplit(":", 1)
    fn = getattr(importlib.import_module(module_name), func_name)
    arity = _detect_judge_arity(fn)
    return fn, arity, spec


def _detect_judge_arity(fn):
    try:
        params = [
            param for param in inspect.signature(fn).parameters.values()
            if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):
        return "ctx"
    required = [param for param in params if param.default is inspect.Parameter.empty]
    if len(required) == 2 or (len(params) == 2 and len(required) <= 2):
        return "tokens"
    return "ctx"


def _invoke_judge(judge, arity, ctx):
    if arity == "tokens":
        raw = judge(ctx["generated_tokens"], ctx["reference_tokens"])
    else:
        raw = judge(ctx)
    score = float(raw)
    if not math.isfinite(score):
        raise ValueError(f"judge returned non-finite reward: {raw!r}")
    return score


def parse_stops(value):
    try:
        stops = json.loads(value)
        valid = (isinstance(stops, list) and len(stops) <= 64 and
                 all(isinstance(s, str) and 1 <= len(s.encode("utf-8")) <= 256 for s in stops))
    except (json.JSONDecodeError, UnicodeEncodeError) as exc:
        raise argparse.ArgumentTypeError("--stop requires a JSON array of strings") from exc
    if not valid:
        raise argparse.ArgumentTypeError("--stop requires up to 64 nonempty strings, each at most 256 UTF-8 bytes")
    return stops


def group_advantages(rewards, algorithm, *, trained_tokens=0, token_budget=1):
    """Scalar advantage per sample for one group.

    grpo:    (r - mean) / std (exact zeros when reward spread/std <= 1e-8).
    dr_grpo: (r - mean) * (trained_tokens / token_budget) so the server's
             division by the batch token count becomes a constant divisor
             (Dr. GRPO, arXiv:2503.20783).
    """
    if algorithm not in ("grpo", "dr_grpo"):
        raise ValueError(f"unknown algorithm {algorithm!r}")
    if not rewards:
        return []
    for reward in rewards:
        if not math.isfinite(reward):
            raise ValueError(f"non-finite reward in group_advantages: {reward!r}")
    if len(rewards) < 2:
        return [0.0] * len(rewards)
    spread = max(rewards) - min(rewards)
    mean, std = statistics.mean(rewards), statistics.pstdev(rewards)
    # Guard against floating-point ULP noise on tied groups (e.g. [0.3, 0.3, 0.3]).
    if spread <= 1e-12 or std <= 1e-8:
        return [0.0] * len(rewards)
    if algorithm == "grpo":
        return [(r - mean) / std for r in rewards]
    scale = trained_tokens / max(1, token_budget)
    return [(r - mean) * scale for r in rewards]


def _normalize_round(item):
    if isinstance(item, dict):
        return {
            "observation_tokens": list(item.get("observation_tokens", ())),
            "reference_tokens": list(item.get("reference_tokens", ())),
            "observation_text": item.get("observation_text"),
            "reference_text": item.get("reference_text"),
            "reference_answer": item.get("reference_answer"),
        }
    obs, ref = item
    return {
        "observation_tokens": list(obs),
        "reference_tokens": list(ref),
        "observation_text": None,
        "reference_text": None,
        "reference_answer": None,
    }


def load_row_rounds(api, row, *, max_turns):
    """Parse either `segments: [{text, train}]` or RLVR `prompt` + `answer`/`expected`."""
    segments = row.get("segments")
    if segments:
        rounds = []
        obs_tokens, obs_parts = [], []
        for seg in segments:
            text = seg.get("text", "")
            ids = api.call("/v1/tokenize", {"text": text})["tokens"] if text else []
            if bool(seg.get("train")):
                if ids:
                    rounds.append({
                        "observation_tokens": obs_tokens,
                        "observation_text": "".join(obs_parts),
                        "reference_tokens": ids,
                        "reference_text": text,
                        "reference_answer": None,
                    })
                    obs_tokens, obs_parts = [], []
                if len(rounds) == max_turns:
                    break
            else:
                obs_tokens.extend(ids)
                obs_parts.append(text)
        if len(rounds) == 1:
            for key in ("answer", "expected", "ground_truth"):
                if key in row and row[key] is not None:
                    val = row[key]
                    rounds[0]["reference_answer"] = (
                        json.dumps(val, ensure_ascii=False, sort_keys=True)
                        if isinstance(val, (dict, list))
                        else str(val)
                    )
                    break
        return rounds

    prompt_text = row.get("prompt") if row.get("prompt") is not None else row.get("question")
    if prompt_text is not None:
        answer = None
        for key in ("answer", "expected", "ground_truth", "reference"):
            if key in row and row[key] is not None:
                answer = row[key]
                break
        if answer is None and row.get("expected_tool_calls") is None:
            raise ValueError("prompt row requires answer, expected, ground_truth, reference, or expected_tool_calls")
        answer_str = (
            json.dumps(answer, ensure_ascii=False, sort_keys=True)
            if isinstance(answer, (dict, list))
            else ("" if answer is None else str(answer))
        )
        prompt_tokens = api.call("/v1/tokenize", {"text": str(prompt_text)})["tokens"]
        ref_tokens = api.call("/v1/tokenize", {"text": answer_str})["tokens"] if answer_str else []
        return [{
            "observation_tokens": prompt_tokens,
            "observation_text": str(prompt_text),
            "reference_tokens": ref_tokens,
            "reference_text": answer_str,
            "reference_answer": answer_str if answer is not None else None,
        }]

    raise ValueError("dataset row expects `segments: [{text, train}]` or `prompt` + `answer`/`expected`")


def collect_rollouts(api, rounds, *, group_size, version, max_tokens, ctx,
                     temperature, seed, judge=judge_auto, stop=None, row=None,
                     strict_episode=True, zero_on_truncation=True):
    """Collect on-policy rollouts with strict truncation and multi-turn failure gating.

    - A truncated or empty completion ends the episode with reward 0.0 (when
      zero_on_truncation=True).
    - Under strict_episode=True (default for verifiable offline replay), a failed
      turn stops further offline ground-truth observation replay and sets the
      episode reward to 0.0, preventing wrong actions from receiving partial
      credit from subsequent spoon-fed observations.
    """
    norm_rounds = [_normalize_round(item) for item in rounds]
    judge_arity = _detect_judge_arity(judge)
    histories = [[] for _ in range(group_size)]
    turns = [[] for _ in histories]
    turn_logprobs = [[] for _ in histories]
    turn_scores = [[] for _ in histories]
    logprob_sums = [0.0 for _ in histories]
    active = [True for _ in histories]
    failed = [False for _ in histories]
    truncated = [False for _ in histories]
    reasons = [None for _ in histories]
    matched = [None for _ in histories]
    truncation_reasons = [None for _ in histories]
    completed_turns = [0 for _ in histories]
    cached = prefilled = generated = 0
    seconds = 0.0

    for turn_index, rnd in enumerate(norm_rounds):
        observation = rnd["observation_tokens"]
        indices = []
        for i in range(group_size):
            if not active[i]:
                continue
            if len(histories[i]) + len(observation) >= ctx:
                active[i] = False
                failed[i] = True
                truncated[i] = True
                reasons[i] = "length"
                matched[i] = None
                truncation_reasons[i] = "context_length"
                continue
            histories[i].extend(observation)
            if observation:
                turns[i].append({"tokens": list(observation), "loss_mask": [0] * len(observation)})
                turn_logprobs[i].append(None)
            indices.append(i)
        if not indices:
            break
        request = {
            "policy_version": version,
            "prompts": [histories[i] for i in indices],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed + turn_index,
        }
        if stop is not None:
            request["stop"] = stop
        result = api.call("/v1/completions", request)
        if result["policy_version"] != version:
            raise RuntimeError(f"policy version mismatch: expected {version!r}, got {result['policy_version']!r}")
        if len(result["completions"]) != len(indices):
            raise RuntimeError("completions count mismatch")
        cached += result["cached_prompt_tokens"]
        prefilled += result["prefill_tokens"]
        generated += result["generated_tokens"]
        seconds += result["seconds"]

        for i, completion in zip(indices, result["completions"]):
            ids = list(completion["tokens"])
            lps = list(completion["logprobs"])
            if len(ids) != len(lps):
                raise RuntimeError("completion tokens/logprobs length mismatch")
            reason = completion.get("finish_reason")
            stop_hit = completion.get("matched_stop")
            is_truncated = bool(completion.get("truncated", reason == "length"))
            reasons[i] = reason
            matched[i] = stop_hit
            truncated[i] = is_truncated

            if not ids:
                active[i] = False
                failed[i] = True
                truncated[i] = True
                truncation_reasons[i] = completion.get("truncation_reason", "empty")
                turn_scores[i].append(0.0)
                continue

            logprob_sums[i] += sum(lps)
            histories[i].extend(ids)
            turns[i].append({"tokens": ids, "loss_mask": [1] * len(ids)})
            turn_logprobs[i].append(lps)
            completed_turns[i] += 1

            if is_truncated:
                active[i] = False
                failed[i] = True
                truncation_reasons[i] = completion.get("truncation_reason", "max_tokens")

            gen_text = completion.get("text")
            visible_text = (
                extract_visible_answer(
                    gen_text,
                    prompt_text=rnd["observation_text"] or "",
                    matched_stop=stop_hit,
                    reference_text=rnd["reference_text"],
                )
                if gen_text is not None
                else None
            )
            if is_truncated and zero_on_truncation:
                score = 0.0
            else:
                judge_ctx = {
                    "generated_text": gen_text,
                    "generated_tokens": ids,
                    "visible_text": visible_text,
                    "reference_text": rnd["reference_text"],
                    "reference_tokens": rnd["reference_tokens"],
                    "reference_answer": rnd["reference_answer"],
                    "prompt_text": rnd["observation_text"] or "",
                    "finish_reason": reason,
                    "truncated": is_truncated,
                    "truncation_reason": truncation_reasons[i],
                    "matched_stop": stop_hit,
                    "turn_index": turn_index,
                    "total_turns": len(norm_rounds),
                    "row": row or {},
                    "turns": turns[i],
                }
                score = _invoke_judge(judge, judge_arity, judge_ctx)
            turn_scores[i].append(score)

            if strict_episode and score <= 0.0:
                failed[i] = True
                active[i] = False

    rewards = []
    total_turns = max(1, len(norm_rounds))
    for i in range(group_size):
        if strict_episode:
            if failed[i] or truncated[i] or completed_turns[i] != len(norm_rounds):
                rewards.append(0.0)
            else:
                rewards.append(sum(turn_scores[i]) / total_turns)
        else:
            if truncated[i] and zero_on_truncation:
                rewards.append(0.0)
            else:
                rewards.append(sum(turn_scores[i]) / total_turns)

    return dict(
        turns=turns,
        turn_logprobs=turn_logprobs,
        rewards=rewards,
        turn_scores=turn_scores,
        logprob_sums=logprob_sums,
        cached=cached,
        prefilled=prefilled,
        generated=generated,
        seconds=seconds,
        finish_reasons=reasons,
        matched_stops=matched,
        truncated=truncated,
        truncation_reasons=truncation_reasons,
        completed_turns=completed_turns,
    )


def attach_reference_logprobs(api, sample_turns, sample_turn_logprobs=None, *, reference_version, temperature):
    """Fetch batched reference logprobs via /v1/logprobs and align them to generated turns."""
    sequences = [[tok for turn in turns for tok in turn["tokens"]] for turns in sample_turns]
    response = api.call("/v1/logprobs", {
        "policy_version": reference_version,
        "temperature": temperature,
        "sequences": sequences,
    })
    ref_seqs = response["logprobs"]
    if len(ref_seqs) != len(sample_turns):
        raise RuntimeError("reference logprobs batch size mismatch")

    kl_sum = 0.0
    kl_tokens = 0
    beh_iter = sample_turn_logprobs if sample_turn_logprobs is not None else [None] * len(sample_turns)
    for turns, beh_list, ref_seq in zip(sample_turns, beh_iter, ref_seqs):
        pos = 0
        for idx, turn in enumerate(turns):
            m = len(turn["tokens"])
            if any(turn["loss_mask"]):
                if pos < 1 or pos - 1 + m > len(ref_seq):
                    raise RuntimeError("reference logprobs length mismatch with generated turn")
                ref_slice = [min(0.0, float(x)) for x in ref_seq[pos - 1:pos - 1 + m]]
                if not all(math.isfinite(x) for x in ref_slice):
                    raise RuntimeError("non-finite reference logprob")
                turn["ref_logprobs"] = ref_slice
                beh = beh_list[idx] if (beh_list is not None and idx < len(beh_list)) else turn.get("behavior_logprobs")
                if beh and len(beh) == m:
                    kl_sum += sum(lp - rp for lp, rp in zip(beh, ref_slice))
                    kl_tokens += m
            pos += m
    return kl_sum / kl_tokens if kl_tokens > 0 else 0.0


def _build_train_turns(turns, turn_logprobs, *, include_behavior, include_ref):
    cleaned = []
    for idx, turn in enumerate(turns):
        item = {"tokens": turn["tokens"], "loss_mask": turn["loss_mask"]}
        if include_behavior and turn_logprobs is not None and idx < len(turn_logprobs) and turn_logprobs[idx] is not None:
            item["behavior_logprobs"] = turn_logprobs[idx]
        if include_ref and "ref_logprobs" in turn:
            item["ref_logprobs"] = turn["ref_logprobs"]
        cleaned.append(item)
    return cleaned


def _make_progress(total):
    try:
        from tqdm import tqdm
        return tqdm(total=total, desc="Online RL", unit="batch")
    except ImportError:
        class _FallbackBar:
            def __init__(self, total):
                self.total = total
                self.n = 0
                self._postfix = ""

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def set_postfix(self, **kwargs):
                self._postfix = " ".join(f"{k}={v}" for k, v in kwargs.items())

            def update(self, n=1):
                self.n += n
                print(f"[{self.n}/{self.total}] {self._postfix}", flush=True)

            @staticmethod
            def write(msg):
                print(msg, flush=True)

        return _FallbackBar(total)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", default="http://127.0.0.1:8848")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--start-row", type=int, default=1, help="first dataset line to process (1-based); earlier lines are skipped")
    p.add_argument("--timeout", type=float, default=3600, help="HTTP response timeout in seconds")
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=2)
    p.add_argument("--max-tokens", "--max-new-tokens", dest="max_new_tokens", type=int,
                   help="per-turn safety cap for repetition (default: server default_max_tokens, normally 1024)")
    p.add_argument("--stop", type=parse_stops,
                   help='JSON array of stop strings; default: server strings; [] explicitly disables stops')
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--algorithm", choices=("grpo", "dr_grpo"), default="grpo",
                   help="grpo: (r-mean)/std; dr_grpo: r-mean with loss divided by "
                        "group-size * max-tokens * turns instead of trained tokens")
    p.add_argument("--lr", type=float, required=True,
                   help="learning rate sent in every train request; custom loops may schedule it per step")
    p.add_argument("--kl-beta", type=float, default=0.0,
                   help="server-side Schulman k3 KL penalty coefficient against reference_version (default: 0.0)")
    p.add_argument("--ppo-clip-low", type=float, default=0.0,
                   help="optional PPO lower clip epsilon sent to /v1/train (default: 0.0)")
    p.add_argument("--ppo-clip-high", type=float, default=0.0,
                   help="optional PPO upper clip epsilon sent to /v1/train (default: 0.0)")
    p.add_argument("--ppo-dual-clip", type=float, default=None,
                   help="optional Dual-Clip PPO upper ratio cap c > 1.0 for negative advantages (0 disables; default: server 3.0)")
    p.add_argument("--tis-cap", type=float, default=0.0,
                   help="optional TIS importance-ratio cap sent to /v1/train (default: 0.0)")
    p.add_argument("--adv-clip", type=float, default=0.0,
                   help="optional symmetric clip bound on advantages before /v1/train (0 disables; default: 0.0)")
    p.add_argument("--adv-length-norm", choices=("none", "seq", "sqrt"), default=None,
                   help="override server Advantage Equilibrium episode length normalization (server default: none)")
    p.add_argument("--adv-length-min-scale", type=float, default=None,
                   help="override lower clamp for Advantage Equilibrium length scale (server default: 0.1)")
    p.add_argument("--adv-length-max-scale", type=float, default=None,
                   help="override upper clamp for Advantage Equilibrium length scale (server default: 1.5)")
    p.add_argument("--adv-neg-scale", type=float, default=None,
                   help="override Advantage Equilibrium negative advantage multiplier, 0.0=Online RFT (server default: 1.0)")
    p.add_argument("--adv-max-neg-pos-ratio", type=float, default=None,
                   help="override Advantage Equilibrium global neg_mass <= ratio * pos_mass cap, 0 disables (server default: 0.0)")
    p.add_argument("--adv-neg-damp-floor", type=float, default=None,
                   help="override Advantage Equilibrium safety floor on negative damping factor (server default: 0.35)")
    l1_cap_group = p.add_mutually_exclusive_group()
    l1_cap_group.add_argument("--adv-l1-cap", dest="adv_preserve_l1_cap", action="store_true", default=None,
                              help="enable Advantage Equilibrium L1 mass upper-bound cap (server default: enabled)")
    l1_cap_group.add_argument("--adv-no-l1-cap", dest="adv_preserve_l1_cap", action="store_false", default=None,
                              help="disable Advantage Equilibrium L1 mass upper-bound cap")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--judge", default="auto",
                   help="built-in verifiable judge (auto, exact, answer, math, tool_call, json) "
                        "or custom module:function taking (ctx_dict) or (generated_tokens, reference_tokens)")
    p.add_argument("--no-strict-episode", action="store_true",
                   help="allow custom continuous judges to average multi-turn rewards without stopping on <=0 turn scores")
    p.add_argument("--allow-truncated-reward", action="store_true",
                   help="pass truncated completions to a custom judge instead of forcing 0.0 reward")
    p.add_argument("--metrics", type=Path, default=Path("online-rl-metrics.jsonl"))
    p.add_argument("--save", action="store_true", help="export adapter/state on each publish")
    p.add_argument("--smoke", action="store_true", help="plumbing test: shorten initial context to 64 tokens; use synthetic +/- advantages if rewards tie")
    args = p.parse_args()

    if not math.isfinite(args.lr) or not 1e-12 <= args.lr <= 10.0:
        p.error("lr must be finite and in 1e-12..10")
    if args.start_row < 1 or not 0 < args.timeout < float("inf"):
        p.error("start-row and timeout must be positive and finite")
    if min(args.steps, args.group_size, args.max_turns) < 1 or args.group_size < 2:
        p.error("positive sizes and group-size >= 2 required")
    if args.max_new_tokens is not None and not 1 <= args.max_new_tokens <= 1048576:
        p.error("max-tokens must be in 1..1048576")
    if not math.isfinite(args.kl_beta) or args.kl_beta < 0.0:
        p.error("kl-beta must be finite and >= 0")
    if not math.isfinite(args.ppo_clip_low) or not 0.0 <= args.ppo_clip_low < 1.0:
        p.error("ppo-clip-low must be finite and in [0, 1)")
    if not math.isfinite(args.ppo_clip_high) or args.ppo_clip_high < 0.0:
        p.error("ppo-clip-high must be finite and >= 0")
    if args.ppo_dual_clip is not None and (
        not math.isfinite(args.ppo_dual_clip) or (args.ppo_dual_clip != 0.0 and args.ppo_dual_clip <= 1.0)
    ):
        p.error("ppo-dual-clip must be 0 or finite > 1.0")
    if not math.isfinite(args.tis_cap) or args.tis_cap < 0.0:
        p.error("tis-cap must be finite and >= 0")
    if not math.isfinite(args.adv_clip) or args.adv_clip < 0.0:
        p.error("adv-clip must be finite and >= 0")
    if args.adv_length_min_scale is not None and (
        not math.isfinite(args.adv_length_min_scale) or not 0.0 < args.adv_length_min_scale <= 1.0
    ):
        p.error("adv-length-min-scale must be finite and in (0, 1]")
    if args.adv_length_max_scale is not None and (
        not math.isfinite(args.adv_length_max_scale) or not 1.0 <= args.adv_length_max_scale <= 100.0
    ):
        p.error("adv-length-max-scale must be finite and in [1, 100]")
    if (
        args.adv_length_min_scale is not None
        and args.adv_length_max_scale is not None
        and args.adv_length_min_scale > args.adv_length_max_scale
    ):
        p.error("adv-length-min-scale must be <= adv-length-max-scale")
    if args.adv_neg_scale is not None and (
        not math.isfinite(args.adv_neg_scale) or not 0.0 <= args.adv_neg_scale <= 2.0
    ):
        p.error("adv-neg-scale must be finite and in [0, 2]")
    if args.adv_max_neg_pos_ratio is not None and (
        not math.isfinite(args.adv_max_neg_pos_ratio) or not 0.0 <= args.adv_max_neg_pos_ratio <= 10.0
    ):
        p.error("adv-max-neg-pos-ratio must be finite and in [0, 10]")
    if args.adv_neg_damp_floor is not None and (
        not math.isfinite(args.adv_neg_damp_floor) or not 0.0 <= args.adv_neg_damp_floor <= 1.0
    ):
        p.error("adv-neg-damp-floor must be finite and in [0, 1]")

    try:
        judge, _, judge_label = resolve_judge(args.judge)
    except Exception as exc:
        p.error(str(exc))

    api = Client(args.url, args.timeout)
    health = api.call("/health")
    if "default_stop" not in health or "default_max_tokens" not in health:
        p.error("server lacks default string stops; rebuild/restart the RL server before running this client")
    if args.max_new_tokens is None:
        args.max_new_tokens = health["default_max_tokens"]
    if health["step"] != health["published_step"]:
        p.error(f"server has unpublished step {health['step']}; POST /v1/publish "
                f"with expected_step={health['step']} and save=true before resuming")
    if args.group_size > health["max_batch"]:
        p.error("group-size exceeds server max_batch")
    if args.kl_beta > 0.0 and not health.get("reference_version"):
        p.error("server /health did not expose reference_version required for --kl-beta > 0")
    adv_eq_override = {}
    if args.adv_length_norm is not None:
        adv_eq_override["length_norm"] = args.adv_length_norm
    if args.adv_length_min_scale is not None:
        adv_eq_override["length_min_scale"] = args.adv_length_min_scale
    if args.adv_length_max_scale is not None:
        adv_eq_override["length_max_scale"] = args.adv_length_max_scale
    if args.adv_neg_scale is not None:
        adv_eq_override["neg_scale"] = args.adv_neg_scale
    if args.adv_max_neg_pos_ratio is not None:
        adv_eq_override["max_neg_pos_ratio"] = args.adv_max_neg_pos_ratio
    if args.adv_neg_damp_floor is not None:
        adv_eq_override["neg_damp_floor"] = args.adv_neg_damp_floor
    if args.adv_preserve_l1_cap is not None:
        adv_eq_override["preserve_l1_cap"] = args.adv_preserve_l1_cap
    send_adv_eq = bool(adv_eq_override)
    if send_adv_eq and not (health.get("advantage_equilibrium") or {}).get("supported"):
        p.error("server /health did not advertise advantage_equilibrium.supported=true; rebuild/restart the RL server")

    version = health["policy_version"]
    reference_version = health.get("reference_version")
    use_behavior_lp = args.ppo_clip_low > 0.0 or args.ppo_clip_high > 0.0 or args.tis_cap > 0.0
    strict_episode = not args.no_strict_episode
    zero_on_truncation = not args.allow_truncated_reward
    updates = 0
    step_num = health["step"]

    with args.data.open() as source, args.metrics.open("a") as metrics, _make_progress(args.steps) as bar:
        for line_number, line in enumerate(source, 1):
            if line_number < args.start_row:
                continue
            if not line.strip():
                continue
            if bar.n >= args.steps:
                break
            row = json.loads(line)
            rounds = load_row_rounds(api, row, max_turns=args.max_turns)
            if not rounds or not rounds[0]["observation_tokens"]:
                continue
            if args.smoke:
                rounds[0]["observation_tokens"] = rounds[0]["observation_tokens"][-64:]
            if len(rounds[0]["observation_tokens"]) >= health["ctx"]:
                bar.write(f"skip row {line_number}: initial prompt leaves no generation capacity in ctx {health['ctx']}")
                continue

            started = time.monotonic()
            rollout = collect_rollouts(
                api,
                rounds,
                group_size=args.group_size,
                version=version,
                max_tokens=args.max_new_tokens,
                ctx=health["ctx"],
                temperature=args.temperature,
                seed=args.seed + bar.n * args.max_turns,
                judge=judge,
                stop=args.stop,
                row=row,
                strict_episode=strict_episode,
                zero_on_truncation=zero_on_truncation,
            )
            turns, rewards = rollout["turns"], rollout["rewards"]
            cached, prefilled, generated = rollout["cached"], rollout["prefilled"], rollout["generated"]
            rollout_seconds = rollout["seconds"]

            # Exclude empty / 0-trained-token samples from group stats and training.
            trainable_indices = [
                i for i, sample in enumerate(turns)
                if sum(sum(t["loss_mask"]) for t in sample) > 0
            ]
            trainable_rewards = [rewards[i] for i in trainable_indices]
            mean = statistics.mean(trainable_rewards) if trainable_rewards else 0.0
            std = statistics.pstdev(trainable_rewards) if len(trainable_rewards) >= 2 else 0.0
            pass_rate = (
                sum(1 for r in trainable_rewards if r >= 1.0) / len(trainable_rewards)
                if trainable_rewards
                else 0.0
            )
            masked = sum(
                sum(t["loss_mask"])
                for i in trainable_indices
                for t in turns[i]
            )
            budget = max(1, len(trainable_indices) * args.max_new_tokens * len(rounds))
            advantages = group_advantages(
                trainable_rewards,
                args.algorithm,
                trained_tokens=masked,
                token_budget=budget,
            )
            if args.adv_clip > 0.0:
                advantages = [max(-args.adv_clip, min(args.adv_clip, a)) for a in advantages]
            synthetic = args.smoke and len(trainable_indices) >= 2 and all(a == 0.0 for a in advantages)
            if synthetic:
                scale = masked / budget if args.algorithm == "dr_grpo" else 1.0
                advantages = [scale if idx % 2 == 0 else -scale for idx in range(len(trainable_indices))]

            skipped_reason = None
            if len(trainable_indices) < 2:
                skipped_reason = "insufficient_trainable_samples"
            elif all(a == 0.0 for a in advantages):
                skipped_reason = "all_zero_reward" if mean <= 0.0 else "zero_variance"

            kl_mean = 0.0
            publish_seconds = 0.0
            if skipped_reason is not None:
                train = {
                    "loss": 0.0,
                    "grad_norm": 0.0,
                    "grad_norm_clipped": False,
                    "grad_norm_post_clip": 0.0,
                    "grad_clip_scale": 1.0,
                    "learning_rate": args.lr,
                    "step": step_num,
                    "trained_tokens": masked,
                    "total_tokens": sum(len(t["tokens"]) for i in trainable_indices for t in turns[i]),
                    "seconds": 0.0,
                    "updated": False,
                }
                rollout_loss = 0.0
            else:
                trainable_turns = [turns[i] for i in trainable_indices]
                trainable_lps = [rollout["turn_logprobs"][i] for i in trainable_indices]
                if args.kl_beta > 0.0:
                    kl_mean = attach_reference_logprobs(
                        api,
                        trainable_turns,
                        trainable_lps,
                        reference_version=reference_version,
                        temperature=args.temperature,
                    )
                train_body = {
                    "policy_version": version,
                    "temperature": args.temperature,
                    "learning_rate": args.lr,
                    "samples": [
                        {
                            "turns": _build_train_turns(
                                t,
                                lps,
                                include_behavior=use_behavior_lp,
                                include_ref=args.kl_beta > 0.0,
                            ),
                            "advantages": a,
                        }
                        for t, lps, a in zip(trainable_turns, trainable_lps, advantages)
                    ],
                }
                if args.kl_beta > 0.0:
                    train_body["kl_beta"] = args.kl_beta
                if args.ppo_clip_low > 0.0:
                    train_body["ppo_clip_low"] = args.ppo_clip_low
                if args.ppo_clip_high > 0.0:
                    train_body["ppo_clip_high"] = args.ppo_clip_high
                if args.ppo_dual_clip is not None:
                    train_body["ppo_dual_clip"] = args.ppo_dual_clip
                if args.tis_cap > 0.0:
                    train_body["tis_cap"] = args.tis_cap
                if adv_eq_override:
                    train_body["advantage_equilibrium"] = dict(adv_eq_override)

                train = api.call("/v1/train", train_body)
                step_num = train["step"]
                if train["updated"]:
                    publish_started = time.monotonic()
                    published = api.call("/v1/publish", {"expected_step": train["step"], "save": args.save})
                    publish_seconds = time.monotonic() - publish_started
                    version = published["policy_version"]
                    updates += 1
                denom = max(1, train["trained_tokens"])
                rollout_loss = -sum(
                    a * rollout["logprob_sums"][i]
                    for i, a in zip(trainable_indices, advantages)
                ) / denom

            adv_eq_enabled = bool((train.get("advantage_equilibrium") or {}).get("enabled"))
            elapsed = time.monotonic() - started
            report = dict(
                row=line_number,
                verifier=judge_label,
                algorithm=args.algorithm,
                reward=mean,
                reward_std=std,
                pass_rate=pass_rate,
                rewards=rewards,
                loss=train["loss"],
                rollout_loss=rollout_loss,
                loss_abs_error=None if adv_eq_enabled else abs(train["loss"] - rollout_loss),
                kl_mean=kl_mean,
                grad_norm=train["grad_norm"],
                grad_norm_clipped=bool(train.get("grad_norm_clipped", False)),
                grad_norm_post_clip=train.get("grad_norm_post_clip", train["grad_norm"]),
                grad_clip_scale=train.get("grad_clip_scale", 1.0),
                learning_rate=train["learning_rate"],
                step=train["step"],
                updated=train["updated"],
                skipped_reason=skipped_reason,
                synthetic_advantages=synthetic,
                generated_tokens=generated,
                max_tokens=args.max_new_tokens,
                stop=health["default_stop"] if args.stop is None else args.stop,
                finish_reasons=rollout["finish_reasons"],
                matched_stops=rollout["matched_stops"],
                truncated_samples=sum(rollout["truncated"]),
                truncation_reasons=rollout["truncation_reasons"],
                completed_turns=rollout["completed_turns"],
                turns=len(rounds),
                trained_tokens=train["trained_tokens"],
                total_tokens=train["total_tokens"],
                rollout_tokens_per_second=generated / max(rollout_seconds, 1e-9),
                rollout_seconds=rollout_seconds,
                train_seconds=train["seconds"],
                publish_seconds=publish_seconds,
                train_tokens_per_second=train["total_tokens"] / max(train["seconds"], 1e-9) if train["updated"] else 0.0,
                seconds=elapsed,
                cache_hit_rate=cached / max(1, cached + prefilled),
                policy_version=version,
            )
            if "grad_norm_b" in train and "grad_norm_a" in train:
                report["grad_norm_b"] = train["grad_norm_b"]
                report["grad_norm_a"] = train["grad_norm_a"]
            if "advantage_equilibrium" in train:
                report["advantage_equilibrium"] = train["advantage_equilibrium"]
            metrics.write(json.dumps(report, allow_nan=False) + "\n")
            metrics.flush()
            bar.set_postfix(
                reward=f"{mean:.3f}",
                pass_rate=f"{pass_rate:.0%}",
                std=f"{std:.3f}",
                loss=f"{train['loss']:.4f}",
                grad=f"{train['grad_norm']:.3g}",
                step=train["step"],
                cache=f"{report['cache_hit_rate']:.0%}",
                tok_s=f"{generated / max(elapsed, 1e-9):.1f}",
                trunc=report["truncated_samples"],
            )
            bar.update()
    print(f"Completed {updates} optimizer updates; policy={version}; metrics={args.metrics}")


if __name__ == "__main__":
    main()
