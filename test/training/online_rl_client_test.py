"""CPU regression for verifiable RLVR rewards, strict multi-turn episodes, and GRPO/KL plumbing."""
import argparse
import copy
import http.server
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest

spec = importlib.util.spec_from_file_location(
    "online_rl", Path(__file__).resolve().parents[2] / "tools/online_rl.py")
online_rl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(online_rl)


def completion(tokens, reason="stop", matched="</tool_call>", truncation=None, text=None, logprobs=None):
    row = dict(
        tokens=list(tokens),
        logprobs=list(logprobs) if logprobs is not None else [-1.0] * len(tokens),
        finish_reason=reason,
        truncated=reason == "length",
    )
    if matched is not None:
        row["matched_stop"] = matched
    if truncation:
        row["truncation_reason"] = truncation
    if text is not None:
        row["text"] = text
    return row


class FakeAPI:
    def __init__(self, batches=None, *, tokenize_map=None, logprobs_batches=None):
        self.batches = list(batches or [])
        self.tokenize_map = dict(tokenize_map or {})
        self.logprobs_batches = list(logprobs_batches or [])
        self.requests = []

    def call(self, path, body):
        self.requests.append((path, copy.deepcopy(body)))
        if path == "/v1/tokenize":
            text = body["text"]
            if text in self.tokenize_map:
                return {"tokens": list(self.tokenize_map[text])}
            return {"tokens": [ord(ch) for ch in text[:16]] or [1]}
        if path == "/v1/logprobs":
            return {"logprobs": self.logprobs_batches.pop(0)}
        assert path == "/v1/completions", path
        batch = self.batches.pop(0)
        return dict(
            policy_version="v",
            completions=batch,
            cached_prompt_tokens=0,
            prefill_tokens=sum(map(len, body["prompts"])),
            generated_tokens=sum(len(c["tokens"]) for c in batch),
            seconds=1.0,
        )


class VerifiableRewardTest(unittest.TestCase):
    def test_token_f1_removed_and_wrong_answers_with_high_overlap_get_zero(self):
        self.assertFalse(hasattr(online_rl, "token_f1"))
        # Same thinking words and almost identical tokens, wrong final number -> strictly 0.0
        ctx = dict(
            prompt_text="User: What is 21 + 21?\n\nAssistant: <think",
            generated_text=">21 + 21 = 42 so the final answer is obvious.</think>\n<answer>43</answer>",
            generated_tokens=[1, 2, 3],
            reference_text=">21 + 21 = 42 so the final answer is obvious.</think>\n<answer>42</answer>",
            reference_tokens=[1, 2, 4],
            finish_reason="stop",
            truncated=False,
            matched_stop="</answer>",
        )
        self.assertEqual(online_rl.judge_auto(ctx), 0.0)
        self.assertEqual(online_rl.judge_answer(ctx), 0.0)
        self.assertEqual(online_rl.judge_math(ctx), 0.0)
        self.assertEqual(online_rl.judge_exact(ctx), 0.0)

        # Completely different reasoning, right final answer -> 1.0
        right = dict(ctx, generated_text=">Short check.</think>\n<answer>42</answer>")
        self.assertEqual(online_rl.judge_auto(right), 1.0)
        self.assertEqual(online_rl.judge_answer(right), 1.0)

    def test_token_only_exact_rejects_reordered_and_partial_overlap(self):
        base = dict(generated_text=None, reference_text=None, finish_reason="stop", truncated=False)
        self.assertEqual(online_rl.judge_exact(dict(base, generated_tokens=[10, 11], reference_tokens=[10, 11])), 1.0)
        self.assertEqual(online_rl.judge_exact(dict(base, generated_tokens=[11, 10], reference_tokens=[10, 11])), 0.0)
        self.assertEqual(online_rl.judge_exact(dict(base, generated_tokens=[10, 99], reference_tokens=[10, 11])), 0.0)
        self.assertEqual(online_rl.judge_exact(dict(base, generated_tokens=[10, 11], reference_tokens=[10, 11], truncated=True)), 0.0)

    def test_think_boundary_and_truncation_and_answer_stuffing_rejected(self):
        # RWKV continuation prompt ending with `<think` requires leading `>` and closing `</think>`
        unclosed = dict(
            prompt_text="User: 2+2?\n\nAssistant: <think",
            generated_text=">2+2=4 so <answer>4</answer>",
            generated_tokens=[1, 2],
            reference_text=">ok</think>\n<answer>4</answer>",
            finish_reason="stop",
            truncated=False,
        )
        self.assertEqual(online_rl.judge_auto(unclosed), 0.0)

        # Fake Think (`></think>\n<answer>4</answer>`) succeeds
        fake_think = dict(unclosed, generated_text="></think>\n<answer>4</answer>")
        self.assertEqual(online_rl.judge_auto(fake_think), 1.0)

        # Truncated right answer gets 0.0
        trunc = dict(fake_think, finish_reason="length", truncated=True)
        self.assertEqual(online_rl.judge_auto(trunc), 0.0)

        # Multiple <answer> tags (answer stuffing) rejected
        stuffed = dict(fake_think, generated_text=">ok</think>\n<answer>3</answer><answer>4</answer>")
        self.assertEqual(online_rl.judge_auto(stuffed), 0.0)

        # Plain reference answer rejects prose substring guessing ("maybe 4 or 5")
        prose_hack = dict(
            prompt_text="User: 2+2?\n\nAssistant:",
            generated_text="<think>hmm</think>\nMaybe 4 or 5?",
            generated_tokens=[1, 2],
            reference_text="4",
            row={"answer": "4"},
            finish_reason="stop",
            truncated=False,
        )
        self.assertEqual(online_rl.judge_auto(prose_hack), 0.0)

        # Trailing turn-delimiter stop (`\n\nUser:`) stripped cleanly
        stopped = dict(
            prompt_text="User: 2+2?\n\nAssistant:",
            generated_text="<think>ok</think>\n4\n\nUser:",
            generated_tokens=[1, 2],
            reference_text="4",
            matched_stop="\n\nUser:",
            finish_reason="stop",
            truncated=False,
        )
        self.assertEqual(online_rl.judge_exact(stopped), 1.0)

    def test_math_verifier_nested_boxed_rationals_percent_and_tuples(self):
        def check(gen, ref):
            return online_rl.judge_math(dict(
                prompt_text="User: solve\n\nAssistant:",
                generated_text=gen,
                generated_tokens=[1],
                reference_text=ref,
                finish_reason="stop",
                truncated=False,
            ))

        self.assertEqual(check(r"<think>ok</think>Hence $\boxed{\frac{1}{2}}$.", r"\boxed{0.5}"), 1.0)
        self.assertEqual(check(r"\boxed{-\dfrac{3}{6}}", r"\boxed{-0.5}"), 1.0)
        self.assertEqual(check(r"\boxed{1,000.0}", r"\boxed{1000}"), 1.0)
        self.assertEqual(check(r"\boxed{50\%}", r"\boxed{0.5}"), 1.0)
        self.assertEqual(check(r"\boxed{50\%}", r"\boxed{50}"), 0.0)
        self.assertEqual(check(r"\boxed{(1, 2)}", r"\boxed{(1,2)}"), 1.0)
        self.assertEqual(check(r"\boxed{(2, 1)}", r"\boxed{(1, 2)}"), 0.0)
        self.assertEqual(check("#### 42", "#### 42.0"), 1.0)
        # Missing \boxed when reference requires \boxed -> 0.0
        self.assertEqual(check("The answer is 0.5.", r"\boxed{0.5}"), 0.0)
        # Unclosed \boxed -> 0.0
        self.assertEqual(check(r"\boxed{\frac{1}{2}", r"\boxed{0.5}"), 0.0)

    def test_tool_call_and_json_verifiers_enforce_structure_and_types(self):
        ref = '>plan</think>\n<tool_call>{"name":"read","arguments":{"path":"a.py","offset":1}}</tool_call>'
        base = dict(
            prompt_text="User: read\n\nAssistant: <think",
            generated_tokens=[1],
            reference_text=ref,
            finish_reason="stop",
            truncated=False,
            matched_stop="</tool_call>",
        )
        # Reordered JSON keys + different thinking -> 1.0
        ok = dict(base, generated_text='>other</think>\n<tool_call>{"arguments":{"offset":1,"path":"a.py"},"name":"read"}</tool_call>')
        self.assertEqual(online_rl.judge_auto(ok), 1.0)

        # OpenAI function wrapper normalized cleanly -> 1.0
        wrapped = dict(base, generated_text='>x</think>\n<tool_call>{"type":"function","function":{"name":"read","arguments":"{\\"path\\":\\"a.py\\",\\"offset\\":1}"}}</tool_call>')
        self.assertEqual(online_rl.judge_tool_call(wrapped), 1.0)

        # Bool vs int mismatch (True != 1) -> 0.0
        bool_bug = dict(base, generated_text='>x</think>\n<tool_call>{"name":"read","arguments":{"path":"a.py","offset":true}}</tool_call>')
        self.assertEqual(online_rl.judge_tool_call(bool_bug), 0.0)

        # Wrong path despite high token overlap -> 0.0
        wrong_arg = dict(base, generated_text='>plan</think>\n<tool_call>{"name":"read","arguments":{"path":"b.py","offset":1}}</tool_call>')
        self.assertEqual(online_rl.judge_auto(wrong_arg), 0.0)

        # <tool_call> only inside <think>, not in visible output -> 0.0
        in_think = dict(base, generated_text='>I will emit <tool_call>{"name":"read","arguments":{"path":"a.py","offset":1}}</tool_call></think>\nDone.')
        self.assertEqual(online_rl.judge_auto(in_think), 0.0)

        # Strict JSON verifier rejects NaN, duplicate keys, and bool/int confusion
        jctx = lambda g, r: online_rl.judge_json(dict(
            prompt_text="User: json\n\nAssistant:",
            generated_text=g,
            generated_tokens=[1],
            reference_text=r,
            finish_reason="stop",
            truncated=False,
        ))
        self.assertEqual(jctx('```json\n{"a": 1, "b": true}\n```', '{"b": true, "a": 1}'), 1.0)
        self.assertEqual(jctx('{"a": true, "b": 1}', '{"a": 1, "b": true}'), 0.0)
        self.assertEqual(jctx('{"a": 1, "a": 1}', '{"a": 1}'), 0.0)
        self.assertEqual(jctx('{"a": NaN}', '{"a": NaN}'), 0.0)


class RolloutTest(unittest.TestCase):
    def collect(self, api, rounds, **kwargs):
        options = dict(group_size=2, version="v", max_tokens=1024, ctx=4096,
                       temperature=1.0, seed=3, judge=online_rl.judge_exact)
        options.update(kwargs)
        return online_rl.collect_rollouts(api, rounds, **options)

    def test_truncated_or_failed_turn_stops_offline_replay_and_gives_zero(self):
        # Sample 0 passes turn 0 and turn 1 -> 1.0.
        # Sample 1 is truncated on turn 0 -> no turn-1 replay, reward 0.0.
        api = FakeAPI([
            [completion([10, 11]), completion([20, 21, 22], "length", None, "max_tokens")],
            [completion([12], matched="\n\nUser:")],
        ])
        result = self.collect(api, [([1, 2], [10, 11]), ([3], [12])])
        self.assertEqual(api.requests[1][1]["prompts"], [[1, 2, 10, 11, 3]])
        self.assertNotIn("stop", api.requests[0][1])
        self.assertEqual(api.requests[0][1]["max_tokens"], 1024)
        self.assertEqual(result["completed_turns"], [2, 1])
        self.assertEqual(result["truncated"], [False, True])
        self.assertEqual(result["truncation_reasons"], [None, "max_tokens"])
        self.assertEqual(result["turns"][1], [
            dict(tokens=[1, 2], loss_mask=[0, 0]),
            dict(tokens=[20, 21, 22], loss_mask=[1, 1, 1]),
        ])
        self.assertEqual(result["logprob_sums"], [-3.0, -3.0])
        self.assertEqual(result["generated"], 6)
        self.assertEqual(result["rewards"], [1.0, 0.0])

    def test_wrong_turn0_stops_offline_replay_and_right_turn0_with_truncated_turn1_gets_zero(self):
        # Sample 0 gets turn 0 right ([10]) but hits max_tokens on turn 1 -> reward 0.0 (no partial 0.5!).
        # Sample 1 gets turn 0 WRONG ([99]) -> offline turn-1 observation is NOT replayed, reward 0.0.
        api = FakeAPI([
            [completion([10]), completion([99])],
            [completion([11], "length", None, "max_tokens")],
        ])
        result = self.collect(api, [([1, 2], [10]), ([3], [11])])
        # Only sample 0 proceeds to turn 1.
        self.assertEqual(len(api.requests), 2)
        self.assertEqual(api.requests[1][1]["prompts"], [[1, 2, 10, 3]])
        self.assertEqual(result["completed_turns"], [2, 1])
        self.assertEqual(result["rewards"], [0.0, 0.0])

    def test_context_uses_actual_lengths_not_worst_case_cap(self):
        api = FakeAPI([[completion([10]), completion([10, 21])], [completion([11])]])
        # Sample 0 passes turn 0 & turn 1; sample 1 fails turn 0 or overflows ctx before turn 1.
        result = self.collect(api, [([1, 2], [10]), ([3], [11])], ctx=5,
                              judge=lambda ctx: 1.0, strict_episode=False)
        self.assertEqual(len(api.requests), 2)
        self.assertEqual(api.requests[1][1]["prompts"], [[1, 2, 10, 3]])
        self.assertEqual(result["truncated"], [False, True])
        self.assertEqual(result["truncation_reasons"][1], "context_length")
        self.assertEqual(len(result["turns"][1]), 2)
        # Truncated episode gets 0.0 even when turn 0 scored 1.0.
        self.assertEqual(result["rewards"], [1.0, 0.0])

    def test_empty_completion_handled_without_crash(self):
        api = FakeAPI([[completion([10]), completion([], "length", None, "context_length")]])
        result = self.collect(api, [([1], [10])])
        self.assertEqual(result["rewards"], [1.0, 0.0])
        self.assertEqual(result["truncated"], [False, True])
        self.assertEqual(result["completed_turns"], [1, 0])

    def test_all_truncated_stops_the_group(self):
        api = FakeAPI([[completion([10], "length", None, "max_tokens"),
                        completion([20], "length", None, "context_length")]])
        result = self.collect(api, [([1], [10]), ([2], [11])], stop=["END"])
        self.assertEqual(len(api.requests), 1)
        self.assertEqual(api.requests[0][1]["stop"], ["END"])
        self.assertEqual(result["completed_turns"], [1, 1])
        self.assertEqual(result["truncated"], [True, True])
        self.assertEqual(result["rewards"], [0.0, 0.0])

    def test_legacy_two_arg_custom_judge_supported_with_truncation_gate(self):
        api = FakeAPI([[completion([10, 11]), completion([10, 11], "length", None, "max_tokens")]])
        legacy_judge = lambda gen, ref: 1.0 if gen == ref else 0.0
        result = self.collect(api, [([1], [10, 11])], judge=legacy_judge)
        self.assertEqual(result["rewards"], [1.0, 0.0])

    def test_load_row_rounds_supports_prompt_answer_and_segments(self):
        api = FakeAPI(tokenize_map={"User: 2+2?\nAssistant:": [1, 2, 3], "4": [4]})
        rounds = online_rl.load_row_rounds(api, {"prompt": "User: 2+2?\nAssistant:", "answer": 4}, max_turns=2)
        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0]["observation_tokens"], [1, 2, 3])
        self.assertEqual(rounds[0]["reference_answer"], "4")

    def test_attach_reference_logprobs_aligns_multiturn_generated_slices(self):
        # Full seq: obs0 [1,2] + gen0 [10,11] + obs1 [3] + gen1 [12] -> len 6, logprobs len 5
        turns = [
            {"tokens": [1, 2], "loss_mask": [0, 0]},
            {"tokens": [10, 11], "loss_mask": [1, 1]},
            {"tokens": [3], "loss_mask": [0]},
            {"tokens": [12], "loss_mask": [1]},
        ]
        beh = [None, [-0.5, -0.5], None, [-0.5]]
        api = FakeAPI(logprobs_batches=[[[-9.0, -1.0, -2.0, -9.0, -3.0]]])
        kl = online_rl.attach_reference_logprobs(
            api, [turns], [beh], reference_version="ref-v0", temperature=1.0,
        )
        # gen0 at indices 2,3 -> ref_seq[1:3] = [-1.0, -2.0]; gen1 at index 5 -> ref_seq[4:5] = [-3.0]
        self.assertEqual(turns[1]["ref_logprobs"], [-1.0, -2.0])
        self.assertEqual(turns[3]["ref_logprobs"], [-3.0])
        # mean(beh - ref) = (( -0.5 - -1.0 ) + ( -0.5 - -2.0 ) + ( -0.5 - -3.0 )) / 3 = (0.5 + 1.5 + 2.5) / 3 = 1.5
        self.assertAlmostEqual(kl, 1.5)

    def test_stop_cli_json_and_explicit_disable(self):
        self.assertEqual(online_rl.parse_stops(r'["</tool_call>", "\n\nUser:"]'),
                         ["</tool_call>", "\n\nUser:"])
        self.assertEqual(online_rl.parse_stops("[]"), [])
        stops = [f"stop-{i}" for i in range(64)]
        self.assertEqual(online_rl.parse_stops(json.dumps(stops)), stops)
        with self.assertRaises(argparse.ArgumentTypeError):
            online_rl.parse_stops(json.dumps(stops + ["extra"]))
        self.assertEqual(online_rl.parse_stops('["结束"]'), ["结束"])
        for value in ('[""]', 'null', '"END"', '[1]', '[', '["' + 'x' * 257 + '"]',
                      '["' + '中' * 86 + '"]', r'["\ud800"]'):
            with self.assertRaises(argparse.ArgumentTypeError):
                online_rl.parse_stops(value)


class AdvantageTest(unittest.TestCase):
    def test_grpo_divides_by_group_std_and_zeros_float_ulp_ties(self):
        self.assertEqual(online_rl.group_advantages([1.0, 0.0, 1.0, 0.0], "grpo"),
                         [1.0, -1.0, 1.0, -1.0])
        self.assertEqual(online_rl.group_advantages([0.5, 0.5], "grpo"), [0.0, 0.0])
        # Tied floats that produce ULP noise in (r - mean) must yield exact 0.0.
        self.assertEqual(online_rl.group_advantages([0.3, 0.3, 0.3], "grpo"), [0.0, 0.0, 0.0])
        self.assertEqual(online_rl.group_advantages([0.7, 0.7, 0.7], "dr_grpo", trained_tokens=10, token_budget=20),
                         [0.0, 0.0, 0.0])
        with self.assertRaises(ValueError):
            online_rl.group_advantages([1.0, float("nan")], "grpo")

    def test_dr_grpo_centers_and_uses_constant_divisor(self):
        rewards = [1.0, 0.0, 0.5, 0.5]
        advantages = online_rl.group_advantages(rewards, "dr_grpo", trained_tokens=30,
                                                token_budget=120)
        self.assertEqual(advantages, [0.125, -0.125, 0.0, 0.0])
        logprob_sums = [-2.0, -6.0, -1.0, -1.0]
        server = -sum(a * lp for a, lp in zip(advantages, logprob_sums)) / 30
        mean = sum(rewards) / len(rewards)
        expected = -sum((r - mean) * lp for r, lp in zip(rewards, logprob_sums)) / 120
        self.assertAlmostEqual(server, expected)
        with self.assertRaises(ValueError):
            online_rl.group_advantages(rewards, "ppo")


class EndToEndLoopTest(unittest.TestCase):
    def test_main_skips_all_wrong_group_and_trains_with_kl_on_mixed_group(self):
        calls = []
        state = {"step": 0, "published_step": 0, "version": "v0", "batch_idx": 0}
        # Batch 0: both answers wrong (high token overlap!) -> rewards [0.0, 0.0] -> must NOT call /v1/train.
        # Batch 1: sample 0 right, sample 1 wrong -> rewards [1.0, 0.0] -> calls /v1/logprobs, /v1/train, /v1/publish.
        batches = [
            [
                completion([10, 11], text=">21+21=42 so answer is clear</think>\n<answer>43</answer>", matched="</answer>", logprobs=[-0.4, -0.6]),
                completion([10, 12], text=">21+21=42 so answer is clear</think>\n<answer>41</answer>", matched="</answer>", logprobs=[-0.5, -0.5]),
            ],
            [
                completion([10, 13], text=">check</think>\n<answer>42</answer>", matched="</answer>", logprobs=[-0.2, -0.3]),
                completion([10, 14], text=">21+21=42</think>\n<answer>99</answer>", matched="</answer>", logprobs=[-0.4, -0.6]),
            ],
        ]

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, payload):
                raw = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                calls.append(("GET", self.path, None))
                assert self.path == "/health"
                self._send(200, {
                    "status": "ok",
                    "step": state["step"],
                    "published_step": state["published_step"],
                    "policy_version": state["version"],
                    "reference_version": "ref-v0",
                    "ctx": 512,
                    "max_batch": 8,
                    "default_max_tokens": 64,
                    "default_stop": ["</tool_call>", "</answer>", "\n\nUser:"],
                })

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length)) if length else None
                calls.append(("POST", self.path, body))
                if self.path == "/v1/tokenize":
                    self._send(200, {"tokens": [1, 2, 3]})
                elif self.path == "/v1/completions":
                    batch = batches[state["batch_idx"]]
                    state["batch_idx"] += 1
                    self._send(200, {
                        "policy_version": state["version"],
                        "completions": batch,
                        "cached_prompt_tokens": 0,
                        "prefill_tokens": 6,
                        "generated_tokens": 4,
                        "seconds": 0.1,
                    })
                elif self.path == "/v1/logprobs":
                    seqs = body["sequences"]
                    self._send(200, {"logprobs": [[-1.0] * (len(seq) - 1) for seq in seqs]})
                elif self.path == "/v1/train":
                    state["step"] += 1
                    self._send(200, {
                        "loss": 0.1,
                        "grad_norm": 0.5,
                        "grad_norm_clipped": True,
                        "grad_norm_post_clip": 0.25,
                        "grad_clip_scale": 0.5,
                        "grad_norm_b": 0.4,
                        "grad_norm_a": 0.3,
                        "learning_rate": body["learning_rate"],
                        "step": state["step"],
                        "trained_tokens": 4,
                        "total_tokens": 10,
                        "seconds": 0.1,
                        "updated": True,
                    })
                elif self.path == "/v1/publish":
                    state["published_step"] = body["expected_step"]
                    state["version"] = f"v{state['published_step']}"
                    self._send(200, {"policy_version": state["version"], "step": state["published_step"]})
                else:
                    self._send(404, {"error": "not found"})

        httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                data_path = Path(tmp) / "data.jsonl"
                metrics_path = Path(tmp) / "metrics.jsonl"
                row = {"prompt": "User: What is 21+21?\n\nAssistant: <think", "answer": "42"}
                data_path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
                old_argv = sys.argv
                sys.argv = [
                    "online_rl.py",
                    "--url", f"http://127.0.0.1:{port}",
                    "--data", str(data_path),
                    "--steps", "2",
                    "--group-size", "2",
                    "--lr", "1e-5",
                    "--kl-beta", "0.05",
                    "--adv-clip", "0.5",
                    "--ppo-dual-clip", "3.0",
                    "--metrics", str(metrics_path),
                ]
                try:
                    online_rl.main()
                finally:
                    sys.argv = old_argv

                records = [json.loads(line) for line in metrics_path.read_text().splitlines()]
                self.assertEqual(len(records), 2)
                # Batch 0: both wrong -> skipped /v1/train completely.
                self.assertFalse(records[0]["updated"])
                self.assertFalse(records[0]["grad_norm_clipped"])
                self.assertEqual(records[0]["grad_norm_post_clip"], 0.0)
                self.assertEqual(records[0]["grad_clip_scale"], 1.0)
                self.assertEqual(records[0]["skipped_reason"], "all_zero_reward")
                self.assertEqual(records[0]["rewards"], [0.0, 0.0])
                self.assertEqual(records[0]["pass_rate"], 0.0)
                # Batch 1: 1 right, 1 wrong -> trained once with k3 KL ref_logprobs and published.
                self.assertTrue(records[1]["updated"])
                self.assertTrue(records[1]["grad_norm_clipped"])
                self.assertAlmostEqual(records[1]["grad_norm_post_clip"], 0.25)
                self.assertAlmostEqual(records[1]["grad_clip_scale"], 0.5)
                self.assertAlmostEqual(records[1]["grad_norm_b"], 0.4)
                self.assertAlmostEqual(records[1]["grad_norm_a"], 0.3)
                self.assertIsNone(records[1]["skipped_reason"])
                self.assertEqual(records[1]["rewards"], [1.0, 0.0])
                self.assertEqual(records[1]["pass_rate"], 0.5)
                self.assertGreater(records[1]["kl_mean"], 0.0)
                train_calls = [body for _, path, body in calls if path == "/v1/train"]
                self.assertEqual(len(train_calls), 1)
                self.assertEqual(train_calls[0]["kl_beta"], 0.05)
                self.assertEqual(train_calls[0]["ppo_dual_clip"], 3.0)
                for sample in train_calls[0]["samples"]:
                    self.assertLessEqual(abs(sample["advantages"]), 0.5)
                    self.assertEqual(sample["turns"][1]["ref_logprobs"], [-1.0, -1.0])
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_main_forwards_advantage_equilibrium_and_requires_health_support(self):
        calls = []

        def make_server(supported, server_adv_eq_enabled=True):
            state = {"step": 0, "published_step": 0, "version": "v0"}

            class Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, format, *args):
                    pass

                def _send(self, code, payload):
                    data = json.dumps(payload).encode()
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def do_GET(self):
                    if self.path == "/health":
                        payload = {
                            "default_stop": ["</answer>"],
                            "default_max_tokens": 16,
                            "step": state["step"],
                            "published_step": state["published_step"],
                            "max_batch": 8,
                            "ctx": 128,
                            "policy_version": state["version"],
                            "reference_version": "v0",
                        }
                        if supported:
                            payload["advantage_equilibrium"] = {"supported": True}
                        self._send(200, payload)
                    else:
                        self._send(404, {"error": "not found"})

                def do_POST(self):
                    length = int(self.headers.get("Content-Length", "0"))
                    body = json.loads(self.rfile.read(length).decode())
                    calls.append((self.path, body))
                    if self.path == "/v1/tokenize":
                        self._send(200, {"tokens": [1, 2, 3]})
                    elif self.path == "/v1/completions":
                        self._send(200, {
                            "policy_version": state["version"],
                            "completions": [
                                completion([4, 5], matched="</answer>", text=">ok</think><answer>42</answer>"),
                                completion([6, 7], matched="</answer>", text=">no</think><answer>99</answer>"),
                            ],
                            "cached_prompt_tokens": 0,
                            "prefill_tokens": 6,
                            "generated_tokens": 4,
                            "seconds": 0.1,
                        })
                    elif self.path == "/v1/train":
                        state["step"] += 1
                        resp = {
                            "loss": 0.1,
                            "grad_norm": 0.2,
                            "learning_rate": body["learning_rate"],
                            "step": state["step"],
                            "trained_tokens": 4,
                            "total_tokens": 10,
                            "seconds": 0.1,
                            "updated": True,
                        }
                        if supported:
                            resp["advantage_equilibrium"] = {
                                "enabled": server_adv_eq_enabled,
                                "eff_neg_pos_ratio": 1.0,
                                "neg_damp_applied": 1.0,
                                "l1_rescale_applied": 1.0,
                            }
                        self._send(200, resp)
                    elif self.path == "/v1/publish":
                        state["published_step"] = body["expected_step"]
                        state["version"] = f"v{state['published_step']}"
                        self._send(200, {"policy_version": state["version"], "step": state["published_step"]})
                    else:
                        self._send(404, {"error": "not found"})

            httpd = http.server.HTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            return httpd

        def run_client(httpd, extra_argv):
            calls.clear()
            with tempfile.TemporaryDirectory() as tmp:
                data_path = Path(tmp) / "data.jsonl"
                metrics_path = Path(tmp) / "metrics.jsonl"
                data_path.write_text(json.dumps({"prompt": "User: 21+21?\n\nAssistant: <think", "answer": "42"}) + "\n")
                old_argv = sys.argv
                sys.argv = [
                    "online_rl.py",
                    "--url", f"http://127.0.0.1:{httpd.server_address[1]}",
                    "--data", str(data_path),
                    "--steps", "1",
                    "--group-size", "2",
                    "--lr", "1e-5",
                    "--metrics", str(metrics_path),
                    *extra_argv,
                ]
                try:
                    online_rl.main()
                finally:
                    sys.argv = old_argv
                train_calls = [body for path, body in calls if path == "/v1/train"]
                rec = json.loads(metrics_path.read_text().splitlines()[0]) if metrics_path.exists() else None
                return train_calls, rec

        # 1. Server lacking advantage_equilibrium.supported must fail fast for active and explicit inactive flags.
        httpd_old = make_server(supported=False)
        try:
            for extra in (
                ["--adv-length-norm", "seq", "--adv-max-neg-pos-ratio", "1.35"],
                ["--adv-length-norm", "none", "--adv-neg-scale", "1.0", "--adv-max-neg-pos-ratio", "0.0"],
            ):
                with self.assertRaises(SystemExit) as cm:
                    run_client(httpd_old, extra)
                self.assertNotEqual(cm.exception.code, 0)
        finally:
            httpd_old.shutdown()
            httpd_old.server_close()

        # 2. Only explicitly supplied fields are forwarded; loss_abs_error is None while server shaping is enabled.
        httpd_new = make_server(supported=True, server_adv_eq_enabled=True)
        try:
            train_calls, rec = run_client(httpd_new, [
                "--adv-length-norm", "seq",
                "--adv-max-neg-pos-ratio", "1.35",
                "--adv-neg-damp-floor", "0.35",
            ])
            self.assertEqual(len(train_calls), 1)
            self.assertEqual(train_calls[0]["advantage_equilibrium"], {
                "length_norm": "seq",
                "max_neg_pos_ratio": 1.35,
                "neg_damp_floor": 0.35,
            })
            self.assertTrue(rec["advantage_equilibrium"]["enabled"])
            self.assertIsNone(rec["loss_abs_error"])
        finally:
            httpd_new.shutdown()
            httpd_new.server_close()

        # 3. Explicitly supplied inactive defaults are forwarded and loss_abs_error is computed when disabled.
        httpd_off = make_server(supported=True, server_adv_eq_enabled=False)
        try:
            train_calls, rec = run_client(httpd_off, [
                "--adv-length-norm", "none",
                "--adv-neg-scale", "1.0",
                "--adv-max-neg-pos-ratio", "0.0",
            ])
            self.assertEqual(len(train_calls), 1)
            self.assertEqual(train_calls[0]["advantage_equilibrium"], {
                "length_norm": "none",
                "neg_scale": 1.0,
                "max_neg_pos_ratio": 0.0,
            })
            self.assertFalse(rec["advantage_equilibrium"]["enabled"])
            self.assertIsInstance(rec["loss_abs_error"], float)
            self.assertTrue(math.isfinite(rec["loss_abs_error"]))
        finally:
            httpd_off.shutdown()
            httpd_off.server_close()

        # 4. Omitting all --adv-* flags omits the request field, yet still suppresses loss_abs_error if server defaults enable shaping.
        httpd_inherited = make_server(supported=True, server_adv_eq_enabled=True)
        try:
            train_calls, rec = run_client(httpd_inherited, [])
            self.assertEqual(len(train_calls), 1)
            self.assertNotIn("advantage_equilibrium", train_calls[0])
            self.assertTrue(rec["advantage_equilibrium"]["enabled"])
            self.assertIsNone(rec["loss_abs_error"])
        finally:
            httpd_inherited.shutdown()
            httpd_inherited.server_close()


if __name__ == "__main__":
    unittest.main()
