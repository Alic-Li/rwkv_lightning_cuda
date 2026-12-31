---
name: codex-subagent
description: >-
  Delegate coding, implementation, refactoring, bugfixing, or remote/SSH dev tasks to
  the local OpenAI Codex CLI (`codex exec`) as a subagent. Use this skill whenever the
  user asks to "用 codex", "让 codex 做/写/改/review", "use codex", or "delegate to
  codex". Do NOT use Codex for routine read-only codebase exploration—use Antigravity's
  built-in `research` subagent for that unless the user explicitly asks for Codex.
---

# Codex Subagent (`codex exec`)

Use the local `codex` CLI (`codex exec`) as a non-interactive coding subagent.

## When to Use Codex vs. Antigravity Subagents

- **Use Codex**: Writing code, implementing features, refactoring, fixing bugs, server/SSH
  workflows, or any task where the user explicitly asks to use Codex.
- **Use Antigravity's built-in `research` subagent**: Routine codebase exploration,
  file/symbol lookup, and general research (faster and cheaper; no need to invoke Codex
  unless the user specifically asks for it).

## Defaults & Tuning

The user's `~/.codex/config.toml` is already configured with:
- `model = "gpt-6.3-astra"`
- `model_reasoning_effort = "medium"`
- `sandbox_mode = "danger-full-access"`
- `approval_policy = "never"`

Follow these defaults when invoking `codex exec`:

- **Model**: Omit `-m` to inherit the user's default model unless overridden.
- **Reasoning effort**: Default to `medium` (inherit from config; covers the vast
  majority of coding tasks). Only pass `--effort high` or `--effort xhigh` for genuinely
  hard problems (tricky concurrency/low-level bugs, complex refactors, deep reviews) or
  when the user explicitly requests higher effort.
- **Sandbox**: Keep `danger-full-access` (inherit from config—do **not** downgrade to
  `workspace-write` or `read-only` by default), because workflows frequently involve
  remote servers, SSH, and external toolchains. Only pass `-s read-only` or
  `-s workspace-write` if the user explicitly asks for sandboxing.
- **Internal subagents & web search**: Add `--subagents` for large multi-module coding
  tasks; add `--web-search live` when up-to-date external docs are needed.
- **Modern flags only**: Use dedicated flags (`--effort`, `-s/--sandbox`, `--subagents`,
  `--web-search`). Do **not** use deprecated `-c` overrides or removed `--full-auto`.

## Common Invocations

| Task Type | Command Pattern |
| :--- | :--- |
| **Standard coding / bugfix / SSH dev** | `codex exec -C <DIR> -o <OUT> -` (inherits `medium` + `danger-full-access`) |
| **Large / multi-module coding** | `codex exec -C <DIR> --subagents -o <OUT> -` |
| **Hard problem / deep refactor** | `codex exec -C <DIR> --effort high --subagents -o <OUT> -` (or `xhigh`) |
| **Isolated parallel edit (Git repo)** | Add `--worktree` when multiple Codex runs write to the same local repo |
| **Code review** | `codex exec review --uncommitted -o <OUT>` (or `--base <BRANCH>` / `--commit <SHA>`) |
| **Continue previous Codex session** | `codex exec resume --last -o <OUT> -` (or `codex exec resume <SESSION_ID> -o <OUT> -`) |

Additional useful flags:
- `--skip-git-repo-check`: Required when `<DIR>` is not inside a Git repository.
- `--ephemeral`: Add for one-off throwaway runs you will not `resume`. Omit if you expect
  multi-turn follow-ups via `codex exec resume`.
- `-i <IMAGE>`: Attach screenshots or mockups for UI tasks.
- `--json`: Stream JSONL events to stdout when you need to extract `session_id` for
  resuming a specific parallel run.

## Execution Procedure

1. **Prepare output paths** (in the conversation scratch directory or `/tmp`):
   - `OUT="<scratch_dir>/codex-out.md"` for `-o "$OUT"` (Codex's clean final message).
   - `LOG="<scratch_dir>/codex-run.log"` for stderr/progress logs so main context stays clean.

2. **Invoke via `run_command` using stdin heredoc** (avoids shell quoting issues):

```bash
codex exec \
  -C "<WORKSPACE_DIR>" \
  -o "<OUT_FILE>" \
  - <<'EOF' >"<LOG_FILE>" 2>&1
<Clear, self-contained coding brief>
EOF
```

   - Set `WaitMsBeforeAsync: 5000` and `NotificationTimeoutSeconds: 300` (use `600` for
     heavy `--effort high`/`xhigh` tasks).
   - Do **not** poll in a loop; wait for the background task completion notification.
   - Multiple independent Codex runs can be launched in parallel with separate `-o` and
     log files (add `--worktree` if more than one writes to the same local Git repo).
   - **Always tell the user the model and reasoning effort**: Whenever you inform the
     user that Codex has been invoked (when launching or in the final report), explicitly
