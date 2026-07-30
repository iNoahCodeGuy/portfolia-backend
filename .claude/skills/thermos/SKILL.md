---
name: thermos
description: "Launch both thermo-nuclear review subagents in parallel, then synthesize their findings. Use for thermos, double thermo review, or combined bug/security and code-quality branch audits."
disable-model-invocation: true
---

# Thermos

Run the two thermo review passes as background subagents in parallel, then synthesize their results.

## Workflow

1. Determine the review scope from the user request, PR, current branch, or relevant changed files. Default base is `main`.
2. Establish the scope with `git diff <base>...HEAD --stat` and `git log <base>..HEAD --oneline`. Confirm the base resolves and the diff is non-empty **before** launching anything — a bad ref should fail here, not inside two parallel subagents.
3. Launch both subagents in the **same message** (two `Agent` tool calls, so they run concurrently):
   - `subagent_type: "thermo-nuclear-review-subagent"` for bugs, breakages, security, devex regressions, feature-flag leaks, and other branch-audit risks.
   - `subagent_type: "thermo-nuclear-code-quality-review-subagent"` for maintainability, structure, file-size growth, spaghetti, abstractions, and codebase-health risks.

   Subagents run in the background by default; you are notified as each finishes.
4. Pass each subagent the same scoped context under `### Git / diff output` and `### Changed files` — the exact diff command to re-run plus the changed-file list. Both subagents have repo access and will read what they need, so pass the command rather than pasting an enormous diff. Ask each for prioritized findings with file:line references and evidence.
5. After both finish, synthesize the results with findings first, deduplicated across reviewers. Weight overlapping findings more heavily, resolve disagreements with your own judgment, and keep summaries brief.

The subagents' reports are **not** shown to the user — relay what matters. Surface the unified verdict, the highest-signal findings, and any remaining uncertainty.

## Single-pass alternative

For one axis only, invoke `/thermo-nuclear-review` or `/thermo-nuclear-code-quality-review` and apply the rubric in the main agent, or launch just the matching subagent after establishing scope.
