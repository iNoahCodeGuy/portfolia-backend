# Vendored skills — cursor/plugins (Thermos)

The Thermos plugin, vendored (copied in, not submoduled) from Cursor's official plugin
marketplace repo.

- **Source:** https://github.com/cursor/plugins — `thermos/`
- **Commit:** `0b7ef5b61f39d60645c54101ebac762fbb493494` (2026-07-30)
- **Plugin version:** 1.0.0
- **License:** MIT — see `LICENSE-cursor`

Separate from `VENDOR.md`, which tracks the mattpocock skills.

## What was taken

All three skills and both agents. No name collisions with existing skills, built-ins, or
the vendored `mp-` set, so nothing is prefixed here.

| Upstream | Local |
| --- | --- |
| `thermos/skills/thermo-nuclear-review/SKILL.md` | `.claude/skills/thermo-nuclear-review/SKILL.md` |
| `thermos/skills/thermo-nuclear-code-quality-review/SKILL.md` | `.claude/skills/thermo-nuclear-code-quality-review/SKILL.md` |
| `thermos/skills/thermos/SKILL.md` | `.claude/skills/thermos/SKILL.md` |
| `thermos/agents/thermo-nuclear-review-subagent.md` | `.claude/agents/thermo-nuclear-review-subagent.md` |
| `thermos/agents/thermo-nuclear-code-quality-review-subagent.md` | `.claude/agents/thermo-nuclear-code-quality-review-subagent.md` |

`README.md`, `CHANGELOG.md`, `.cursor-plugin/plugin.json`, and `assets/logo.png` were left
out — they're plugin-marketplace packaging, not behavior.

This is the first thing in this repo to use `.claude/agents/`. That directory did not exist
before; the two subagents are what created it.

## Ported from Cursor to Claude Code

The two rubric skills (`thermo-nuclear-review`, `thermo-nuclear-code-quality-review`) are
**byte-identical** to upstream — they are pure prose rubrics naming no harness-specific
tools, so they stay diffable against the source. `disable-model-invocation: true` means all
three are slash-only, same as upstream and same as 13 of the mattpocock skills.

The `thermos` orchestrator and both agent files named Cursor-specific machinery and needed
translation:

| Upstream (Cursor) | Local (Claude Code) | Why |
| --- | --- | --- |
| `Task` tool | `Agent` tool | Claude Code's subagent tool is `Agent`. |
| `subagent_type: "shell"` + `"explore"` to gather the diff | Parent runs `git diff`/`git log` via `Bash` | Those agent types don't exist here. Gathering a diff is one Bash call; a dedicated agent for it was Cursor-specific overhead. |
| Parent pastes full diff + full file contents into each prompt | Parent passes the diff command + changed-file list | Claude Code subagents inherit repo access, so they re-run the diff and `Read`/`Grep` what they need. Keeps the parent's context small and lets the rubrics do what they demand — tracing cross-package side effects and checking real `wc -l` counts needs repo access, not a pasted blob. This matches the local `mp-code-review` convention. |
| `run_in_background: true` | (default) | Claude Code subagents already run in the background. |
| agents load "the skill shipped in the Thermos plugin" | agents read `.claude/skills/<name>/SKILL.md` by path | No plugin loader here; the fallback-if-missing clause is kept either way. |

Both agent files also gained an explicit `tools: Bash, Read, Grep, Glob, WebFetch`
allowlist. Upstream set no allowlist. This grants what the rubrics actually call for —
`git`, `gh`/`glab`, file reads, searching — while withholding `Edit`/`Write` (a reviewer
shouldn't mutate the branch it's auditing) and `Agent` (upstream already says not to spawn
nested subagents; removing the tool enforces it).

Added a note that a subagent's final message *is* its report and is not shown to the user —
a Claude Code detail the parent has to relay around.

## Updating

Re-clone upstream, diff `thermos/` against these files, and re-apply the translation table
above — upstream ships the Cursor-flavored orchestration. Bump the commit SHA. The two
rubric skills should stay byte-identical; if a `shasum -a 256` against upstream diverges
after an update, that divergence is the whole review.
