# Vendored skills — mattpocock/skills

These skills are vendored (copied in, not submoduled) from Matt Pocock's skills repo.

- **Source:** https://github.com/mattpocock/skills
- **Commit:** `ed37663cc5fbef691ddfecd080dff42f7e7e350d` (2026-07-21)
- **Plugin version:** 1.2.0
- **License:** MIT — see `LICENSE-mattpocock`

## What was taken

Only the 22 skills listed in the upstream `.claude-plugin/plugin.json` `skills` array —
i.e. the published plugin set. Upstream's `deprecated/`, `in-progress/`, `misc/`, and
`personal/` skills were deliberately left out.

The upstream layout groups skills under `skills/engineering/` and `skills/productivity/`.
Those category directories are flattened here, since Claude Code discovers skills at
`.claude/skills/<name>/SKILL.md`. No skill referenced a sibling by path, so flattening is
safe.

| Skill | Upstream category |
| --- | --- |
| ask-matt | engineering |
| code-review | engineering |
| codebase-design | engineering |
| diagnosing-bugs | engineering |
| domain-modeling | engineering |
| grill-with-docs | engineering |
| implement | engineering |
| improve-codebase-architecture | engineering |
| prototype | engineering |
| research | engineering |
| resolving-merge-conflicts | engineering |
| setup-matt-pocock-skills | engineering |
| tdd | engineering |
| to-spec | engineering |
| to-tickets | engineering |
| triage | engineering |
| wayfinder | engineering |
| grill-me | productivity |
| grilling | productivity |
| handoff | productivity |
| teach | productivity |
| writing-great-skills | productivity |

## Updating

Re-clone upstream, diff against this directory, and copy over the dirs named in
`plugin.json`. Bump the commit SHA above.
