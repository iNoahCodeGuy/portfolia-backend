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

## Local renames

Three upstream names collide with skills that already exist in this environment. Project
skills win over built-ins, so leaving them would silently shadow tools we use — notably
`/code-review`, which is our own branch/PR review command. They carry an `mp-` prefix here:

| Upstream | Local |
| --- | --- |
| `code-review` | `mp-code-review` |
| `implement` | `mp-implement` |
| `research` | `mp-research` |

Each rename touches the directory name, the `name:` field in its `SKILL.md`, and the
slash-references in `ask-matt/SKILL.md`, `wayfinder/SKILL.md`, and `mp-implement/SKILL.md`
(`ask-matt` is a router, so it names the others directly). Ticket-type labels and branch
prefixes that happen to read `research` are *not* renamed — they aren't skill invocations.
The other 19 skills keep their upstream names so they stay diffable against the source.

| Skill | Upstream category |
| --- | --- |
| ask-matt | engineering |
| mp-code-review (upstream `code-review`) | engineering |
| codebase-design | engineering |
| diagnosing-bugs | engineering |
| domain-modeling | engineering |
| grill-with-docs | engineering |
| mp-implement (upstream `implement`) | engineering |
| improve-codebase-architecture | engineering |
| prototype | engineering |
| mp-research (upstream `research`) | engineering |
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
`plugin.json`. Bump the commit SHA above, and re-apply the `mp-` renames above — upstream
ships them unprefixed.
