---
id: GE-0002
title: Add specialist agent definitions
module: infra
owner: steven
priority: high
depends_on: [GE-0001]
branch: ge-0002-agent-files
---
## Goal
Define the eight specialist agents from MVP.md section 7 in `.claude/agents/`, each knowing what it owns, what it must not edit, and the shared ground rules.

## Acceptance criteria
- [x] One file per agent: `architect`, `data-engineer`, `ml-engineer`, `backend`, `frontend`, `devops`, `reviewer`, `geo-advisor`
- [x] Each has valid YAML frontmatter with `name` (matching the filename), `description` and `tools`
- [x] Owned and forbidden paths match the table in MVP.md section 7
- [x] `reviewer` and `geo-advisor` have no Edit/Write tools and are told not to change files
- [x] Every agent carries the section 7 rules and section 11 guardrails

## Notes / handoff
- Writing agents get `Read, Grep, Glob, Edit, Write, Bash`. Read-only agents get `Read, Grep, Glob, Bash` so they can run `git diff` and tests; their prompt forbids changing files. Bash can technically still write, so if you want a hard guarantee, drop Bash from those two.
- No `model` is set, so every agent uses the session's model. Add `model:` per agent if you want cheaper ones (e.g. for `reviewer`).
- Each agent got domain hints from MVP.md: the sinusoid equation and normal-angle metric (ml-engineer), pad masking and the 2 GB ask (data-engineer), the granite caveat and stress-aligned breakouts (geo-advisor).
- Frontmatter was checked by parsing every file with PyYAML. The project-wide frontmatter validator belongs to GE-0003.
- Branch is stacked on `ge-0001-repo-skeleton`: merge GE-0001 first.
- Next: GE-0003 (ticket system + frontmatter validator).
- **Local only:** Steven's global git ignore excludes `.claude/` and `CLAUDE.md`, and he chose to keep them out of the GitHub repo. The agent files exist on his machine only; each clone needs them copied in.
