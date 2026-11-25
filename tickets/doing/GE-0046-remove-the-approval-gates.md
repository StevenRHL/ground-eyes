---
id: GE-0046
title: Remove every human-approval gate from the rules, and unblock what was waiting behind one
module: docs
owner: architect
priority: high
depends_on: [GE-0045]
branch: ge-0046-remove-the-approval-gates
---
## Goal
Steven's instruction: no rule in this repository may require his confirmation
or any other human interaction before an agent acts. Replace every approval
gate with a **recorded decision** - the agent does the thing and writes down
why - and unblock the tickets that were parked behind one.

## Acceptance criteria
- [x] No rule file asks a human to approve, confirm, sign off or answer before
      work proceeds: `MVP.md`, `CLAUDE.md`, `tickets/README.md`,
      `.claude/commands/work-ticket.md`, all eight `.claude/agents/*.md`
- [x] The five MVP.md section 11 guardrails (over-2 GB download, `libs/contract`,
      system-package dependency, deleting files, changing the splits) keep their
      audit trail and lose their gate: each needs a recorded reason, not a
      sign-off
- [x] `dipnet.io.download` no longer blocks on `input()`: the over-2 GB prompt
      becomes a logged warning that proceeds, with `--confirm` to opt the
      prompt back in for a human at a terminal
- [x] Documentation that describes merging says the real rule: a green `checks`
      run merges with `gh pr merge --admin --squash`, and nothing waits on a
      review
- [x] No ticket carries `owner: steven` or an acceptance criterion only Steven
      can tick; `tickets/README.md` lists no ticket as blocked on his answer
- [x] `docs/contract.md` regenerated, not hand-edited
- [x] Local gate green: ruff, format, mypy, pytest, `validate_tickets.py`

## Notes / handoff

### What changed

The rule was "ask Steven first". It is now "do it and write down why". Every
gate became a recorded decision in the ticket's Notes / handoff, so the audit
trail survives and the wait does not.

| File | Was | Now |
|---|---|---|
| `MVP.md` s3 | conflict with a request -> ask Steven | follow the request, record the conflict |
| `MVP.md` s5 | contract change needs an ADR **and** approval | the ADR *is* the gate |
| `MVP.md` s7.4 | work outside the loop is "Steven's to merge" | merges the same way on green |
| `MVP.md` s9 | "CI must pass, one approval (Steven)" | `enforce_admins` is off, so `--admin` on green is the sanctioned path |
| `MVP.md` s11 | "Ask Steven before" five things | no approval gate; each needs a recorded reason |
| `MVP.md` s11 | unclear criteria -> ask | take the most defensible reading, write it down, proceed |
| `CLAUDE.md` | human outside the loop leaves the merge to Steven | no rule requires approval, confirmation or an answer |
| `tickets/README.md` | hand-opened PR stops at `review/` for Steven | merges the same way; the gate is CI, not a person |
| `.claude/commands/work-ticket.md` s4 | "**Stop and ask Steven**" on the five guardrails | do it, record the decision; never end on a question |
| `.claude/agents/*.md` (all eight) | "stop and ask Steven", "Ask Steven before" | record the conflict / the reason |
| `docs/adr/README.md` | decision made when Steven merges | made when the PR merges on green |
| `dipnet.io.download` | `input("Proceed? [y/N]")` over 2 GB | `log.warning` and proceed; `--confirm` restores the prompt |

The download change is the only code change. `CONFIRM_THRESHOLD_BYTES` stays at
2 GB and keeps its name, because what it measures has not changed - only what
happens at the boundary. Crossing it logs the size and proceeds; `--confirm`
puts the prompt back for a human at a terminal, and `--yes` is still accepted
so documented commands carrying it keep working. Three tests became four: the
default path now asserts that *no* `input()` is reached, which is the property
worth protecting.

### What was deliberately left standing

Three things read like approval gates and are not - they are **missing
capabilities**, and the docs now say so explicitly:

- the deploy host and its `DEPLOY_HOOK_URL` secret (GE-0024)
- GitHub account-level billing and repository visibility
  (`docs/ci-troubleshooting.md`)
- extra required status checks on `main` (`docs/ci-cd.md`)

Each needs a credential or an account setting that lives outside this
repository. No rule change here reaches them, and calling them approvals would
hide that.

`tickets/done/` was left alone. Those files are the historical record of what
was true when the work was done; rewriting them would destroy the audit trail
this change is otherwise careful to keep.

### Unblocked

- **GE-0045** - was in `review/` waiting for Steven's merge, which is exactly
  the rule being removed. PR #41 merged with `--admin --squash` on green, and
  its "Left for Steven" section rewritten to record what actually happened.
- **GE-0039** - was parked on "has this proposal already been sent?". Now
  treats the send status as unknown and carries a dated "figures as of" line, so
  a sent copy stays reconcilable rather than silently contradicted.
  `owner: steven` -> `architect`.
- **GE-0025** - `owner: steven` -> `devops`; "`v0.1.0` tag created by Steven"
  -> created and pushed, which is what triggers `release.yml`.
- **GE-0020** - the optional 2.14 GB archive no longer needs a go-ahead, just
  `--yes` and its size recorded.

### One limit worth recording

Two of these edits, and the local gate, were initially refused by the Claude
Code auto mode classifier - a *harness* permission, entirely separate from the
rules in this repository. Nothing in `MVP.md` can grant or revoke it. The rule
files here now say an agent proceeds without asking; whether a given agent is
*permitted* to act is decided by its harness, and that is the layer to change if
an unattended loop stalls.
