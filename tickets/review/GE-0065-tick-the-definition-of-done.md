---
id: GE-0065
title: Tick the definition of done against the evidence, and name every miss
module: docs
owner: architect
priority: high
depends_on: []
branch: ge-0065-tick-the-definition-of-done
---
## Goal
All ten boxes in MVP.md's definition of done are unticked, including six the
committed results already satisfy, so the file cannot be used to see what is
left. Tick what the evidence supports, cite the evidence, and for each box still
open write the one line saying what is missing. Advances every
definition-of-done line by making the list readable; changes no target.

## Acceptance criteria
- [x] Every one of the ten boxes either ticked with a citation - a row in
      `docs/results.md`, a ticket in `tickets/done/`, or a named module - or
      left unticked with a one-line reason
- [x] **No box reworded, softened or removed.** MVP.md line 41 forbids it, and
      a checklist that drifts to match what was built is worse than one that is
      never ticked
- [x] No new number introduced: every figure quoted already exists in
      `docs/results.md` (MVP.md section 11)
- [x] `tickets/README.md`'s "current line of work" table updated, since it
      says "the last three unchecked boxes" and there are four
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff

**The answer is six of ten, not three unchecked as `tickets/README.md`
believed.** Met: the skeleton and CI; the week-1 data gate; the classical
baseline on real data; beating that baseline on 16A; calibrated confidence; the
service and viewer. Open: the generator's "realistic images with exact labels";
`docker compose up`; one command that reproduces every number; the README and
tag.

**Two ticks carry a caveat into the README, and both are written into the box
rather than left for someone to rediscover.**

1. *"Expert picks overlay correctly"* is ticked **on depth only**. GE-0010's
   gate passes at a +0.150 m shift with t = +3.79, but the half-turn azimuth
   control scores the same (t = -0.95) where the identical measurement recovers
   azimuth on planted synthetic traces at t = +7.0. So the picks are at the
   right depths and which way they face is unconfirmed by this image. That is a
   real limitation of the headline orientation number and belongs in GE-0025.
2. *"Beats the Hough baseline"* is ticked on exactly the two metrics the box
   names - F1 0.273 against 0.095, orientation median 49.7 against 60.8 degrees
   - and the share of picks within 10 degrees is 0.036 against 0.029. The win
   is in the median, not in how many picks are good enough to use. Ticking it
   is correct; quoting it without that sentence would not be.

**One box is unticked on a measurement rather than on absence of work.**
"Realistic images with exact labels" fails both halves: the labels are not
exact (`bed_boundary` and `conductive_fracture` are drawn pixel-identically,
ceiling 0.771), and realism failed its first direct test against a network
rather than against an image (GE-0036's fitted generator made the model *less*
selective on real granite). That is the clearest statement available of why
GE-0062 exists, so the box is where it should be said.

**`22.9%` was dropped on purpose.** It appears in `tickets/README.md`'s prose as
`1 - 0.771` and is arithmetic on a published number rather than a figure any
run produced, so under MVP.md section 11 it does not belong in MVP.md. The
ceiling itself, 0.771, is cited instead.

**What this does not do.** No box text changed - MVP.md line 41 forbids it, and
the point of the exercise was to find out what is true, not to make the list
agree with the code. Nothing was ticked that a citation does not support:
`docker compose up` stays open even though every static check around it passes,
because the box says the stack runs and it has never been run.

**The lesson, recorded because it cost real time.** This list sat ten-for-ten
unticked for sixty-odd tickets while six boxes were met. The result was not a
cosmetic documentation lag: it is why the backlog spent GE-0035, 0036, 0041,
0048, 0049, 0058, 0059, 0060 and 0061 on the sim-to-real gap while the release
was blocked only by a README and a cross-well ticket that its own criteria
allow closing on a negative. Keep it ticked as work lands.
