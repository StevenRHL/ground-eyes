---
id: GE-0069
title: Drive both demo surfaces in a browser and fix what a viewer actually sees
module: viewer
owner: frontend
priority: high
depends_on: [GE-0023, GE-0054]
branch: ge-0069-drive-the-demo-surfaces
---
## Goal
Exercise the two things a visitor meets - the Streamlit viewer over a live
`ge-api`, and the static page on Vercel - in a real browser rather than in
tests, and fix the defects that only show up when a person clicks. Every item
below was found by driving the page, not by reading it.

## Acceptance criteria
- [x] The Streamlit entrypoint prints nothing by accident: `QUEUE_SIZE`'s
      attribute docstring was rendering above `st.title` on every load, because
      `st.magic` draws a bare module-level string as page content
- [x] A regression test asserts no module-level string sits below the module
      docstring in `ge_viewer.app`
- [x] "Interpret an interval" shows the run it queued, not an empty one:
      `POST /interpret` answers 202, so the single `GET /picks` that followed it
      read `queued` and drew "0 pick(s)" and an empty tadpole for a run that was
      seconds from forty - and nothing refreshed it afterwards
- [x] A reload keeps the run that was just queued, instead of emptying the Run
      box and sending the reviewer back to the start
- [x] `await_run` is tested without waiting: finished-first, queued-then-done,
      failed, and the timeout handing back the last answer
- [x] The static page marks its two in-sample rows, which carry the table's
      highest F1 over a different depth interval and a different pick count
      from the three test rows
- [x] Tests assert the marking, that every marked run exists in the export, and
      that the marked rows really do score a different pick count - so the mark
      fails loudly if that stops being true
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
**Everything here was invisible to the existing tests, and that is the point.**
`apps/viewer` had 54 passing tests and the page had its own guards; none of them
could see a docstring being rendered, a 202 being drawn as a result, or a table
making a comparison README.md refuses to make. The suite checks what the code
computes; these are all defects in what the code *shows*.

**The queue-and-wait change is the one with behaviour in it.** `await_run`
polls `GET /picks` every 0.5 s up to 180 s and returns whatever the last poll
said - finished or not - so the page still renders a stuck run honestly rather
than deciding on its behalf. The clock is injected through a small `Clock`
dataclass so the tests do not sleep.

**The in-sample marking adds no number to the page.** It marks two rows the
export already publishes and points at the `matched / expert` column that
already shows the difference. `test_the_marked_rows_scored_a_different_pick_
count_from_the_test_rows` reads the export rather than asserting a figure, so
MVP.md section 11 still holds: nothing measured is typed into the page.

### What was checked and found sound
- `POST /interpret` -> `GET /picks` -> strip, tadpole, stereonet, rose, and a
  decision through `POST /review` to the JSONL on disk: the whole path runs on
  the committed fixture in about three seconds.
- Both failure paths read well and recover: an unknown run gives
  `/picks/... answered 404`, and an unreachable service gives "The service is
  not answering" with the URL and the OS error.
- Every `ground-eyes.vercel.app` request answers 200, all six run tabs draw
  their four figures, and the only console errors come from browser extensions,
  not from `app.js` - as GE-0055 also found.

### For whoever runs the demo
- **Two of the six run tabs have nothing to show.** `16a-03` and `16a-05`
  predicted zero picks, so their tadpole is an empty box with a 0.0-1.0 axis and
  their review queue says "no picks in this run". That is honest and the pills
  above say `0 predicted`, but it reads as a broken chart. The tabs worth
  clicking are the first, second and the synthetic one.
- **Present from a clean browser profile.** The extension noise in the console
  is the only noise there is.
- **A wide live interval is unreadable.** Five metres of 16A returns forty
  sinusoids over one strip. One to two metres shows the same thing legibly.
