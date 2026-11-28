---
id: GE-0066
title: Register the 16B image product, correct the orientation tick, unblock the release
module: docs
owner: architect
priority: high
depends_on: [GE-0065]
branch: ge-0066-register-16b-and-unblock-the-release
---
## Goal
GE-0021's data archaeology came back **positive** - the 16B FMI image is
published, in a different submission from the picks - and GE-0065 ticked the
"beats the Hough baseline" box on an orientation number `docs/results.md` says
may not be reported as validated. Register the data, correct the tick, and take
GE-0021 out of the release's dependency chain so shipping stops waiting on it.

## Acceptance criteria
- [ ] `forge-16b-logs` registered in `configs/data.yaml` with title, well,
      licence, DOI and citation, and `data/MANIFEST.md` regenerated from it by
      `dipnet.io.manifest` rather than edited by hand
- [ ] Every registered file carries `sha256: null` and `required: false`,
      because nothing has been downloaded and which archive holds a readable
      image is unverified
- [ ] MVP.md's "beats the Hough baseline" box **unticked**, with pick F1
      recorded as met and orientation recorded as not measurable on 16A, citing
      GE-0026's sweep
- [ ] The audit count corrected everywhere it appears (MVP.md,
      `tickets/README.md`)
- [ ] `GE-0025.depends_on` no longer names GE-0021, with the decision recorded
      in GE-0025's own notes per MVP.md section 11
- [ ] GE-0021's notes replaced: it is unblocked, the submission named, and what
      is still unverified stated
- [ ] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff

**The archaeology failed for weeks because it was aimed at the wrong
submission.** GE-0021 said to search "GDR submission 1727 and its neighbours".
1727 is *Reinterpretation of Thrubit FMI Log* and publishes exactly one file,
the 437 kB dip LAS - no image, confirmed. The image is in **GDR 1531, "Well
16B(78)-32 Logs from Schlumberger Technologies"** (May & Jones, 2023, DOI
10.15121/2001059, CC BY 4.0), which is a logging-contractor deliverable dump
rather than an interpretation product, so it never came up in searches aimed at
fracture logs. Three archives in it carry FMI: 1.81 GB to 8585 ft, 9.07 GB
processed, 2.05 GB to 6938 ft.

**Nothing was downloaded, and the registration says so.** All three files are
`required: false` with `sha256: null`. The landing page lists no inner
filenames, so which archive contains a readable image DLIS is unknown. On 16A
the processed deliverable was a zip within a zip while the file that unpacked
directly was the raw button log with no azimuth axis at all - budget for that
shape here too. Registering a located-but-unverified dataset is what GE-0021's
first criterion asked for; claiming it loads would not be.

**The tick GE-0065 got wrong, and why.** That ticket ticked "beats the Hough
baseline on the held-out FORGE well (pick F1 **and orientation error**)"
because both medians favour the model - F1 0.273 against 0.095, orientation
49.7 against 60.8 degrees - and noted 49.7 was "not a usable orientation". That
was not enough. GE-0026 swept 4320 candidate readings of 16A's image azimuth
axis and none cleared its thresholds; the picks' best mean resultant is 0.114
(Rayleigh p = 0.02) against 0.059 expected from picks carrying no azimuthal
information, while the same sweep recovers a planted +73 degrees on synthetic
strips. `docs/results.md` ends that section "no orientation may be reported as
validated against the image". So both orientation numbers sit in an
unestablished frame near chance, the comparison is relative-only, and a box
naming orientation error cannot be ticked on it. Five of ten, not six.

**Why GE-0021 left `GE-0025.depends_on`.** The definition of done asks for a
README, a results table and a reproduction command; it lists cross-well
nowhere. The dependency was written in when GE-0021 was assumed to be part of
the results story, and its only effect since was to hold the release behind a
data search. Now that the data is found, the experiment is a 1.8 GB download
plus a training run - worth doing, and not worth blocking a tag on. The
orientation row lands in v0.2.0. Recorded under MVP.md section 11 as a decision
rather than taken to anyone for approval.

**The honest shape of v0.1.0, so the README writes it rather than discovers
it.** A detection result and no validated orientation result. That is a
genuinely weaker claim than the backlog had been assuming, and it is the
correct one.
