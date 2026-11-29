---
id: GE-0021
title: Cross-well test on 16B, experiments 3 and 6
module: dipnet
owner: ml-engineer
priority: high
depends_on: [GE-0015, GE-0019, GE-0076]
branch: ge-0021-cross-well
---
## Goal
Show the model generalises to a well it never saw - and, because 16B is the
only well whose pick convention is proved, get a real-data orientation number
that means something.

## Acceptance criteria
- [x] An FMI image product for 16B located and registered in
      `configs/data.yaml` + `data/MANIFEST.md`, or the search written up as a
      negative result and this ticket closed on that - **located**, GE-0066,
      see the handoff below
- [x] One of the registered archives fetched and proved to contain a readable
      image: which one holds a 360-column processed deliverable is still
      unverified, because the landing page lists no inner filenames - **done in
      GE-0071**: `TBI_DYN_TOH_FINAL`, read through `dipnet.io.wells`
- [x] Experiment 6: tune on 16A, test on all of 16B - **done by GE-0075 with
      58-32 as the tuning well** (16A's axis cannot be drawn on; ADR 0005):
      `16-*-16b`, 120 blocks of 16B
- [x] Orientation scored against 16B's published true orientations, which is
      the one real-well orientation number this project can honestly report -
      **GE-0075**: median 25.3 deg, 0.234 within 10 deg (fine-tuned)
- [ ] Stereonet fracture-set comparison vs expert picks
- [ ] Rows and figures in `docs/results.md`; reviewed by `geo-advisor`

## Notes / handoff
**Plan for what is left (2026-11-30).** Stereonet: fine-tuned picks against expert picks on 16B with `ge_viewer.plots`' stereonet, plus a set-clustering count, mean pole per set and angular difference between matched sets. Then `geo-advisor` reviews the `16-*` rows and figures. Runs after GE-0076 so the figures carry calibrated confidence.

**GE-0070 to GE-0075 delivered most of this ticket** (2026-11-30): 16B's
image fetched (GE-0071), its axis established (GE-0072), experiment 6 and the
orientation number recorded (GE-0075). **Left:** the stereonet fracture-set
comparison and a `geo-advisor` review of the 16B rows.

**Experiment 3 moved out on 2026-11-24.** The realism ablation is now part of
GE-0036, where it has a measured sim-to-real gap to be ablated against instead
of being a list of knobs with no target. It also no longer has to wait behind
this ticket's data problem, which is the real reason to split them:

**No longer blocked on data: the archaeology came back positive (GE-0066,
2026-11-28).** The image was never in submission 1727 - that publishes the
reinterpreted dip log and nothing else, which is why looking there kept
failing. It is in **GDR submission 1531, "Well 16B(78)-32 Logs from
Schlumberger Technologies"** (May & Jones, 2023, DOI 10.15121/2001059, CC BY
4.0), now registered as `forge-16b-logs` in `configs/data.yaml` and
`data/MANIFEST.md`. Three candidate archives:

| archive | size | why |
|---|---|---|
| `Log halfway down tangent at 8585 ft.zip` | 1.81 GB | **try first** - the only one under the 2 GB guardrail, and 6254-8585 ft overlaps the picks by about 710 m |
| `Processed FMI and UBI.zip` | 9.07 GB | most likely to hold a 360-column processed image like 16A's; over the guardrail, so a recorded decision |
| `Log though the end of build at 6938 ft.zip` | 2.05 GB | fallback: overlaps the picks by only about 210 m |

**What is still unverified, and do not assume it.** No `sha256` is recorded and
nothing has been downloaded: the landing page does not list inner filenames, so
*which* archive contains a readable image DLIS is unknown. Expect 16A's shape -
there the processed deliverable was a zip within a zip and the file that
unpacked directly was the raw button log, which has no azimuth axis at all
(`dipnet.io.forge`). Budget for that nesting rather than being surprised by it.

**Scheduled after v0.1.0.** GE-0066 removed this ticket from GE-0025's
`depends_on`: the definition of done never made cross-well a release gate, and
the dependency was only holding the release behind this archaeology. The
orientation row lands in v0.2.0.

**Why it is worth the archaeology.** 16B publishes both an apparent and a true
orientation for every pick, which is what let `docs/pick-conventions.md` prove
its convention. 16A does not, and GE-0026 established that its image's azimuth
reference cannot be recovered from the picks - so 16A orientation is at chance
and stays there. 16B is therefore the only route in the whole MVP to a
real-data orientation claim, which is half of the definition-of-done line
"beats the Hough baseline on the held-out FORGE well (pick F1 and orientation
error)".

**Expect the detection numbers to depend on the sim-to-real program.** 16B is
granite too, and is logged with a different tool (Thrubit), so the gap GE-0035
and GE-0036 are measuring applies here at least as strongly. Run this after
them, or the cross-well row measures the gap rather than the generalisation.
