# ADR 0005: Real labelled FMI joins training, from wells whose image axis is established

## Status

Accepted (2026-11-30)

## Context

`configs/splits.yaml` was fixed before any training (MVP.md section 4) with
**no labelled real depth** in training: synthetic strips, plus unlabelled real
FMI for pretraining, plus one optional 100 m fine-tune block of 16A(78)-32
(54 picks), which was used only to choose a threshold. Every real-data result
since has been a synthetic network meeting real rock for the first time.

Four tickets changed what is possible:

- **GE-0070** loaded 58-32's first-run dip log: 2,312 expert picks, the
  project's only real bed boundaries among them, unread since GE-0007.
- **GE-0071** put the processed image under every one of those picks (run 1,
  674.9-2306.9 m) and under every 16B pick.
- **GE-0072** established both images' azimuth axes: 58-32 north, clockwise,
  +359 deg; 16B highside, clockwise, +1 deg. 16A's was swept by GE-0026 and
  could not be established.
- **GE-0073** made `read_fmi` return resistivity, so a real window reaches the
  network with the contrast the generator draws.

A pick can only be drawn as a training mask on an image whose axis is
established: on any other, the label lands on the wrong side of the hole.

## Decision

1. **58-32 is labelled training data**, 674.9-2150.0 m. Its deepest block,
   2150.0-2307.0 m, is a **real validation block**: never trained on, used to
   choose the kept step and the threshold saved with it.
2. **16B stays a test well, whole.** It is the only real well where an
   orientation error is a measurement (GE-0072), and the cross-well test
   MVP.md section 4 asks for.
3. **16A keeps its roles unchanged**: the 1800-1900 m fine-tune block and the
   test blocks every published row is scored on. Its picks are not drawn as
   masks, because its axis is not established.
4. Real windows join training by **fine-tuning** a synthetic checkpoint on a
   mix of real and synthetic batches (`configs/finetune.yaml`), not by
   replacing the generator.

## Consequences

- `configs/splits.yaml` gains `train.labelled` and `validation`, and its
  "frozen, needs approval" header becomes this record: MVP.md section 11 makes
  a split change a recorded decision, not a sign-off.
- `train.unlabelled_wells` still lists 58-32. Its pixels were already allowed
  for unlabelled use; this adds its labels for the stated interval only.
- Rows scored on the 16A test blocks remain comparable with every earlier
  row: nothing about 16A moved.
- A model fine-tuned here has seen granite from a second Utah FORGE well. A
  16B score is still cross-well - different well, different tool (Thrubit FMI
  against FMI-HD), different years - but not cross-site.

## Alternatives considered

- **Train on 16A's picks too.** Its 893 picks would more than double the real
  labels, but with no established axis a drawn label is as likely to face the
  wrong way as the right one. Depth-only supervision is possible and is left
  for a later ticket.
- **Make 16B training data and test on 58-32.** 16B is the better test: its
  axis is the one its file declares, and its orientations are published both
  apparent and true.
- **Retrain from scratch on the mix.** 2.3 hours for a full synthetic run here
  against a fraction of that to fine-tune, for a first measurement of whether
  real labels help at all.
