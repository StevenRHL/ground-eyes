"""Experiment 17: calibrate the real-label model's pick confidence, re-measure 16B ECE (GE-0076).

GE-0075 scored the fine-tuned model on 16B with an expected calibration error
of 0.393: the confidence on each pick is the fitter's azimuth span times
support, a score that was never turned into a probability for this network.
This fits that map and stores it in the checkpoint.

* **Fitted on 58-32's validation block** (`configs/finetune.yaml`
  `validation_m`) - the never-trained-on block GE-0074 chose its step on and
  GE-0075 chose its pick threshold on. Nothing is fitted on 16B or 16A.
* **At the pick-F1 operating point**, chosen by experiment 16's own sweep on
  the same block, because a map fitted at one threshold says nothing about
  picks made at another.
* **"Correct" is matched to an expert pick at the headline tolerance**, the
  definition `dipnet.eval` scores ECE by, with every false positive counted.

Then 16B is scored raw and calibrated over experiment 16's blocks. The F1 is
the same by construction - calibration moves confidences, not picks - so the
row's only new number is the ECE.

    uv run python -m dipnet.model.finetune
    uv run python experiments/17_recalibrate.py
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from dipnet.eval import EvalConfig, to_borehole_frame
from dipnet.eval.calibration import ReliabilityCurve, reliability
from dipnet.eval.report import EvalReport
from dipnet.eval.results import record_note, record_result
from dipnet.eval.splits import DepthBlock, Split, load_splits, overlap
from dipnet.fit.ransac import FitConfig
from dipnet.io import wells
from dipnet.io.picks import WELL_16B, WELL_5832, Pick, load_picks
from dipnet.io.registry import repo_root
from dipnet.io.survey import read_survey
from dipnet.model.calibrate import PickCalibration, fit_pick_calibration, write_calibration
from dipnet.model.finetune import FinetuneConfig
from dipnet.model.train import load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
first = importlib.import_module("05_first_real_eval")
sixth = importlib.import_module("06_ensemble_calibration")
sweeping = importlib.import_module("08_real_threshold")
sixteen = importlib.import_module("16_real_labels")

log = logging.getLogger("experiment-17")

CHECKPOINT: Final = sixteen.FINETUNED_CHECKPOINT
FIGURE: Final = repo_root() / "docs" / "figures" / "finetuned-reliability-16b.png"
ROW_RAW: Final = "17-finetuned-raw-16b"
ROW_CALIBRATED: Final = "17-finetuned-calibrated-16b"
NOTE: Final = "17-recalibrate"


def validation_blocks(validation_m: tuple[float, float]) -> tuple[DepthBlock, ...]:
    """58-32's validation interval cut into the blocks experiment 16 swept on."""
    block = Split(name="58-32-validation", well=WELL_5832)
    return tuple(block.blocks(validation_m, sweeping.BLOCK_HEIGHT_M))


def assert_inside(blocks: tuple[DepthBlock, ...], interval_m: tuple[float, float]) -> None:
    """Refuse to fit on anything outside the validation interval."""
    low, high = interval_m
    for block in blocks:
        if block.md_start_m < low or block.md_stop_m > high:
            raise ValueError(
                f"block {block.md_start_m:.1f}-{block.md_stop_m:.1f} m is outside the "
                f"validation interval {low:.1f}-{high:.1f} m"
            )


@dataclass(frozen=True)
class Fitted:
    calibration: PickCalibration
    n_blocks: int
    n_picks: int
    n_expert: int
    raw: ReliabilityCurve
    calibrated: ReliabilityCurve
    """Both on the fitting picks: the second is in-sample and says only that the fit converged."""


def fit_on_validation(threshold: float, validation_m: tuple[float, float]) -> Fitted:
    """Predict on 58-32's validation block at ``threshold`` and fit the map there."""
    blocks = validation_blocks(validation_m)
    assert_inside(blocks, validation_m)
    image = wells.read_well_image(WELL_5832)
    path = wells.image_path(WELL_5832)
    assert path is not None
    survey = read_survey(path)
    tuned = load_checkpoint(CHECKPOINT)
    predictor = first.model_predictor(tuned.network, FitConfig.from_yaml(), threshold=threshold)
    found, read = first.run_blocks(image, survey, blocks, {"finetuned": predictor}, WELL_5832)
    expert = to_borehole_frame(
        [p for p in load_picks(WELL_5832) if any(b.holds(p.md_m) for b in blocks)], survey
    )
    config = EvalConfig.from_yaml()
    assert config.headline_tolerance_m is not None
    picks = found["finetuned"]
    calibration = fit_pick_calibration(
        picks,
        expert,
        threshold=threshold,
        tolerance_m=config.headline_tolerance_m,
        fitted_on=(
            f"{WELL_5832} validation block {validation_m[0]:g}-{validation_m[1]:g} m, "
            f"{read} blocks, {len(picks)} picks against {len(expert)} expert picks"
        ),
    )
    return Fitted(
        calibration=calibration,
        n_blocks=read,
        n_picks=len(picks),
        n_expert=len(expert),
        raw=_curve(picks, expert, config),
        calibrated=_curve(calibration.apply(picks), expert, config),
    )


def _curve(picks: list[Pick], expert: list[Pick], config: EvalConfig) -> ReliabilityCurve:
    from dipnet.model.calibrate import pick_outcomes  # noqa: PLC0415

    assert config.headline_tolerance_m is not None
    scores, correct = pick_outcomes(picks, expert, tolerance_m=config.headline_tolerance_m)
    return reliability(scores, correct, bins=config.calibration_bins)


@dataclass(frozen=True)
class Scored:
    raw: EvalReport
    calibrated: EvalReport
    raw_curve: ReliabilityCurve
    calibrated_curve: ReliabilityCurve
    where: str


def score_16b(calibration: PickCalibration, blocks_wanted: int) -> Scored:
    """Experiment 16's 16B blocks, at the calibration's threshold, raw and calibrated."""
    image, survey = sixteen.load(WELL_16B)
    split: Split = load_splits().named(sixteen.SPLITS[WELL_16B])
    scored = overlap(image.md_range_m, split.logged_md_range_m(load_picks(split.well)))
    blocks = split.blocks(scored, first.BLOCK_HEIGHT_M, count=blocks_wanted)
    tuned = load_checkpoint(CHECKPOINT)
    predictor = first.model_predictor(
        tuned.network, FitConfig.from_yaml(), threshold=calibration.threshold
    )
    found, read = first.run_blocks(image, survey, blocks, {"finetuned": predictor}, WELL_16B)
    expert = first.expert_picks_in(blocks, split, WELL_16B)
    picks = found["finetuned"]
    adjusted = calibration.apply(picks)
    config = EvalConfig.from_yaml()
    expert_frame = to_borehole_frame(expert, survey)
    raw = first.score("finetuned", picks, expert, survey)
    calibrated = first.score("finetuned-calibrated", adjusted, expert, survey)
    return Scored(
        raw=dataclasses.replace(raw, name=ROW_RAW, well=WELL_16B),
        calibrated=dataclasses.replace(calibrated, name=ROW_CALIBRATED, well=WELL_16B),
        raw_curve=_curve(picks, expert_frame, config),
        calibrated_curve=_curve(adjusted, expert_frame, config),
        where=(
            f"{len(blocks)} blocks of {first.BLOCK_HEIGHT_M:g} m over {scored[0]:.0f}-"
            f"{scored[1]:.0f} m ({read} with live samples), {len(expert)} published picks"
        ),
    )


def verdict(raw_ece: float, calibrated_ece: float) -> str:
    """One sentence for the note and the README limitation, decided by the numbers."""
    if calibrated_ece < raw_ece:
        return (
            f"Calibration lowers 16B's ECE from {raw_ece:.3f} to {calibrated_ece:.3f}, "
            "with nothing fitted on 16B."
        )
    return (
        f"Calibration does not help on 16B: ECE {raw_ece:.3f} raw, {calibrated_ece:.3f} "
        "calibrated. A map fitted on 58-32 does not transfer to this well."
    )


def _table(result: Scored) -> str:
    rows = [
        f"| `{r.name}` | {r.headline.precision:.3f} | {r.headline.recall:.3f} | "
        f"{r.headline.f1:.3f} | {r.calibration_error:.3f} |"
        for r in (result.raw, result.calibrated)
    ]
    return "| row | precision | recall | F1 | ECE |\n|---|---|---|---|---|\n" + "\n".join(rows)


def note(fitted: Fitted, result: Scored, figure: Path) -> str:
    cal = fitted.calibration
    raw_ece = result.raw.calibration_error
    cal_ece = result.calibrated.calibration_error
    return f"""\
The real-label model's pick confidence, mapped to a probability
(`experiments/17_recalibrate.py`, `dipnet.model.calibrate`).

**Fitted on 58-32's validation block only.** {cal.fitted_on}, at threshold
{cal.threshold:g} - the pick-F1 operating point experiment 16 chose on the same
block. "Correct" means matched to an expert pick at +/-{cal.tolerance_m:g} m,
with every false positive counted, which is how `dipnet.eval` scores ECE. The
map is isotonic (`dipnet.eval.calibration.Calibrator`, the one experiment 06
uses) and is stored in `{CHECKPOINT.name}` under `calibration`, so the worker
serves calibrated confidence when it reads the checkpoint at {cal.threshold:g}.

On the fitting picks the ECE goes from {fitted.raw.expected_calibration_error:.3f}
to {fitted.calibrated.expected_calibration_error:.3f}. The second number is
in-sample and says only that the fit converged.

**16B, never fitted on** - {result.where}.

{_table(result)}

{verdict(raw_ece, cal_ece)} Precision, recall and F1 are identical between
the rows because calibration changes confidences, not picks.

Reliability of the calibrated confidence on 16B (the figure draws both):

{result.calibrated_curve.as_markdown()}

![16B reliability](figures/{figure.name})
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=sixteen.BLOCKS)
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--no-write", action="store_true", help="do not store the map")
    args = parser.parse_args(argv)
    if not CHECKPOINT.exists():
        print(f"{CHECKPOINT} is missing: uv run python -m dipnet.model.finetune")
        return 1
    validation_m = FinetuneConfig.from_yaml().validation_m[WELL_5832]
    cut = sixteen.choose_pick_threshold(validation_m)
    log.info("pick-F1 threshold on 58-32 validation: %g", cut.threshold)
    fitted = fit_on_validation(cut.threshold, validation_m)
    log.info("fitted on %d pick(s): %s", fitted.n_picks, fitted.calibration.fitted_on)
    if not args.no_write:
        log.info("stored the map in %s", write_calibration(CHECKPOINT, fitted.calibration))
    result = score_16b(fitted.calibration, args.blocks)
    figure = sixth.reliability_figure(
        result.raw_curve,
        result.calibrated_curve,
        path=FIGURE,
        title=f"Experiment 17: fine-tuned pick confidence on {WELL_16B} (never fitted on)",
        raw_label="raw fitter score",
    )
    body = note(fitted, result, figure)
    print(body)
    if not args.no_record:
        record_result(result.raw)
        record_result(result.calibrated)
        print(f"recorded in {record_note(NOTE, body)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
