"""Experiment 16: what real labels buy, on the test well and on a well never trained on (GE-0075).

GE-0074 fine-tuned the synthetic network on 58-32's expert picks drawn onto
its image (`configs/finetune.yaml`, ADR 0005). This scores it, beside the
synthetic model it started from and the two classical baselines, through the
same `dipnet.eval` code and experiment 05's block machinery:

* **16A(78)-32 test blocks** - the same blocks every published `05-*` row is
  scored on, so the fine-tuned row compares directly with the headline.
* **16B(78)-32**, the cross-well test (MVP.md section 4 experiment 6). No pick
  from it was trained on, and no threshold was chosen on it. Its image axis is
  established (GE-0072: highside, clockwise, +1 deg), so - unlike 16A - the
  orientation columns here are a measurement, against the published true
  orientations rotated into the borehole frame.

Each model is read at a threshold chosen off the well being scored: the
synthetic one at `configs/predict.yaml`'s real-domain value (swept on 16A's
fine-tune block, GE-0033), the fine-tuned one at the threshold saved in its
checkpoint (swept on 58-32's validation block, GE-0074).

    uv run python -m dipnet.model.finetune
    uv run python experiments/16_real_labels.py
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from dipnet.eval import EvalConfig, to_borehole_frame
from dipnet.eval.report import EvalReport
from dipnet.eval.results import record_note, record_result
from dipnet.eval.splits import Split, load_splits, overlap
from dipnet.fit.ransac import FitConfig
from dipnet.io import wells
from dipnet.io.dlis import FmiImage
from dipnet.io.picks import WELL_16A, WELL_16B, WELL_5832, load_picks
from dipnet.io.registry import repo_root
from dipnet.io.survey import Survey, read_survey
from dipnet.model.finetune import FinetuneConfig
from dipnet.model.predict import Thresholds
from dipnet.model.train import load_checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
first = importlib.import_module("05_first_real_eval")
sweeping = importlib.import_module("08_real_threshold")

log = logging.getLogger("experiment-16")

SYNTHETIC_CHECKPOINT: Final = repo_root() / "models" / "dipnet-synthetic.pt"
FINETUNED_CHECKPOINT: Final = repo_root() / "models" / "dipnet-real-5832.pt"
BLOCKS: Final = 120
"""Experiment 05's count, so the 16A rows score the same blocks as the headline."""

WELL_SLUG: Final = {WELL_16A: "16a", WELL_16B: "16b"}

PICK_GRID: Final = (0.5, 0.74, 0.8, 0.9, 0.95, 0.97, 0.99, 0.995, 0.998, 0.999)
"""Thresholds swept by pick F1 on 58-32's validation block. 0.74 is the pixel-F1
choice GE-0074's checkpoint carries, so the sweep shows what moving off it buys."""
SPLITS: Final = {WELL_16A: "test", WELL_16B: "cross_well"}


def row_name(predictor: str, well: str) -> str:
    return f"16-{predictor}-{WELL_SLUG[well]}"


def load(well: str) -> tuple[FmiImage, Survey]:
    if well == WELL_16A:
        loaded = first.load_image_and_survey()
        if loaded is None:
            raise SystemExit("16A image not unpacked: uv run python -m dipnet.io.forge")
        return loaded  # type: ignore[no-any-return]
    image = wells.read_well_image(well)
    path = wells.image_path(well)
    assert path is not None
    return image, read_survey(path)


@dataclass(frozen=True)
class PickCut:
    """The fine-tuned model's operating point, chosen by pick F1 off every test well."""

    threshold: float
    rows: tuple[tuple[float, float, float, float, float], ...]
    """``(threshold, precision, recall, F1, features per block)`` for each swept value."""

    n_blocks: int
    n_expert: int


def choose_pick_threshold(validation_m: tuple[float, float]) -> PickCut:
    """Sweep the fine-tuned model by pick F1 over 58-32's validation block.

    The checkpoint's own threshold was swept on *pixel* F1 against expert
    labels, which reward a dense mask wherever experts left features unpicked.
    The fitter turns pixels into picks, so the operating point is chosen where
    picks are scored - on the same never-trained-on block, so no test well is
    read. Experiment 08's machinery, unchanged, does the sweep.
    """
    image = wells.read_well_image(WELL_5832)
    path = wells.image_path(WELL_5832)
    assert path is not None
    survey = read_survey(path)
    block = Split(name="58-32-validation", well=WELL_5832)
    blocks = block.blocks(validation_m, sweeping.BLOCK_HEIGHT_M)
    context = sweeping.Context(
        reader=sweeping.Reader(image=image, survey=survey, well=WELL_5832, blocks=blocks),
        fit=FitConfig.from_yaml(),
        eval_config=EvalConfig.from_yaml(),
    )
    tuned = load_checkpoint(FINETUNED_CHECKPOINT)
    sweep = sweeping.run_sweep(tuned.network, context, grid=PICK_GRID)
    expert = to_borehole_frame(
        [p for p in load_picks(WELL_5832) if any(b.holds(p.md_m) for b in blocks)], survey
    )
    scored = [sweep.at(t, expert, context=context) for t in PICK_GRID]
    best = max(scored, key=lambda row: row.report.headline.f1)
    return PickCut(
        threshold=best.threshold,
        rows=tuple(
            (
                row.threshold,
                row.report.headline.precision,
                row.report.headline.recall,
                row.report.headline.f1,
                row.features_per_block,
            )
            for row in scored
        ),
        n_blocks=len(blocks),
        n_expert=len(expert),
    )


def predictors(well: str, pick_cut: float) -> tuple[dict[str, Any], dict[str, str]]:
    """Each predictor, and where each model's threshold came from."""
    fit = FitConfig.from_yaml()
    chosen: dict[str, Any] = {}
    sources: dict[str, str] = {}
    if well == WELL_16B:
        from dipnet.baseline import BaselineConfig  # noqa: PLC0415

        chosen["hough"] = first.hough_predictor(BaselineConfig.from_yaml())
        chosen["edge-ransac"] = first.edge_ransac_predictor(BaselineConfig.from_yaml(), fit)
        synthetic = load_checkpoint(SYNTHETIC_CHECKPOINT)
        real_cut = Thresholds.from_yaml().for_domain("real")
        cut = real_cut if real_cut is not None else synthetic.threshold
        chosen["synthetic"] = first.model_predictor(synthetic.network, fit, threshold=cut)
        sources["synthetic"] = f"{SYNTHETIC_CHECKPOINT.name} at {cut:g}, configs/predict.yaml"
    tuned = load_checkpoint(FINETUNED_CHECKPOINT)
    chosen["finetuned-pixelcut"] = first.model_predictor(
        tuned.network, fit, threshold=tuned.threshold
    )
    sources["finetuned-pixelcut"] = (
        f"{FINETUNED_CHECKPOINT.name} at {tuned.threshold:g}, the one it carries, swept by "
        "pixel F1 on 58-32's validation block"
    )
    chosen["finetuned"] = first.model_predictor(tuned.network, fit, threshold=pick_cut)
    sources["finetuned"] = (
        f"{FINETUNED_CHECKPOINT.name} at {pick_cut:g}, swept by pick F1 on 58-32's validation block"
    )
    return chosen, sources


def run_well(
    well: str, blocks_wanted: int, pick_cut: float
) -> tuple[dict[str, EvalReport], dict[str, str], str]:
    image, survey = load(well)
    split: Split = load_splits().named(SPLITS[well])
    scored = overlap(image.md_range_m, split.logged_md_range_m(load_picks(split.well)))
    blocks = split.blocks(scored, first.BLOCK_HEIGHT_M, count=blocks_wanted)
    chosen, sources = predictors(well, pick_cut)
    found, read = first.run_blocks(image, survey, blocks, chosen, well)
    expert = first.expert_picks_in(blocks, split, well)
    log.info("%s: %d block(s) read, %d expert pick(s)", well, read, len(expert))
    reports = {}
    for name, picks in found.items():
        report = first.score(name, picks, expert, survey)
        reports[name] = dataclasses.replace(report, name=row_name(name, well), well=well)
    where = (
        f"{len(blocks)} blocks of {first.BLOCK_HEIGHT_M:g} m over {scored[0]:.0f}-"
        f"{scored[1]:.0f} m ({read} with live samples), {len(expert)} published picks"
    )
    return reports, sources, where


def _row(report: EvalReport) -> str:
    score = report.headline
    return (
        f"| `{report.name}` | {score.precision:.3f} | {score.recall:.3f} | {score.f1:.3f} | "
        f"{_q(report.orientation.median_deg, '{:.1f}')} | {_q(report.headline_within)} | "
        f"{_q(report.confusion.accuracy)} | {score.n_matched} / {score.n_expert} |"
    )


def _q(value: float | None, spec: str = "{:.3f}") -> str:
    return "n/a" if value is None or math.isnan(value) else spec.format(value)


def cut_table(cut: PickCut) -> str:
    rows = "\n".join(
        f"| {t:g}{' **<- chosen**' if t == cut.threshold else ''} | {p:.3f} | {r:.3f} | "
        f"{f:.3f} | {n:.1f} |"
        for t, p, r, f, n in cut.rows
    )
    return (
        "| threshold | precision | recall | pick F1 | features / block |\n"
        f"|---|---|---|---|---|\n{rows}"
    )


def note(
    results: dict[str, tuple[dict[str, EvalReport], dict[str, str], str]], cut: PickCut
) -> str:
    sections = []
    for well, (reports, sources, where) in results.items():
        rows = "\n".join(_row(r) for r in reports.values())
        read = "; ".join(f"`{k}`: {v}" for k, v in sources.items())
        sections.append(
            f"**{well}** - {where}. Models read at: {read}.\n\n"
            "| row | precision | recall | F1 | orientation median (deg) | within 10 deg | "
            f"type accuracy | matched / expert |\n|---|---|---|---|---|---|---|---|\n{rows}"
        )
    body = "\n\n".join(sections)
    return f"""\
What 58-32's expert picks, drawn onto its image as training labels, buy
(`experiments/16_real_labels.py`). The fine-tuned model is GE-0074's; every
row is scored by experiment 05's block machinery and the same `dipnet.eval`.

**The operating point.** GE-0074 kept the threshold that maximised *pixel* F1
on 58-32's validation block, 0.74 - and the first run of this experiment showed
what that costs: about ten picks per 2 m block against roughly one expert pick,
because pixel F1 against incomplete expert labels rewards a dense mask. So the
fine-tuned model is read at the threshold that maximises *pick* F1 on the same
never-trained-on block ({cut.n_blocks} blocks, {cut.n_expert} published picks),
with experiment 08's sweep machinery. The pixel-chosen reading is kept as
`finetuned-pixelcut` so the difference is on the record.

{cut_table(cut)}

{body}

**Orientation on 16B is a measurement.** GE-0072 established 16B's image axis
as highside, clockwise, +1 deg, so the borehole frame the predictions are made
in is the one the published true orientations rotate into. On 16A it is not,
and its orientation columns stay what `05-*` says they are.

**Nothing here was tuned on a scored well.** No 16B or 16A-test pick was
trained on; the fine-tuned threshold was swept on 58-32's validation block and
the synthetic model's on 16A's fine-tune block.
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--well", action="append", help="only this well (repeatable)")
    parser.add_argument("--no-record", action="store_true")
    args = parser.parse_args(argv)
    if not FINETUNED_CHECKPOINT.exists():
        print(f"{FINETUNED_CHECKPOINT} is missing: uv run python -m dipnet.model.finetune")
        return 1
    tuning = FinetuneConfig.from_yaml()
    cut = choose_pick_threshold(tuning.validation_m[WELL_5832])
    log.info("pick-F1 threshold on 58-32 validation: %g", cut.threshold)
    results = {}
    for well in tuple(args.well) if args.well else (WELL_16A, WELL_16B):
        results[well] = run_well(well, args.blocks, cut.threshold)
        for report in results[well][0].values():
            print(f"\n{report.as_markdown()}")
    body = note(results, cut)
    print(body)
    if not args.no_record:
        for reports, _sources, _where in results.values():
            for report in reports.values():
                record_result(report)
        print(f"recorded in {record_note('16-real-labels', body)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
