"""Experiment 1: the classical Hough baseline (GE-0014).

Establishes the number DipNet has to beat. Runs the edge + Hough baseline over
strips with known ground truth, scores it through `dipnet.eval` with
`configs/eval.yaml`, and writes a figure plus a row into `docs/results.md`.

    uv run python experiments/01_hough_baseline.py

By default it runs on synthetic strips, where the truth is exact. Add
``--well 16A(78)-32`` to score against the real expert picks once the image
archive is present (MVP.md section 11 gate):

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes

Reproducible from the config and the seed: nothing here is random except the
synthetic strips, and those are generated from ``--seed``.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.baseline import BaselineConfig, HoughResult, run_baseline  # noqa: E402
from dipnet.eval import EvalConfig, EvalReport, evaluate, record_result  # noqa: E402
from dipnet.io.dlis import FmiImage, read_fmi  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import load_registry, repo_root  # noqa: E402
from dipnet.synth import SynthConfig, SyntheticStrip, generate  # noqa: E402

log = logging.getLogger("experiment-01")

FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "hough-baseline.png"
SYNTHETIC_STRIPS: Final = 12
RUN_NAME_SYNTHETIC: Final = "01-hough-synthetic"
RUN_NAME_REAL: Final = "01-hough-real"


def truth_picks(strip: SyntheticStrip, well: str) -> list[Pick]:
    """The generator's ground-truth planes as picks, so eval can consume them."""
    return [
        Pick(
            well=well,
            md_m=plane.z0_m,
            dip_deg=plane.dip_deg,
            azimuth_deg=plane.azimuth_deg,
            label=label,
            feature_type=label,
        )
        for plane, label in zip(strip.planes, strip.labels, strict=True)
    ]


def run_on_synthetic(
    *, seed: int, strips: int, config: BaselineConfig
) -> tuple[EvalReport, SyntheticStrip, HoughResult]:
    """Score the baseline over a batch of synthetic strips with exact truth."""
    synth_config = SynthConfig.from_yaml()
    well = "synthetic"
    predicted: list[Pick] = []
    expected: list[Pick] = []
    first: tuple[SyntheticStrip, HoughResult] | None = None

    # Strips are stacked onto one depth axis so the whole batch scores as one
    # run; each strip is offset past the last so depths cannot collide.
    offset = 0.0
    for index in range(strips):
        strip = generate(synth_config, seed=seed + index)
        result = run_baseline(strip.image, config, well=well)
        if first is None:
            first = (strip, result)
        span = strip.image.md_range_m[1] - strip.image.md_range_m[0]
        base = offset - strip.image.md_range_m[0]
        predicted += [_shifted(pick, base) for pick in result.picks]
        expected += [_shifted(pick, base) for pick in truth_picks(strip, well)]
        offset += span + 100.0  # a gap no tolerance could bridge

    assert first is not None
    report = evaluate(predicted, expected, config=EvalConfig.from_yaml(), name=RUN_NAME_SYNTHETIC)
    return report, first[0], first[1]


def _shifted(pick: Pick, base: float) -> Pick:
    return Pick(
        well=pick.well,
        md_m=pick.md_m + base,
        dip_deg=pick.dip_deg,
        azimuth_deg=pick.azimuth_deg,
        label=pick.label,
        feature_type=pick.feature_type,
        confidence=pick.confidence,
    )


def real_strip(well_key: str) -> FmiImage | None:
    directory = repo_root() / load_registry().root / well_key
    candidates = sorted(directory.rglob("*.dlis")) + sorted(directory.rglob("*.DLIS"))
    if not candidates:
        log.warning(
            "no DLIS under %s; skipping the real-data run. Fetch it with: "
            "uv run python -m dipnet.io.download --dataset %s --yes",
            directory,
            well_key,
        )
        return None
    return read_fmi(candidates[0])


def run_on_real(well: str, *, config: BaselineConfig) -> EvalReport | None:
    """Score the baseline against the published expert picks for one well."""
    image = real_strip("forge-16a-logs")
    if image is None:
        return None
    result = run_baseline(image, config, well=well)
    expert = list(load_picks(well))
    low, high = image.md_range_m
    in_window = [pick for pick in expert if low <= pick.md_m <= high]
    log.info("%d expert pick(s) fall inside the image's %.1f-%.1f m", len(in_window), low, high)
    return evaluate(
        list(result.picks), in_window, config=EvalConfig.from_yaml(), name=RUN_NAME_REAL
    )


def build_figure(strip: SyntheticStrip, result: HoughResult) -> Path:
    """Image, edges and the accumulator's best score per depth, side by side."""
    figure, axes = plt.subplots(1, 3, figsize=(10, 5), width_ratios=[2, 2, 1.4])
    extent = (0.0, 360.0, strip.image.md_range_m[1], strip.image.md_range_m[0])

    axes[0].imshow(
        np.ma.masked_invalid(strip.image.image),
        aspect="auto",
        cmap="YlOrBr_r",
        extent=extent,
        interpolation="nearest",
    )
    axes[0].set_title("synthetic strip", fontsize=9)
    axes[0].set_ylabel("depth (m MD)", fontsize=8)

    axes[1].imshow(
        result.edges, aspect="auto", cmap="magma", extent=extent, interpolation="nearest"
    )
    axes[1].set_title("depth-gradient edges", fontsize=9)

    best = result.accumulator.reshape(result.accumulator.shape[0], -1).max(axis=1)
    axes[2].plot(best, result.depth_m, linewidth=0.8)
    for pick in result.picks:
        axes[2].axhline(pick.md_m, color="tab:red", linewidth=0.6, alpha=0.7)
    for plane in strip.planes:
        axes[2].axhline(plane.z0_m, color="tab:green", linewidth=0.6, linestyle="--", alpha=0.7)
    axes[2].invert_yaxis()
    axes[2].set_title("best vote per depth\nred = pick, green dashed = truth", fontsize=8)

    for axis in axes[:2]:
        axis.set_xlabel("azimuth (deg)", fontsize=8)
        axis.tick_params(labelsize=7)
    axes[2].tick_params(labelsize=7)

    figure.suptitle("Experiment 1: Hough baseline on a synthetic strip", fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=150)
    plt.close(figure)
    return FIGURE_PATH


SYNTHETIC_NOTE: Final = """\
Classical edge + Hough baseline on synthetic strips, where the ground truth is
exact. This is the number the model has to beat.

Two things to read carefully. The baseline assigns every pick the same class,
because a Hough transform over sinusoid space finds *where* a planar feature is
and not *what kind* it is; its type accuracy is therefore the prevalence of
that class, not a capability. Its confidence is vote strength relative to the
strongest vote in the strip, which is a score and not a calibrated
probability, so the ECE column says what it is worth rather than how well
calibrated it is.

![Hough baseline](figures/hough-baseline.png)
"""

REAL_NOTE: Final = """\
The same baseline, unchanged, against the published expert picks for the well.
Scored with the same `configs/eval.yaml` as every other run.
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--strips", type=int, default=SYNTHETIC_STRIPS)
    parser.add_argument("--well", default=None, help="also score against this well's expert picks")
    parser.add_argument("--skip-synthetic", action="store_true")
    args = parser.parse_args(argv)

    config = BaselineConfig.from_yaml()
    wrote: list[Path] = []

    if not args.skip_synthetic:
        report, strip, result = run_on_synthetic(seed=args.seed, strips=args.strips, config=config)
        figure = build_figure(strip, result)
        wrote.append(record_result(report, notes=SYNTHETIC_NOTE))
        print(f"\n{report.as_markdown()}\n")
        print(f"figure: {figure}")

    if args.well:
        real = run_on_real(args.well, config=config)
        if real is None:
            print("real-data run skipped: the image archive is not present")
        else:
            wrote.append(record_result(real, notes=REAL_NOTE))
            print(f"\n{real.as_markdown()}\n")

    for path in dict.fromkeys(wrote):
        print(f"recorded in {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
