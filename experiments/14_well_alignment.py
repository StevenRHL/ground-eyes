"""Experiment 14: do the picks sit on the image, and which way does it face? (GE-0072)

GE-0010 and GE-0026 asked these two questions of 16A(78)-32 alone, because it
was the only well with an image. GE-0071 put an image under 58-32's and 16B's
picks, and neither answer transfers: a depth offset is a property of one log's
registration, and an azimuth reference of one deliverable. So the same two
measurements are run on each of them, unchanged:

* **Depth** - `dipnet.eval.alignment.align_picks`, the GE-0010 gate: each pick
  rotated into the borehole frame, drawn as a sinusoid, scored by the signed
  rank contrast of the pixels it passes through, over a sweep of depth shifts,
  with a half-turn control that keeps every depth and destroys only facing.
* **Azimuth reference** - `dipnet.eval.azimuth.sweep_azimuth`, the GE-0026
  sweep: three references for column zero, both handednesses, every one-degree
  offset, two kernels, judged by a searched t, a held-out t on both halves and
  a Rayleigh test on the picks' individual preferences, at the thresholds in
  `configs/azimuth.yaml`.

Both were shown to recover planted answers on synthetic strips when they were
written (`16A(78)-32 pick alignment`, `16A(78)-32 image azimuth reference`), so
that is not repeated here.

What comes out decides how each well's picks may be used as training labels
(GE-0074): a well whose image reference is established can have its picks
drawn as full sinusoid masks; a well whose depths pass but whose facing does
not can only say *where* a feature is.

    uv run python -m dipnet.io.wells
    uv run python experiments/14_well_alignment.py
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval.alignment import AlignmentConfig, AlignmentReport, align_picks  # noqa: E402
from dipnet.eval.azimuth import (  # noqa: E402
    AzimuthConfig,
    AzimuthReport,
    AzimuthSweep,
    ImageAxis,
    radial_angles_deg,
    sweep_azimuth,
)
from dipnet.eval.results import record_note  # noqa: E402
from dipnet.io import wells  # noqa: E402
from dipnet.io.picks import WELL_16B, WELL_5832, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402

log = logging.getLogger("experiment-14")

WELLS: Final = (WELL_5832, WELL_16B)
FIGURES: Final = repo_root() / "docs" / "figures"

PIXEL: Final = "pixel"
"""Label use: draw the pick as a full sinusoid mask - depth *and* facing are established."""

DEPTH_ONLY: Final = "depth-only"
"""Label use: the pick says where a feature is along the hole, not which way it faces."""

UNUSABLE: Final = "unusable"
"""Label use: the picks do not land on the image at all, so they label nothing."""

MIN_DEPTH_T: Final = 3.0
"""The depth gate: contrast at the fitted shift must beat no alignment at this t.

GE-0010 passed 16A at +3.79 and nothing tighter has been asked of a well since,
so the bar is set just under that rather than invented higher for the new ones.
"""


MAX_KERNEL_GAP_DEG: Final = 5.0
"""Criterion 1: the two kernels must put column zero within this of each other.

Five one-degree sweep steps. The kernels answer to different things - the
boxcar to the band around the trace, the matched filter to the trace against
its flanks - so agreeing to a few degrees is agreement, and disagreeing by more
is two different answers.
"""

EQUIVALENT_DEG: Final = 10.0
EQUIVALENT_SHARE: Final = 0.9
"""Criterion 3: two candidates are one axis when they put column zero, and the
column a quarter-turn on, within :data:`EQUIVALENT_DEG` of each other at this
share of the scored picks. A tool-referenced axis is a highside one turned by
the relative bearing; where the bearing barely moves, the two are the same
reading written two ways, and asking the data to choose between them asks it
something it cannot answer and need not.
"""


def run_name(well: str) -> str:
    return f"{well} pick alignment and azimuth reference"


def figure_path(well: str) -> Path:
    slug = "".join(ch if ch.isalnum() else "-" for ch in well.lower()).strip("-")
    return FIGURES / f"well-alignment-{slug}.png"


@dataclass(frozen=True)
class RivalCheck:
    """How the strongest candidate stands against one other that also clears."""

    rival: AzimuthSweep
    paired_t: float
    """Top minus rival, pick by pick, each at its own peak offset."""

    equivalent_share: float
    """Share of scored picks where the two put column zero (and 90) within tolerance."""

    def ruled_out(self, min_t: float) -> bool:
        return self.equivalent_share >= EQUIVALENT_SHARE or (
            np.isfinite(self.paired_t) and self.paired_t >= min_t
        )

    def reason(self, min_t: float) -> str:
        if self.equivalent_share >= EQUIVALENT_SHARE:
            return "the same axis written another way"
        if np.isfinite(self.paired_t) and self.paired_t >= min_t:
            return "beaten pick by pick"
        return "**not separated**"


@dataclass(frozen=True)
class Establishment:
    """Whether one reading of the axis is established, and the evidence each way."""

    top: AzimuthSweep
    twin: AzimuthSweep | None
    """The same frame and handedness under the other kernel."""

    opposite: AzimuthSweep | None
    """The strongest candidate of the other handedness."""

    rivals: tuple[RivalCheck, ...]
    config: AzimuthConfig = dataclasses.field(repr=False)

    @property
    def min_t(self) -> float:
        return self.config.min_held_out_t

    @property
    def kernels_agree(self) -> bool:
        if self.twin is None or not self.twin.clears(self.config):
            return False
        gap = abs((self.twin.peak_offset_deg - self.top.peak_offset_deg + 180.0) % 360.0 - 180.0)
        return gap <= MAX_KERNEL_GAP_DEG

    @property
    def handedness_clear(self) -> bool:
        if self.opposite is None or not np.isfinite(self.opposite.peak_t):
            return True
        return self.opposite.peak_t <= 0.5 * self.top.peak_t

    @property
    def rivals_ruled_out(self) -> bool:
        return all(check.ruled_out(self.min_t) for check in self.rivals)

    @property
    def axis(self) -> ImageAxis | None:
        if self.top.clears(self.config) and self.kernels_agree and self.handedness_clear:
            return self.top.axis if self.rivals_ruled_out else None
        return None


def _contrast_at_peak(sweep: AzimuthSweep) -> dict[float, float]:
    index = sweep.peak_index
    return {trace.md_m: float(trace.contrast[index]) for trace in sweep.traces}


def paired_t(top: AzimuthSweep, rival: AzimuthSweep) -> float:
    """t of (top - rival) over the picks both scored, each read at its own peak."""
    a, b = _contrast_at_peak(top), _contrast_at_peak(rival)
    diffs = np.array([a[md] - b[md] for md in a if md in b and np.isfinite(a[md] - b[md])])
    if diffs.size < 2 or float(np.std(diffs, ddof=1)) == 0.0:  # noqa: PLR2004
        return math.nan
    return float(diffs.mean() / (np.std(diffs, ddof=1) / math.sqrt(diffs.size)))


def equivalent_share(top: AzimuthSweep, rival: AzimuthSweep, survey: Survey) -> float:
    """Share of the top's scored picks where the two axes agree at columns 0 and 90."""
    columns = np.array([0.0, 90.0])
    agree = 0
    for trace in top.traces:
        point = survey.at(trace.md_m)
        a = radial_angles_deg(top.axis, columns, point)
        b = radial_angles_deg(rival.axis, columns, point)
        gap = np.abs((a - b + 180.0) % 360.0 - 180.0)
        agree += bool(np.all(gap <= EQUIVALENT_DEG))
    return agree / len(top.traces) if top.traces else 0.0


def establish(report: AzimuthReport, survey: Survey) -> Establishment:
    """Is one reading of the image axis established, despite several clearing?

    `AzimuthReport.winner` refuses whenever two frames or handednesses clear,
    which was right on 16A, where nothing cleared and a second near-miss was
    noise. On a well where the signal is strong several candidates clear
    because they are *the same axis written differently*, or because a weaker
    wrong axis still lands near enough of each trace to score. Three checks
    separate those, each reported, so the verdict can be audited row by row:

    1. The top candidate's frame and handedness clear under the other kernel
       too, at an offset within :data:`MAX_KERNEL_GAP_DEG`.
    2. Its handedness is unambiguous: the best of the other handedness scores
       at most half its searched t.
    3. Every other candidate that clears is either equivalent to it
       (:func:`equivalent_share`) or beaten by it pick by pick
       (:func:`paired_t`) at the held-out bar in `configs/azimuth.yaml`.
    """
    config = report.config
    by_t = sorted((s for s in report.sweeps if np.isfinite(s.peak_t)), key=lambda s: -s.peak_t)
    top = by_t[0]
    twin = next(
        (
            s
            for s in by_t
            if s.frame is top.frame
            and s.handedness is top.handedness
            and s.kernel is not top.kernel
        ),
        None,
    )
    opposite = next((s for s in by_t if s.handedness is not top.handedness), None)
    rivals = tuple(
        RivalCheck(s, paired_t(top, s), equivalent_share(top, s, survey))
        for s in by_t
        if s.kernel is top.kernel
        and s is not top
        and s.clears(config)
        and s.handedness is top.handedness
    )
    return Establishment(top, twin, opposite, rivals, config)


@dataclass(frozen=True)
class WellFinding:
    """Both measurements on one well, and what they license."""

    well: str
    n_published: int
    n_inside: int
    depth: AlignmentReport
    azimuth: AzimuthReport
    established: Establishment

    @property
    def label_use(self) -> str:
        return label_use(self.depth, self.established.axis)


def label_use(depth: AlignmentReport, axis: ImageAxis | None) -> str:
    """What a well's picks may be used for, from its two measurements.

    Depth comes first: a well whose picks do not land on the image at the
    right depth labels nothing, whatever the sweep says. Past that, full masks
    need the azimuth reference *established* (:func:`establish`) - a half-turn
    t is not enough, because GE-0026 showed a half turn can be a second
    near-correct hypothesis rather than a control.
    """
    if not np.isfinite(depth.depth_t) or depth.depth_t < MIN_DEPTH_T:
        return UNUSABLE
    return PIXEL if axis is not None else DEPTH_ONLY


def measure(well: str, depth_config: AlignmentConfig, azimuth_config: AzimuthConfig) -> WellFinding:
    image = wells.read_well_image(well)
    path = wells.image_path(well)
    assert path is not None  # read_well_image raised otherwise
    survey = read_survey(path)
    picks = list(load_picks(well))
    low, high = image.md_range_m
    inside = sum(low <= pick.md_m <= high for pick in picks)
    log.info("%s: %d of %d picks inside %.1f-%.1f m", well, inside, len(picks), low, high)
    depth = align_picks(image, picks, survey, depth_config, well=well)
    log.info("%s: depth t %+.2f, half-turn t %+.2f", well, depth.depth_t, depth.phase_t)
    azimuth = sweep_azimuth(image, picks, survey, azimuth_config, well=well)
    established = establish(azimuth, survey)
    log.info("%s: established axis %s", well, established.axis)
    return WellFinding(well, len(picks), inside, depth, azimuth, established)


def figure(finding: WellFinding) -> Path:
    """Contrast against depth shift, and the best sweep curve for each reference."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    shifts = finding.depth.shifts_m
    left.plot(shifts, finding.depth.mean_contrast, color="tab:blue")
    left.axvline(finding.depth.best_shift_m, color="tab:blue", linestyle=":")
    left.axhline(0.0, color="grey", linewidth=0.8)
    left.set_xlabel("depth shift applied to the picks (m)")
    left.set_ylabel("mean signed trace contrast")
    left.set_title(f"{finding.well}: depth (t = {finding.depth.depth_t:+.1f})")
    config = finding.azimuth.config
    offsets = config.offsets_deg
    for frame in config.frames:
        best = finding.azimuth.best_for_frame(frame)
        right.plot(offsets, best.mean_contrast, label=f"{best.axis} (t = {best.peak_t:+.1f})")
    right.axhline(0.0, color="grey", linewidth=0.8)
    right.set_xlabel("offset of column zero (deg)")
    right.set_ylabel("mean signed trace contrast")
    right.set_title(f"{finding.well}: azimuth reference")
    right.legend(fontsize=7)
    fig.tight_layout()
    path = figure_path(finding.well)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def note(finding: WellFinding, figure_file: Path) -> str:
    """The finding, written from the run rather than by hand."""
    depth, azimuth = finding.depth, finding.azimuth
    low_shift, high_shift = depth.shift_interval_m
    est = finding.established
    axis = est.axis
    depth_sentence = (
        f"**Depth: the gate passes.** The contrast peaks at a shift of "
        f"{depth.best_shift_m:+.3f} m (t = {depth.depth_t:+.1f} against no alignment, "
        f"bar {MIN_DEPTH_T:+.1f}); every shift from {low_shift:+.3f} to {high_shift:+.3f} m "
        f"scores within one standard error of the peak. "
        + (
            f"That interval excludes zero, so a constant shift of {depth.best_shift_m:+.3f} m "
            "is the measured registration of this log."
            if depth.shift_is_significant
            else "Zero is inside it, so no shift is applied."
        )
        if finding.label_use != UNUSABLE
        else f"**Depth: the gate fails.** The best contrast reaches t = {depth.depth_t:+.1f} "
        f"against no alignment, under the {MIN_DEPTH_T:+.1f} GE-0010 passed 16A at."
    )
    half_turn = (
        f"Turning every sinusoid half a turn - which keeps each depth it passes through "
        f"and destroys only which way it faces - changes the score by t = {depth.phase_t:+.1f} "
        "under the reader's default axis."
    )
    top = est.top
    rival_rows = "\n".join(
        f"| {check.rival.axis} | {check.rival.peak_t:+.1f} | {check.paired_t:+.1f} | "
        f"{check.equivalent_share:.2f} | {check.reason(est.min_t)} |"
        for check in est.rivals
    )
    rival_table = (
        "| other clearing candidate | its t at peak | top minus it, paired t | "
        "same axis at share of picks | verdict |\n|---|---|---|---|---|\n" + rival_rows
        if est.rivals
        else "No other candidate of the same handedness and kernel clears."
    )
    twin = est.twin
    checks = f"""\
1. **Kernel agreement - {"yes" if est.kernels_agree else "no"}.** The top candidate,
   {top.axis} ({top.kernel}), has its {twin.kernel if twin else "other kernel"} twin at
   {f"{twin.peak_offset_deg:+.0f} deg, t = {twin.peak_t:+.1f}" if twin else "nothing"}
   (bar: clears, within {MAX_KERNEL_GAP_DEG:.0f} deg).
2. **Handedness - {"unambiguous" if est.handedness_clear else "ambiguous"}.** The best
   {est.opposite.handedness if est.opposite else "other"}-handed candidate reaches
   t = {est.opposite.peak_t if est.opposite else math.nan:+.1f} against the top's
   {top.peak_t:+.1f} (bar: at most half).
3. **Every other clearing frame - {"ruled out" if est.rivals_ruled_out else "not all ruled out"}.**
   Equivalent at {EQUIVALENT_SHARE:.0%} of picks within {EQUIVALENT_DEG:.0f} deg, or beaten
   pick by pick at the held-out bar of t = {est.min_t:+.1f}:

{rival_table}"""
    if axis is not None:
        azimuth_sentence = (
            f"**Azimuth: established - {axis}.** {half_turn} `AzimuthReport.winner` returns "
            "nothing here, because several candidates clear; it was written for 16A, where "
            "none did. The three checks below separate an axis written two ways, or a weaker "
            "wrong one that still lands near each trace, from a real disagreement, and all "
            f"three pass:\n\n{checks}\n\nSo on this well an orientation error is a "
            "measurement, which on 16A it could not be."
        )
    else:
        azimuth_sentence = (
            f"**Azimuth: not established.** {half_turn} The strongest candidate is "
            f"{top.axis} at searched t = {top.peak_t:+.1f}, but not every check passes:"
            f"\n\n{checks}\n\nThe picks' depths are usable; which way they face on this "
            "image is not."
        )
    use = {
        PIXEL: "full sinusoid masks: depth and facing are both established",
        DEPTH_ONLY: "depth-only labels: where a feature is along the hole, not its trace",
        UNUSABLE: "nothing: the picks do not land on the image",
    }[finding.label_use]
    return f"""\
The GE-0010 depth gate and the GE-0026 azimuth sweep, run unchanged on a well
GE-0071 put an image under (`experiments/14_well_alignment.py`).

**What was measured.** {finding.n_inside} of the {finding.n_published} published
picks fall inside the image; {depth.n_picks} have a stated contrast and a dip in
the scored range and were scored for depth, and {azimuth.n_picks} for azimuth,
on the terms of `configs/alignment.yaml` and `configs/azimuth.yaml`.

{depth.as_markdown()}

{depth_sentence}

{azimuth.as_markdown()}

{azimuth_sentence}

**What its picks may label: {finding.label_use}.** {use[0].upper()}{use[1:]}.
This is what GE-0074 reads when it turns picks into training targets.

![{finding.well} alignment]({figure_file.relative_to(repo_root() / "docs").as_posix()})
"""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--well", action="append", help="only this well (repeatable)")
    parser.add_argument("--no-record", action="store_true", help="skip writing docs/results.md")
    args = parser.parse_args(argv)
    depth_config = AlignmentConfig.from_yaml()
    azimuth_config = AzimuthConfig.from_yaml(alignment=depth_config)
    for well in tuple(args.well) if args.well else WELLS:
        finding = measure(well, depth_config, azimuth_config)
        path = figure(finding)
        body = note(finding, path)
        print(f"\n## {run_name(well)}\n\n{body}")
        print(f"label use: {finding.label_use}")
        if not args.no_record:
            print(f"recorded in {record_note(run_name(well), body)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
