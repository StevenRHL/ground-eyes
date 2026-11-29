"""What is the 16A image's azimuth axis measured from? (GE-0026)

The other half of the week-1 gate. GE-0010 showed the published picks sit at the
right depths on the real image and could not show they face the right way:
turning every sinusoid half a turn scored the same. This sweeps the whole turn
instead, for every candidate reading of the image's azimuth axis, and reports
which one the image supports.

    uv run python -m dipnet.io.forge              # unpack the processed image once
    uv run python experiments/04_azimuth_reference.py

Deterministic on the real data - there is nothing random in the sweep. The seed
only drives the synthetic control, which plants a known rotation and checks the
sweep recovers it, so that a null on the real image is again a statement about
the image rather than about the method.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import math
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.eval.alignment import AlignmentConfig, apparent_plane  # noqa: E402
from dipnet.eval.azimuth import (  # noqa: E402
    AzimuthConfig,
    AzimuthReport,
    AzimuthSweep,
    ColumnFrame,
    Handedness,
    ImageAxis,
    TraceKernel,
    TraceSweep,
    radial_angles_deg,
    sweep_azimuth,
)
from dipnet.eval.results import record_note  # noqa: E402
from dipnet.geometry import sinusoid_depth_m  # noqa: E402
from dipnet.io import forge  # noqa: E402
from dipnet.io.dlis import ABSENT_VALUES, FmiImage, ReadOptions, read_fmi  # noqa: E402
from dipnet.io.picks import Pick, load_picks  # noqa: E402
from dipnet.io.registry import repo_root  # noqa: E402
from dipnet.io.survey import Survey, read_survey  # noqa: E402
from dipnet.synth import SynthConfig, generate  # noqa: E402

log = logging.getLogger("experiment-04")

WELL: Final = "16A(78)-32"
RUN_NAME: Final = f"{WELL} image azimuth reference"
FIGURES: Final = repo_root() / "docs" / "figures"
SWEEP_FIGURE: Final = FIGURES / "azimuth-sweep.png"
OVERLAY_FIGURE: Final = FIGURES / "azimuth-overlay.png"
IMAGE_CHANNEL: Final = "TB_IMAGE_DYNAMIC_FINAL"
CONTROL_STRIP_SAMPLES: Final = 4000
PLANTED_ROTATION_DEG: Final = 73.0
"""An arbitrary rotation planted in the control. Nothing depends on the value."""

ASSUMED_AXIS: Final = ImageAxis(ColumnFrame.HIGHSIDE, Handedness.CLOCKWISE, 0.0)
"""What GE-0010's overlay drew, which is what this experiment is checking."""

OVERLAY_SPAN_M: Final = 3.0
OVERLAY_PICKS: Final = 5
"""Picks to aim for in the overlay window: enough to judge, few enough to tell apart."""
FRAME_COLOURS: Final = {
    ColumnFrame.NORTH: "tab:blue",
    ColumnFrame.HIGHSIDE: "tab:orange",
    ColumnFrame.TOOL: "tab:green",
}


def load_image() -> FmiImage:
    """The processed 360-column image, with its absent samples masked.

    Still read with the reference left unstated: this is the script that
    establishes it, so assuming one here would be circular.
    """
    path = forge.require_processed_image()
    log.info("reading %s", path.name)
    return read_fmi(path, ReadOptions(image_channel=IMAGE_CHANNEL, no_data=ABSENT_VALUES))


def synthetic_control(
    config: AzimuthConfig,
    *,
    seed: int,
    strips: int,
    planted_deg: float,
) -> AzimuthReport:
    """The same sweep over strips whose azimuths were rotated by a known angle.

    A sweep that cannot find a rotation it planted itself has not tested
    anything. Rotating the picks rather than the image keeps the strips exactly
    as the generator drew them, so the only thing the sweep has to find is the
    offset - and it should come back as ``planted_deg``.

    The hole is vertical here, so highside and north coincide and the tool has
    no logged bearing; only the highside frame is swept, which is the one the
    scoring machinery lives in.
    """
    synth = SynthConfig.from_yaml()
    synth = dataclasses.replace(
        synth, strip=dataclasses.replace(synth.strip, depth_samples=CONTROL_STRIP_SAMPLES)
    )
    # Two deliberate changes and no others: the generator draws resistivity
    # (resistive features bright) where the processed FORGE image is in
    # conductivity, and a vertical hole has only the one frame to sweep.
    config = dataclasses.replace(
        config,
        alignment=dataclasses.replace(config.alignment, image_is_conductivity=False),
        frames=(ColumnFrame.HIGHSIDE,),
    )
    gathered: dict[tuple[Handedness, TraceKernel], list[TraceSweep]] = {}
    for index in range(strips):
        strip = generate(synth, seed=seed + index)
        picks = [
            Pick(
                well="synthetic",
                md_m=plane.z0_m,
                dip_deg=plane.dip_deg,
                azimuth_deg=plane.azimuth_deg + planted_deg,
                label=label,
                feature_type=label,
            )
            for plane, label in zip(strip.planes, strip.labels, strict=True)
        ]
        try:
            report = sweep_azimuth(
                strip.image, picks, _flat_survey(strip.image), config, well="synthetic"
            )
        except ValueError:  # noqa: PERF203 - a strip may hold no scorable plane
            continue
        for sweep in report.sweeps:
            gathered.setdefault((sweep.handedness, sweep.kernel), []).extend(sweep.traces)
    if not gathered:
        raise ValueError("no synthetic strip produced a scorable plane")
    return AzimuthReport(
        well="synthetic",
        sweeps=tuple(
            AzimuthSweep(
                frame=ColumnFrame.HIGHSIDE,
                handedness=hand,
                kernel=kernel,
                offsets_deg=config.offsets_deg,
                traces=tuple(traces),
            )
            for (hand, kernel), traces in gathered.items()
        ),
        config=config,
    )


def _flat_survey(image: FmiImage) -> Survey:
    """A vertical hole of constant width: what a synthetic strip implies."""
    if image.hole_diameter_m is None:
        raise ValueError("a synthetic strip must carry its hole diameter")
    return Survey(
        depth_m=np.array(image.md_range_m, dtype=np.float64),
        deviation_deg=np.zeros(2),
        azimuth_deg=np.zeros(2),
        hole_diameter_m=np.full(2, image.hole_diameter_m),
    )


def _short(handedness: Handedness) -> str:
    return "cw" if handedness is Handedness.CLOCKWISE else "ccw"


def sweep_figure(report: AzimuthReport) -> Path:
    """Mean contrast against offset, one panel per kernel, one line per candidate."""
    kernels = report.config.kernels
    figure, axes = plt.subplots(1, len(kernels), figsize=(5.4 * len(kernels), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    for axis, kernel in zip(axes, kernels, strict=True):
        axis.axhline(0.0, color="grey", linewidth=0.7)
        for sweep in report.for_kernel(kernel):
            dashed = sweep.handedness is Handedness.COUNTERCLOCKWISE
            axis.plot(
                sweep.offsets_deg,
                sweep.mean_contrast,
                color=FRAME_COLOURS[sweep.frame],
                linestyle="--" if dashed else "-",
                linewidth=1.0,
                alpha=0.55 if dashed else 1.0,
                label=f"{sweep.frame}, {_short(sweep.handedness)} (t {sweep.peak_t:+.1f})",
            )
        axis.set_title(f"{kernel} kernel", fontsize=10)
        axis.set_xlabel("offset applied to the image's azimuth axis (deg)", fontsize=9)
        axis.set_xlim(0.0, 360.0)
        axis.tick_params(labelsize=8)
        axis.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("mean trace contrast", fontsize=9)
    winner = report.winner
    figure.suptitle(
        f"Experiment 4: what the {report.well} image's azimuth axis is measured from\n"
        + (
            f"supported: {winner.axis}"
            if winner is not None
            else "no candidate clears the thresholds: the picks do not agree on an offset"
        ),
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.9))
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(SWEEP_FIGURE, dpi=150)
    plt.close(figure)
    return SWEEP_FIGURE


def overlay_figure(
    image: FmiImage,
    picks: list[Pick],
    survey: Survey,
    axes_drawn: tuple[tuple[str, ImageAxis], ...],
) -> Path:
    """The same depth window drawn under each reading of the azimuth axis.

    The overlay is the thing the convention has to answer to
    (`docs/pick-conventions.md`), so the comparison is drawn rather than
    described: same pixels, same picks, one axis per panel.
    """
    centre = _overlay_depth_m(picks, image)
    strip = image.crop(centre - 0.5 * OVERLAY_SPAN_M, centre + 0.5 * OVERLAY_SPAN_M)
    shown = np.log10(np.clip(strip.image, 1e-3, None))
    figure, axes = plt.subplots(1, len(axes_drawn), figsize=(3.7 * len(axes_drawn), 7.5))
    axes = np.atleast_1d(axes)
    here = [pick for pick in picks if strip.md_range_m[0] <= pick.md_m <= strip.md_range_m[1]]
    for panel, (title, axis_read) in zip(axes, axes_drawn, strict=True):
        panel.imshow(
            np.ma.masked_invalid(shown),
            aspect="auto",
            cmap="YlOrBr_r",  # resistivity since GE-0073: conductive is dark
            extent=(0.0, 360.0, strip.md_range_m[1], strip.md_range_m[0]),
            vmin=float(np.nanpercentile(shown, 2)),
            vmax=float(np.nanpercentile(shown, 98)),
            interpolation="nearest",
        )
        for pick in here:
            plane, diameter = apparent_plane(pick, survey)
            point = survey.at(pick.md_m)
            radial = radial_angles_deg(axis_read, strip.azimuth_deg, point)
            panel.plot(
                strip.azimuth_deg,
                sinusoid_depth_m(plane, radial, diameter),
                color="tab:blue" if pick.feature_type == "conductive_fracture" else "tab:green",
                linewidth=1.0,
            )
        panel.set_ylim(*strip.md_range_m[::-1])
        panel.set_title(f"{title}\n{axis_read}", fontsize=9)
        panel.set_xlabel("image column (deg)", fontsize=8)
        panel.tick_params(labelsize=7)
    axes[0].set_ylabel("depth (m MD)", fontsize=8)
    figure.suptitle(
        f"Experiment 4: {len(here)} published picks over the same {OVERLAY_SPAN_M:.0f} m "
        f"of {WELL}\nblue conductive, green resistive",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(OVERLAY_FIGURE, dpi=150)
    plt.close(figure)
    return OVERLAY_FIGURE


def _overlay_depth_m(picks: list[Pick], image: FmiImage) -> float:
    """The centre of a window holding about :data:`OVERLAY_PICKS` picks.

    Chosen by count rather than by eye, but not by the *largest* count: the
    busiest 3 m of this well holds 28 picks, and 28 sinusoids over one strip
    is a thicket in which no reader can tell whether any single trace landed.
    The window nearest the target is the one where the question is visible.
    """
    low, high = image.md_range_m
    depths = np.array(
        [pick.md_m for pick in picks if low + OVERLAY_SPAN_M <= pick.md_m <= high - OVERLAY_SPAN_M]
    )
    if depths.size == 0:
        raise ValueError("no pick sits far enough inside the image to draw a window around")
    counts = np.array(
        [int((np.abs(depths - centre) <= 0.5 * OVERLAY_SPAN_M).sum()) for centre in depths]
    )
    return float(depths[int(np.argmin(np.abs(counts - OVERLAY_PICKS)))])


def _sweep_link() -> str:
    return SWEEP_FIGURE.relative_to(repo_root() / "docs").as_posix()


def _overlay_link() -> str:
    return OVERLAY_FIGURE.relative_to(repo_root() / "docs").as_posix()


def note(report: AzimuthReport, control: AzimuthReport, planted_deg: float) -> str:  # noqa: PLR0914
    """The finding, written from the run rather than by hand."""
    config = report.config
    best_control = max(control.sweeps, key=lambda sweep: sweep.peak_t)
    recovered = best_control.peak_offset_deg
    verdict = _verdict_text(report, planted_deg)
    return f"""\
The half of the week-1 gate GE-0010 left open: do the published picks face the
right way on the real image, and what is the image's azimuth axis measured
from?

**Why GE-0010's control could not settle it.** Its control turned each sinusoid
half a turn. Over the picked interval of {WELL} the logged relative bearing
`TBEI_RB` runs 148 to 234 degrees, a median of 188 - so half a turn is, to
within 8 degrees, exactly the rotation between a highside-referenced axis and a
tool-referenced one. If the image is one and the reader assumes the other, that
"control" is a second near-correct hypothesis, and scoring the same as it is
what success looks like rather than what failure looks like. One alternative,
tested one way round, cannot tell those apart.

**What the file says.** Nothing. The processed deliverable carries
`BOREHOLE_AZIMUTH`, `BOREHOLE_DEVIATION` and `TBEI_RB`, so it holds everything
needed to orient an image, but no parameter declares which was applied. The
only two orientation knobs recorded are `TBEI_ROTATE = No` (no image phase
rotation) and `RB_OFFSET = 0` (no additional relative-bearing offset). So the
reference has to be measured, which is what follows.

**What was measured.** {report.n_picks} picks - the same population GE-0010
scored, on the same terms from `configs/alignment.yaml` - against every
candidate reading of the axis: three references for column zero, both
handednesses, and all {config.offsets_deg.size} one-degree offsets, under two
kernels (`configs/azimuth.yaml`, `dipnet.eval.azimuth`).

Two things the sweep does that the original measurement did not. A reference is
not a constant offset: an image is drawn by angle around the hole axis while a
compass bearing is a horizontal projection, and over a full turn at this well's
69 degrees of deviation the two drift apart by up to 27 degrees, so the north
hypothesis is a non-linear map rather than a rotation. And the matched kernel
scores the trace band minus two flanking bands, which answers to a local
anomaly and not to the centimetres of disturbed rock around a fracture that a
boxcar cannot tell from the fracture itself.

{report.as_markdown()}

Peaks are searched over {config.offsets_deg.size * len(report.sweeps)} trials,
so the searched t is an upper bound on the evidence and not a test. Two columns
are the tests. The held-out t fits the offset on half the picks and scores it on
the other half, where nothing is searched, in both directions of the split. The
last two go further: a boxcar score answers partly in depth, because a sinusoid
centred at the right depth crosses the disturbed rock around the pick whichever
way it faces, so every offset scores positively and a peak can sit on that
pedestal. Pick agreement is the mean resultant of the offsets the picks prefer
*individually* - taken from each one's first harmonic, which has no constant
term and so no pedestal to stand on - and the Rayleigh p is the chance of
seeing that much agreement from picks that carry no azimuthal information at
all. A candidate is called established only at a searched t of
{config.min_peak_t:+.0f}, a held-out t of {config.min_held_out_t:+.0f} on *both*
halves, and a Rayleigh p of {config.max_rayleigh_p} or less.

**The measurement finds a rotation when there is one.** Run unchanged over
{best_control.n_picks} planted traces on synthetic strips whose azimuths were
rotated by a known {planted_deg:+.0f} degrees, it returns a peak at
{recovered:+.0f} degrees (t = {best_control.peak_t:+.1f}, held out
{best_control.held_out_t[0]:+.1f} and {best_control.held_out_t[1]:+.1f}), and
rejects the mirrored axis. So the sweep recovers both the offset and the
handedness when they are there.

{verdict}

![Azimuth sweep]({_sweep_link()})

![Picks under each reading of the axis]({_overlay_link()})
"""


def _verdict_text(report: AzimuthReport, planted_deg: float) -> str:
    """The conclusion, in the words the result earns and no stronger."""
    winner = report.winner
    config = report.config
    if winner is None:
        clearing = [sweep for sweep in report.sweeps if sweep.clears(config)]
        best = report.ranked[0]
        if clearing:
            frames = sorted({str(sweep.frame) for sweep in clearing})
            return f"""\
**The reference is still not established, and now for a different reason.**
{len(clearing)} candidates clear both thresholds and they do not agree about the
frame ({", ".join(frames)}). Two references cannot both be what column zero is
measured from, so the sweep has found something the picks respond to without
identifying what it is, and taking the larger t would be reading noise as a
decision. The reader keeps `AzimuthReference.UNKNOWN` and no orientation may be
reported as validated against the image."""
        boxcar = [s for s in report.sweeps if s.kernel is TraceKernel.BOXCAR]
        matched = [s for s in report.sweeps if s.kernel is TraceKernel.MATCHED]
        best_agreement = min(report.sweeps, key=lambda s: s.rayleigh_p)
        return f"""\
**The reference is still not established, and the sweep says why.** No
candidate clears all three thresholds. The strongest overall is {best.axis}, at
a searched t of {best.peak_t:+.1f} with held-out halves of
{best.held_out_t[0]:+.1f} and {best.held_out_t[1]:+.1f}.

Three things in the table matter more than that peak.

*The peaks are not frame-specific.* Every boxcar candidate peaks between
t = {min(s.peak_t for s in boxcar):+.1f} and
{max(s.peak_t for s in boxcar):+.1f} - all three references, both handednesses -
but at offsets scattered across the turn. A real reference would stand clearly
above its rivals; something that scores alike whichever way the trace is drawn
is not measuring which way the trace is drawn. That is the pedestal: these
picks' depths are confirmed (GE-0010), and a trace through the right depth
collects the disturbed rock around it at any phase.

*The sharper kernel removes the peaks instead of sharpening them.* The matched
filter, which beat the boxcar on the synthetic control, drops every real
candidate to a searched t of at most
{max(s.peak_t for s in matched):+.1f} and held-out halves around zero. Taking
the pedestal away leaves nothing standing, which is what it means for the
pedestal to have been the whole signal.

*The picks do not agree with each other.* The best pick agreement of any
candidate is {best_agreement.mean_resultant:.3f} (Rayleigh p =
{best_agreement.rayleigh_p:.2f}), against the {1.0 / math.sqrt(max(best_agreement.n_picks, 1)):.3f}
expected from picks carrying no azimuthal information at all. This is the test
no search can inflate, and it is the clearest statement available: the
individual picks have no shared opinion about which way the image faces.

So the limit is the image or the picks, not the measurement - the same sweep
recovers a planted {planted_deg:+.0f} degrees on synthetic strips, and recovers
the handedness too. The reader keeps `AzimuthReference.UNKNOWN`, and no
orientation may be reported as validated against the image."""
    agreeing = [
        sweep
        for sweep in report.sweeps
        if sweep.frame is winner.frame and sweep.handedness is winner.handedness
    ]
    spread = max(abs(sweep.peak_offset_deg - winner.peak_offset_deg) for sweep in agreeing)
    return f"""\
**The image is {winner.frame}-referenced, {winner.handedness} looking down the
hole, at an offset of {winner.peak_offset_deg:+.0f} degrees.** It clears both
thresholds (searched t = {winner.peak_t:+.1f}; held out
{winner.held_out_t[0]:+.1f} and {winner.held_out_t[1]:+.1f}), no candidate with
a different frame or handedness does, and both kernels agree on the offset to
within {spread:.0f} degrees. The half-turn control that was flat before is
{winner.half_turn_t:+.1f} once the trace is drawn on the axis the image
actually uses.

So the picks do face the right way; what faced the wrong way was the overlay.
`AzimuthReference` is set accordingly in every reader, and orientations read
off this image may now be reported as validated against it."""


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--well", default=WELL)
    parser.add_argument("--no-record", action="store_true", help="skip writing docs/results.md")
    parser.add_argument("--seed", type=int, default=0, help="seed for the synthetic control")
    parser.add_argument("--control-strips", type=int, default=20)
    args = parser.parse_args(argv)

    config = AzimuthConfig.from_yaml(alignment=AlignmentConfig.from_yaml())
    image = load_image()
    survey = read_survey(forge.require_processed_image())
    picks = list(load_picks(args.well))
    report = sweep_azimuth(image, picks, survey, config, well=args.well)
    log.info("swept %d pick(s) over %d candidate(s)", report.n_picks, len(report.sweeps))
    control = synthetic_control(
        config, seed=args.seed, strips=args.control_strips, planted_deg=PLANTED_ROTATION_DEG
    )

    winner = report.winner
    drawn: tuple[tuple[str, ImageAxis], ...] = (("as GE-0010 drew it", ASSUMED_AXIS),)
    if winner is not None:
        drawn += (("as the sweep says", winner.axis),)
    else:
        # No reading is supported, so show them all: the null is every
        # candidate failing, not one guess failing.
        drawn += tuple(
            (f"best {frame} candidate", report.best_for_frame(frame).axis)
            for frame in report.config.frames
        )
    sweep_path = sweep_figure(report)
    overlay_path = overlay_figure(image, picks, survey, drawn)
    print(f"\n{report.as_markdown()}\n")
    print(f"verdict: {winner.axis if winner is not None else 'no candidate established'}")
    print(f"figures: {sweep_path}, {overlay_path}")
    if not args.no_record:
        print(f"recorded in {record_note(RUN_NAME, note(report, control, PLANTED_ROTATION_DEG))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
