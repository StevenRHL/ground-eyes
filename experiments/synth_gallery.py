"""Sample gallery: synthetic strips beside real FORGE FMI (GE-0015).

The realism claim is the generator's whole justification, so it has to be
lookable-at rather than asserted. This writes one figure: a row of generated
strips above a row of real ones, on the same grey scale and the same depth
extent, so a geologist can say whether they are in the same family.

    uv run python experiments/synth_gallery.py
    uv run python experiments/synth_gallery.py --no-real   # synthetic only

Real strips need the gated image archive (MVP.md section 11):

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes

Without it the figure is produced with the synthetic row alone and says so, so
the script is never a dead end.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import matplotlib

matplotlib.use("Agg")  # no display in CI or over ssh
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from dipnet.io.dlis import FmiImage, read_fmi  # noqa: E402
from dipnet.io.registry import load_registry, repo_root  # noqa: E402
from dipnet.synth import SynthConfig, generate  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

log = logging.getLogger("synth_gallery")

FIGURE_PATH: Final = repo_root() / "docs" / "figures" / "synth-gallery.png"
STRIP_HEIGHT_M: Final = 1.0
"""Depth window each panel shows, so synthetic and real are at one scale."""

GREY: Final = "YlOrBr_r"
"""FMI products are conventionally shown on a warm scale, dark = conductive."""


def _show(axis: Axes, strip: FmiImage, title: str) -> None:
    """Draw one strip, leaving pad gaps blank rather than interpolated."""
    image = np.ma.masked_invalid(strip.image)
    finite = strip.image[np.isfinite(strip.image)]
    low, high = (
        (float(np.percentile(finite, 2)), float(np.percentile(finite, 98)))
        if finite.size
        else (0.0, 1.0)
    )
    axis.imshow(
        image,
        aspect="auto",
        cmap=GREY,
        vmin=low,
        vmax=high,
        extent=(0.0, 360.0, strip.md_range_m[1], strip.md_range_m[0]),
        interpolation="nearest",
    )
    axis.set_title(title, fontsize=8)
    axis.set_xticks([0, 90, 180, 270, 360])
    axis.tick_params(labelsize=6)


def synthetic_strips(count: int, *, seed_base: int = 0) -> list[tuple[FmiImage, str]]:
    config = SynthConfig.from_yaml()
    rows = int(STRIP_HEIGHT_M / config.strip.sample_spacing_m)
    config = SynthConfig(
        strip=type(config.strip)(
            depth_samples=rows,
            azimuth_samples=config.strip.azimuth_samples,
            sample_spacing_m=config.strip.sample_spacing_m,
            start_depth_m=config.strip.start_depth_m,
            hole_diameter_m=config.strip.hole_diameter_m,
        ),
        background=config.background,
        features=config.features,
        artefacts=config.artefacts,
    )
    out = []
    for index in range(count):
        strip = generate(config, seed=seed_base + index)
        label = f"synthetic (seed {strip.seed}, {len(strip.planes)} features)"
        out.append((strip.image, label))
    return out


def real_strips(count: int) -> list[tuple[FmiImage, str]]:
    """Evenly spaced windows from the real 16A image, or an empty list if absent."""
    directory = repo_root() / load_registry().root / "forge-16a-logs"
    candidates = sorted(directory.rglob("*.dlis")) + sorted(directory.rglob("*.DLIS"))
    if not candidates:
        log.warning(
            "no DLIS under %s; the gallery will show synthetic strips only. "
            "Fetch and unpack the archive with: "
            "uv run python -m dipnet.io.download --dataset forge-16a-logs --yes",
            directory,
        )
        return []
    image = read_fmi(candidates[0])
    low, high = image.md_range_m
    starts = np.linspace(low, high - STRIP_HEIGHT_M, count)
    out = []
    for start in starts:
        window = image.crop(float(start), float(start) + STRIP_HEIGHT_M)
        out.append((window, f"real 16A, {start:.0f} m MD"))
    return out


def build_figure(columns: int, *, include_real: bool) -> Path:
    synthetic = synthetic_strips(columns)
    real = real_strips(columns) if include_real else []
    rows = 2 if real else 1
    figure, axes = plt.subplots(rows, columns, figsize=(2.1 * columns, 4.2 * rows), squeeze=False)
    for column, (strip, title) in enumerate(synthetic):
        _show(axes[0][column], strip, title)
    axes[0][0].set_ylabel("depth (m MD)", fontsize=7)
    if real:
        for column, (strip, title) in enumerate(real):
            _show(axes[1][column], strip, title)
        axes[1][0].set_ylabel("depth (m MD)", fontsize=7)

    caption = (
        "Synthetic FMI strips (top) and real Utah FORGE 16A(78)-32 FMI (bottom). "
        if real
        else "Synthetic FMI strips. Real strips omitted: the image archive is not present. "
    )
    figure.suptitle(
        caption + "Azimuth 0-360 degrees across, depth down. White = pad gap, never filled.",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_PATH, dpi=150)
    plt.close(figure)
    return FIGURE_PATH


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--columns", type=int, default=4)
    parser.add_argument(
        "--no-real", action="store_true", help="skip the real strips even if present"
    )
    args = parser.parse_args(argv)
    path = build_figure(args.columns, include_real=not args.no_real)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
