"""Turning an image into contract records: the work a run actually does (GE-0022).

The pipeline is the one the rest of the repository already built, assembled in
the order the MVP describes: a per-pixel mask from the model
(:mod:`dipnet.model`), sinusoids fitted to it by RANSAC
(:mod:`dipnet.fit.ransac`), and each fitted plane emitted as an
``UncertaintyRecord``. Nothing is reimplemented here; this module's job is to
hold the three together and to be honest about what it cannot do.

**The service will not invent a model.** If no checkpoint is configured,
:func:`segmenter_from` raises and the run fails with a message saying so,
rather than falling back to the edge detector and serving the result as if a
model had produced it. GE-0018 established how differently those two read on
real rock, and a client cannot tell them apart from the records.

**A checkpoint is read at its own threshold.** The on-feature head is trained
with the rare class weighted up by about thirty, so its sigmoid is not a
calibrated probability and a half is nowhere near its break-even point, and
where it does sit differs per run: `07-fit-and-accuracy` in `docs/results.md`
records 0.93 for one checkpoint and 0.94 for another. Reading weights at a half
instead costs most of their precision. The threshold is therefore a
property of the weights and is stored beside them, and :func:`segmenter_from`
defaults to whatever the checkpoint recorded. Serving one value across every
checkpoint would put most of them at the wrong operating point.

**Confidences are calibrated only where the checkpoint says they can be.**
The raw ``confidence`` on a fitted pick is azimuth coverage times support
(:attr:`dipnet.fit.ransac.Candidate.confidence`), which is a score and not a
probability. A checkpoint that carries a map fitted on held-out real picks
(GE-0076, :mod:`dipnet.model.calibrate`) has it applied - but only when it is
served at the threshold the map was fitted at, because a different threshold
yields different picks with different support. Otherwise the raw score is
served and a log line says why.

Dipnet is imported lazily throughout. Importing torch costs seconds, and a
``GET /health`` should not pay for it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
from ge_contract import UncertaintyRecord

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.io.dlis import FmiImage
    from dipnet.model.calibrate import PickCalibration
    from dipnet.model.unet import DipNet

__all__ = [
    "InterpretRequest",
    "ModelSegmenter",
    "Segmenter",
    "discard_upload",
    "interpret_image",
    "segmenter_from",
]

log = logging.getLogger(__name__)

SOURCE: Final = "dipnet"
VERSION: Final = "0.1.0"

Segmenter = Callable[["FmiImage"], npt.NDArray[np.int16]]
"""An image in, a per-pixel class mask out: 0 for background, else the class index."""


@dataclass(frozen=True, slots=True)
class InterpretRequest:
    """What to interpret. Either an uploaded file or a named interval."""

    well: str
    dlis_path: Path | None = None
    md_start_m: float | None = None
    md_stop_m: float | None = None
    temporary: bool = False
    """Whether ``dlis_path`` is a scratch copy this run should delete when it finishes."""

    def __post_init__(self) -> None:
        both_given = self.md_start_m is not None and self.md_stop_m is not None
        if both_given and self.md_stop_m <= self.md_start_m:  # type: ignore[operator]
            raise ValueError(
                f"the interval {self.md_start_m} to {self.md_stop_m} m is empty or reversed"
            )
        if not self.well.strip():
            raise ValueError("a run needs a well name")
        if self.temporary and self.dlis_path is None:
            raise ValueError("there is no uploaded file to clean up")

    @property
    def description(self) -> str:
        """What this run is, in words, for the job record."""
        where = self.dlis_path.name if self.dlis_path is not None else "the FORGE archive"
        if self.md_start_m is None or self.md_stop_m is None:
            return f"{self.well} from {where}"
        return f"{self.well} {self.md_start_m:.1f}-{self.md_stop_m:.1f} m from {where}"


def discard_upload(request: InterpretRequest) -> None:
    """Delete an uploaded file once its run is over, successfully or not.

    An upload is a scratch copy the service made to hand `dlisio` a path, so
    nothing is lost by removing it, and a service that kept every uploaded
    borehole image would fill its disk in a working day.
    """
    if not request.temporary or request.dlis_path is None:
        return
    try:
        request.dlis_path.unlink(missing_ok=True)
    except OSError:  # pragma: no cover - the run already produced its answer
        log.warning("could not remove the uploaded copy at %s", request.dlis_path)


@dataclass(frozen=True, slots=True)
class ModelSegmenter:
    """A checkpoint's network, plus the threshold it is being read at.

    The threshold travels with the network rather than being passed at every
    call, because it belongs to those weights and to no others: it is a
    property of how skewed one particular on-feature head came out. Carrying
    it here is also what lets ``GET /health`` say which operating point a
    deployment is serving, so two services reading the same file differently
    are telling two different stories and a client can see it.
    """

    network: DipNet
    threshold: float
    tuned: bool
    """Did the checkpoint record a threshold, or is 0.5 a fallback it never measured?"""

    calibration: PickCalibration | None = None
    """The checkpoint's pick-confidence map, kept only if it holds at ``threshold``."""

    def __call__(self, image: FmiImage) -> npt.NDArray[np.int16]:
        from dipnet.model.predict import segment  # noqa: PLC0415

        return segment(self.network, image, threshold=self.threshold)


def segmenter_from(
    checkpoint: Path | None,
    *,
    threshold: float | None = None,
) -> ModelSegmenter:
    """A segmenter backed by a trained checkpoint, read at its own threshold.

    ``threshold`` of ``None`` means "whatever the checkpoint recorded", which
    is the only value that checkpoint was ever evaluated at. Pass a number to
    override it; either way it is range-checked.

    Raises when there is no checkpoint. The service would rather refuse a run
    than serve picks from something that is not the model: GE-0018 measured how
    differently an edge detector reads on real rock, and nothing in a record
    would tell a client which had produced it.
    """
    if checkpoint is None:
        raise FileNotFoundError(
            "no model checkpoint is configured, so this service cannot interpret anything. "
            "Train one with `uv run python -m dipnet.model.train` and point "
            "GROUND_EYES_CHECKPOINT at it."
        )
    path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if threshold is not None and not 0.0 < threshold < 1.0:
        raise ValueError(f"the on-feature threshold must be in (0, 1), got {threshold}")

    from dipnet.model.train import load_checkpoint  # noqa: PLC0415

    loaded = load_checkpoint(path)
    if threshold is None and not loaded.tuned:
        log.warning(
            "%s recorded no threshold, so the model is being read untuned at %.2f. "
            "Expect a mask several times too dense than the weights can support: the "
            "on-feature head's break-even point is nowhere near a half, and this "
            "checkpoint never measured where its own is.",
            path,
            loaded.threshold,
        )
    served = loaded.threshold if threshold is None else threshold
    log.info("%s serving at an on-feature threshold of %.2f", path.name, served)
    calibration = loaded.calibration
    if calibration is None:
        log.info("%s carries no confidence calibration; serving the raw fitter score", path.name)
    elif not calibration.applies_at(served):
        log.warning(
            "%s's confidence calibration was fitted at threshold %g, not the %g being "
            "served, so it does not hold; serving the raw fitter score",
            path.name,
            calibration.threshold,
            served,
        )
        calibration = None
    else:
        log.info("%s serving calibrated confidence (%s)", path.name, calibration.fitted_on)
    return ModelSegmenter(
        network=loaded.network, threshold=served, tuned=loaded.tuned, calibration=calibration
    )


def interpret_image(
    image: FmiImage,
    segmenter: Segmenter,
    *,
    well: str,
) -> tuple[UncertaintyRecord, ...]:
    """Segment one strip, fit sinusoids to the mask, and emit contract records.

    The records come from :meth:`dipnet.io.picks.Pick.as_record`, so the shape
    the API serves is the contract's by construction rather than by a mapping
    written here that could drift from it.
    """
    from dipnet.fit.ransac import FitConfig, fit_mask  # noqa: PLC0415

    mask = segmenter(image)
    result = fit_mask(image, mask, FitConfig.from_yaml(), well=well)
    log.info(
        "%s: %d feature(s) from %d masked pixel(s)",
        well,
        len(result.candidates),
        int(np.count_nonzero(mask)),
    )
    calibration = segmenter.calibration if isinstance(segmenter, ModelSegmenter) else None
    if calibration is None:
        return tuple(result.as_records(version=VERSION))
    return tuple(
        pick.as_record(source="dipnet", version=VERSION) for pick in calibration.apply(result.picks)
    )
