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

**The confidences are not calibrated and the records say so.** ``confidence``
on a fitted pick is azimuth coverage times support
(:attr:`dipnet.fit.ransac.Candidate.confidence`), which is a score and not a
probability until GE-0019 calibrates one. The field exists because the contract
requires it; its meaning is the fitter's, and the API documents that.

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

__all__ = [
    "DEFAULT_ON_FEATURE_THRESHOLD",
    "InterpretRequest",
    "Segmenter",
    "discard_upload",
    "interpret_image",
    "segmenter_from",
]

log = logging.getLogger(__name__)

SOURCE: Final = "dipnet"
VERSION: Final = "0.1.0"

DEFAULT_ON_FEATURE_THRESHOLD: Final = 0.5
"""Probability above which a pixel is handed to the fitter.

A plain half, and deliberately not tuned. The on-feature head is trained with
the rare class weighted up, so its probabilities are not calibrated either; a
threshold swept against this uncalibrated output would be fitting one unknown
to another. GE-0019 is where that becomes answerable.
"""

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


def segmenter_from(
    checkpoint: Path | None,
    *,
    threshold: float = DEFAULT_ON_FEATURE_THRESHOLD,
) -> Segmenter:
    """A segmenter backed by a trained checkpoint.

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
    if not Path(checkpoint).exists():
        raise FileNotFoundError(f"{checkpoint} does not exist")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"the on-feature threshold must be in (0, 1), got {threshold}")

    import torch  # noqa: PLC0415  (deferred: importing torch is slow)
    from dipnet.model import load  # noqa: PLC0415
    from dipnet.model.data import normalise  # noqa: PLC0415

    network = load(Path(checkpoint))

    def segment(image: FmiImage) -> npt.NDArray[np.int16]:
        features = torch.stack(
            [
                normalise(image.image, image.pad_mask),
                torch.from_numpy(np.asarray(image.pad_mask, dtype=np.float32)),
            ]
        ).unsqueeze(0)
        with torch.no_grad():
            on_logits, type_logits = network(features)
        on_feature = torch.sigmoid(on_logits)[0, 0] > threshold
        classes = type_logits[0].argmax(dim=0) + 1
        mask = torch.where(on_feature, classes, torch.zeros_like(classes))
        # A pad gap has no measurement, so it cannot carry a feature however
        # confident the network is about pixels it was never shown.
        mask[~torch.from_numpy(np.asarray(image.pad_mask, dtype=bool))] = 0
        return np.asarray(mask.to(torch.int16).cpu().numpy(), dtype=np.int16)

    return segment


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
    return tuple(result.as_records(version=VERSION))
