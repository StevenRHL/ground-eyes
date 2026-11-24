"""Running a trained network over a strip (GE-0019).

This lives here rather than in the service that first needed it
(`ge_worker.interpret`). Turning an image into a per-pixel class mask is a
statement about what the model means - how its two heads combine, what a pad
gap is allowed to carry - and that belongs next to the network. The API calls
it; so does the ensemble; neither owns it.

The forward pass and the threshold are separated (GE-0033). :func:`predict`
runs the network and stops; :class:`Prediction` turns its probabilities into a
mask at whatever cut is asked for. A sweep therefore pays for the network once
per strip instead of once per candidate threshold, which is the difference
between minutes and hours over a hundred metres of real hole - and
:func:`segment` is still one call for the callers that only want a mask.

The mask it returns is the shape :func:`dipnet.fit.ransac.fit_mask` expects:
``0`` for background and the generator's class index otherwise, so a model's
output and the synthetic generator's ground truth go through the same fitter
without a translation step.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import yaml

from dipnet.io.registry import repo_root

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.io.dlis import FmiImage
    from dipnet.model.unet import DipNet

__all__ = [
    "DEFAULT_THRESHOLD",
    "DEFAULT_THRESHOLDS_PATH",
    "DOMAINS",
    "Prediction",
    "Thresholds",
    "predict",
    "segment",
]

DEFAULT_THRESHOLDS_PATH: Final = repo_root() / "configs" / "predict.yaml"
DOMAINS: Final = ("synthetic", "real")

DEFAULT_THRESHOLD: Final = 0.5
"""Probability above which a pixel is called a feature, when nothing better is known.

A fallback now, not a choice. This file used to argue that a half was right
*because* the head is trained with the rare class weighted up, so its outputs
are not calibrated probabilities and "a threshold swept against them would be
fitting one unknown to another". The first half of that is true and the
conclusion was backwards: the weighting is precisely why a half is the wrong
cut, and the second unknown stopped being unknown once there was a held-out
synthetic set with exact labels to sweep against.

GE-0031 measured it on the GE-0019 checkpoint. Read at its own swept 0.94 it
scores held-out pixel F1 0.596 at precision 0.735 (`07-fit-and-accuracy` in
`docs/results.md`); at the untuned half the pipeline then used it scored 0.370,
on the 24-strip diagnostic that measured the generalisation gap. Those are two
different held-out sets, so what is like for like is the direction and not the
difference - and the direction is not in doubt. The mask being several times
too fat was the upstream cause of the fitter saturating at its 40-candidate
ceiling in every block and so of the 0.113 precision reported on 16A.

So a threshold belongs to the weights that were measured at it, and it is
written into the checkpoint beside them
(:func:`dipnet.model.train.load_checkpoint`). Prefer that over this constant.
It stays because the checkpoints from before GE-0031 carry no threshold and are
still the comparison every new number is quoted against.
"""


@dataclass(frozen=True, slots=True)
class Thresholds:
    """On-feature thresholds by domain, from ``configs/predict.yaml``.

    A checkpoint carries the threshold its weights were swept at, and that
    threshold was swept on synthetic strips - the only data whose labels are
    exact enough to sweep against. GE-0033 measured what it is worth on real
    rock and the answer was: the two domains want values that are nowhere near
    each other, so one number per checkpoint is one too few.

    ``None`` for a domain means "use whatever the checkpoint recorded", which
    is the right default for synthetic and a measured mistake for real FMI.
    """

    synthetic: float | None
    real: float | None

    @classmethod
    def from_yaml(cls, path: Path | str = DEFAULT_THRESHOLDS_PATH) -> Thresholds:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(
            synthetic=_optional_threshold(raw.get("synthetic")),
            real=_optional_threshold(raw.get("real")),
        )

    def for_domain(self, domain: str) -> float | None:
        """The threshold for one domain, or ``None`` to defer to the checkpoint."""
        if domain not in DOMAINS:
            raise ValueError(f"domain must be one of {DOMAINS}, got {domain!r}")
        return self.synthetic if domain == "synthetic" else self.real


def _optional_threshold(value: float | str | None) -> float | None:
    """A configured threshold, range-checked, or ``None`` to defer to the checkpoint."""
    return None if value is None else _checked(float(value))


def _checked(threshold: float) -> float:
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"the on-feature threshold must be in (0, 1), got {threshold}")
    return threshold


@dataclass(frozen=True, slots=True)
class Prediction:
    """What the network said about one strip, before any threshold was applied.

    Both heads are kept as they came out, so the only thing left to decide is
    the cut. That is what makes a sweep affordable: the probabilities are the
    expensive part and they do not depend on the threshold.
    """

    on_feature: npt.NDArray[np.float32]
    """Probability per pixel that it sits on a feature. Not calibrated - see
    :data:`DEFAULT_THRESHOLD` for why its break-even point is not a half."""

    classes: npt.NDArray[np.int16]
    """The type head's pick per pixel, as the generator's class index (1-4)."""

    live: npt.NDArray[np.bool_]
    """Pixels a pad actually measured."""

    def mask_at(self, threshold: float) -> npt.NDArray[np.int16]:
        """Per-pixel class mask at one cut: 0 background, else the class index.

        The two heads are combined the way they were trained: the on-feature
        head decides *whether* a pixel is on a feature and the type head
        decides *which* class, read only where the first said yes
        (:mod:`dipnet.model.losses`).

        A pad gap is always background, however confident the network is. There
        was no measurement there, so a feature predicted in one is an artefact
        of convolutions reaching across the gap rather than something on the
        wall.
        """
        mask = np.where(
            (self.on_feature > _checked(threshold)) & self.live, self.classes, np.int16(0)
        )
        return np.asarray(mask, dtype=np.int16)


def predict(network: DipNet, image: FmiImage) -> Prediction:
    """Run the network over one strip and return both heads, unthresholded."""
    import torch  # noqa: PLC0415  (deferred: importing torch is slow)

    from dipnet.model.data import normalise  # noqa: PLC0415

    live = np.asarray(image.pad_mask, dtype=bool)
    features = torch.stack(
        [
            normalise(image.image, image.pad_mask),
            torch.from_numpy(live.astype(np.float32)),
        ]
    ).unsqueeze(0)

    was_training = network.training
    network.eval()
    try:
        with torch.no_grad():
            on_logits, type_logits = network(features)
    finally:
        network.train(was_training)

    return Prediction(
        on_feature=np.asarray(torch.sigmoid(on_logits)[0, 0].cpu().numpy(), dtype=np.float32),
        classes=np.asarray(
            (type_logits[0].argmax(dim=0) + 1).to(torch.int16).cpu().numpy(), dtype=np.int16
        ),
        live=live,
    )


def segment(
    network: DipNet,
    image: FmiImage,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> npt.NDArray[np.int16]:
    """Per-pixel class mask for one strip, in one call.

    The threshold is checked before the forward pass rather than after it, so a
    bad one costs nothing.
    """
    return predict(network, image).mask_at(_checked(threshold))
