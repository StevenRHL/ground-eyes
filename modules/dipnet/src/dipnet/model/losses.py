"""What the network is scored on while training (GE-0016).

Two masked losses, and the masks are the whole point.

**Pad gaps are excluded.** A quarter to a half of every FMI strip is gap where
no electrode touched rock. Those pixels have no label - the generator refuses to
put a class there - so a loss that averaged over them would be averaging over
invented truth, and the easiest way to improve it would be to predict
background everywhere a gap is, which is a fact about the tool and not about
the rock.

**Class is only scored where there is a feature.** A class prediction on
background is an answer to a question nobody asked: the fitter reads the type
head only on pixels the on-feature head has already claimed
(:mod:`dipnet.fit.ransac`). Training it on background would spend most of the
gradient teaching a fifth "none of these" class through the back door, and the
on-feature head already answers that.

**Features are rare, so the positive class is weighted.** On a typical strip a
few per cent of measured pixels sit on a feature, so predicting background
everywhere scores well and learns nothing. The weight is computed from the
batch rather than configured, because it is a property of the data: the
generator's feature density changes with its own config, and a hand-set weight
would silently stop matching it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import torch
from torch import Tensor
from torch.nn import functional as F  # noqa: N812

from dipnet.model.data import StripTensors
from dipnet.synth.generator import BACKGROUND_CLASS

__all__ = [
    "LossParts",
    "masked_losses",
    "positive_weight",
]

MAX_POSITIVE_WEIGHT: Final = 200.0
"""Ceiling on the rare-class weight.

A strip that happens to hold one short trace would otherwise produce a weight
in the thousands and a single batch would dominate the run. The cap is a
numerical guard, not a tuned value.
"""


@dataclass(frozen=True, slots=True)
class LossParts:
    """The total and its two halves, for logging."""

    total: Tensor
    on_feature: Tensor
    feature_type: Tensor
    n_feature_pixels: int

    def as_floats(self) -> dict[str, float]:
        return {
            "loss": float(self.total.detach()),
            "on_feature": float(self.on_feature.detach()),
            "type": float(self.feature_type.detach()),
            "feature_px": float(self.n_feature_pixels),
        }


def positive_weight(on_feature: Tensor, pad_mask: Tensor) -> Tensor:
    """Ratio of measured background to measured feature pixels, capped.

    One when the two are balanced, larger when features are rare. Computed over
    the measured pixels only, so pad gaps do not inflate the background count.
    """
    measured = pad_mask
    positive = (on_feature > 0.0) & measured
    n_positive = int(positive.sum())
    n_measured = int(measured.sum())
    if n_positive in (0, n_measured):
        return torch.ones((), device=on_feature.device)
    ratio = (n_measured - n_positive) / n_positive
    return torch.tensor(
        min(ratio, MAX_POSITIVE_WEIGHT), dtype=torch.float32, device=on_feature.device
    )


def masked_losses(
    on_logits: Tensor,
    type_logits: Tensor,
    targets: StripTensors,
    *,
    type_weight: float = 1.0,
) -> LossParts:
    """Score both heads over the pixels each one is answerable for.

    ``on_logits`` is ``(B, 1, H, W)`` and ``type_logits`` ``(B, C, H, W)``;
    the targets carry the batch's masks. Returns the weighted total and both
    parts, so a run can log which half is learning.
    """
    measured = targets.pad_mask
    if not bool(measured.any()):
        raise ValueError("this batch has no measured pixels at all; nothing to learn from")

    on_target = targets.on_feature
    weight = positive_weight(on_target, measured)
    per_pixel = F.binary_cross_entropy_with_logits(
        on_logits.squeeze(1), on_target, pos_weight=weight, reduction="none"
    )
    on_loss = per_pixel[measured].mean()

    # The type head answers only where a feature actually is. Class indices are
    # the generator's 1..C with background at 0, so they shift down by one to
    # become cross-entropy targets.
    on_feature = (targets.classes != BACKGROUND_CLASS) & measured
    n_feature = int(on_feature.sum())
    if n_feature == 0:
        type_loss = torch.zeros((), device=on_logits.device)
    else:
        classes = targets.classes[on_feature] - 1
        logits = type_logits.permute(0, 2, 3, 1)[on_feature]
        type_loss = F.cross_entropy(logits, classes)

    return LossParts(
        total=on_loss + type_weight * type_loss,
        on_feature=on_loss,
        feature_type=type_loss,
        n_feature_pixels=n_feature,
    )
