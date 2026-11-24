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

**And that weight has a price, which is what the Dice term is for.** Weighting
the positive class by about thirty tells the network a missed feature pixel
costs thirty false ones, so it answers with a mask several times too fat and
its sigmoid stops being a probability - on the GE-0019 checkpoint read at a
half, precision 0.242 at recall 0.786, from the 24-strip diagnostic GE-0031
recorded in its ticket rather than in a results row. Part of that is recoverable after
the fact by thresholding somewhere other than a half
(:mod:`dipnet.model.validate`), but a threshold can only reorder pixels the
network already ranks correctly. Soft Dice is scale-free in a way
cross-entropy is not: it compares the overlap of the predicted and true masks
with their combined size, so a mask twice too fat scores badly however rare the
class is, and no per-batch weight is needed to make the rare class count. The
two are summed rather than swapped - cross-entropy keeps a useful gradient on
pixels Dice has stopped caring about once the overlap is roughly right.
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
    "LossWeights",
    "masked_losses",
    "positive_weight",
    "soft_dice_loss",
]

MAX_POSITIVE_WEIGHT: Final = 200.0
"""Ceiling on the rare-class weight.

A strip that happens to hold one short trace would otherwise produce a weight
in the thousands and a single batch would dominate the run. The cap is a
numerical guard, not a tuned value.
"""


@dataclass(frozen=True, slots=True)
class LossWeights:
    """How the parts of the objective count against each other.

    One object rather than a pair of floats because they travel together
    everywhere: the training step, the held-out score that has to be comparable
    with it, and the config that sets both.
    """

    type_weight: float = 1.0
    dice_weight: float = 0.0

    def __post_init__(self) -> None:
        for name in ("type_weight", "dice_weight"):
            value = getattr(self, name)
            if value < 0.0:
                raise ValueError(f"{name} must not be negative, got {value}")


DICE_EPS: Final = 1.0
"""Smoothing added to both halves of the Dice ratio.

One, in units of pixels. A tile whose measured area holds no feature at all has
an undefined overlap ratio; with this it scores zero loss for predicting
nothing there, which is the right answer, instead of dividing by zero.
"""


@dataclass(frozen=True, slots=True)
class LossParts:
    """The total and its parts, for logging."""

    total: Tensor
    on_feature: Tensor
    feature_type: Tensor
    n_feature_pixels: int
    dice: Tensor | None = None

    def as_floats(self) -> dict[str, float]:
        parts = {
            "loss": float(self.total.detach()),
            "on_feature": float(self.on_feature.detach()),
            "type": float(self.feature_type.detach()),
            "feature_px": float(self.n_feature_pixels),
        }
        if self.dice is not None:
            parts["dice"] = float(self.dice.detach())
        return parts


def soft_dice_loss(on_logits: Tensor, on_target: Tensor, measured: Tensor) -> Tensor:
    """One minus the soft Dice overlap of the predicted and true masks.

    Computed per tile and averaged, not over the batch pooled together: pooling
    would let one feature-rich tile's overlap carry a tile that found nothing,
    and the fitter reads one strip at a time.

    Probabilities enter directly rather than thresholded, which is what makes
    this differentiable - "soft" is the whole trick.
    """
    probs = torch.sigmoid(on_logits.squeeze(1)) * measured
    truth = on_target * measured
    axes = tuple(range(1, probs.ndim))
    overlap = (probs * truth).sum(dim=axes)
    sizes = probs.sum(dim=axes) + truth.sum(dim=axes)
    return (1.0 - (2.0 * overlap + DICE_EPS) / (sizes + DICE_EPS)).mean()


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
    weights: LossWeights | None = None,
) -> LossParts:
    """Score both heads over the pixels each one is answerable for.

    ``on_logits`` is ``(B, 1, H, W)`` and ``type_logits`` ``(B, C, H, W)``;
    the targets carry the batch's masks. Returns the weighted total and every
    part, so a run can log which one is learning.
    """
    weights = weights if weights is not None else LossWeights()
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

    dice = (
        soft_dice_loss(on_logits, on_target, measured.to(on_logits.dtype))
        if weights.dice_weight > 0.0
        else None
    )
    total = on_loss + weights.type_weight * type_loss
    if dice is not None:
        total = total + weights.dice_weight * dice
    return LossParts(
        total=total,
        on_feature=on_loss,
        feature_type=type_loss,
        n_feature_pixels=n_feature,
        dice=dice,
    )
