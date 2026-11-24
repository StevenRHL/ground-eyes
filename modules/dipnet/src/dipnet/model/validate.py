"""Scoring the network on strips it never trained on (GE-0031).

Until this module existed the training loop reported a training loss and
nothing else, so the two questions anyone asks of a fitted model - *is it
underfitting* and *is it overfitting* - had no measurement behind them. Both
are statements about the gap between seen and unseen data, and one curve cannot
show a gap.

Three decisions in here are load-bearing.

**The validation strips are fixed, generated once.** The generator never
repeats, so the obvious thing - draw fresh strips at every check - would score
every checkpoint on different data and the resulting curve would mix the model
improving with the data changing. The set is built once and reused, which is
what makes two points on the curve comparable.

**The seeds cannot overlap the training stream.** They are offset by
:data:`VALIDATION_SEED_OFFSET`, which is far past any run's consumption, and
:func:`seeds_are_disjoint` is what a test asserts rather than what a comment
claims. A validation strip the model trained on would make the gap read as zero
for the one reason that does not mean the model generalises.

**Validation is scored on tiles of the training height.** A loss on whole
strips and a loss on tiles are not the same number - the padding at a tile's
edges differs - and the whole point is to subtract one from the other.

The threshold sweep is the other half of this module, and it exists because of
a specific asymmetry. The on-feature head is trained with the rare class
weighted up by about thirty (:mod:`dipnet.model.losses`), so its sigmoid is not
a calibrated probability and a half is not its break-even point: the GE-0019
ensemble member read at its own swept 0.94 scores held-out pixel F1 0.596 at
precision 0.735, against 0.370 at the half the pipeline then used
(`07-fit-and-accuracy` in `docs/results.md`; the two figures come from
different held-out sets, so they establish the direction rather than a
difference).
`predict.py` declined to sweep it on the grounds that it would be "fitting one
unknown to another", which was true while there was no labelled held-out set.
There is one now, the labels in it are exact, and the sweep below is fitted on
it and nowhere near the real wells.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch

from dipnet.model.data import StripTensors, batches, collate
from dipnet.model.losses import LossWeights, masked_losses
from dipnet.model.unet import DipNet
from dipnet.synth.generator import BACKGROUND_CLASS, SyntheticStrip

__all__ = [
    "THRESHOLD_GRID",
    "VALIDATION_SEED_OFFSET",
    "Assessment",
    "SegmentationScore",
    "ThresholdSweep",
    "assess",
    "evaluate",
    "localisation_ceiling",
    "probabilities",
    "seeds_are_disjoint",
    "sweep_threshold",
    "tiles_from_strips",
    "validation_tiles",
]

log = logging.getLogger(__name__)

VALIDATION_SEED_OFFSET: Final = 1_000_000
"""Added to the run's seed to get the validation stream's seeds.

A run of ``n`` steps at batch ``b`` consumes about ``n * b / 4`` strips, since a
512-row strip yields four 128-row tiles. A million is past that for any run this
project will do on a laptop, and :func:`seeds_are_disjoint` checks it for the
run actually configured rather than trusting the margin.
"""

THRESHOLD_GRID: Final = tuple(float(value) for value in np.round(np.arange(0.05, 1.00, 0.01), 2))
"""Thresholds the sweep considers: 0.05 to 0.99 in hundredths.

Hundredths because the optimum sits high and sharply: on the GE-0019 member,
F1 rose from 0.370 at 0.50 to a peak and fell back to 0.185 by 0.999 - the
shape is from GE-0031's diagnostic, recorded in its ticket rather than in a
results row, and `07-fit-and-accuracy` publishes the chosen value,
so a coarse grid would miss the peak and the far end would look like success.
"""

_EPS: Final = 1e-12


@dataclass(frozen=True, slots=True)
class SegmentationScore:
    """What one pass over a held-out set says, at one threshold."""

    loss: float
    on_feature_loss: float
    type_loss: float
    threshold: float
    precision: float
    recall: float
    f1: float
    iou: float
    type_accuracy: float
    n_tiles: int
    n_feature_pixels: int

    def as_floats(self) -> dict[str, float]:
        """Flat form for a history row, prefixed by the caller."""
        return {
            "loss": self.loss,
            "on_feature": self.on_feature_loss,
            "type": self.type_loss,
            "threshold": self.threshold,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "iou": self.iou,
            "type_accuracy": self.type_accuracy,
        }


@dataclass(frozen=True, slots=True)
class ThresholdSweep:
    """The on-feature threshold that scored best, and the curve behind it."""

    threshold: float
    f1: float
    precision: float
    recall: float
    curve: tuple[tuple[float, float, float, float], ...]
    """``(threshold, precision, recall, f1)`` per grid point, in grid order."""

    def as_markdown(self) -> str:
        lines = [
            "| threshold | precision | recall | F1 |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {threshold:.2f} | {precision:.3f} | {recall:.3f} | {f1:.3f} |"
            for threshold, precision, recall, f1 in self.curve
        ]
        return "\n".join(lines)


def localisation_ceiling(tiles: Sequence[StripTensors], *, shift_px: int = 1) -> float:
    """Pixel F1 a *perfect* mask scores when it is ``shift_px`` rows out of place.

    This exists because pixel F1 flatters nothing and punishes the wrong thing.
    The generator draws traces a median of four pixels thick (two at the tenth
    percentile), so shifting an otherwise exactly correct mask by a single row
    in depth already costs most of the overlap - measured over twelve held-out
    strips, F1 0.785 at one pixel and 0.586 at two.

    That matters for reading the number, because the fitter downstream does not
    need pixel-exact placement at all: `configs/fit.yaml` accepts an inlier
    within 15 mm of a candidate sinusoid, which at the FMI's 2.54 mm sampling
    is about six pixels. So a mask that is "wrong" by a pixel everywhere, and
    scores around 0.785 for it, is a mask the fitter is entirely happy with.

    A held-out score is therefore not compared against one. It is compared
    against this, which is what the metric's own sensitivity allows.
    """
    if shift_px < 1:
        raise ValueError(f"a ceiling needs a shift of at least one pixel, got {shift_px}")
    true_positive = false_positive = false_negative = 0
    for batch in tiles:
        truth = (batch.on_feature > 0.0) & batch.pad_mask
        moved = torch.zeros_like(truth)
        moved[..., shift_px:, :] = truth[..., : -shift_px or None, :]
        moved &= batch.pad_mask
        true_positive += int((moved & truth).sum())
        false_positive += int((moved & ~truth).sum())
        false_negative += int((~moved & truth).sum())
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    return 2.0 * precision * recall / max(precision + recall, _EPS)


def seeds_are_disjoint(
    *, seed: int, steps: int, batch_size: int, tile_height: int, strip_rows: int
) -> bool:
    """Can the training stream reach the validation stream's first seed?

    Both streams advance their seed by one per strip
    (:func:`dipnet.model.train.strip_stream`), so this is arithmetic rather
    than a guess: training consumes at most one strip per tile it asks for and
    counts upward from ``seed``, while validation counts upward from
    ``seed + VALIDATION_SEED_OFFSET``. Only the training side can grow into the
    other, so only its reach has to be checked.
    """
    tiles_per_strip = max(strip_rows // tile_height, 1)
    training_strips = -(-steps * batch_size // tiles_per_strip)  # ceiling division
    return seed + training_strips < seed + VALIDATION_SEED_OFFSET


def validation_tiles(
    strips: Iterator[SyntheticStrip],
    *,
    tile_height: int,
    batch_size: int,
    n_batches: int,
) -> tuple[StripTensors, ...]:
    """Build the fixed validation set: ``n_batches`` collated batches, once.

    Taken in order with no shuffle buffer. Shuffling exists to stop a *training*
    batch being one strip's handful of classes (:func:`dipnet.model.data.batches`);
    a validation set is scored whole, so the order it is cut in changes nothing
    and taking it in order makes it reproducible from the seed alone.
    """
    if n_batches < 1:
        raise ValueError(f"a validation set needs at least one batch, got {n_batches}")
    stream = batches(strips, tile_height=tile_height, batch_size=batch_size, shuffle_buffer=0)
    held = tuple(batch for batch, _ in zip(stream, range(n_batches), strict=False))
    if len(held) < n_batches:
        raise ValueError(f"the strip stream ran out after {len(held)} of {n_batches} batch(es)")
    kept = sum(batch.pad_mask.shape[0] for batch in held)
    log.debug("validation set: %d tile(s) in %d batch(es)", kept, len(held))
    return held


@dataclass(frozen=True, slots=True)
class _Pass:
    """Everything one forward pass over a held-out set yields.

    Collected together because validation runs inside the training loop, where
    a second pass over the set costs as much as the first: the losses, the pixel
    population the threshold sweep needs, and the class predictions all come
    out of the same forward call or none of them do.
    """

    loss: float
    on_feature_loss: float
    type_loss: float
    probs: np.ndarray
    targets: np.ndarray
    predicted_class: np.ndarray
    true_class: np.ndarray
    n_tiles: int
    n_feature_pixels: int

    @property
    def type_accuracy(self) -> float:
        if not self.true_class.size:
            return float("nan")
        return float(np.mean(self.predicted_class == self.true_class))


def _run_pass(
    network: DipNet,
    tiles: Sequence[StripTensors],
    *,
    weights: LossWeights,
    device: torch.device | None,
) -> _Pass:
    """One pass over the set, harvesting losses and per-pixel outputs together."""
    if not tiles:
        raise ValueError("nothing to evaluate: the validation set is empty")
    was_training = network.training
    network.eval()
    totals = {"loss": 0.0, "on_feature": 0.0, "type": 0.0}
    n_feature = 0
    probs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    predicted_classes: list[np.ndarray] = []
    true_classes: list[np.ndarray] = []
    try:
        with torch.no_grad():
            for batch in tiles:
                moved = batch.to(device) if device is not None else batch
                on_logits, type_logits = network(moved.features)
                parts = masked_losses(on_logits, type_logits, moved, weights=weights)
                totals["loss"] += float(parts.total)
                totals["on_feature"] += float(parts.on_feature)
                totals["type"] += float(parts.feature_type)
                n_feature += parts.n_feature_pixels
                measured = moved.pad_mask
                probs.append(torch.sigmoid(on_logits).squeeze(1)[measured].cpu().numpy())
                targets.append((moved.on_feature > 0.0)[measured].cpu().numpy())
                on_feature = (moved.classes != BACKGROUND_CLASS) & measured
                predicted_classes.append((type_logits.argmax(dim=1) + 1)[on_feature].cpu().numpy())
                true_classes.append(moved.classes[on_feature].cpu().numpy())
    finally:
        network.train(was_training)
    n_batches = len(tiles)
    return _Pass(
        loss=totals["loss"] / n_batches,
        on_feature_loss=totals["on_feature"] / n_batches,
        type_loss=totals["type"] / n_batches,
        probs=np.concatenate(probs),
        targets=np.concatenate(targets).astype(bool),
        predicted_class=np.concatenate(predicted_classes),
        true_class=np.concatenate(true_classes),
        n_tiles=sum(batch.pad_mask.shape[0] for batch in tiles),
        n_feature_pixels=n_feature,
    )


def probabilities(
    network: DipNet,
    tiles: Sequence[StripTensors],
    *,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """On-feature probability, target, predicted class and true class, measured pixels only.

    Returned flat and concatenated across the set, because every consumer here
    - the metrics and the threshold sweep - asks a question about the pixel
    population rather than about any one tile.
    """
    done = _run_pass(network, tiles, weights=LossWeights(), device=device)
    return done.probs, done.targets, done.predicted_class, done.true_class


def _pixel_scores(
    probs: np.ndarray, targets: np.ndarray, threshold: float
) -> tuple[float, float, float, float]:
    """Precision, recall, F1 and IoU of the on-feature mask at one threshold."""
    predicted = probs > threshold
    true_positive = float(np.count_nonzero(predicted & targets))
    false_positive = float(np.count_nonzero(predicted & ~targets))
    false_negative = float(np.count_nonzero(~predicted & targets))
    precision = true_positive / max(true_positive + false_positive, _EPS)
    recall = true_positive / max(true_positive + false_negative, _EPS)
    f1 = 2.0 * precision * recall / max(precision + recall, _EPS)
    iou = true_positive / max(true_positive + false_positive + false_negative, _EPS)
    return precision, recall, f1, iou


def _score_from(done: _Pass, threshold: float) -> SegmentationScore:
    precision, recall, f1, iou = _pixel_scores(done.probs, done.targets, threshold)
    return SegmentationScore(
        loss=done.loss,
        on_feature_loss=done.on_feature_loss,
        type_loss=done.type_loss,
        threshold=threshold,
        precision=precision,
        recall=recall,
        f1=f1,
        iou=iou,
        type_accuracy=done.type_accuracy,
        n_tiles=done.n_tiles,
        n_feature_pixels=done.n_feature_pixels,
    )


def _sweep_from(done: _Pass, grid: Iterable[float]) -> ThresholdSweep:
    if not done.targets.any():
        raise ValueError(
            "the validation set holds no on-feature pixels at all, so there is no "
            "threshold to choose between"
        )
    curve: list[tuple[float, float, float, float]] = []
    for threshold in grid:
        precision, recall, f1, _ = _pixel_scores(done.probs, done.targets, threshold)
        curve.append((float(threshold), precision, recall, f1))
    if not curve:
        raise ValueError("the threshold grid is empty")
    best = max(curve, key=lambda row: row[3])
    return ThresholdSweep(
        threshold=best[0], f1=best[3], precision=best[1], recall=best[2], curve=tuple(curve)
    )


def evaluate(
    network: DipNet,
    tiles: Sequence[StripTensors],
    *,
    weights: LossWeights | None = None,
    threshold: float = 0.5,
    device: torch.device | None = None,
) -> SegmentationScore:
    """Score the network over a held-out set: the losses it trains on, plus the mask.

    The losses are the same function the training loop optimises
    (:func:`dipnet.model.losses.masked_losses`), so the two numbers subtract.
    The pixel scores are what the fitter downstream actually consumes - it reads
    a thresholded mask, not a probability - so both are reported.
    """
    return _score_from(
        _run_pass(
            network, tiles, weights=weights if weights is not None else LossWeights(), device=device
        ),
        threshold,
    )


def sweep_threshold(
    network: DipNet,
    tiles: Sequence[StripTensors],
    *,
    grid: Iterable[float] = THRESHOLD_GRID,
    device: torch.device | None = None,
) -> ThresholdSweep:
    """The on-feature threshold with the best held-out pixel F1.

    Fitted on held-out *synthetic* strips, whose labels are exact, and never on
    a real well: the threshold is a property of how the loss weighted the rare
    class, which is the same on both, and fitting it on 16A would be tuning on
    the test set.

    F1 is the criterion because it is the mask the fitter reads. Precision alone
    would drive the threshold to one and report a model that finds nothing;
    recall alone would drive it to zero and report the fat mask this sweep
    exists to fix.
    """
    done = _run_pass(network, tiles, weights=LossWeights(), device=device)
    swept = _sweep_from(done, grid)
    log.info(
        "threshold swept on %d held-out pixel(s): %.2f at F1 %.3f (precision %.3f, recall %.3f)",
        done.probs.size,
        swept.threshold,
        swept.f1,
        swept.precision,
        swept.recall,
    )
    return swept


@dataclass(frozen=True, slots=True)
class Assessment:
    """One validation check: the swept threshold and the score at it.

    Both from a single forward pass. The threshold is re-swept at every check
    rather than fixed once, because it tracks how skewed the head currently is
    and that moves while the run is still learning - a threshold fitted at step
    500 and applied at step 20,000 would report the wrong operating point for
    the weights being scored.
    """

    score: SegmentationScore
    sweep: ThresholdSweep


def assess(
    network: DipNet,
    tiles: Sequence[StripTensors],
    *,
    weights: LossWeights | None = None,
    grid: Iterable[float] = THRESHOLD_GRID,
    device: torch.device | None = None,
) -> Assessment:
    """Validate in one pass: sweep the threshold, then score at the one it chose.

    This is what the training loop calls. Scoring and sweeping separately would
    double the cost of every check, and at the interval a long run needs that
    is a measurable share of the run.
    """
    done = _run_pass(
        network, tiles, weights=weights if weights is not None else LossWeights(), device=device
    )
    swept = _sweep_from(done, grid)
    return Assessment(score=_score_from(done, swept.threshold), sweep=swept)


def tiles_from_strips(
    strips: Iterable[SyntheticStrip], *, tile_height: int, batch_size: int
) -> tuple[StripTensors, ...]:
    """Collate a known list of strips into batches, for tests and experiments."""
    from dipnet.model.data import tile, to_tensors  # noqa: PLC0415  (circular at module scope)

    cut: list[StripTensors] = []
    for strip in strips:
        cut += tile(to_tensors(strip), tile_height)
    return tuple(
        collate(cut[start : start + batch_size])
        for start in range(0, len(cut) - batch_size + 1, batch_size)
    )
