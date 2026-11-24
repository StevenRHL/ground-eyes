"""Running a trained network over a strip (GE-0019).

One function, and it lives here rather than in the service that first needed it
(`ge_worker.interpret`). Turning an image into a per-pixel class mask is a
statement about what the model means - how its two heads combine, what a pad
gap is allowed to carry - and that belongs next to the network. The API calls
it; so does the ensemble; neither owns it.

The mask it returns is the shape :func:`dipnet.fit.ransac.fit_mask` expects:
``0`` for background and the generator's class index otherwise, so a model's
output and the synthetic generator's ground truth go through the same fitter
without a translation step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:  # pragma: no cover - imported for types only
    from dipnet.io.dlis import FmiImage
    from dipnet.model.unet import DipNet

__all__ = ["DEFAULT_THRESHOLD", "segment"]

DEFAULT_THRESHOLD: Final = 0.5
"""Probability above which a pixel is called a feature, when nothing better is known.

A fallback now, not a choice. This file used to argue that a half was right
*because* the head is trained with the rare class weighted up, so its outputs
are not calibrated probabilities and "a threshold swept against them would be
fitting one unknown to another". The first half of that is true and the
conclusion was backwards: the weighting is precisely why a half is the wrong
cut, and the second unknown stopped being unknown once there was a held-out
synthetic set with exact labels to sweep against.

GE-0031 measured it on the GE-0019 checkpoint. At a half it scored pixel F1
0.370 at precision 0.242; at the swept 0.93, F1 0.702 at precision 0.835 - the
same weights, read at the right cut. The mask being several times too fat was
the upstream cause of the fitter saturating at its 40-candidate ceiling in
every block and so of the 0.113 precision reported on 16A.

So a threshold belongs to the weights that were measured at it, and it is
written into the checkpoint beside them
(:func:`dipnet.model.train.load_checkpoint`). Prefer that over this constant.
It stays because the checkpoints from before GE-0031 carry no threshold and are
still the comparison every new number is quoted against.
"""


def segment(
    network: DipNet,
    image: FmiImage,
    *,
    threshold: float = DEFAULT_THRESHOLD,
) -> npt.NDArray[np.int16]:
    """Per-pixel class mask for one strip: 0 background, else the class index.

    The two heads are combined the way they were trained: the on-feature head
    decides *whether* a pixel is on a feature and the type head decides *which*
    class, read only where the first said yes (:mod:`dipnet.model.losses`).

    A pad gap is always background, however confident the network is. There was
    no measurement there, so a feature predicted in one is an artefact of
    convolutions reaching across the gap rather than something on the wall.
    """
    import torch  # noqa: PLC0415  (deferred: importing torch is slow)

    from dipnet.model.data import normalise  # noqa: PLC0415

    if not 0.0 < threshold < 1.0:
        raise ValueError(f"the on-feature threshold must be in (0, 1), got {threshold}")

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

    on_feature = torch.sigmoid(on_logits)[0, 0] > threshold
    classes = type_logits[0].argmax(dim=0) + 1
    mask = torch.where(on_feature, classes, torch.zeros_like(classes))
    mask[~torch.from_numpy(live)] = 0
    return np.asarray(mask.to(torch.int16).cpu().numpy(), dtype=np.int16)
