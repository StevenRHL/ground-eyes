"""The generator's fingerprint must answer "same training data?" (GE-0059).

Before GE-0059 it hashed `repr(SynthConfig)` and nothing else, so GE-0058
changed what every synthetic pixel is worth without moving it: the
clipped-generator checkpoint and the fixed generator both read
`f3da5caa1ca82a98`. These tests pin both halves of the fix - it has to move on
behaviour and sit still on prose - because a digest that fails either way is
worse than none: one hides a stale row, the other gets switched off.
"""

from __future__ import annotations

import dataclasses
import hashlib

from dipnet.model.train import synth_fingerprint
from dipnet.synth import SynthConfig
from dipnet.synth.fingerprint import (
    GENERATOR_MODULES,
    generator_code_digest,
    source_digest,
)

LEGACY_CONFIG_ONLY_FINGERPRINT = "f3da5caa1ca82a98"
"""What the committed config hashed to under the old config-only scheme.

Kept as a literal so the regression is named rather than described: this is
the string `models/ge0049-probe-before.pt` still carries, and it is a
*different* generator from the committed one.
"""


class TestTheCodeIsInTheDigest:
    def test_a_behaviour_change_moves_the_digest(self) -> None:
        before = source_digest("m", "def f(x):\n    return x + 1\n")
        after = source_digest("m", "def f(x):\n    return x + 2\n")
        assert before != after

    def test_a_comment_only_change_does_not(self) -> None:
        plain = source_digest("m", "def f(x):\n    return x + 1\n")
        commented = source_digest(
            "m",
            "# a thorough explanation of why one is added\ndef f(x):\n    return x + 1  # here\n",
        )
        assert plain == commented

    def test_a_docstring_only_change_does_not(self) -> None:
        """`optimize=2` is what buys this, and this repo needs it bought."""
        bare = source_digest("m", "def f(x):\n    return x + 1\n")
        documented = source_digest(
            "m",
            'def f(x):\n    """Add one to x, at length, with reasoning."""\n    return x + 1\n',
        )
        assert bare == documented

    def test_renaming_a_local_still_moves_it(self) -> None:
        """A false positive, and the acceptable direction: it asks for a
        re-measurement that was not needed rather than hiding one that was."""
        first = source_digest("m", "def f(x):\n    total = x + 1\n    return total\n")
        second = source_digest("m", "def f(x):\n    amount = x + 1\n    return amount\n")
        assert first != second


class TestTheFingerprintCombinesBoth:
    def test_same_config_and_code_is_stable(self) -> None:
        assert synth_fingerprint(SynthConfig.from_yaml()) == synth_fingerprint(
            SynthConfig.from_yaml()
        )

    def test_a_different_config_differs(self) -> None:
        base = SynthConfig.from_yaml()
        moved = dataclasses.replace(
            base,
            background=dataclasses.replace(base.background, bed_contrast=(0.1, 0.2)),
        )
        assert synth_fingerprint(base) != synth_fingerprint(moved)

    def test_the_code_half_actually_contributes(self) -> None:
        """Same config, different code digest must not collide.

        The real code half cannot be varied from a test without editing the
        generator, so the composition is asserted directly against the same
        hashing rule `synth_fingerprint` uses: hold the config still, vary only
        the code digest, and require the result to move. That is precisely the
        case GE-0058 slipped through.
        """
        config = SynthConfig.from_yaml()
        one = hashlib.sha256(f"aaaaaaaaaaaaaaaa\0{config!r}".encode()).hexdigest()[:16]
        other = hashlib.sha256(f"bbbbbbbbbbbbbbbb\0{config!r}".encode()).hexdigest()[:16]
        assert one != other
        assert synth_fingerprint(config) in {
            hashlib.sha256(f"{generator_code_digest()}\0{config!r}".encode()).hexdigest()[:16]
        }

    def test_the_committed_generator_is_not_the_legacy_string(self) -> None:
        """`models/ge0049-probe-before.pt` carries the legacy string.

        If this ever passes by equality again, that checkpoint has become
        indistinguishable from the committed generator and GE-0058's probe
        cannot be read.
        """
        assert synth_fingerprint(SynthConfig.from_yaml()) != LEGACY_CONFIG_ONLY_FINGERPRINT


class TestWhatCountsAsTheGenerator:
    def test_the_module_list_is_importable_and_digestible(self) -> None:
        assert GENERATOR_MODULES
        digest = generator_code_digest()
        assert len(digest) == 16  # noqa: PLR2004
        assert digest == generator_code_digest(), "cached, so stable within a run"

    def test_the_image_producing_modules_are_covered(self) -> None:
        """The three that decide what a pixel is worth.

        `dipnet.io.dlis` and `dipnet.eval.metrics` are deliberately out; the
        reasoning, and the residual gap that leaves, is in
        `dipnet.synth.fingerprint.GENERATOR_MODULES`.
        """
        assert "dipnet.synth.generator" in GENERATOR_MODULES
        assert "dipnet.synth.config" in GENERATOR_MODULES
        assert "dipnet.geometry" in GENERATOR_MODULES
