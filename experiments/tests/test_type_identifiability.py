"""Experiment 10's write-up: that it describes the generator it was handed (GE-0036).

The ceiling itself is tested in `modules/dipnet/tests/test_identifiability.py`,
where it lives. What is pinned here is the script's own judgement, which
GE-0036 gave a second branch: the committed generator no longer draws an
unlearnable class, so the paragraph GE-0041 wrote about one has no subject.
A template that silently degenerates to "why none cannot be learned" publishes
a sentence no reader can use, which is what these tests exist to catch.
"""

from __future__ import annotations

import dataclasses
import importlib

import pytest
from dipnet.synth import SynthConfig
from dipnet.synth.identifiability import ceiling
from ge_contract import FeatureType

experiment = importlib.import_module("10_type_identifiability")

GE0041_WEIGHTS: dict[FeatureType, float] = {
    "bed_boundary": 0.15,
    "conductive_fracture": 0.5,
    "resistive_fracture": 0.25,
    "induced_fracture": 0.1,
}


def committed() -> SynthConfig:
    return SynthConfig.from_yaml()


def ge0041_generator() -> SynthConfig:
    """The generator GE-0041 measured: four classes, every one drawn alike."""
    base = committed()
    return dataclasses.replace(
        base,
        features=dataclasses.replace(
            base.features,
            class_weights=dict(GE0041_WEIGHTS),
            class_thickness_m={},
            class_contrast={},
        ),
    )


class TestTheWriteUpMatchesTheGenerator:
    def test_the_committed_generator_names_no_unlearnable_class(self) -> None:
        config = committed()
        body = experiment.note(ceiling(config), synth=config)
        assert "Why nothing it draws is unlearnable" in body
        # The degenerate renderings of GE-0041's paragraph, which is what this
        # file was added to prevent: an empty class list formatted into prose
        # written to name one.
        assert "none cannot be learned" not in body
        assert "the generator draws ." not in body

    def test_ge0041s_generator_still_gets_ge0041s_paragraph(self) -> None:
        config = ge0041_generator()
        body = experiment.note(ceiling(config), synth=config)
        assert "`bed_boundary` cannot be learned" in body
        assert "class weight of 0.15" in body
        assert "Why nothing it draws is unlearnable" not in body

    def test_the_dropped_class_is_explained_rather_than_left_absent(self) -> None:
        # A reader who knows the 0.771 row has to be able to see why this one
        # is different, so the subtraction is stated and not merely implied.
        config = committed()
        body = experiment.note(ceiling(config), synth=config)
        assert "removed the class from `features.class_weights`" in body
        assert "0.771" in body

    def test_the_void_published_rows_are_marked_void(self) -> None:
        # ADR 0003 decision 6: both type accuracies in `PUBLISHED` were
        # measured on the generator this ticket replaced. Quoting them against
        # the new ceiling without saying so would read as a model comparison.
        config = committed()
        body = experiment.note(ceiling(config), synth=config)
        assert "decision 6" in body
        for name in experiment.PUBLISHED:
            assert f"`{name}`" in body


class TestWhereTheLossIsAttributed:
    def test_the_induced_decomposition_sums_to_its_recall(self) -> None:
        # The paragraph claims the class's recall is exactly the two routes it
        # is drawn by above `features.dip_deg`. Recomputed here from the config
        # rather than read back from the script, so the two shares are checked
        # to account for the recall instead of merely being printed beside it.
        config = committed()
        measured = ceiling(config)
        features = config.features
        induced = config.artefacts.induced_fractures
        top = float(features.dip_deg[1])
        low = float(induced.dip_deg[0])
        total_weight = sum(float(value) for value in features.class_weights.values())
        expected = 0.5 * (features.count[0] + features.count[1])
        ordinary = expected * float(features.class_weights["induced_fracture"]) / total_weight
        artefact = 0.5 * (induced.count[0] + induced.count[1])
        drawn = ordinary + artefact
        by_artefact = artefact / drawn
        by_crossing = ordinary * (top - low) / top / drawn
        assert by_artefact + by_crossing == pytest.approx(
            measured.recall["induced_fracture"], abs=0.001
        )
        body = experiment.overlap(measured, config)
        assert f"{by_artefact:.1%} of its features" in body
        assert f"{by_crossing:.1%} of its ordinary copies" in body

    def test_the_overlap_band_is_read_from_the_config(self) -> None:
        # Not hard-coded: the band is where the two densities cross, so a
        # generator with a different artefact window gets a different sentence.
        config = committed()
        narrower = dataclasses.replace(
            config,
            artefacts=dataclasses.replace(
                config.artefacts,
                induced_fractures=dataclasses.replace(
                    config.artefacts.induced_fractures, dip_deg=(84.0, 89.5)
                ),
            ),
        )
        body = experiment.overlap(ceiling(narrower), narrower)
        assert "84-85 overlap" in body
        assert "82" not in body

    def test_conductive_loses_only_what_the_crossing_costs(self) -> None:
        config = committed()
        measured = ceiling(config)
        assert measured.recall["conductive_fracture"] < 1.0
        assert f"last {1.0 - measured.recall['conductive_fracture']:.1%}" in experiment.overlap(
            measured, config
        )
