"""Tests for the job queue, the review store and the interpretation (GE-0022).

The queue's job is to make a failure into a result. A run that raises must come
back as a ``failed`` job carrying its reason, because the client already has a
run number and is going to ask about it; losing the run, or letting the
exception escape into the pool, both leave them with nothing to read. Most of
what follows is that property from several directions.

The review store's job is to never lose a judgement. Reviews are training data
for the fine-tuning step, so the tests check that a changed mind appends rather
than overwrites, and that a round trip through the file preserves the
correction.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from dipnet.eval.calibration import Calibrator
from dipnet.io.dlis import AzimuthReference, FmiImage
from dipnet.model.calibrate import PickCalibration, write_calibration
from dipnet.model.train import TrainConfig, load_checkpoint, train
from dipnet.model.unet import ModelConfig
from dipnet.synth import SynthConfig
from ge_contract import DipPickValue, UncertaintyRecord, Where
from ge_worker.__main__ import main as batch_main
from ge_worker.__main__ import settings_from_env as batch_settings_from_env
from ge_worker.interpret import (
    InterpretRequest,
    ModelSegmenter,
    discard_upload,
    interpret_image,
    segmenter_from,
)
from ge_worker.jobs import Job, JobQueue, JobStatus, JobStore, new_run_id
from ge_worker.reviews import Decision, Review, ReviewStore

WELL = "16A(78)-32"
HOLE_D_M = 0.2159
SPACING_M = 0.00254
ROWS = 1200
COLUMNS = 360
BAND_ROWS = 6
RUN_ID_CHARS = 12
SAMPLE_IDS = 100
TWO_RUNS = 2
CONCURRENT_RUNS = 50
CALIBRATED = 0.25
"""What the test map sends every raw score to."""
DEPTH_TOLERANCE_M = 0.05
"""How close a flat band's fitted depth must land to where it was planted."""


def a_record(md_m: float = 100.0) -> UncertaintyRecord:
    return UncertaintyRecord(
        source="dipnet",
        version="0.1.0",
        where=Where(well=WELL, md_m=md_m),
        quantity="dip_pick",
        value=DipPickValue(dip_deg=45.0, azimuth_deg=100.0, type="conductive_fracture"),
        confidence=0.5,
    )


def flat_image(*, rows: int = ROWS, columns: int = COLUMNS) -> FmiImage:
    """A measured strip with a pad gap, in the shape the reader returns."""
    depth = np.asarray(100.0 + np.arange(rows) * SPACING_M, dtype=np.float64)
    pad = np.ones((rows, columns), dtype=bool)
    pad[:, : columns // 9] = False
    image = np.ones((rows, columns))
    image[~pad] = np.nan
    return FmiImage(
        image=image,
        depth_m=depth,
        azimuth_deg=np.linspace(0.0, 360.0, columns, endpoint=False),
        pad_mask=pad,
        azimuth_reference=AzimuthReference.UNKNOWN,
        well=WELL,
        hole_diameter_m=HOLE_D_M,
    )


def image_with_band() -> FmiImage:
    return flat_image()


def _with_band(served: ModelSegmenter) -> ModelSegmenter:
    """The served segmenter, its calibration kept, but drawing a known band.

    A two-step network's mask is anything; what is under test is that the map
    stored beside the weights reaches the records.
    """

    class Banded(ModelSegmenter):
        def __call__(self, image: FmiImage) -> np.ndarray:
            return band_mask(image)

    return Banded(
        network=served.network,
        threshold=served.threshold,
        tuned=served.tuned,
        calibration=served.calibration,
    )


def band_mask(image: FmiImage) -> np.ndarray:
    mask = np.zeros(image.image.shape, dtype=np.int16)
    middle = image.image.shape[0] // 2
    mask[middle : middle + BAND_ROWS, :] = 2
    mask[~image.pad_mask] = 0
    return mask


class TestRunIds:
    def test_they_are_short_and_unique(self) -> None:
        ids = {new_run_id() for _ in range(SAMPLE_IDS)}
        assert len(ids) == SAMPLE_IDS
        assert all(len(value) == RUN_ID_CHARS for value in ids)


class TestJob:
    def test_a_failed_job_must_say_why(self) -> None:
        with pytest.raises(ValueError, match="must carry the reason"):
            Job(run_id="x", source="s", status=JobStatus.FAILED)

    def test_an_unfinished_job_cannot_already_hold_records(self) -> None:
        with pytest.raises(ValueError, match="cannot already have records"):
            Job(run_id="x", source="s", status=JobStatus.RUNNING, records=(a_record(),))

    def test_finished_covers_done_and_failed_only(self) -> None:
        assert JobStatus.DONE.finished
        assert JobStatus.FAILED.finished
        assert not JobStatus.QUEUED.finished
        assert not JobStatus.RUNNING.finished


class TestJobStore:
    def test_a_created_run_starts_queued_and_is_retrievable(self) -> None:
        store = JobStore()
        job = store.create("something")
        found = store.get(job.run_id)
        assert found is not None
        assert found.status is JobStatus.QUEUED
        assert found.source == "something"

    def test_an_unknown_run_is_none_not_an_error(self) -> None:
        assert JobStore().get("nope") is None

    def test_updating_a_run_nobody_created_is_a_bug_not_a_no_op(self) -> None:
        with pytest.raises(KeyError, match="no run called"):
            JobStore().update("nope", status=JobStatus.DONE)

    def test_counts_are_by_status(self) -> None:
        store = JobStore()
        first = store.create("a")
        store.create("b")
        store.update(first.run_id, status=JobStatus.DONE)
        assert store.count() == TWO_RUNS
        assert store.count(JobStatus.DONE) == 1
        assert store.count(JobStatus.QUEUED) == 1

    def test_the_snapshot_is_newest_first(self) -> None:
        store = JobStore()
        older = store.create("older")
        store.update(older.run_id, created_at=dt.datetime(2020, 1, 1, tzinfo=dt.UTC))
        newer = store.create("newer")
        assert [job.run_id for job in store.snapshot()] == [newer.run_id, older.run_id]

    def test_concurrent_updates_do_not_lose_runs(self) -> None:
        store = JobStore()
        jobs = [store.create(f"run {index}") for index in range(CONCURRENT_RUNS)]

        def finish(job: Job) -> None:
            store.update(job.run_id, status=JobStatus.DONE)

        threads = [threading.Thread(target=finish, args=(job,)) for job in jobs]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert store.count(JobStatus.DONE) == CONCURRENT_RUNS


class TestJobQueue:
    def test_an_inline_queue_finishes_before_it_returns(self) -> None:
        store = JobStore()
        queue = JobQueue(store, inline=True)
        job = store.create("x")
        returned = queue.submit(job, lambda: (a_record(),))
        assert returned.status is JobStatus.DONE
        assert returned.n_records == 1

    def test_a_failing_run_becomes_a_failed_job_rather_than_an_exception(self) -> None:
        store = JobStore()
        queue = JobQueue(store, inline=True)
        job = store.create("x")

        def explode() -> tuple[UncertaintyRecord, ...]:
            raise RuntimeError("the image is upside down")

        returned = queue.submit(job, explode)
        assert returned.status is JobStatus.FAILED
        assert returned.error is not None
        assert "the image is upside down" in returned.error
        assert returned.records == ()

    def test_a_finished_run_records_when_it_finished(self) -> None:
        store = JobStore()
        queue = JobQueue(store, inline=True)
        job = store.create("x")
        assert queue.submit(job, lambda: ()).finished_at is not None

    def test_a_threaded_queue_eventually_finishes_the_run(self) -> None:
        store = JobStore()
        done = threading.Event()

        def work() -> tuple[UncertaintyRecord, ...]:
            done.set()
            return (a_record(),)

        with JobQueue(store, inline=False) as queue:
            job = store.create("x")
            queued = queue.submit(job, work)
            assert queued.status is JobStatus.QUEUED
            assert done.wait(timeout=10.0)
        finished = store.get(job.run_id)
        assert finished is not None
        assert finished.status is JobStatus.DONE

    def test_a_queue_needs_a_worker(self) -> None:
        with pytest.raises(ValueError, match="at least one worker"):
            JobQueue(JobStore(), workers=0)


class TestInterpretRequest:
    def test_a_reversed_interval_is_refused(self) -> None:
        with pytest.raises(ValueError, match="empty or reversed"):
            InterpretRequest(well=WELL, md_start_m=100.0, md_stop_m=50.0)

    def test_a_run_needs_a_well(self) -> None:
        with pytest.raises(ValueError, match="needs a well name"):
            InterpretRequest(well="   ")

    def test_a_temporary_request_needs_a_file_to_clean_up(self) -> None:
        with pytest.raises(ValueError, match="no uploaded file"):
            InterpretRequest(well=WELL, temporary=True)

    def test_the_description_names_the_interval_when_there_is_one(self) -> None:
        request = InterpretRequest(well=WELL, md_start_m=100.0, md_stop_m=200.0)
        assert "100.0-200.0 m" in request.description
        assert "FORGE archive" in request.description

    def test_the_description_names_an_uploaded_file(self) -> None:
        request = InterpretRequest(well=WELL, dlis_path=Path("/tmp/abc.dlis"))
        assert "abc.dlis" in request.description


class TestDiscardUpload:
    def test_an_uploaded_copy_is_removed(self, tmp_path: Path) -> None:
        path = tmp_path / "upload.dlis"
        path.write_bytes(b"bytes")
        discard_upload(InterpretRequest(well=WELL, dlis_path=path, temporary=True))
        assert not path.exists()

    def test_a_file_the_client_named_is_left_alone(self, tmp_path: Path) -> None:
        # A path on disk that the service did not create is not its to delete.
        path = tmp_path / "theirs.dlis"
        path.write_bytes(b"bytes")
        discard_upload(InterpretRequest(well=WELL, dlis_path=path, temporary=False))
        assert path.exists()

    def test_a_missing_file_is_not_an_error(self, tmp_path: Path) -> None:
        discard_upload(
            InterpretRequest(well=WELL, dlis_path=tmp_path / "gone.dlis", temporary=True)
        )


class TestSegmenterFrom:
    def test_no_checkpoint_is_a_clear_refusal(self) -> None:
        # The service would rather refuse than serve picks from something that
        # is not the model (GE-0018).
        with pytest.raises(FileNotFoundError, match="no model checkpoint is configured"):
            segmenter_from(None)

    def test_a_checkpoint_that_is_not_there_is_named(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="does not exist"):
            segmenter_from(tmp_path / "absent.pt")


class TestInterpretImage:
    def test_a_planted_band_becomes_contract_records(self) -> None:
        image = flat_image()
        records = interpret_image(image, band_mask, well=WELL)
        assert records
        for record in records:
            assert isinstance(record, UncertaintyRecord)
            assert record.source == "dipnet"
            assert record.quantity == "dip_pick"
            assert record.where.well == WELL

    def test_an_empty_mask_produces_no_records_rather_than_failing(self) -> None:
        image = flat_image()
        assert (
            interpret_image(image, lambda img: np.zeros(img.image.shape, np.int16), well=WELL) == ()
        )

    def test_the_depth_of_a_flat_band_is_where_it_was_planted(self) -> None:
        image = flat_image()
        records = interpret_image(image, band_mask, well=WELL)
        planted = image.depth_m[ROWS // 2]
        assert min(abs(record.where.md_m - planted) for record in records) < DEPTH_TOLERANCE_M


class TestReview:
    def test_an_edit_must_carry_its_correction(self) -> None:
        with pytest.raises(ValueError, match="must carry the corrected value"):
            Review(run_id="r", md_m=1.0, decision=Decision.EDIT)

    def test_an_acceptance_must_not(self) -> None:
        with pytest.raises(ValueError, match="carries no corrected value"):
            Review(
                run_id="r",
                md_m=1.0,
                decision=Decision.ACCEPT,
                corrected=DipPickValue(dip_deg=1.0, azimuth_deg=2.0, type="bed_boundary"),
            )

    def test_a_review_must_name_its_run(self) -> None:
        with pytest.raises(ValueError, match="must name the run"):
            Review(run_id=" ", md_m=1.0, decision=Decision.ACCEPT)

    def test_it_round_trips_through_json(self) -> None:
        original = Review(
            run_id="r",
            md_m=2410.5,
            decision=Decision.EDIT,
            corrected=DipPickValue(dip_deg=62.0, azimuth_deg=118.0, type="conductive_fracture"),
            note="picked one degree shallower",
            reviewer="steven",
            at=dt.datetime(2026, 11, 23, 12, 0, tzinfo=dt.UTC),
        )
        restored = Review.from_json(original.as_json())
        assert restored == original


class TestReviewStore:
    def test_an_empty_store_reads_as_empty_rather_than_missing(self, tmp_path: Path) -> None:
        assert ReviewStore(tmp_path / "none.jsonl").all() == ()

    def test_appending_creates_the_file_and_stamps_the_time(self, tmp_path: Path) -> None:
        store = ReviewStore(tmp_path / "nested" / "reviews.jsonl")
        stored = store.append(Review(run_id="r", md_m=1.0, decision=Decision.ACCEPT))
        assert store.path.exists()
        assert stored.at is not None
        assert store.count() == 1

    def test_a_changed_mind_appends_rather_than_replaces(self, tmp_path: Path) -> None:
        # Both judgements are training data; the last one wins by being last.
        store = ReviewStore(tmp_path / "reviews.jsonl")
        store.append(Review(run_id="r", md_m=1.0, decision=Decision.ACCEPT))
        store.append(Review(run_id="r", md_m=1.0, decision=Decision.REJECT))
        assert [str(review.decision) for review in store.all()] == ["accept", "reject"]

    def test_reviews_are_filtered_by_run(self, tmp_path: Path) -> None:
        store = ReviewStore(tmp_path / "reviews.jsonl")
        store.append(Review(run_id="a", md_m=1.0, decision=Decision.ACCEPT))
        store.append(Review(run_id="b", md_m=2.0, decision=Decision.ACCEPT))
        assert len(store.for_run("a")) == 1
        assert store.for_run("nope") == ()

    def test_a_correction_survives_the_file(self, tmp_path: Path) -> None:
        store = ReviewStore(tmp_path / "reviews.jsonl")
        store.append(
            Review(
                run_id="r",
                md_m=1.0,
                decision=Decision.EDIT,
                corrected=DipPickValue(dip_deg=62.0, azimuth_deg=118.0, type="resistive_fracture"),
            )
        )
        restored = store.all()[0]
        assert restored.corrected is not None
        assert restored.corrected.type == "resistive_fracture"
        assert restored.corrected.dip_deg == pytest.approx(62.0)


class TestSegmenterOnARealCheckpoint:
    """The one path the fakes cannot cover: a trained network producing a mask.

    Everything else here substitutes a segmenter, so without this the service
    could pass its whole suite and still be unable to load the thing it exists
    to serve. The network is trained for two steps on one tiny strip - what is
    under test is the wiring, not the learning.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def checkpoint(cls, tmp_path_factory: pytest.TempPathFactory) -> Path:
        """One checkpoint for the whole class.

        Training is cheap here but not free, and four tests that each trained
        their own took thirteen seconds between them for no extra coverage.
        """
        tmp_path = tmp_path_factory.mktemp("checkpoint")
        synth = SynthConfig.from_yaml()
        synth = dataclasses.replace(
            synth, strip=dataclasses.replace(synth.strip, depth_samples=64, azimuth_samples=36)
        )
        config = TrainConfig(
            model=ModelConfig(base_channels=4, blocks_per_stage=(1, 1)),
            seed=0,
            steps=2,
            batch_size=1,
            tile_height=64,
            shuffle_buffer=2,
            learning_rate=0.001,
            weight_decay=0.0,
            type_weight=1.0,
            dice_weight=0.0,
            device="cpu",
            log_every=1,
            val_every=1,
            val_batches=1,
            warmup_steps=0,
            min_lr_fraction=0.05,
            checkpoint_dir=tmp_path,
            checkpoint_name="served.pt",
        )
        result = train(config, synth=synth, save=True)
        assert result.checkpoint is not None
        return result.checkpoint

    def test_a_trained_checkpoint_segments_a_strip(self, checkpoint: Path) -> None:
        segment = segmenter_from(checkpoint)
        image = flat_image()
        mask = segment(image)
        assert mask.shape == image.image.shape
        assert mask.dtype == np.int16
        # Background is 0 and the four classes are 1..4; nothing else is valid.
        assert set(np.unique(mask)) <= {0, 1, 2, 3, 4}

    def test_a_pad_gap_never_carries_a_feature(self, checkpoint: Path) -> None:
        # However confident the network is about pixels it was never shown,
        # a gap has no measurement and so cannot hold a fracture.
        segment = segmenter_from(checkpoint)
        image = flat_image()
        assert not np.any(segment(image)[~image.pad_mask])

    def test_a_threshold_outside_zero_to_one_is_refused(self, checkpoint: Path) -> None:
        for threshold in (0.0, 1.0, 1.5):
            with pytest.raises(ValueError, match="threshold must be in"):
                segmenter_from(checkpoint, threshold=threshold)

    def test_the_default_is_the_threshold_the_checkpoint_recorded(self, checkpoint: Path) -> None:
        # The whole point of GE-0032: the served model is the one that was
        # evaluated. Reading weights at a half instead of their own swept value
        # costs most of their precision (`07-fit-and-accuracy`).
        stored = load_checkpoint(checkpoint)
        served = segmenter_from(checkpoint)
        assert served.threshold == pytest.approx(stored.threshold)
        assert served.tuned is True

    def test_an_explicit_threshold_still_wins(self, checkpoint: Path) -> None:
        served = segmenter_from(checkpoint, threshold=0.77)
        assert served.threshold == pytest.approx(0.77)
        # Overriding the value does not rewrite the file's history: the
        # checkpoint did record a threshold, whatever is being served.
        assert served.tuned is True

    @pytest.fixture
    def untuned(self, checkpoint: Path, tmp_path: Path) -> Path:
        """A checkpoint as GE-0019 wrote them: weights, and no swept threshold."""
        blob = torch.load(checkpoint, map_location="cpu", weights_only=True)
        for key in ("threshold", "validation", "seen", "threshold_curve"):
            blob[key] = None
        path = tmp_path / "pre-ge0031.pt"
        torch.save(blob, path)
        return path

    def test_a_checkpoint_with_no_threshold_loads_untuned_and_says_so(
        self, untuned: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        # It must still load - the GE-0019 members on disk are the comparison
        # every new number is quoted against - but nobody should be able to
        # serve one of them without seeing in the log that it is untuned.
        with caplog.at_level(logging.WARNING, logger="ge_worker.interpret"):
            served = segmenter_from(untuned)
        assert served.threshold == pytest.approx(0.5)
        assert served.tuned is False
        assert "untuned" in caplog.text

    def test_an_untuned_checkpoint_can_still_be_given_a_threshold(self, untuned: Path) -> None:
        served = segmenter_from(untuned, threshold=0.94)
        assert served.threshold == pytest.approx(0.94)
        assert served.tuned is False

    @pytest.fixture
    def calibrated(self, checkpoint: Path, tmp_path: Path) -> Path:
        """The served checkpoint with a GE-0076 map stored at its own threshold.

        The map sends every raw score to 0.25, so a served record can only carry
        that value if the map was applied.
        """
        path = tmp_path / "calibrated.pt"
        path.write_bytes(checkpoint.read_bytes())
        stored = load_checkpoint(checkpoint)
        write_calibration(
            path,
            PickCalibration(
                calibrator=Calibrator(
                    scores=np.asarray([0.0, 1.0]),
                    probabilities=np.asarray([CALIBRATED, CALIBRATED]),
                    n_fitted=2,
                ),
                threshold=stored.threshold,
                tolerance_m=0.2,
                fitted_on="a test",
            ),
        )
        return path

    def test_a_stored_map_is_served_at_its_own_threshold(self, calibrated: Path) -> None:
        served = segmenter_from(calibrated)
        assert served.calibration is not None
        records = interpret_image(image_with_band(), _with_band(served), well=WELL)
        assert records
        assert all(r.confidence == pytest.approx(CALIBRATED) for r in records)

    def test_a_stored_map_is_dropped_at_another_threshold(
        self, calibrated: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        stored = load_checkpoint(calibrated)
        other = 0.5 if abs(stored.threshold - 0.5) > 0.01 else 0.6  # noqa: PLR2004
        with caplog.at_level(logging.WARNING, logger="ge_worker.interpret"):
            served = segmenter_from(calibrated, threshold=other)
        assert served.calibration is None
        assert "does not hold" in caplog.text

    def test_an_older_checkpoint_has_no_map(self, checkpoint: Path) -> None:
        assert load_checkpoint(checkpoint).calibration is None
        assert segmenter_from(checkpoint).calibration is None

    def test_the_whole_run_works_through_the_real_segmenter(self, checkpoint: Path) -> None:
        # End to end: checkpoint on disk -> mask -> fitted sinusoids ->
        # contract records, with nothing faked.
        segment = segmenter_from(checkpoint)
        records = interpret_image(flat_image(rows=200, columns=72), segment, well=WELL)
        for record in records:
            assert isinstance(record, UncertaintyRecord)
            assert record.where.well == WELL


class TestTheBatchRunner:
    """`python -m ge_worker`, the one job that genuinely runs out of process.

    The container reports `Exited (0)` when it finishes, so the thing to pin is
    that the two *quiet* exits mean different things: no interval configured is
    success and no checkpoint configured is failure. A batch that silently did
    nothing because its weights were missing would look identical to one with
    nothing to do.
    """

    def test_no_interval_is_not_a_failure(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in ("GE_WORKER_MD_START_M", "GE_WORKER_MD_STOP_M"):
            monkeypatch.delenv(name, raising=False)

        assert batch_main() == 0

    def test_an_interval_with_no_checkpoint_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GE_WORKER_MD_START_M", "3227.0")
        monkeypatch.setenv("GE_WORKER_MD_STOP_M", "3229.0")
        monkeypatch.delenv("GROUND_EYES_CHECKPOINT", raising=False)

        assert batch_main() == 1

    def test_the_settings_come_off_the_mapping(self) -> None:
        settings = batch_settings_from_env(
            {
                "GROUND_EYES_CHECKPOINT": "/models/dipnet-synthetic.pt",
                "GE_ON_FEATURE_THRESHOLD": "0.9995",
                "GE_IMAGE_SOURCE": "fixture",
                "GE_WORKER_MD_START_M": "3227.0",
                "GE_WORKER_MD_STOP_M": "3229.0",
            }
        )

        assert settings.has_interval
        assert settings.threshold == pytest.approx(0.9995)
        assert settings.image_source == "fixture"

    def test_a_blank_checkpoint_is_no_checkpoint(self) -> None:
        assert batch_settings_from_env({"GROUND_EYES_CHECKPOINT": ""}).checkpoint is None
