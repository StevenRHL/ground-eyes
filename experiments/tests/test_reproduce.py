"""Tests for `experiments/reproduce.py`.

Only the planning and skipping logic is covered. Nothing here runs a real
experiment: they need multi-GB datasets and minutes of compute, which is the
whole reason the module under test has a skip path to begin with.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pytest

reproduce = importlib.import_module("reproduce")


def test_plan_step_names_are_unique() -> None:
    """`--only` and `--skip` address steps by name, so names must be keys."""
    names = [step.name for step in reproduce.PLAN]
    assert len(names) == len(set(names))


def test_every_plan_script_exists() -> None:
    """A plan naming a script that is not there would skip for the wrong reason."""
    for step in reproduce.PLAN:
        assert (reproduce.EXPERIMENTS / step.script).is_file(), step.script


def test_every_plan_step_says_what_it_writes() -> None:
    """The point of the table is to be checkable against docs/results.md."""
    for step in reproduce.PLAN:
        assert step.writes.startswith(("row:", "rows:", "section:", "sections:")), step.name


def test_the_three_void_rows_are_marked() -> None:
    """ADR 0003 decision 6: re-running them must not read as re-blessing them."""
    void = {step.name for step in reproduce.PLAN if step.void}
    assert void == {"06-ensemble-test", "07-fit-and-accuracy"}
    # 07-model-synthetic is written by 07-fit-and-accuracy, not by a step of
    # its own, so two steps cover the three void rows.
    writes = " ".join(step.writes for step in reproduce.PLAN if step.void)
    for row in ("06-ensemble-test", "07-fit-and-accuracy", "07-model-synthetic"):
        assert row in writes


class TestSelect:
    def test_default_is_the_whole_plan_in_order(self) -> None:
        assert reproduce.select(reproduce.PLAN) == list(reproduce.PLAN)

    def test_only_keeps_plan_order_not_argument_order(self) -> None:
        chosen = reproduce.select(reproduce.PLAN, only=("08-real-threshold", "pick-alignment"))
        assert [step.name for step in chosen] == ["pick-alignment", "08-real-threshold"]

    def test_skip_removes_just_that_step(self) -> None:
        chosen = reproduce.select(reproduce.PLAN, skip=("pick-alignment",))
        assert "pick-alignment" not in {step.name for step in chosen}
        assert len(chosen) == len(reproduce.PLAN) - 1

    def test_skip_wins_over_only(self) -> None:
        chosen = reproduce.select(
            reproduce.PLAN, only=("pick-alignment",), skip=("pick-alignment",)
        )
        assert chosen == []

    @pytest.mark.parametrize("field", ["only", "skip"])
    def test_an_unknown_name_is_an_error(self, field: str) -> None:
        """A typo would otherwise look identical to a plan that matched nothing."""
        with pytest.raises(SystemExit, match="unknown step 'nope'"):
            reproduce.select(reproduce.PLAN, **{field: ("nope",)})


class TestUnmet:
    def test_a_step_needing_nothing_can_always_run(self, tmp_path: Path) -> None:
        step = reproduce.Step(name="s", script="x.py", writes="row: x")
        assert reproduce.unmet(step, root=tmp_path) == []

    def test_a_missing_dataset_names_the_download_command(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: False)
        step = reproduce.Step(
            name="s", script="x.py", writes="row: x", datasets=("forge-16a-logs",)
        )
        (reason,) = reproduce.unmet(step, root=tmp_path)
        assert "forge-16a-logs" in reason
        assert reproduce.DOWNLOAD_HINT in reason

    def test_a_missing_checkpoint_names_the_path_and_the_skip_flag(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: True)
        step = reproduce.Step(
            name="s", script="x.py", writes="row: x", checkpoints=("models/absent.pt",)
        )
        (reason,) = reproduce.unmet(step, root=tmp_path)
        assert "models/absent.pt" in reason
        assert "--skip s" in reason

    def test_a_present_checkpoint_is_met(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: True)
        (tmp_path / "models").mkdir()
        (tmp_path / "models" / "there.pt").write_bytes(b"")
        step = reproduce.Step(
            name="s", script="x.py", writes="row: x", checkpoints=("models/there.pt",)
        )
        assert reproduce.unmet(step, root=tmp_path) == []

    def test_every_unmet_requirement_is_reported_not_just_the_first(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """One run should tell you everything to fix, not make you iterate."""
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: False)
        step = reproduce.Step(
            name="s",
            script="x.py",
            writes="row: x",
            datasets=("a", "b"),
            checkpoints=("models/c.pt",),
        )
        expected = 3  # two datasets and one checkpoint
        assert len(reproduce.unmet(step, root=tmp_path)) == expected


class TestRun:
    def test_an_unrunnable_step_is_skipped_without_invoking_anything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: False)

        def explode(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("subprocess.run must not be reached")

        monkeypatch.setattr(reproduce.subprocess, "run", explode)
        step = reproduce.Step(name="s", script="x.py", writes="row: x", datasets=("a",))
        outcome = reproduce.run(step, root=tmp_path, dry_run=False)
        assert outcome.state == "skipped"
        assert outcome.reasons

    def test_dry_run_resolves_the_plan_without_invoking_anything(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: True)

        def explode(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("subprocess.run must not be reached")

        monkeypatch.setattr(reproduce.subprocess, "run", explode)
        step = reproduce.Step(name="s", script="x.py", writes="row: x")
        outcome = reproduce.run(step, root=tmp_path, dry_run=True)
        assert outcome.state == "skipped"
        assert outcome.reasons == ["--dry-run"]

    @pytest.mark.parametrize(("code", "state"), [(0, "ran"), (1, "failed"), (2, "failed")])
    def test_the_exit_code_decides_ran_against_failed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int, state: str
    ) -> None:
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: True)
        monkeypatch.setattr(
            reproduce.subprocess,
            "run",
            lambda *args, **kwargs: type("R", (), {"returncode": code})(),
        )
        step = reproduce.Step(name="s", script="x.py", writes="row: x")
        assert reproduce.run(step, root=tmp_path, dry_run=False).state == state


class TestMain:
    def test_list_prints_the_plan_and_runs_nothing(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        def explode(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("subprocess.run must not be reached")

        monkeypatch.setattr(reproduce.subprocess, "run", explode)
        assert reproduce.main(["--list"]) == 0
        printed = capsys.readouterr().out
        assert "08-real-threshold" in printed
        assert "VOID under ADR 0003 decision 6" in printed
        assert "steps can run here" in printed

    def test_everything_skipped_is_a_success(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A fresh clone has no data; that is not a failure to report."""
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: False)
        monkeypatch.setattr(reproduce, "PLAN", (reproduce.PLAN[0],))
        assert reproduce.main([]) == 0
        assert "skipped 1" in capsys.readouterr().out

    def test_a_failed_step_makes_the_command_fail(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        monkeypatch.setattr(reproduce, "dataset_available", lambda key: True)
        monkeypatch.setattr(
            reproduce.subprocess,
            "run",
            lambda *args, **kwargs: type("R", (), {"returncode": 1})(),
        )
        # A step needing no checkpoint, chosen by that property rather than by
        # position: CI has no weights, so a step that needs them is skipped and
        # never reaches the failing subprocess, and an index goes stale the
        # moment a step is inserted (GE-0072 did exactly that).
        runnable = next(step for step in reproduce.PLAN if not step.checkpoints)
        monkeypatch.setattr(reproduce, "PLAN", (runnable,))
        assert reproduce.main([]) == 1
        out = capsys.readouterr().out
        assert "FAILED" in out
        assert "half-written" in out
