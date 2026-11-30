"""Run every experiment that writes a number to ``docs/results.md``.

Definition-of-done line 9 asks for "one command reproduces every reported
number". This is that command. It is a plan plus a runner, and deliberately
nothing else: each step is one of the scripts beside this file, invoked exactly
as a person would invoke it, so there is no second code path that could
reproduce something subtly different from what a hand run produces.

Three rules shape it.

**A missing input is a skip, not a failure.** The datasets are gitignored
(ADR 0002) and the checkpoints are not in git either, so on CI - and on a fresh
clone - most steps cannot run. A command that fails in that situation tells you
nothing you did not already know. Each step therefore declares what it needs,
and a step whose needs are unmet prints the command that would meet them and is
counted as skipped. This is the same distinction
``experiments/05_first_real_eval.py`` draws for its model row.

**The exit code means what it says.** Non-zero if and only if a step that could
run did not succeed. "Everything was skipped" is a successful run of a plan
with nothing in it, and ``--list`` is how you find out which that was.

**Void rows are labelled.** ADR 0003 decision 6 voids a synthetic row when the
generator changes, and three rows in ``docs/results.md`` are currently void.
Re-running their scripts on today's generator is a legitimate thing to want,
but the command must not let "reproduce" be read as "those numbers are fine".

Usage:

    uv run python experiments/reproduce.py --list
    uv run python experiments/reproduce.py
    uv run python experiments/reproduce.py --only 08-real-threshold
    uv run python experiments/reproduce.py --skip 12-generator-probe
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from dipnet.io.registry import dataset_available, repo_root

log = logging.getLogger("reproduce")

EXPERIMENTS: Final = Path(__file__).resolve().parent

DOWNLOAD_HINT: Final = "uv run python -m dipnet.io.download --dataset"
"""Prefix of the command that fetches a dataset, for skip messages."""


@dataclass(frozen=True, slots=True)
class Step:
    """One experiment run, and what it needs before it can run."""

    name: str
    """Stable id, matching the run name in ``docs/results.md`` where there is one."""

    script: str
    """Filename beside this module."""

    writes: str
    """What it puts in ``docs/results.md``: row names, or a section heading."""

    args: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()
    """Registry keys that must be downloaded for this step to mean anything."""

    checkpoints: tuple[str, ...] = ()
    """Paths relative to the repo root, usually under ``models/``."""

    void: bool = False
    """True when the row it writes is void under ADR 0003 decision 6."""

    note: str = ""


# Order follows `docs/results.md` top to bottom, so a reader can hold the two
# side by side. The data gates (02, 04) come first because every later real-data
# number is conditional on them: if the picks do not line up, nothing below is
# measuring what it claims to.
PLAN: Final = (
    Step(
        name="pick-alignment",
        script="02_pick_alignment.py",
        writes="section: 16A(78)-32 pick alignment",
        datasets=("forge-16a-logs", "forge-16a-picks"),
        note="the week-1 gate; everything real below is conditional on it",
    ),
    Step(
        name="azimuth-reference",
        script="04_azimuth_reference.py",
        writes="section: 16A(78)-32 image azimuth reference",
        datasets=("forge-16a-logs", "forge-16a-picks"),
        note="the negative that keeps 16A orientation out of the headline",
    ),
    Step(
        name="well-alignment",
        script="14_well_alignment.py",
        writes=(
            "sections: 58-32 pick alignment and azimuth reference, "
            "16B(78)-32 pick alignment and azimuth reference"
        ),
        datasets=("forge-58-32-fmi", "forge-16b-logs", "forge-16b-picks"),
        note="the same two gates on the wells GE-0071 put an image under; decides label use",
    ),
    Step(
        name="image-polarity",
        script="15_polarity.py",
        writes="section: image polarity",
        datasets=("forge-58-32-fmi", "forge-16b-logs", "forge-16b-picks"),
        checkpoints=("models/dipnet-synthetic.pt",),
        note="whether the network reads real images the way up it was trained on",
    ),
    Step(
        name="real-labels",
        script="16_real_labels.py",
        writes="rows: 16-*-16a, 16-*-16b; section: 16-real-labels",
        datasets=("forge-16a-logs", "forge-16a-picks", "forge-16b-logs", "forge-16b-picks"),
        checkpoints=("models/dipnet-synthetic.pt", "models/dipnet-real-5832.pt"),
        note="the fine-tuned checkpoint comes from `uv run python -m dipnet.model.finetune`",
    ),
    Step(
        name="recalibrate",
        script="17_recalibrate.py",
        writes="rows: 17-finetuned-raw-16b, 17-finetuned-calibrated-16b; section: 17-recalibrate",
        datasets=("forge-58-32-fmi", "forge-16b-logs", "forge-16b-picks"),
        checkpoints=("models/dipnet-real-5832.pt",),
        note="fits the pick-confidence map on 58-32 validation and stores it in the checkpoint",
    ),
    Step(
        name="depth-tolerance",
        script="03_depth_tolerance.py",
        writes="section: depth matching tolerance",
        datasets=("forge-16a-logs", "forge-16a-picks"),
        note="fixes the +/-0.2 m headline tolerance",
    ),
    Step(
        name="01-hough-synthetic",
        script="01_hough_baseline.py",
        writes="rows: 01-hough-synthetic, 01-hough-real",
        datasets=("forge-16a-logs", "forge-16a-picks"),
    ),
    Step(
        name="05-first-real-eval",
        script="05_first_real_eval.py",
        writes="rows: 05-hough-real, 05-edge-ransac-real, 05-model-real",
        datasets=("forge-16a-logs", "forge-16a-picks"),
        checkpoints=("models/dipnet-synthetic.pt",),
        note="the model row alone needs the checkpoint; the classical rows do not",
    ),
    Step(
        name="06-ensemble-test",
        script="06_ensemble_calibration.py",
        writes="row: 06-ensemble-test",
        datasets=("forge-16a-logs", "forge-16a-picks"),
        checkpoints=tuple(f"models/ge0019-ensemble-{seed}.pt" for seed in range(5)),
        void=True,
        note="members trained on the by-eye generator (GE-0034 retrains)",
    ),
    Step(
        name="07-fit-and-accuracy",
        script="07_fit_and_accuracy.py",
        writes="rows: 07-fit-and-accuracy, 07-model-synthetic",
        checkpoints=("models/dipnet-synthetic.pt",),
        void=True,
        note="synthetic rows describe a superseded generator",
    ),
    Step(
        name="08-real-threshold",
        script="08_real_threshold.py",
        writes="row: 08-real-threshold",
        datasets=("forge-16a-logs", "forge-16a-picks"),
        checkpoints=("models/dipnet-synthetic.pt",),
        note="the headline real-data row",
    ),
    Step(
        name="09-domain-gap",
        script="09_domain_gap.py",
        writes="section: 09-domain-gap",
        datasets=("forge-16a-logs", "forge-58-32-fmi"),
        checkpoints=("models/dipnet-synthetic.pt",),
    ),
    Step(
        name="10-type-identifiability",
        script="10_type_identifiability.py",
        writes="section: 10-type-identifiability",
        note="the generator's 0.771 type-accuracy ceiling; synthetic only",
    ),
    Step(
        name="11-generator-fit",
        script="11_calibrate_generator.py",
        writes="section: 11-generator-fit",
        datasets=("forge-16a-logs", "forge-58-32-fmi"),
        note="slow: a search over generator knobs (GE-0062 re-fits it)",
    ),
    Step(
        name="12-generator-probe",
        script="12_generator_probe.py",
        writes="sections: 12-generator-probe, 12-emission-probe",
        datasets=("forge-16a-logs",),
        note="slow: trains two short networks to compare generators",
    ),
    Step(
        name="13-fitter-gates",
        script="13_fitter_gates.py",
        writes="row: 13-fitter-gates",
        datasets=("forge-16a-logs", "forge-16a-picks"),
        checkpoints=("models/dipnet-synthetic.pt",),
    ),
)


@dataclass(slots=True)
class Outcome:
    """What happened to one step."""

    step: Step
    state: str
    """``ran``, ``failed`` or ``skipped``."""

    seconds: float = 0.0
    reasons: list[str] = field(default_factory=list)
    """Why it was skipped, one line per unmet requirement."""


def unmet(step: Step, *, root: Path) -> list[str]:
    """Human-readable reasons ``step`` cannot run, empty when it can."""
    reasons: list[str] = []
    for key in step.datasets:
        if not dataset_available(key):
            reasons.append(f"dataset {key} not downloaded: {DOWNLOAD_HINT} {key}")
    for relative in step.checkpoints:
        if not (root / relative).exists():
            reasons.append(f"checkpoint {relative} absent: train one, or pass --skip {step.name}")
    return reasons


def select(
    plan: Sequence[Step],
    *,
    only: Sequence[str] = (),
    skip: Sequence[str] = (),
) -> list[Step]:
    """Apply ``--only`` and ``--skip``, preserving plan order.

    Unknown names are an error rather than a silent no-op: a typo in ``--only``
    would otherwise look exactly like a plan where nothing matched.
    """
    known = {step.name for step in plan}
    for name in (*only, *skip):
        if name not in known:
            raise SystemExit(f"unknown step {name!r}. Known steps: {', '.join(sorted(known))}")
    chosen = [step for step in plan if not only or step.name in only]
    return [step for step in chosen if step.name not in skip]


def describe(plan: Sequence[Step], *, root: Path) -> str:
    """The ``--list`` table: the plan, its requirements and what can run now."""
    lines = [
        f"{'step':<24} {'writes':<52} {'can run':<8} notes",
        f"{'-' * 24} {'-' * 52} {'-' * 8} {'-' * 5}",
    ]
    runnable = 0
    for step in plan:
        reasons = unmet(step, root=root)
        if not reasons:
            runnable += 1
        notes = []
        if step.void:
            notes.append("VOID under ADR 0003 decision 6")
        if step.note:
            notes.append(step.note)
        lines.append(
            f"{step.name:<24} {step.writes:<52} {'yes' if not reasons else 'no':<8} "
            f"{'; '.join(notes)}"
        )
        for reason in reasons:
            lines.append(f"{'':<24} {'':<52} {'':<8} - {reason}")
    lines.append("")
    lines.append(f"{runnable} of {len(plan)} steps can run here.")
    if runnable != len(plan):
        lines.append(
            "The rest need data or weights that are not in git (ADR 0002); "
            "they will be skipped, not failed."
        )
    return "\n".join(lines)


def run(step: Step, *, root: Path, dry_run: bool) -> Outcome:
    """Invoke one step as a subprocess, the way a person would."""
    reasons = unmet(step, root=root)
    if reasons:
        for reason in reasons:
            log.warning("skip %s: %s", step.name, reason)
        return Outcome(step=step, state="skipped", reasons=reasons)

    command = [sys.executable, str(EXPERIMENTS / step.script), *step.args]
    if dry_run:
        log.info("would run %s: %s", step.name, " ".join(command))
        return Outcome(step=step, state="skipped", reasons=["--dry-run"])

    log.info("running %s (%s)", step.name, step.script)
    started = time.monotonic()
    completed = subprocess.run(command, cwd=root, check=False)
    elapsed = time.monotonic() - started
    if completed.returncode != 0:
        log.error(
            "%s failed with exit code %d after %.0fs",
            step.name,
            completed.returncode,
            elapsed,
        )
        return Outcome(step=step, state="failed", seconds=elapsed)
    log.info("%s finished in %.0fs", step.name, elapsed)
    return Outcome(step=step, state="ran", seconds=elapsed)


def summarise(outcomes: Sequence[Outcome]) -> str:
    """One block a reader can paste into a handoff."""
    ran = [outcome for outcome in outcomes if outcome.state == "ran"]
    failed = [outcome for outcome in outcomes if outcome.state == "failed"]
    skipped = [outcome for outcome in outcomes if outcome.state == "skipped"]
    lines = [
        "",
        f"ran {len(ran)}, skipped {len(skipped)}, failed {len(failed)}"
        f" in {sum(outcome.seconds for outcome in outcomes):.0f}s total",
    ]
    for outcome in ran:
        lines.append(f"  ran     {outcome.step.name} ({outcome.seconds:.0f}s)")
    for outcome in skipped:
        why = outcome.reasons[0] if outcome.reasons else ""
        lines.append(f"  skipped {outcome.step.name}: {why}")
    for outcome in failed:
        lines.append(f"  FAILED  {outcome.step.name}")
    if failed:
        lines.append("")
        lines.append("docs/results.md may now be half-written; re-run the failed steps.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--list",
        action="store_true",
        dest="list_only",
        help="print the plan and what can run here, then exit",
    )
    parser.add_argument(
        "--only", nargs="+", default=(), metavar="STEP", help="run only these steps"
    )
    parser.add_argument("--skip", nargs="+", default=(), metavar="STEP", help="leave these out")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="resolve the plan and print each command without running it",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    root = repo_root()
    plan = select(PLAN, only=tuple(args.only), skip=tuple(args.skip))

    if args.list_only:
        print(describe(plan, root=root))
        return 0

    outcomes = [run(step, root=root, dry_run=args.dry_run) for step in plan]
    print(summarise(outcomes))
    # Non-zero only for a step that could run and did not. Everything skipped
    # is a successful run of an empty plan, which `--list` explains.
    return 1 if any(outcome.state == "failed" for outcome in outcomes) else 0


if __name__ == "__main__":
    sys.exit(main())
