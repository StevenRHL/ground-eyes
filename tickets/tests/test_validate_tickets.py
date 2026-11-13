"""Unit tests for tickets/validate_tickets.py: a good ticket plus each kind of bad one."""

from __future__ import annotations

import sys
from pathlib import Path

TICKETS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TICKETS_DIR))

from validate_tickets import validate  # noqa: E402

GOOD = """\
---
id: GE-0001
title: Do a thing
module: infra
owner: steven
priority: high
depends_on: []
branch: ge-0001-do-a-thing
---
## Goal
Text.
"""

GOOD_WITH_DEP = """\
---
id: GE-0002
title: Do a second thing
module: dipnet
owner: ml-engineer
priority: medium
depends_on: [GE-0001]
branch: ge-0002-second-thing
---
## Goal
Text.
"""


def make_tree(tmp_path: Path, files: dict[str, str]) -> Path:
    """Create a tickets dir with the four status folders and the given backlog files."""
    for folder in ("backlog", "doing", "review", "done"):
        (tmp_path / folder).mkdir()
    for name, content in files.items():
        (tmp_path / "backlog" / name).write_text(content, encoding="utf-8")
    return tmp_path


def test_good_tickets_pass(tmp_path: Path) -> None:
    tree = make_tree(
        tmp_path,
        {"GE-0001-do-a-thing.md": GOOD, "GE-0002-second-thing.md": GOOD_WITH_DEP},
    )
    assert validate(tree) == []


def test_missing_status_folder(tmp_path: Path) -> None:
    (tmp_path / "backlog").mkdir()
    errors = validate(tmp_path)
    assert any("status folder is missing" in e for e in errors)


def test_missing_frontmatter(tmp_path: Path) -> None:
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": "## Goal\nNo frontmatter.\n"})
    assert any("missing frontmatter" in e for e in validate(tree))


def test_unterminated_frontmatter(tmp_path: Path) -> None:
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": "---\nid: GE-0001\n## Goal\n"})
    assert any("unterminated frontmatter" in e for e in validate(tree))


def test_missing_required_key(tmp_path: Path) -> None:
    content = GOOD.replace("priority: high\n", "")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("missing required keys: priority" in e for e in validate(tree))


def test_unknown_key(tmp_path: Path) -> None:
    content = GOOD.replace("---\n## Goal", "estimate: 3d\n---\n## Goal")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("unknown keys: estimate" in e for e in validate(tree))


def test_duplicate_key(tmp_path: Path) -> None:
    content = GOOD.replace("title: Do a thing\n", "title: Do a thing\ntitle: Again\n")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("duplicate frontmatter key: title" in e for e in validate(tree))


def test_id_filename_mismatch(tmp_path: Path) -> None:
    tree = make_tree(tmp_path, {"GE-0009-do-a-thing.md": GOOD})
    assert any("does not match filename id" in e for e in validate(tree))


def test_bad_filename(tmp_path: Path) -> None:
    tree = make_tree(tmp_path, {"ge1-thing.md": GOOD})
    assert any("does not match GE-XXXX-short-name.md" in e for e in validate(tree))


def test_bad_module(tmp_path: Path) -> None:
    content = GOOD.replace("module: infra", "module: seismic")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("module 'seismic' not in" in e for e in validate(tree))


def test_bad_owner(tmp_path: Path) -> None:
    content = GOOD.replace("owner: steven", "owner: claude")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("owner 'claude' not in" in e for e in validate(tree))


def test_bad_priority(tmp_path: Path) -> None:
    content = GOOD.replace("priority: high", "priority: urgent")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("priority 'urgent' not in" in e for e in validate(tree))


def test_malformed_depends_on(tmp_path: Path) -> None:
    content = GOOD.replace("depends_on: []", "depends_on: GE-0002")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("is not a flat list" in e for e in validate(tree))


def test_depends_on_missing_ticket(tmp_path: Path) -> None:
    tree = make_tree(tmp_path, {"GE-0002-second-thing.md": GOOD_WITH_DEP})
    assert any("depends_on GE-0001 does not exist" in e for e in validate(tree))


def test_bad_branch_format(tmp_path: Path) -> None:
    content = GOOD.replace("branch: ge-0001-do-a-thing", "branch: feature/thing")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("does not match ge-xxxx-short-name" in e for e in validate(tree))


def test_branch_id_mismatch(tmp_path: Path) -> None:
    content = GOOD.replace("branch: ge-0001-do-a-thing", "branch: ge-0002-do-a-thing")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": content})
    assert any("number does not match id" in e for e in validate(tree))


def test_duplicate_id_across_files(tmp_path: Path) -> None:
    other = GOOD.replace("branch: ge-0001-do-a-thing", "branch: ge-0001-other-thing")
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": GOOD, "GE-0001-other-thing.md": other})
    assert any("duplicate id GE-0001" in e for e in validate(tree))


def test_non_markdown_file_rejected(tmp_path: Path) -> None:
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": GOOD})
    (tree / "backlog" / "notes.txt").write_text("x", encoding="utf-8")
    assert any("only .md ticket files" in e for e in validate(tree))


def test_gitkeep_is_ignored(tmp_path: Path) -> None:
    tree = make_tree(tmp_path, {"GE-0001-do-a-thing.md": GOOD})
    (tree / "done" / ".gitkeep").write_text("", encoding="utf-8")
    assert validate(tree) == []
