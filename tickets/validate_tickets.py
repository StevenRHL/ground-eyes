"""Validate ticket frontmatter for every ticket in tickets/{backlog,doing,review,done}.

Run with: uv run python tickets/validate_tickets.py
Exits non-zero with one message per problem. See tickets/README.md for the rules.

The frontmatter format is deliberately narrow (scalar strings plus one flat
list of IDs), so this module parses it directly instead of depending on a YAML
library.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

STATUS_FOLDERS = ("backlog", "doing", "review", "done")
REQUIRED_KEYS = ("id", "title", "module", "owner", "priority", "depends_on", "branch")
ALLOWED_MODULES = frozenset({"dipnet", "contract", "infra", "api", "viewer", "docs"})
ALLOWED_PRIORITIES = frozenset({"high", "medium", "low"})
ALLOWED_OWNERS = frozenset(
    {
        "architect",
        "data-engineer",
        "ml-engineer",
        "backend",
        "frontend",
        "devops",
        "reviewer",
        "geo-advisor",
        "steven",
    }
)

ID_RE = re.compile(r"^GE-\d{4}$")
FILENAME_RE = re.compile(r"^(GE-\d{4})-[a-z0-9][a-z0-9-]*\.md$")
BRANCH_RE = re.compile(r"^(ge-\d{4})-[a-z0-9][a-z0-9-]*$")
KEY_VALUE_RE = re.compile(r"^([a-z_]+):\s*(.*)$")


@dataclass
class Ticket:
    """One parsed ticket file."""

    path: Path
    frontmatter: dict[str, str] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def error(self, message: str) -> None:
        self.errors.append(f"{self.path}: {message}")


def parse_depends_on(raw: str) -> list[str] | None:
    """Parse a flat inline list like `[]` or `[GE-0001, GE-0002]`. None if malformed."""
    raw = raw.strip()
    if not (raw.startswith("[") and raw.endswith("]")):
        return None
    inner = raw[1:-1].strip()
    if not inner:
        return []
    return [item.strip() for item in inner.split(",")]


def parse_ticket(path: Path) -> Ticket:
    """Parse frontmatter; records parse problems on the returned ticket."""
    ticket = Ticket(path=path)
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        ticket.error("missing frontmatter: first line must be `---`")
        return ticket
    try:
        end = next(i for i, line in enumerate(lines[1:], start=1) if line.strip() == "---")
    except StopIteration:
        ticket.error("unterminated frontmatter: no closing `---`")
        return ticket
    for line in lines[1:end]:
        if not line.strip():
            continue
        match = KEY_VALUE_RE.match(line)
        if match is None:
            ticket.error(f"bad frontmatter line: {line!r} (expected `key: value`)")
            continue
        key, value = match.group(1), match.group(2).strip()
        if key in ticket.frontmatter:
            ticket.error(f"duplicate frontmatter key: {key}")
            continue
        ticket.frontmatter[key] = value
    return ticket


def check_keys(ticket: Ticket) -> None:
    """Required and unknown frontmatter keys."""
    fm = ticket.frontmatter
    missing = [key for key in REQUIRED_KEYS if key not in fm]
    if missing:
        ticket.error(f"missing required keys: {', '.join(missing)}")
    unknown = [key for key in fm if key not in REQUIRED_KEYS]
    if unknown:
        ticket.error(f"unknown keys: {', '.join(unknown)}")


def check_identity(ticket: Ticket) -> None:
    """id format, filename format, and id <-> filename agreement."""
    fm = ticket.frontmatter
    ticket_id = fm.get("id", "")
    if "id" in fm and not ID_RE.match(ticket_id):
        ticket.error(f"id {ticket_id!r} does not match GE-XXXX")
    name_match = FILENAME_RE.match(ticket.path.name)
    if name_match is None:
        ticket.error(f"filename {ticket.path.name!r} does not match GE-XXXX-short-name.md")
    elif "id" in fm and ticket_id != name_match.group(1):
        ticket.error(f"id {ticket_id!r} does not match filename id {name_match.group(1)!r}")


def check_enums(ticket: Ticket) -> None:
    """title, module, owner and priority values."""
    fm = ticket.frontmatter
    if "title" in fm and not fm["title"]:
        ticket.error("title is empty")
    if "module" in fm and fm["module"] not in ALLOWED_MODULES:
        ticket.error(f"module {fm['module']!r} not in {sorted(ALLOWED_MODULES)}")
    if "owner" in fm and fm["owner"] not in ALLOWED_OWNERS:
        ticket.error(f"owner {fm['owner']!r} not in {sorted(ALLOWED_OWNERS)}")
    if "priority" in fm and fm["priority"] not in ALLOWED_PRIORITIES:
        ticket.error(f"priority {fm['priority']!r} not in {sorted(ALLOWED_PRIORITIES)}")


def check_depends_and_branch(ticket: Ticket) -> None:
    """depends_on list shape and branch naming."""
    fm = ticket.frontmatter
    if "depends_on" in fm:
        deps = parse_depends_on(fm["depends_on"])
        if deps is None:
            ticket.error(f"depends_on {fm['depends_on']!r} is not a flat list like [GE-0001]")
        else:
            ticket.depends_on = deps
            for dep in deps:
                if not ID_RE.match(dep):
                    ticket.error(f"depends_on entry {dep!r} does not match GE-XXXX")
    ticket_id = fm.get("id", "")
    branch = fm.get("branch", "")
    if "branch" in fm:
        branch_match = BRANCH_RE.match(branch)
        if branch_match is None:
            ticket.error(f"branch {branch!r} does not match ge-xxxx-short-name")
        elif ID_RE.match(ticket_id) and branch_match.group(1) != ticket_id.lower():
            ticket.error(f"branch {branch!r} number does not match id {ticket_id!r}")


def check_ticket(ticket: Ticket) -> None:
    """Validate one ticket's frontmatter values against the rules."""
    check_keys(ticket)
    check_identity(ticket)
    check_enums(ticket)
    check_depends_and_branch(ticket)


def check_cross_ticket(tickets: list[Ticket]) -> list[str]:
    """Checks spanning the whole set: unique IDs and depends_on targets existing."""
    errors: list[str] = []
    ids: dict[str, Path] = {}
    for ticket in tickets:
        ticket_id = ticket.frontmatter.get("id", "")
        if not ID_RE.match(ticket_id):
            continue
        if ticket_id in ids:
            errors.append(f"{ticket.path}: duplicate id {ticket_id} (also in {ids[ticket_id]})")
        else:
            ids[ticket_id] = ticket.path
    for ticket in tickets:
        for dep in ticket.depends_on:
            if ID_RE.match(dep) and dep not in ids:
                errors.append(f"{ticket.path}: depends_on {dep} does not exist as a ticket")
    return errors


def validate(tickets_dir: Path) -> list[str]:
    """Validate every ticket under tickets_dir. Returns all error messages."""
    tickets: list[Ticket] = []
    errors: list[str] = []
    for folder in STATUS_FOLDERS:
        folder_path = tickets_dir / folder
        if not folder_path.is_dir():
            errors.append(f"{folder_path}: status folder is missing")
            continue
        for path in sorted(folder_path.glob("*")):
            if path.name == ".gitkeep":
                continue
            if path.suffix != ".md":
                errors.append(f"{path}: only .md ticket files belong in {folder}/")
                continue
            ticket = parse_ticket(path)
            check_ticket(ticket)
            tickets.append(ticket)
    for ticket in tickets:
        errors.extend(ticket.errors)
    errors.extend(check_cross_ticket(tickets))
    return errors


def main() -> int:
    tickets_dir = Path(__file__).resolve().parent
    errors = validate(tickets_dir)
    for message in errors:
        print(message, file=sys.stderr)
    if errors:
        print(f"ticket validation failed: {len(errors)} problem(s)", file=sys.stderr)
        return 1
    print("all tickets valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())
