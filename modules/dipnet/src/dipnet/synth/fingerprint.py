"""What counts as "the generator", for the purpose of saying two runs saw the same data.

`dipnet.model.train.synth_fingerprint` used to hash `repr(SynthConfig)` and
nothing else. That was reasonable when it was written - GE-0036 changed the
generator by moving four knobs, so the config *was* the difference - and
GE-0058 proved it insufficient: it changed what every synthetic pixel is worth,
leaving 64.8% of live pixels no longer pinned to the log floor, and the
fingerprint did not move. The clipped-generator checkpoint and the fixed
generator both read `f3da5caa1ca82a98`.

The training set is a function of the config **and of the code that reads it**,
so both belong in the digest. ADR 0003 decision 6 voids a synthetic row when
the generator changes; this is what lets that be detected mechanically rather
than remembered.
"""

from __future__ import annotations

import ast
import hashlib
import importlib
from functools import lru_cache
from pathlib import Path
from types import CodeType
from typing import Final

__all__ = ["GENERATOR_MODULES", "generator_code_digest", "source_digest"]

GENERATOR_MODULES: Final = (
    "dipnet.synth.config",
    "dipnet.synth.generator",
    "dipnet.geometry",
)
"""The modules whose code decides what a generated pixel is worth.

**Where the line was drawn, and why, because "everything reachable" is neither
obviously right nor obviously wrong.** These three produce the image:
`generator` draws it, `config` holds the defaults and the validation that
decide what may be drawn, and `geometry` is the sinusoid maths every feature is
drawn with - change `sinusoid_depth_m` and every strip changes.

Deliberately out:

* `dipnet.io.dlis` - it supplies `FmiImage`, a container. Its reader code has
  no part in generating anything, and it changes for real-data reasons that
  would void every synthetic row for nothing.
* `dipnet.eval.metrics` - the generator reads `FEATURE_TYPES` from it to build
  `CLASS_INDEX`, so a *reordering* there would relabel classes without moving
  this digest. That is a real residual gap and it is accepted rather than
  hidden: the rest of that module is scoring code that changes often, and
  pulling it in would make this digest move constantly for reasons unrelated to
  the images. If the class inventory is ever reordered, every synthetic row is
  void regardless of what any fingerprint says.
* numpy and the standard library - a dependency bump is not a generator change,
  and `uv.lock` is where that is recorded.
"""


_CODE_FIELDS: Final = (
    "co_argcount",
    "co_posonlyargcount",
    "co_kwonlyargcount",
    "co_nlocals",
    "co_flags",
    "co_code",
    "co_names",
    "co_varnames",
    "co_freevars",
    "co_cellvars",
    "co_name",
)
"""Code-object fields that describe what the code *does*.

What is missing matters more than what is here. ``co_firstlineno``,
``co_linetable`` and ``co_filename`` are all excluded, because they move when a
comment is added above a function and nothing about the generated image
changes. Marshalling the code object wholesale - the obvious implementation -
includes them, which is why it was not used: adding one comment line to
`generator.py` moved the digest, and a digest that behaves that way in a
repository written in this comment style would be switched off within a week.
"""


def _code_parts(code: CodeType, into: list[bytes]) -> None:
    """Append ``code``'s behaviour-bearing fields, recursing into nested code.

    Nested code objects are the bodies of functions, comprehensions and
    classes, and they carry no line information of their own that survives this
    filter, so the recursion is what makes the whole module's behaviour
    covered rather than just its top level.
    """
    for field in _CODE_FIELDS:
        into.append(repr(getattr(code, field)).encode("utf-8"))
    for const in code.co_consts:
        if isinstance(const, CodeType):
            _code_parts(const, into)
        else:
            into.append(repr(const).encode("utf-8"))


def _without_docstrings(source: str) -> ast.Module:
    """``source`` parsed, with every docstring removed from the tree.

    `optimize=2` alone is not enough, and the reason is worth recording because
    it is invisible from the outside: it removes the docstring from
    ``co_consts`` but **leaves a `NOP` behind in `co_code`**, so on Python 3.11
    a documented function and an undocumented one still have different
    bytecode. Removing the statement before the compiler sees it means there is
    nothing to strip and no `NOP` to leave.

    A body that was *only* a docstring becomes ``pass``, which is what it
    already did.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if not isinstance(node, ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        first = node.body[0] if node.body else None
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
    return ast.fix_missing_locations(tree)


def source_digest(name: str, source: str) -> bytes:
    """A digest of what ``source`` *does*, ignoring how it is written.

    Compiled rather than hashed as text, which discards comments, and compiled
    at ``optimize=2``, which discards docstrings - so ``co_consts`` holds the
    same constants whether or not anything is documented. Then hashed field by
    field rather than marshalled, to leave the line tables out; see
    :data:`_CODE_FIELDS`.

    Both exclusions are deliberate and this repository needs both: it is
    written comment-heavy on purpose, and GE-0058 is the evidence for what the
    digest must catch instead - a change to what a pixel is worth.

    Two caveats, accepted:

    * ``optimize=2`` also strips ``assert`` statements, so an assert-only
      change does not move the digest. An assert does not change behaviour for
      valid input.
    * Renaming a local variable *does* move it, because ``co_varnames`` is in
      the digest. That is a false positive, and it is the acceptable
      direction: it asks for a re-measurement that was not needed rather than
      hiding one that was.

    ``dont_inherit`` so the calling module's ``__future__`` flags cannot leak
    in and make the digest depend on who asked for it.
    """
    code = compile(_without_docstrings(source), name, "exec", optimize=2, dont_inherit=True)
    parts: list[bytes] = []
    _code_parts(code, parts)
    return hashlib.sha256(b"\0".join(parts)).digest()


@lru_cache(maxsize=1)
def generator_code_digest() -> str:
    """One short digest over every module in :data:`GENERATOR_MODULES`.

    Cached: the files cannot change inside a run, and this is called once per
    checkpoint write and once per probe arm.
    """
    parts: list[bytes] = []
    for name in GENERATOR_MODULES:
        module = importlib.import_module(name)
        if module.__file__ is None:  # pragma: no cover - namespace package
            raise RuntimeError(f"{name} has no file to fingerprint")
        source = Path(module.__file__).read_text(encoding="utf-8")
        parts.append(name.encode("utf-8") + b"\0" + source_digest(name, source))
    return hashlib.sha256(b"\0".join(parts)).hexdigest()[:16]
