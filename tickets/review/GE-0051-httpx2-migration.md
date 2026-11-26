---
id: GE-0051
title: Move the whole HTTP stack to httpx2, or stay on httpx deliberately
module: infra
owner: backend
priority: low
depends_on: []
branch: ge-0051-httpx2-migration
---
## Goal
Starlette 1.10 deprecated the httpx 0.x backend for its `TestClient` and asks
for `httpx2`. Every test session prints one `StarletteDeprecationWarning` from
the import itself. Decide the migration on purpose rather than when the
backend is removed and CI goes red overnight.

## Acceptance criteria
- [x] `apps/viewer` and the dev group agree on **one** HTTP library - either
      both on `httpx2`, or both on `httpx` with the warning filtered and this
      ticket's reasoning quoted in the filter
- [x] `uv run pytest` reports **zero** warnings
- [x] `ge_viewer.client` catches the error type its own client raises,
      asserted by a test that makes the client fail rather than succeed
- [x] The viewer image still builds and `docker run` smoke-tests green, since
      this is a production dependency and not only a test one

## Notes / handoff
**Tried in GE-0050's branch and backed out on purpose.** Swapping only the dev
group to `httpx2>=2.16` does clear the warning and all 1,186 tests pass - but
it leaves two HTTP libraries in the process at once, and that is worse than
the warning.

`apps/viewer/src/ge_viewer/client.py` is production code on `httpx`:

```python
except httpx.HTTPError as error:
```

With `httpx2` installed, Starlette's `TestClient` becomes an `httpx2.Client`,
so `apps/viewer/tests/test_viewer.py:346` - which passes a `TestClient`
straight into `GroundEyesClient(http=...)` - hands httpx-typed code an
httpx2 object. `mypy` catches the type mismatch, and that mismatch is standing
in for a real defect: an `httpx2` client raises `httpx2.HTTPError`, which
`except httpx.HTTPError` does **not** catch. The happy-path test still passes,
so the only thing that would have noticed is a viewer failing to handle a
dead API in production.

So the two options are both whole-stack, and neither is "add httpx2 to dev":

1. **Migrate.** `apps/viewer/pyproject.toml` to `httpx2>=2.16`, and
   `import httpx` to `import httpx2` in `client.py` and `test_viewer.py`. The
   API surface matches - `Client`, `Response`, `Request`, `MockTransport`,
   `HTTPError`, `ConnectError` all exist on `httpx2` 2.16.2, checked. The cost
   is that a Streamlit app that ships in a Docker image picks up a library
   released far more recently than the one it replaces.
2. **Stay, and say so.** Keep `httpx`, add a `filterwarnings` entry in
   `pyproject.toml`'s pytest config naming this ticket, and revisit when
   Starlette removes the backend rather than deprecates it.

**Not urgent, and that is the finding.** The warning is emitted by test-only
infrastructure and nothing is broken today. What makes it worth a ticket is
that the obvious one-line fix is the unsafe one, and the next person to see
the warning will reach for it.

---

## Done 2026-11-26

**Decision: migrated, option 1.** Both `apps/viewer` and the dev group are on
`httpx2>=2.16` (2.16.2 resolved), `httpx` is gone from the lock entirely, and
`uv sync` reports the swap as `- httpx==0.28.1 / + httpx2==2.16.2` with
`httpcore` likewise replaced by `httpcore2`. Recorded under MVP.md section 11:
this was a free choice between two defensible options and nothing waited on it.

**What decided it, which is not in the ticket above.**
`starlette/testclient.py` does this:

```python
if TYPE_CHECKING:
    import httpx2 as httpx
else:
    try:
        import httpx2 as httpx
    except ModuleNotFoundError:
        import httpx  # + StarletteDeprecationWarning
```

The `TYPE_CHECKING` branch imports `httpx2` **unconditionally**. So under
option 2 - stay on `httpx` and filter the warning - every type checker reads
`TestClient` as an `httpx2.Client` no matter what is installed, while
`GroundEyesClient.__init__` declares `http: httpx.Client | None` and
`apps/viewer/tests/test_viewer.py` passes a `TestClient` straight into it. That
disagreement is permanent and unfixable while we stay: `mypy --strict` is in
the gate, so option 2 ends in a silenced type error *and* a filtered warning,
two suppressions standing in for one migration. Option 1 has neither.

The runtime half is worse than the ticket's framing, too. Starlette prefers
`httpx2` whenever it is merely *importable*, so any future dependency pulling
`httpx2` in transitively would have flipped `TestClient` under us while
`client.py` still caught `httpx.HTTPError` - the defect arriving with no change
of ours at all.

**The migration is genuinely whole, which was worth checking rather than
assuming.** `uv tree --invert --package httpx` named exactly two dependents -
`ge-viewer` and the root dev group - and nothing transitive, so there is no
third place still holding the old library. `httpx2` 2.16.2 is Tom Christie's,
published by the `pydantic` org, `Development Status :: 5 - Production/Stable`,
`requires-python >=3.11`. Every symbol this repository uses exists on it:
`Client`, `Request`, `Response`, `MockTransport`, `HTTPError`, `ConnectError`,
plus `Client(base_url=, timeout=)`, `.get(params=)`, `.post(json=)`, `.close()`,
`Response.is_success/.json()/.text/.status_code`, `request.url.params` and
`client.base_url`. No call site needed reshaping - only the module name
changed.

**`TRANSPORT_ERROR`, and why a new public name was the right answer.** The
third criterion asks for a test that the client catches what its own client
raises. The honest version of that test needs both ends, and the first draft
only had one: asserting `isinstance(TestClient(FastAPI()), httpx2.Client)`
passes even if `client.py` reverts to `httpx`, because the *test file's* own
import would still be `httpx2`. Reaching into `client_module.httpx2` instead
failed `mypy --strict` - and correctly, since a module's incidental imports are
not its interface.

So `client.py` now binds what it catches to one exported name,
`TRANSPORT_ERROR: Final = httpx2.HTTPError`, and its three `except` clauses
use it. The code uses the same object the test asserts, so the two ends cannot
drift: move either side to a different library and
`TestTheHttpStackIsOneLibrary` fails on an import rather than against a dead
service months later.

**The guard was verified to fire, not just to pass.** With
`TRANSPORT_ERROR` temporarily rebound to `OSError`, the test fails as intended
(`where <class 'httpx2.HTTPError'> = httpx2.HTTPError`); restored, the suite is
green. A regression test that has never been seen to fail is an assumption, and
this one is cheap to check.

**Zero warnings, with nothing suppressed.** `uv run pytest` is 1,212 passed and
**no warnings summary at all** - the section is absent rather than empty. The
two new tests are the +2 over the previous 1,210. `pytest -W error` also passes
on the viewer and API suites, so the result does not depend on warnings being
merely tolerated. No `filterwarnings` entry was added anywhere, which is the
part of criterion 1 option 2 would have required.

**The docker criterion is met by CI, and deliberately not claimed locally.**
Docker is not installed on this machine (`docker not found`), so the local gate
cannot build an image. It is covered properly rather than skipped: `ci.yml`'s
`images` job builds all three targets from `infra/docker/Dockerfile` on every
pull request and runs `docker run --rm` on each. The viewer target is
`uv sync --locked --no-dev --package ge-viewer`, so it installs the
*production* dependency set - `httpx2`, not the dev group - and its smoke test
is `python -c "import ge_viewer"`, which imports `ge_viewer.client` through
`__init__.py` and therefore imports `httpx2` inside the image. `--locked` also
means the build fails outright if `uv.lock` disagrees with the two
`pyproject.toml` files. `images (viewer)` passing on this PR is the evidence,
and it is a real test of this change rather than an incidental one.

### What is left

- **Nothing in this ticket.** `ruff`, `ruff format`, `mypy` (118 files),
  `pytest` (1,212 passed, zero warnings), `validate_tickets.py` and
  `experiments/nightly_eval.py` all green.
- **`httpx2` is young and this is a production dependency.** That was the cost
  side of option 1 and it has not gone away: the viewer ships in a Docker image
  on a library whose 2.x line is much newer than the `httpx` 0.28 it replaces.
  Nothing in the repository depends on `httpx2` behaviour beyond the plain
  request/response surface listed above, so the exposure is small, but it is
  real and is the thing to look at first if the viewer misbehaves over HTTP.

### Gotchas for the next person

- **Do not add `httpx` back for anything**, including a one-off script.
  Starlette switches `TestClient` to whichever of the two it can import, so a
  second HTTP library in the environment re-creates the exact mismatch this
  ticket closed - and it would land on the error path, which no happy-path test
  covers.
- `TRANSPORT_ERROR` is exported and used by the `except` clauses on purpose.
  Inlining `httpx2.HTTPError` back into them would leave the test with nothing
  to hold the viewer's end of the invariant, and it would pass anyway.
- The `-W error` run is worth repeating after a dependency bump. The suite is
  warning-free now, so the next warning is a new one, and `pytest -W error`
  is how to see it rather than scroll past it.
