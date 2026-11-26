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
- [ ] `apps/viewer` and the dev group agree on **one** HTTP library - either
      both on `httpx2`, or both on `httpx` with the warning filtered and this
      ticket's reasoning quoted in the filter
- [ ] `uv run pytest` reports **zero** warnings
- [ ] `ge_viewer.client` catches the error type its own client raises,
      asserted by a test that makes the client fail rather than succeed
- [ ] The viewer image still builds and `docker run` smoke-tests green, since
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
