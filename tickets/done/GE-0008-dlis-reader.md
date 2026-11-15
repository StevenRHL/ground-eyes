---
id: GE-0008
title: Build the DLIS reader for FMI images
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0007]
branch: ge-0008-dlis-reader
---
## Goal
Load FMI image arrays with depth, azimuth and pad mask from DLIS using `dlisio`.

## Acceptance criteria
- [x] `dipnet.io` function returns image (depth x azimuth), depth axis (m MD), azimuth axis (0-360 deg) and pad mask
- [x] Pad gaps are masked, never filled
- [x] Tool orientation / azimuth reference handled and documented (relative bearing vs north)
- [x] Clear error messages for missing channels, unexpected units or bad frames
- [x] Tested on a small fixture (until GE-0011 lands, a synthetic DLIS or a skipped real-data test)

## Notes / handoff
**Verified against the real file** (see the follow-up commit "verified against
the real 16A image"). Originally implemented in `dipnet/io/dlis.py` without
real data, because: the only FMI image archive is the 6.34 GB
`forge-16a-logs/16A(78)-32 Schlumberger.zip`, which trips the MVP.md section 11
download gate and needs Steven's go-ahead:

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes

So the ticket is done in the sense that every rule it asks for is implemented
and tested, and open in the sense that the `dlisio` call itself has only been
exercised against a deliberately corrupt file. `TestRealDlis` runs the moment
the archive is present and unpacked. **Do not treat GE-0010 as reachable until
that download happens.**

How it is structured, so the untested part is as small as possible:

- `read_fmi` is the only function that touches `dlisio`. It locates the frame
  and channels, hands the arrays to `assemble_image` / `depth_to_metres`, and
  interprets nothing itself.
- `assemble_image`, `depth_to_metres` and the `FmiImage` invariants carry all
  the logic and are fully tested through a `FakeChannel` that satisfies the
  `ChannelLike` protocol.

Decisions:

- **Pad gaps are never filled.** `FmiImage.__post_init__` rejects any image
  where a masked sample still carries a value, so "never fill a gap" is an
  invariant rather than a convention someone has to remember.
- **Depth units are refused rather than guessed.** `0.1 in` is DLIS's usual
  index unit; reading it as inches would scale every depth by ten. An unknown
  unit raises.
- **`-9999` is only a null if the file declares it.** Treating it as null
  unconditionally would punch holes in a legitimate resistivity log.
- **The azimuth reference is a parameter, not an inference.**
  `AzimuthReference` is `north` / `highside` / `unknown`, and defaults to
  `unknown`. A guessed reference silently rotates every orientation the model
  reports, which is the kind of error that survives all the way to a results
  table. It must be confirmed for the real file during GE-0010 and passed
  explicitly from then on.
- `dlisio` raises a bare `RuntimeError` about "visible record envelope
  pattern" that never names the file. `read_fmi` wraps load failures in
  `DlisError` naming the path, per MVP.md section 9.
- `dlisio` ships no `py.typed`, so `pyproject.toml` has a narrow mypy override
  for it. The contact surface is one deferred import inside one function.

Channel-name guessing (`FMI_DYN`, `FMI_STAT`, `IMAGE`, ...) is a starting list;
`image_channel` / `depth_channel` override it. The real file will almost
certainly need an explicit name, and the error message lists what the frame
actually holds so that is a one-line fix rather than a hunt.
