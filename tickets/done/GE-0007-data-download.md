---
id: GE-0007
title: Write the FORGE download script with checksums and MANIFEST
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0006]
branch: ge-0007-data-download
---
## Goal
Reproducibly fetch the public Utah FORGE FMI datasets without committing them.

## Acceptance criteria
- [x] Download script (or DVC import) for well 58-32 FMI DLIS, 16A(78)-32 fracture log + FMI, 16B(78)-32 Thrubit FMI log
- [x] Every file is verified against a SHA-256 checksum stored in the repo; re-running skips files already verified
- [x] `data/MANIFEST.md` lists for each file: source URL, size, licence (CC BY 4.0 unless noted), citation, checksum
- [x] Script lists total download size and **asks before anything over 2 GB**
- [x] Nothing under `data/` except MANIFEST and DVC pointers is committed

## Notes / handoff
Done. Three modules under `modules/dipnet/src/dipnet/io/`:

- `registry.py` parses and validates `configs/data.yaml` (the single source of
  truth for what exists, its licence, citation, size and digest).
- `download.py` fetches and verifies, with the CLI
  `uv run python -m dipnet.io.download`.
- `manifest.py` generates `data/MANIFEST.md` from the registry, so the manifest
  cannot drift from what the script fetches. A test asserts the committed file
  matches, the same pattern `ge_contract.docs` uses for `docs/contract.md`.

Real URLs and sizes were taken from the publishers' landing pages (GDR
submissions 1076, 1595, 1292, 1727). The 16A raw FMI lives in submission 1292,
not 1595 as MVP.md section 4 implies: 1595 is the expert pick spreadsheet and
links to 1292 for the logs. Both are registered.

Actually downloaded and verified (well under the 2 GB gate, so no prompt):

- `forge-16a-picks`: the Handwerger reinterpretation .xlsx (62 kB) - the expert
  picks for the primary test well
- `forge-16b-picks`: the reinterpreted Thrubit dip .las (438 kB) - cross-well

Their digests are recorded in `configs/data.yaml`. Every other entry is
`sha256: null`, which is the honest value: nothing has downloaded them here, so
there is no digest to publish. A test asserts no recorded digest is a
placeholder.

**Not downloaded:** `forge-16a-logs/16A(78)-32 Schlumberger.zip` is 6.34 GB and
holds the raw through-bit FMI in DLIS. It trips the MVP.md section 11 gate, so
it needs Steven's go-ahead:

    uv run python -m dipnet.io.download --dataset forge-16a-logs --yes

Until then GE-0008's real-data tests stay skipped, which is what that ticket
already planned for.

Decisions worth knowing:

- Verified files are skipped on re-run. A file present with no recorded digest
  is re-hashed, not re-downloaded: we cannot prove it is intact, but re-pulling
  6 GB every run to learn nothing is worse. The run reports it as unverified.
- A digest mismatch deletes the file and raises, so a corrupt download can
  never look usable. `--record-checksums` only fills in `null` entries; it never
  overwrites an existing digest, which is how a bad source would otherwise be
  laundered into the repo.
- `--record-checksums` edits the YAML line by line. The first version used
  `yaml.safe_dump` and silently deleted every comment in the file.
- TLS uses certifi's root bundle. A stock macOS Python has no root store that
  `ssl` can see, so the publishers' HTTPS failed with
  CERTIFICATE_VERIFY_FAILED; verification is never disabled.
- Downloads stream through a `.part` file, so an interrupted run leaves no
  half-file that looks complete.

DVC was not introduced: a checksummed download script satisfies the ticket and
ADR 0002, and adding DVC would be a second mechanism for the same job. Open a
ticket if remote caching becomes worth it.

IODP 346 and KTB are still unregistered; they are optional in MVP.md section 4.
