# ADR 0002: Raw data and model weights stay out of git

## Status

Accepted (2026-11-13)

## Context

The MVP tests on real public SLB FMI data from the Utah FORGE wells: DLIS
files of hundreds of MB to GB scale, plus expert pick logs, plus (later)
trained model weights of tens to hundreds of MB. Git stores every version of
every blob forever; committing even one DLIS file would bloat the repository
permanently, break clones on slow connections, and may conflict with dataset
redistribution terms. The datasets are CC BY 4.0 (unless noted) and publicly
hosted by the Geothermal Data Repository / OSTI — rehosting them in a git repo
is unnecessary and muddies attribution.

CI must also run without the real data: tests use small cropped fixtures.

## Decision

1. **Nothing heavy enters git**: raw data, processed arrays, model weights and
   experiment outputs live under `data/` and are gitignored (set up in
   GE-0001).
2. **Acquisition is reproducible**: a download script (GE-0007) fetches every
   dataset from its original public source and verifies a pinned checksum.
   DVC may replace or wrap this later; the checksummed script is the floor.
3. **`data/MANIFEST.md` is the ledger**: source URL, licence, citation and
   checksum for every file. A dataset that is not in the manifest does not
   exist as far as the pipeline is concerned.
4. **Never rehost**: link and cite the original repositories; the README cites
   every dataset used (MVP.md section 11).
5. **CI never touches real data**: tests run on cropped fixtures of a few MB
   at most in `tests/fixtures/` (GE-0011), which are committed because they
   are small, derived, and attributed in the manifest.

## Consequences

- The repo stays small and fast to clone regardless of how much data the
  program accumulates.
- Every reported number can be reproduced from a fresh clone plus one
  download command; checksums catch silently-updated upstream files.
- Contributors must run the download step before working on data-dependent
  code; error messages for missing data must say exactly what to run.
- Licence and citation obligations are discharged in one place (the manifest
  plus README), not scattered.
- Model weights need a storage home outside git when they arrive (Phase 3);
  options are DVC remotes, GitHub Releases or object storage — decided in a
  future ADR when the weights exist.

## Alternatives considered

- **Commit the data.** Permanent repo bloat, possible licence issues,
  no-go.
- **Git LFS.** Keeps the repo clean but puts the data behind GitHub's LFS
  quota/billing, and still rehosts licensed datasets. The originals are
  already publicly and stably hosted; pointing at them is both cheaper and
  more correct.
- **DVC from day one.** Likely where this ends up; but DVC needs a remote to
  be useful, and choosing/paying for one is premature before the first
  download script exists. The decision here (out of git, checksummed,
  manifest) holds either way; GE-0007 picks the mechanism.
