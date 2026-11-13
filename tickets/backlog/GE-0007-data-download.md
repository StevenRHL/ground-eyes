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
- [ ] Download script (or DVC import) for well 58-32 FMI DLIS, 16A(78)-32 fracture log + FMI, 16B(78)-32 Thrubit FMI log
- [ ] Every file is verified against a SHA-256 checksum stored in the repo; re-running skips files already verified
- [ ] `data/MANIFEST.md` lists for each file: source URL, size, licence (CC BY 4.0 unless noted), citation, checksum
- [ ] Script lists total download size and **asks before anything over 2 GB**
- [ ] Nothing under `data/` except MANIFEST and DVC pointers is committed

## Notes / handoff
Sources are listed in MVP.md section 4. IODP 346 and KTB are optional: add later if wanted.
