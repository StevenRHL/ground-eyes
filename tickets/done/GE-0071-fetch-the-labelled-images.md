---
id: GE-0071
title: Fetch and read the processed image under every labelled well's picks
module: dipnet
owner: data-engineer
priority: high
depends_on: [GE-0070]
branch: ge-0071-fetch-the-labelled-images
---
## Goal
Three wells publish expert picks and only 16A's image was on disk. Fetch the
processed 360-column image that lies under 58-32's and 16B's picks, prove each
one reads, and give every caller one way to ask for a well's image.

## Acceptance criteria
- [x] 58-32's image under its dip log downloaded, digest recorded, and read by
      `read_fmi`: run 1, 674.9-2306.9 m, every one of its 2,312 picks inside it
- [x] 16B's processed image located, downloaded, digest recorded and read:
      `TBI_DYN_TOH_FINAL`, 1905.6-3326.9 m, every one of its 2,087 picks inside
      it
- [x] `dipnet.io.wells` unpacks and reads any labelled well's image under its
      FORGE name, tested on stand-in archives in CI and on the real files when
      present
- [x] `read_survey` reads both new deliverables' survey channels
- [x] `configs/data.yaml` and `data/MANIFEST.md` say which file is the image
      and record the negative result for the one that is not

## Notes / handoff
**Every labelled well now has its image on disk** - 5,292 expert picks in all:

| well | picks | image | interval |
|---|---|---|---|
| 16A(78)-32 | 893 | processed TBFMI (already there, via `dipnet.io.forge`) | 601-3320 m |
| 58-32 | 2,312 | FMI-HD run 1, `FMI_DYN` | 674.9-2306.9 m |
| 16B(78)-32 | 2,087 | Thrubit FMI trip 3, `TBI_DYN_TOH_FINAL` | 1905.6-3326.9 m |

`uv run python -m dipnet.io.wells` unpacks them; `--list` says what is where.

**16B: the obvious archive was the wrong one.** GE-0066 said try "Log halfway
down tangent at 8585 ft.zip" first, the only candidate under 2 GB. It was
downloaded and is raw field data - pads and flaps of 12 button currents,
accelerometers, magnetometers - with no processed channel. **Recorded decision:
it was deleted** (1.94 GB, on a disk with 16 GB free) and its registry entry now
says it is not an image, so the negative result stays reproducible.

The image is a zip *stored* inside the 9.07 GB "Processed FMI and UBI.zip". Its
central directory was read with HTTP range requests (`accept-ranges: bytes`),
which showed `TBFMI Processed Images T3 TOH 6252-10914.zip`, stored, at a known
offset - the same tool, trip and interval as the 1727 picks. **New registry
field `byte_range: [start, length]`** makes the downloader fetch exactly that
740 MB slice, resume inside it, refuse a server that ignores Range rather than
save the whole file, and never copy past the slice end even when the server
sends more. Digest recorded; `zipfile.testzip()` passes on it.

**16B's image is drawn from top of hole.** `TOH` in the channel name, and the
picks' apparent azimuth column is `TBI_DYN_TOH_Final_Azimuth`. So the
orientation reference GE-0026 could not establish on 16A should be checkable
here; GE-0072 measures it.

**58-32's run 1** is the image under every one of its picks; run 3 (the
existing `dipnet.io.unlabelled` image) covers 42 m. Its `read_fmi` reports
`azimuth_reference = unknown` like 16A; GE-0072 measures that too.

**Disk.** 16 GB free after this. The 58-32 run 1/2 archive (2.3 GB) is kept so
`--force` can re-extract; the 16B slice (740 MB) likewise.

**Left.** `Processed FMI and UBI.zip` whole and "Log though the end of build"
stay registered but unfetched; nothing needs them.
