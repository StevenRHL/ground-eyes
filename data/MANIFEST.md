# Data manifest

<!-- GENERATED FILE: do not edit by hand. Regenerate with:
     uv run python -m dipnet.io.manifest -->

Every dataset Ground Eyes uses is real, public and cited. Nothing is rehosted:
the links below point at the publishers. Raw data never enters git (ADR 0002);
this file and the DVC pointers are the only things under `data/` that are
committed.

Fetch everything the MVP needs with:

```bash
uv run python -m dipnet.io.download --list        # see what is registered
uv run python -m dipnet.io.download               # fetch the required files
```

Downloads land in `data/raw/<dataset key>/`. The script asks before
transferring more than 2 GB in one run (MVP.md section 11).

## Checksums

The `sha256` column records the digest of the file as downloaded and verified.
`not recorded` means nobody has downloaded that file into this repo yet, so
there is no digest to publish: the script re-hashes such a file on every run
and prints the result rather than assuming it is intact. Record digests with
`--record-checksums` and commit the updated `configs/data.yaml`.


## Utah FORGE: Well 58-32 Schlumberger FMI Logs DLIS and XML files

- **Key:** `forge-58-32-fmi`
- **Well:** 58-32
- **Use:** Unlabelled pretraining, plus a small labelled check
- **Licence:** CC BY 4.0
- **Source:** https://gdr.openei.org/submissions/1076
- **DOI:** https://doi.org/10.15121/1464529

**Citation**

> Nash, G., & Moore, J. (2017). Utah FORGE: Well 58-32 Schlumberger FMI Logs DLIS and XML files [Data set]. Geothermal Data Repository. Energy and Geoscience Institute at the University of Utah. https://doi.org/10.15121/1464529

| File | Size | Required | sha256 | Contents |
|---|---|---|---|---|
| `SchlumbergerData.zip` | 267.72 MB | yes | `f4b2cfcc0311e3744662aeefd6658efd78cc4c46cab111228306e2f7d19edf48` | FMI run 3 logs (DLIS + XML). The processed image covers 7390-7527 ft only - 41.76 m of hole - which is the whole of the unlabelled image data in the required files. Not 2226-7550 ft: that is the first run's dip log, below. |
| `58-32FMI_DLIS_XML2.zip` | 2.14 GB | optional | `87df21def0c6c88a3f77354797f8c8fa33e5503b1a01684f47072f0e341e8dd0` | FMI runs 1 and 2 logs (DLIS + XML). Run 1 (2226-7550 ft, 1.9 GB unpacked, `FMI_DYN` 360 columns) is the image under every pick of the first-run dip log below, so this is the labelled 58-32 image (GE-0071), not only GE-0020's pretraining volume. Unpack with `uv run python -m dipnet.io.wells`. |
| `University_of_Utah_MU_ESW1_FMI_HD_2226_7550ft_Dip_1stRun_Final.las` | 874.13 kB | yes | `6b68350baf60bd81abd907e4ea20af7ce10dcbc46fbc3241ea2189ea219f63e9` | FMI dip log, first run, LAS format, 2226-7550 ft. Dips, not an image: the depth range here is the widest in this dataset and belongs to no image file. |


## Utah FORGE: Updated FMI Fracture Log from Well 16A(78)-32

- **Key:** `forge-16a-picks`
- **Well:** 16A(78)-32
- **Use:** Expert picks for the primary real test set
- **Licence:** CC BY 4.0
- **Source:** https://gdr.openei.org/submissions/1595
- **DOI:** https://doi.org/10.15121/2339498

**Citation**

> Handwerger, D. (2024). Utah FORGE: Updated FMI Fracture Log from Well 16A(78)-32 [Data set]. Geothermal Data Repository. Energy and Geoscience Institute at the University of Utah. https://doi.org/10.15121/2339498

| File | Size | Required | sha256 | Contents |
|---|---|---|---|---|
| `16A(78)-32 FMI_Handwerger reinterpretation_GDR upload.xlsx` | 62.12 kB | yes | `ab66c76ac97be96bf4a8b8a112e0977389a149cdc6ff84dd6a4e8217cc0611aa` | Expert fracture picks: measured depth, true vertical depth, azimuth, dip direction, dip and fracture type |
| `16A_FMI_Appendix.zip` | 308.42 MB | optional | not recorded | Appendix FMI graphics at various scales (reference images, not used for training) |


## Utah FORGE: Well 16A(78)-32 Logs

- **Key:** `forge-16a-logs`
- **Well:** 16A(78)-32
- **Use:** Raw FMI image logs (DLIS) for the primary real test set
- **Licence:** CC BY 4.0
- **Source:** https://gdr.openei.org/submissions/1292
- **DOI:** https://doi.org/10.15121/1777912

**Citation**

> Gilmour, B., Wooden, J., Pulka, F., Rose, B., Barker, C., & Borchardt, E. (2021). Utah FORGE: Well 16A(78)-32 Logs [Data set]. Geothermal Data Repository. Energy and Geoscience Institute at the University of Utah. https://doi.org/10.15121/1777912

| File | Size | Required | sha256 | Contents |
|---|---|---|---|---|
| `16A(78)-32 Schlumberger.zip` | 6.34 GB | yes | `a86317f7e83810f564204ec62bfadffe143828ebdd94131dcbaf34962b0da1d2` | All Schlumberger logs for the well. Holds the FMI twice: the raw TBEI button log unpacks directly, and the processed 360-column image is a zip within this zip (unpack it with `python -m dipnet.io.forge`). Only the processed one is an image; see `dipnet/io/forge.py`. Large: expect the confirmation gate. |
| `Forge 16A78-32 processed Anisotropy.zip` | 1.42 GB | optional | not recorded | Processed anisotropy products (DLIS, LAS, PDF) |


## Utah FORGE: Well 16B(78)-32 Reinterpretation of Thrubit FMI Log

- **Key:** `forge-16b-picks`
- **Well:** 16B(78)-32
- **Use:** Expert picks for the cross-well test set (6,252-10,914 ft MD)
- **Licence:** CC BY 4.0
- **Source:** https://gdr.openei.org/submissions/1727
- **DOI:** none published

**Citation**

> Wray, A., & Hamilton, D. (2023). Utah FORGE: Well 16B(78)-32 Reinterpretation of Thrubit FMI Log [Data set]. Geothermal Data Repository. Energy and Geoscience Institute at the University of Utah. https://gdr.openei.org/submissions/1727

| File | Size | Required | sha256 | Contents |
|---|---|---|---|---|
| `Univ of Utah Forge 16B-78-32 TBFMI T3 TOH 6252-10914 DIPS Mar25 REV.las` | 437.72 kB | yes | `9d309eb59b8071cab44e66ac56dc6ffe73040be0d04ddf7fa4452c1792e2f93b` | Reinterpreted Thrubit FMI dip picks, LAS format |


## Utah FORGE: Well 16B(78)-32 Logs from Schlumberger Technologies

- **Key:** `forge-16b-logs`
- **Well:** 16B(78)-32
- **Use:** Processed FMI image for the cross-well test set (GE-0021)
- **Licence:** CC BY 4.0
- **Source:** https://gdr.openei.org/submissions/1531
- **DOI:** https://doi.org/10.15121/2001059

**Citation**

> May, D., & Jones, D. (2023). Utah FORGE: Well 16B(78)-32 Logs from Schlumberger Technologies [Data set]. Geothermal Data Repository. Energy and Geoscience Institute at the University of Utah. https://doi.org/10.15121/2001059

| File | Size | Required | sha256 | Contents |
|---|---|---|---|---|
| `Log halfway down tangent at 8585 ft.zip` | 1.81 GB | optional | not recorded | FMI and UBI field logs to 8585 ft. **Not an image**: GE-0071 downloaded it and its FMI DLIS (`Trip2_FMI-Main.dlis`) holds raw button currents and accelerometry only, no processed 360-column channel. Kept registered so the negative result is reproducible. |
| `16B TBFMI Processed Images T3 TOH 6252-10914.zip` | 740.56 MB | yes | `61e2f760b5380cb8aee3de9b5d5ee12783325e5c9c4da14ace71ac6e2160a8b2` | The processed 16B image, and the one this project uses: a zip *stored* uncompressed inside `Processed FMI and UBI.zip` below, holding one 1.69 GB DLIS over 6252-10914 ft - the same tool, trip and interval as the 1727 picks (`TBFMI T3 TOH 6252-10914 DIPS`). Fetched as a byte range of that 9.07 GB archive rather than the whole of it (GE-0071), whose other members are PDFs, UBI images and a meeting recording. Unpack with `uv run python -m dipnet.io.wells`. |
| `Processed FMI and UBI.zip` | 9.07 GB | optional | not recorded | Processed FMI and UBI deliverables, 9.07 GB: PDFs, UBI images, a meeting recording and the processed FMI zip registered above as a byte range. Not needed whole. |
| `Log though the end of build at 6938 ft.zip` | 2.05 GB | optional | not recorded | FMI and UBI logs to 6938 ft (the landing page spells "though"). Overlaps the picks by only about 210 m, so it is the fallback rather than the target. |


## Test fixtures

CI never downloads anything, so a small excerpt of each published file is
committed under `modules/dipnet/tests/fixtures/` - a few kB of each pick log
and about 1.4 MB of image. Each excerpt carries the licence and citation of the
dataset it was cut from (CC BY 4.0, cited above); it is an excerpt of a CC BY
4.0 work, not a new work.

| Fixture | Cut from | Contents |
|---|---|---|
| `modules/dipnet/tests/fixtures/16a_picks_sample.xlsx` | `forge-16a-picks` (Utah FORGE: Updated FMI Fracture Log from Well 16A(78)-32) | Six rows of the 16A pick spreadsheet, one per published label, with the original header. Regenerate with `uv run python -m dipnet.io.fixtures`. |
| `modules/dipnet/tests/fixtures/16a_window_picks.xlsx` | `forge-16a-picks` (Utah FORGE: Updated FMI Fracture Log from Well 16A(78)-32) | Every published 16A pick inside 3226-3231 m, the interval the image fixture covers, in the original spreadsheet format. Regenerate with `uv run python -m dipnet.io.fixtures`. |
| `modules/dipnet/tests/fixtures/16a_image_window.npz` | `forge-16a-logs` (Utah FORGE: Well 16A(78)-32 Logs) | Five metres (3226-3231 m) of the processed 16A FMI image with its axes, pad mask and survey, as arrays rather than DLIS because nothing writes DLIS. Regenerate with `uv run python -m dipnet.io.fixtures`. |
| `modules/dipnet/tests/fixtures/16b_picks_head.las` | `forge-16b-picks` (Utah FORGE: Well 16B(78)-32 Reinterpretation of Thrubit FMI Log) | The 16B pick log's full header plus its first nine data rows. Regenerate with `uv run python -m dipnet.io.fixtures`. |
| `modules/dipnet/tests/fixtures/5832_picks_sample.las` | `forge-58-32-fmi` (Utah FORGE: Well 58-32 Schlumberger FMI Logs DLIS and XML files) | The 58-32 first-run dip log's full header plus the first data row of each of its seven published labels. Regenerate with `uv run python -m dipnet.io.fixtures`. |
