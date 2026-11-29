"""Generate ``data/MANIFEST.md`` from the dataset registry.

The manifest is the one committed record of what was downloaded, where it came
from, under what licence and how to cite it (MVP.md section 4). Generating it
from ``configs/data.yaml`` means it cannot disagree with what the download
script actually fetches; a test asserts the committed file matches this
module's output.

    uv run python -m dipnet.io.manifest
"""

from __future__ import annotations

import sys
from typing import Final

from dipnet.io.registry import Registry, human_bytes, load_registry, repo_root

__all__ = ["CI_FIXTURES", "MANIFEST_PATH", "main", "manifest_markdown"]

MANIFEST_PATH: Final = repo_root() / "data" / "MANIFEST.md"

HEADER: Final = """\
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
"""


CI_FIXTURES: Final = (
    (
        "modules/dipnet/tests/fixtures/16a_picks_sample.xlsx",
        "forge-16a-picks",
        "Six rows of the 16A pick spreadsheet, one per published label, with the "
        "original header. Regenerate with `uv run python -m dipnet.io.fixtures`.",
    ),
    (
        "modules/dipnet/tests/fixtures/16a_window_picks.xlsx",
        "forge-16a-picks",
        "Every published 16A pick inside 3226-3231 m, the interval the image "
        "fixture covers, in the original spreadsheet format. Regenerate with "
        "`uv run python -m dipnet.io.fixtures`.",
    ),
    (
        "modules/dipnet/tests/fixtures/16a_image_window.npz",
        "forge-16a-logs",
        "Five metres (3226-3231 m) of the processed 16A FMI image with its "
        "axes, pad mask and survey, as arrays rather than DLIS because nothing "
        "writes DLIS. Regenerate with `uv run python -m dipnet.io.fixtures`.",
    ),
    (
        "modules/dipnet/tests/fixtures/16b_picks_head.las",
        "forge-16b-picks",
        "The 16B pick log's full header plus its first nine data rows. "
        "Regenerate with `uv run python -m dipnet.io.fixtures`.",
    ),
    (
        "modules/dipnet/tests/fixtures/5832_picks_sample.las",
        "forge-58-32-fmi",
        "The 58-32 first-run dip log's full header plus the first data row of "
        "each of its seven published labels. Regenerate with "
        "`uv run python -m dipnet.io.fixtures`.",
    ),
)
"""Small excerpts committed so CI can test the loaders without the full datasets.

Each one inherits the licence and citation of the dataset it was cut from, which
is why they are listed against it rather than described loosely.
"""

FIXTURE_HEADER: Final = """\

## Test fixtures

CI never downloads anything, so a small excerpt of each published file is
committed under `modules/dipnet/tests/fixtures/` - a few kB of each pick log
and about 1.4 MB of image. Each excerpt carries the licence and citation of the
dataset it was cut from (CC BY 4.0, cited above); it is an excerpt of a CC BY
4.0 work, not a new work.

| Fixture | Cut from | Contents |
|---|---|---|
"""


def manifest_markdown(registry: Registry) -> str:
    """Render the whole manifest."""
    parts = [HEADER]
    for dataset in registry.datasets.values():
        parts.append(f"\n## {dataset.title}\n")
        rows = [
            ("Key", f"`{dataset.key}`"),
            ("Well", dataset.well),
            ("Use", dataset.use),
            ("Licence", dataset.licence),
            ("Source", dataset.landing_page),
            ("DOI", f"https://doi.org/{dataset.doi}" if dataset.doi else "none published"),
        ]
        parts.append("\n".join(f"- **{label}:** {value}" for label, value in rows))
        parts.append("\n**Citation**\n")
        parts.append(f"> {dataset.citation}\n")
        parts.append("| File | Size | Required | sha256 | Contents |")
        parts.append("|---|---|---|---|---|")
        for file in dataset.files:
            digest = f"`{file.sha256}`" if file.sha256 else "not recorded"
            required = "yes" if file.required else "optional"
            parts.append(
                f"| `{file.name}` | {human_bytes(file.size_bytes)} | {required} "
                f"| {digest} | {file.description} |"
            )
        parts.append("")

    parts.append(FIXTURE_HEADER.rstrip("\n"))
    for path, dataset_key, description in CI_FIXTURES:
        title = registry.datasets[dataset_key].title
        parts.append(f"| `{path}` | `{dataset_key}` ({title}) | {description} |")
    return "\n".join(parts).rstrip() + "\n"


def main() -> int:
    MANIFEST_PATH.write_text(manifest_markdown(load_registry()), encoding="utf-8")
    print(f"wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
