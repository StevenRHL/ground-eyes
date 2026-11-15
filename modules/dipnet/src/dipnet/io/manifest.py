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

__all__ = ["MANIFEST_PATH", "main", "manifest_markdown"]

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
    return "\n".join(parts).rstrip() + "\n"


def main() -> int:
    MANIFEST_PATH.write_text(manifest_markdown(load_registry()), encoding="utf-8")
    print(f"wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
