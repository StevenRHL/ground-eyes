---
id: GE-0068
title: Publish the repository under Apache-2.0
module: docs
owner: devops
priority: high
depends_on: [GE-0025]
branch: ge-0068-publish-the-repository
---
## Goal
Make `StevenRHL/ground-eyes` public under Apache-2.0, with the FORGE data's CC
BY 4.0 attribution discharged in a `NOTICE`, the released container images
pullable, and the live demo linking back to the code.

## Acceptance criteria
- [x] `LICENSE` holds the verbatim Apache-2.0 text and `NOTICE` carries the
      copyright line plus the CC BY 4.0 attribution for the committed
      FORGE-derived artefacts, saying plainly that the Apache grant covers the
      code and not the data
- [x] All six `pyproject.toml` files declare `license = "Apache-2.0"`, and
      every wheel `uv build --all-packages` produces - the same build
      `release.yml` runs on a tag - carries `License-Expression: Apache-2.0` in
      its METADATA. **Bundling the licence files into the member wheels is not
      possible here**; see the handoff
- [x] `README.md` has a `## Licence` section, written outside the blocks
      `experiments/build_readme.py` owns, and `--check` still passes
- [x] `apps/web/index.html` links to the repository: from the footer, and from
      the `#local` section that tells a reader to run `docker compose`
- [x] `docs/ci-cd.md`'s open "GHCR package visibility" row is closed with what
      was actually done, and states that `infra/compose.yaml` builds locally
      rather than pulling from GHCR
- [x] The repository is public, secret scanning and push protection are on, and
      the repository URL and both README CI badges return 200 to an anonymous
      request - all three were 404 before this ticket
- [x] The three GHCR container packages are public, or the ticket records why
      they are not - **they are not**; see "GHCR: still private" below

## Notes / handoff

### Why this ticket exists

Everything about the project was shipped except the repository. `v0.1.0` was
tagged and released, `cd.yml` had published images, GE-0025 had written the
README, and <https://ground-eyes.vercel.app> was live and publicly reachable -
but `gh repo view` said `PRIVATE`, so for everyone except Steven the repository
URL was a 404, both README CI badges were a 404, and the
`ghcr.io/stevenrhl/ground-eyes/<target>:v0.1.0` coordinates printed in the
release notes could not be pulled. "An open benchmark on public SLB FMI data"
was a claim nobody could check. There was also no `LICENSE` anywhere and no
`license` field in any of the six `pyproject.toml` files, so flipping
visibility alone would have published the code as all-rights-reserved.

### Pre-flight, before anything was changed

- **History is clean.** No `.env`, credential, token, key, `.vercel` or
  `settings.local` file was ever committed (`git log --all --diff-filter=A`). A
  grep across every ref for `ghp_`, `github_pat_`, `AKIA`, `sk-ant-` and PEM
  private-key headers returned nothing. `gh secret list` and `gh variable list`
  are both empty.
- **Size is fine.** 15.9 MB on GitHub; the largest blob is a 1.7 MB figure.
- **No AI attribution in the git log** - the only matches are legitimate
  references to `CLAUDE.md` as a filename.

### Decision: the licence files cannot go inside the member wheels

The plan asked for `license-files = ["LICENSE", "NOTICE"]` in all six
`pyproject.toml` files. That was tried and does not work in this workspace, for
a structural reason worth recording so nobody tries it again:

1. Declaring it in a member **silently matches nothing**. `uv build --package
   ge-contract` succeeded, but the wheel contained no licence file and METADATA
   carried no `License-File:` header - the glob resolves against the member
   directory, and `LICENSE` is two levels up at the repository root.
2. Reaching up with a symlink **breaks the build**: `uv build` refuses the
   sdist with `unsafe symbolic-link target "../../LICENSE": escapes the
   destination root`.
3. `force-include` with a `../../` source fails the same way, because uv builds
   each wheel *from* the member's sdist and no path outside the member
   directory can enter one.

The remaining options were to copy the 11 KB `LICENSE` and the `NOTICE` into
five member directories - duplication that drifts - or to declare the SPDX
expression alone. **Decision: the SPDX expression alone.** Every wheel's
METADATA now reads `License-Expression: Apache-2.0`, which is what names the
licence; the files themselves live once, at the repository root, where `uv
sync` and every reader find them. The root `pyproject.toml` is the one that
*can* name them, and does, since they sit beside it. Both pyprojects carry a
comment saying why. These wheels are only ever attached to a GitHub release -
`release.yml` does not publish to PyPI and there is no PyPI token - so nothing
downstream needs a bundled copy.

### Decisions recorded under MVP.md section 11

Two things going public exposes. Neither is a gate; both were considered and
kept.

1. **`CLAUDE.md` and `.claude/agents/` become publicly readable.** They are
   tracked deliberately (GE-0045) and are in the history already, so deleting
   them at HEAD would hide nothing. Kept: the agent definitions and the ticket
   system are part of the engineering story.
2. **`tickets/` is candid about failures** - the generator that became *less*
   selective on real rock, the class the network never learned, the orientation
   frame that could not be established. Kept unchanged: for this audience that
   is the strongest signal in the repository.

### Cost: this step is free, and it reduces spend

GitHub Actions minutes are unlimited and free on standard runners for public
repositories; a private repository draws down the 2,000 min/month allowance,
which `ci.yml`, `cd.yml`, `nightly-eval.yml` and `release.yml` were spending.
GHCR storage and bandwidth are free for public packages and counted against the
500 MB free tier while private. Vercel is already free Hobby tier and is
unaffected by repository visibility - its Git integration is separate (ADR
0004, GE-0055). Secret scanning, push protection and Dependabot alerts are free
on public repositories. Nothing here touches PyPI.

### Done after #70 merged

The flip was deliberately held until the PR landed, so that the first thing any
visitor saw was a repository that already had a `LICENSE`.

```
gh repo edit StevenRHL/ground-eyes --visibility public \
  --accept-visibility-change-consequences
```

Verified anonymously, with the three 404s this ticket opened on:

| URL | before | after |
|---|---|---|
| `github.com/StevenRHL/ground-eyes` | 404 | **200** |
| `.../actions/workflows/ci.yml/badge.svg` | 404 | **200** |
| `.../actions/workflows/nightly-eval.yml/badge.svg` | 404 | **200** |
| `.../releases/tag/v0.1.0` | 404 | **200** |
| `raw.githubusercontent.com/.../main/LICENSE` | 404 | **200** |

`GET /repos/StevenRHL/ground-eyes/license` returns `Apache-2.0` at `LICENSE`,
so GitHub's own detector agrees. (`gh repo view --json licenseInfo` read `null`
for a few minutes afterwards - a stale cache, not a detection failure.)

Settings turned on, all free on a public repository:

- secret scanning: **enabled**
- secret scanning push protection: **enabled** - note the field is
  `security_and_analysis[secret_scanning_push_protection][status]`, a sibling
  key, not nested under `secret_scanning`; the nested spelling is accepted and
  silently does nothing
- Dependabot vulnerability alerts: **enabled** (`PUT .../vulnerability-alerts`)

Topics, so the repository is findable: `fmi`, `borehole-imaging`, `geothermal`,
`pytorch`, `uncertainty-quantification`, `forge`, `geoscience`,
`fracture-detection`. Homepage was already the demo.

### GHCR: still private, and it needs a browser

The `api`, `worker` and `viewer` packages inherited the repository's visibility
*at first publish* and did not follow it public. Confirmed: an anonymous pull
token for `stevenrhl/ground-eyes/api` returns **401**.

Two reasons an agent cannot finish this, both recorded in `docs/ci-cd.md`:

1. The CLI token's scopes are `gist, read:org, repo, user, workflow` - no
   `read:packages`, so the packages cannot even be listed (403).
2. Package visibility has **no REST endpoint** at all. It is a web-UI setting.

For Steven, when wanted - two minutes, and nothing waits on it:

```
gh auth refresh -s read:packages,write:packages
```

then <https://github.com/users/StevenRHL/packages> -> each of the three
packages -> *Package settings* -> *Change visibility* -> Public.

**Nothing in the repository is blocked by this.** `infra/compose.yaml` builds
the three images locally (`image: ground-eyes/api:dev`) and never pulls from
GHCR, and `cd.yml`'s pull-back smoke test authenticates with the repository's
own `GITHUB_TOKEN`. The only cost is that the
`ghcr.io/stevenrhl/ground-eyes/<target>:v0.1.0` coordinates printed in the
`v0.1.0` release notes cannot be pulled by a reader.

### Still open elsewhere

The 2-minute demo video is now the single remaining piece of the README box in
MVP.md's definition of done, and it is the one item in that whole list that
needs a person. Line 8 (`docker compose up`, GE-0057) is unrelated and still
blocked on this machine having no container runtime.
