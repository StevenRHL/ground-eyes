---
id: GE-0055
title: Deploy the public demo to Vercel and record the URL
module: infra
owner: devops
priority: medium
depends_on: [GE-0054]
branch: ge-0055-deploy-the-demo
---
## Goal
Turn the committed `apps/web/` bundle into a live public URL that redeploys on
every push to `main`, and write that URL into the documents that promised it.

## Acceptance criteria
- [x] A Vercel project serving `apps/web/`, root directory `apps/web`, framework
      preset **Other**, no build step - free Hobby, no payment card, nothing
      added to this repository but a `.gitignore` line
- [x] The Git integration connected, so a push to `main` redeploys and a pull
      request gets a preview URL (ADR 0004: deployment needs nothing in this
      repository, and `cd.yml` stays out of it)
- [x] `vercel.json`'s headers and caching are live, checked against the
      deployed response rather than the file
- [x] The page verified **in a browser on the deployed URL**: six run tabs, the
      four figures per run, the results table, the gap cards, the review queue
      and its download, no console errors, both colour schemes
- [x] `.vercel/` gitignored, and `git status` clean after a deploy - no project
      id, no token, no `package.json`
- [x] The URL recorded in `README.md` and `docs/ci-cd.md`, with the one line
      saying the page replays recorded runs and that live interpretation is the
      local stack
- [x] `uv run pytest`, `ruff`, `mypy`, `validate_tickets.py` green

## Notes / handoff
GE-0054 left this as the one account action in the program. ADR 0004 is the
decision; GE-0053 exports the bundle; GE-0054 built the page and verified it at
`127.0.0.1:8099`. Nothing here changes what is served - it serves it.

**The README line is deliberately narrow.** GE-0025 owns the README's results
table, citations and reproduction command; this ticket adds the link and the
caveat and stops there, so the two tickets do not fight over the same file.

---

## Done 2026-11-27

**The site is live at <https://ground-eyes.vercel.app>**, project
`steven-rhl/ground-eyes` on the free Hobby tier. Root Directory `apps/web`,
framework `null`, no build command, no install command, no output directory -
Vercel serves the files and builds nothing, which is what keeping
`package.json` out of `apps/web/` was for (GE-0054).

**Deployed by Vercel's Git integration, not by CI.** The repository is
connected as `github/StevenRHL/ground-eyes` with `main` as the production
branch, so a merge redeploys and a pull request gets a preview URL. `cd.yml` is
untouched and its `deploy` job stays the no-op ADR 0004 describes. The only
change this ticket makes to the repository besides documentation is one
`.gitignore` entry.

**Verified against the deployed response, not the committed file.** All three
`vercel.json` rules are live: `x-content-type-options: nosniff` and
`referrer-policy: strict-origin-when-cross-origin` on the page,
`max-age=300, stale-while-revalidate=86400` on `/data/`, and
`max-age=300, must-revalidate` on the CSS and JS. All **32** files under
`apps/web/data/` answer 200.

**And driven in a browser, because a static page's failure mode is a `fetch`
that did not happen.** Six run tabs, tab switching between a real window and
the synthetic one, the strip with its fitted sinusoids and the tadpole plot
drawing over real 16A, the results table at 18 rows, and the review queue:
clicking `accept` on the least-confident pick moved the button to its decided
state and the download label to "Download 1 decision(s) (.jsonl)". The only
console error on the page comes from a browser extension's `content.js`, not
from `app.js`.

**The phone check GE-0054 could not do, done.** At a 500 px viewport
`document.documentElement.scrollWidth` equals `clientWidth` - no page-level
horizontal scroll - with 4 images on the page and **0** broken
(`naturalWidth === 0`). The wide tables clip inside their own `.scroll` box, as
designed. Both colour schemes were verified by GE-0054 against this same CSS;
the deployed CSS is the committed file byte for byte, so that check was not
repeated here.

### Gotchas for the next person

- **`vercel link` writes `apps/web/.vercel/project.json`** (project and org id)
  and drops an `apps/web/.gitignore` containing `.vercel`. The root
  `.gitignore` now covers `.vercel/` for the whole tree, so that second file was
  removed rather than committed - `apps/web/` stays the four files plus `data/`.
  Re-running `vercel link` will recreate it; delete it again.
- **`vercel link` and `vercel git connect` both need `--scope steven-rhl`** on
  this account, and `git connect` needs the repository URL spelled out
  (`vercel git connect https://github.com/StevenRHL/ground-eyes --cwd apps/web`)
  because `--cwd apps/web` makes it look for a `.git` directory that is two
  levels up.
- **Set the root directory before connecting Git.** The CLI has no flag for it;
  it is `PATCH /v9/projects/{id}` with `{"rootDirectory": "apps/web"}`. Connect
  first and the next push builds the repository root, finds a Python monorepo
  and fails.
- **The canonical domain is not an alias on the first CLI deploy.** `vercel
  inspect` showed no aliases while `GET /v9/projects/{id}/domains` already had
  `ground-eyes.vercel.app` verified. Ask the domains endpoint, not `inspect`.
- **Preview deployments are not public, production is.** The Git integration
  gave this ticket's own pull request a preview at
  `ground-eyes-git-ge-0055-deploy-the-demo-steven-rhl.vercel.app`, and it answers
  **302** to an unauthenticated request - Vercel's deployment protection is on by
  default for previews. `ground-eyes.vercel.app` answers 200 with no credentials.
  That is the right way round (a preview is a draft), but do not hand a preview
  URL to anyone outside the account expecting them to see it.
- The CLI token lives in
  `~/Library/Application Support/com.vercel.cli/auth.json`. It is on the laptop
  only and nothing in this repository reads it.
