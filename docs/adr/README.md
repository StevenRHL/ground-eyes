# Architecture decision records

An ADR records one significant, hard-to-reverse decision: the context it was
made in, the decision itself, its consequences, and the alternatives that were
considered. Code shows *what*; ADRs preserve *why*.

## Index

| ADR | Title | Status |
|---|---|---|
| [0001](0001-monorepo.md) | Monorepo with a single contract boundary | Accepted |
| [0002](0002-data-out-of-git.md) | Raw data and model weights stay out of git | Accepted |
| [0003](0003-calibrate-the-generator.md) | The generator is fitted to real FMI, not just physically plausible | Proposed |
| [0004](0004-static-vercel-demo.md) | The public demo is static files on Vercel, not a hosted service | Accepted |
| [0005](0005-correlated-noise-model.md) | The generator's background texture is one power-law field, not a sum of upsampled octaves | Proposed |

## Adding an ADR

1. Copy the section structure of an existing ADR: **Status**, **Context**,
   **Decision**, **Consequences**, **Alternatives considered**.
2. Number it sequentially: `NNNN-short-name.md`.
3. Status is one of `Proposed`, `Accepted`, `Superseded by NNNN`.
   Never delete a superseded ADR; mark it and link forward.
4. Add it to the index above, open a ticket/PR as usual; the decision is made
   when the PR merges on a green `checks` run. No approval stands between the
   two (GE-0046).

Changes to `libs/contract` always need an ADR first (MVP.md section 11).
