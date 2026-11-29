# CI/CD

| Workflow | Trigger | Jobs | Cost |
|----------|---------|------|------|
| `ci.yml` | every PR, push to `main` | `lint-and-test` (ruff, actionlint, mypy, unit tests, hand-written dataset schema), `integration` (real Qdrant, fake embedders), `changes` (path filter), `eval-smoke` | smoke: ~20 Haiku calls when relevant paths change |
| `eval-full.yml` | manual (nightly schedule off until data is committed) | ingest pinned filings → dataset QA → full eval with LLM judge → report artifact | full dataset × (Haiku + Sonnet judge) |

## eval-smoke (quality gates on PRs)

Two gates in one job (ADR-031):
1. **Retrieval smoke** - always (no secret needed): the ~21 smoke items through filters + hybrid
   search only, gated on `context_has_numbers` and `mrr` (`smoke` profile).
2. **Generation smoke** - only when the `ANTHROPIC_API_KEY` secret exists: the same items through
   the real generator, deterministic metrics.

Qdrant runs via `docker run` with its storage in `.cache/qdrant`, restored from the Actions cache
together with the embedding models. The snapshot is indexed only on a cache miss (snapshot,
`uv.lock`, indexing code or Qdrant version changed); a cache hit saves ~8 minutes.

The original description of the generation gate:
Runs only if the PR touches `src/` (code and prompts), `eval/datasets/`, `eval/snapshots/`,
`eval/thresholds.yaml`, `pyproject.toml`, `uv.lock` or the workflows themselves. It indexes the committed chunk snapshot
(`eval/snapshots/smoke_chunks.jsonl.gz`, no SEC access), asks the ~20 stratified smoke items with
the real generator (LLM cache off), computes deterministic metrics only and fails on the `smoke`
thresholds. The report is in the job summary and as an artifact.

Without the dataset/snapshot the whole job is skipped with a warning; without
`ANTHROPIC_API_KEY` (or on PRs from forks, which get no secrets) only the generation gate is
skipped, with a notice.

## eval-full (manual; nightly later)
Runs only on manual dispatch for now: the nightly schedule is commented out in the workflow until
the manifest and golden dataset are committed, so it does not burn CI minutes failing its
prerequisites check. Downloads the pinned filings (cached by manifest hash), indexes the full corpus, runs
`dataset validate` (including answerability) and the full eval with the LLM judge. Fails when a
`full` threshold fails, so a red nightly run means a quality regression. LLM responses are cached
between nightly runs; the cache key includes model, effort and prompt, so only changed requests
cost tokens. Manual runs can disable the judge or pick one category.

## Setup checklist
1. Repository secrets: `ANTHROPIC_API_KEY`, `SEC_USER_AGENT` (e.g. `FilingsQA you@example.com`).
2. Commit `data/manifest/filings.json` (`make manifest`), `eval/datasets/golden_vN.jsonl` +
   `.meta.json` (`make dataset`), and `eval/snapshots/smoke_chunks.jsonl.gz` (`make snapshot`).
3. Branch protection on `main`: require `lint-and-test`, `integration` and `eval-smoke`.
   A path-filtered-out `eval-smoke` shows as *skipped*, which GitHub treats as passing.
