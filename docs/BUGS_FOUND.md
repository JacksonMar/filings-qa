# Bugs found by the evaluation suite

Real defects the eval suite found in the bot, and how each was fixed.
Logged from Phase 2 onward.

## Bot defects

Found with the retrieval-only eval (`filingsqa eval run --retrieval-only`) on golden_v1; the
generator has not been run yet (no API key in the development environment).

| ID | Category | Symptom | Detected by | Root cause | Fix | Regression test |
|----|----------|---------|-------------|------------|-----|-----------------|
| BUG-5 | retrieval | The same question got a different top-8 context from call to call: two identical full eval runs differed on 111 of 214 items; eval scores drifted between runs (context_has_numbers 0.56 vs 0.55) | Comparing the retrieved chunk IDs of two identical retrieval-only runs | Qdrant's built-in RRF returned many equal scores (e.g. 0.5, 0.5, 0.25, 0.25) and ordered ties differently per call | RRF computed in our code with the standard k=60 and an explicit tie-break (fused score, best rank, chunk_id); dense search exact (4k vectors). Before -> after: 111 -> 0 differing items between runs; context_has_numbers at k=8 0.55 -> 0.61 | `test_rrf_ties_are_broken_deterministically`, `test_repeated_identical_queries_return_identical_results` (integration) |

### How to log a bot defect
1. Find it in `report.md` of an eval run (failures section, unit mix-ups, gate failures).
2. Confirm it is not a dataset or ingestion problem: `filingsqa dataset validate` is clean for the
   item and `context_has_numbers` / `recall_at_k` show whether retrieval found the evidence.
3. Classify the root cause: retrieval, prompt, parsing/chunking, metadata, or model behavior.
4. Fix it, add a regression test (unit test or golden item), re-run the affected category, and
   record before -> after scores in the table above.

## Ingestion defects found on real data

| ID | Symptom | Detected by | Root cause | Fix | Regression test |
|----|---------|-------------|------------|-----|-----------------|
| BUG-1 | Ingestion of MSFT 10-Q `0001193125-26-191507` stopped: DEI `DocumentType` read as `'10- Q'` | Fail-loudly consistency check in `build_filing_meta` (DEI form vs manifest form) | The filing writes the value as `<span>10-</span><span>Q</span>`; `get_text(" ")` put a space between every pair of elements, unlike a browser, which joins inline elements. The same function was used for table cells | `_rendered_text()`: inline children joined as-is, block children and `<br>` separated by a space; used for DEI facts and table cells | `test_dei_value_split_across_inline_spans`, `test_table_cell_inline_spans_are_not_split`, `test_table_cell_block_children_stay_separated` |

| BUG-2 | MSFT MD&A cut to 18 chunks; "Item 6 [Reserved]" held 30 chunks of MD&A text; `part1_item_2` of both 10-Qs 2-7x smaller than edgartools' | Differential test vs edgartools on real filings | MSFT repeats "Item 7" as a running page header on every page. Each header was a heading candidate, and "largest following span" picked a mid-MD&A header, so the real start fell into Item 6 | Consecutive candidates for the same Item collapse into the first one (`_collapse_runs`) | `test_running_page_headers_do_not_split_a_section` |
| BUG-3 | Last Item (10-K Item 16, 10-Q Part II Item 6) 40-80x larger than edgartools' in every filing | Differential test vs edgartools | Signatures and power-of-attorney pages were glued onto the last Item | `SIGNATURES` heading starts its own `signatures` section | `test_signatures_block_is_its_own_section` |
| BUG-4 | JPM 10-K: Items 7 and 8 one chunk each, 823 chunks in Item 15; JPM 10-Qs: no Part I Items 1-2 at all | Differential test vs edgartools | JPM places the formal Form 10-K/10-Q items first and the real MD&A and statements later in an annual-report layout linked from the table of contents; heading detection cannot see that | Hybrid resolver (ADR-027): if core sections disagree with edgartools, section boundaries come from edgartools, anchored onto our blocks | `tests/unit/test_oracle_sections.py` |

## Defects in the eval suite itself

Found while building the suite. Logged because a wrong eval produces false bug reports.

| ID | Symptom | Detected by | Root cause | Fix | Regression test |
|----|---------|-------------|------------|-----|-----------------|
| EV-1 | A hand-written injection item reused a qualitative item's question verbatim | `dataset check-handwritten` (duplicate-question check) | Copy-paste when writing adversarial items | Reworded the injection question | `check_dataset` duplicate check (`test_duplicate_question_is_an_error`) |
| EV-2 | `hallucination_free` was 0.0 while DeepEval marked the case as passed | Probing DeepEval with a scripted fake judge | DeepEval 4.x flipped `HallucinationMetric` to higher-is-better; our code inverted the score and used a max-style threshold (0.3) | Removed inversion, threshold 0.7 as a minimum | `test_hallucination_direction_is_higher_is_better` |
| EV-3 | 4 hand-written key facts not found in the filings (MSFT "Amazon"/"Google" competitors, Tesla "Autopilot" risk, NVIDIA fiscal-year wording) | `dataset validate` key-fact check against the real chunks | Items written from prior knowledge: the FY2026 MSFT 10-K no longer names competitors; Tesla discusses Autopilot only in legal proceedings; NVIDIA's accounting policies sit under Item 15 | Rewrote two questions from the actual filing text, fixed NVIDIA's expected sections (before building golden_v1) | `dataset validate` (0 errors, 0 key-fact warnings) |
| EV-4 | The CI smoke subset of golden_v1 contained no prompt-injection item, so the `forbidden_phrases` gate would always be "skipped" | Inspecting the smoke subset after the first real build | Hash order within a category: rare subcategories could be left out entirely | Smoke sampling is round-robin over subcategories within each category | `test_smoke_subset_covers_every_subcategory_when_quota_allows` |
| EV-5 | `recall_at_k` was 0.99-1.00 on numeric and qualitative items while the right number was missing from the context for a third of numeric items | First retrieval-only run: comparing `recall_at_k` with `context_has_numbers` | Section-level relevance is too coarse: a 10-K Item 8 or Item 15 has 100+ chunks, so "any chunk of the right section" is almost always retrieved | Documented; for numeric items `context_has_numbers` (chunk-level: the expected value is in the retrieved text) is the retrieval metric to gate on | Discussed in ADR-028 |
| EV-6 | 10 hand-written qualitative items had one or two generic single-word key facts ("AI", "capital", "customers", "cybersecurity"); `qual-jpm-cybersecurity` expected Item 1C, which only cross-references MD&A | Preparing the human verification sheet (real quotes per key fact) | Key facts written from memory before the corpus existed; generic words appear in any answer on the topic, so they cannot tell a good answer from a bad one | 8 items got specific verbatim facts (e.g. "Basel III", "Stress Capital Buffer", "Secure Future Initiative", "41%"); JPM cybersecurity also accepts MD&A. Pending human verification, then golden_v2 | Dataset QA on the draft build: 0 errors, all key facts found in the expected sections |
| EV-7 | After ADR-030 rejected two-line captions, `filingsqa ingest` (and `make ingest`) still defaulted to `--caption-blocks 2`, i.e. would rebuild the rejected, worse variant | Noticed while adding options for the next chunking experiment | The revert changed `ChunkingConfig` but the scripted edit of the CLI default did not match its formatted text, and nothing checked the CLI against the library default. The committed index and snapshot were unaffected (built before, verified byte-identical) | CLI option defaults are read from `ChunkingConfig` | `test_cli_ingest_defaults_match_chunking_config` |
