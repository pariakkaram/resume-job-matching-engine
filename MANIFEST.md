# Manifest

Every file in the repository and its status (spec §0.2, §19):

| Status | Meaning |
|---|---|
| `planned` | not written yet |
| `implemented` | written but not executed or tested |
| `tested` | executed or covered by passing tests |
| `blocked` | cannot proceed (reason given) |

Last updated: **Phase 9 (final audit and delivery)** (2026-11-29). Test run: `pytest` gives **277 passed, 0 skipped**, including every integration test on the real data, MiniLM, the real cross-encoder and the real System D with the Colab-trained model (Python 3.11.9, Windows, CPU).

Phase 9 status: the final audit is in `docs/FINAL_AUDIT.md`. Every spec requirement is implemented. The **primary evaluation is open**: the blind labelling pool was exported on the full data (1,076 pairs, 40 test resumes) but has not been graded. Code licence: MIT (D99). Dataset licences were verified from Kaggle's API (Resume CC0 1.0, LinkedIn CC BY-SA 4.0). Phase 9 also added `scipy` to `pyproject.toml`, `tests/test_docs.py` and two real screenshots.

Phase 8 execution status: the **full CLI chain ran end to end on the smoke subset** in one command (`scripts/smoke_pipeline.py`, CPU, about 2.5 min): all 12 steps from raw-file validation to the app check passed, rebuilding every smoke artifact (`results/smoke_pipeline/20261129-095819/`, logs contain no resume text). It found one integration bug, fixed: on Windows, scripts crashed printing `−`/`→` when their output was piped (D95). On the full data, `launch_demo.py --check` answered with all four systems (System D 1,311 ms, no fallback), and the real-data integration tests are part of the test run. `prepare_data` on the full raw data could **not** run (no `job_skills.csv` on this laptop, D86); the smoke subset was built without it. `notebooks/colab_full_pipeline.ipynb` **ran end to end on Colab in smoke mode** (2026-11-29, commit `7fa3455`, `SMOKE_TEST = True`, from the raw files on Drive): evaluation and ablation reports were written for all four systems and both arms (no N/A), and the export zip was written (168 MB, 60 files). The full-data mode of this notebook has not been run; its training steps are the ones `colab_train.ipynb` ran.

Phase 7 execution status: the Gradio app **ran on the full data** in a browser (`scripts/launch_demo.py --preload`, CPU, every system loaded). The synthetic demo resume returned a top 10 with skill evidence from the fine-tuned bi-encoder (49 ms) and from System D (1,372 ms, no fallback), the stage-1 table showed with the toggle on, and an empty box gave a message instead of results. The server log contained no resume text.

Full training status: **both bi-encoder runs trained on a Colab T4** (2026-11-29, notebook at commit `cba7a72`): 435 steps (1 epoch) each; `biencoder_hard` best val NDCG@10 0.7622 (549 s), `biencoder_random` 0.7576 (525 s); best checkpoint = the last one (step 435) for both. The notebook used the uploaded `data/processed/` and passed the labels-v1 freeze check on the loaded corpus. Its System D test ran and passed on Colab. The export zip was installed into `artifacts/` on the laptop; Colab's negatives are row-for-row identical to the ones mined on the laptop.

Phase 6 execution status: every Phase 6 script **ran end to end on the smoke data** with all four systems and both ablation arms (smoke models retrained on CPU for this). The labelling export → import → manual-judgment evaluation round trip was checked on the smoke pool with stand-in grades taken from the weak labels (deleted afterwards; no manual judgments exist yet). On the **full data**, the weak-label (secondary) evaluation **ran for all four systems on all 484 test resumes** (`results/evaluation/20261129-all-systems-weak/`, CPU, no fallback queries) and the **ablation ran for both arms** (`results/evaluation/20261129-ablation/`; the random arm's index was built on CPU). Results and their reading are in the README and D87. The primary (manual) evaluation is next: all four systems are built, so the labelling pool can be exported.

Environment note (this checkout, 2026-11-28): `data/raw/linkedin/job_skills.csv` is not available on this laptop, so `prepare_data.py` cannot rebuild the full corpus here. `data/processed/` was restored from the Drive backup of the previous checkout and verified against `FROZEN.json` (corpus `31b06e0e…`, 10,000 jobs, splits 1,740/194/484). The BM25 and pretrained indexes and both negatives files were rebuilt from it; the negatives reproduce the recorded counts exactly (hard: 13,576 BM25 + 344 `random_fallback`). The smoke corpus (`data/processed_smoke/`) was rebuilt without function codes, which only affects smoke runs.

Colab notebook status: `notebooks/colab_train.ipynb` is written but **not executed** (it needs Colab and Drive). Checked locally only: every code cell parses, the torch line is removed from the requirements, and the System D step stops when that test is skipped (verified on this laptop, where it skips).

Phase 5 execution status: System D (top 50 → cross-encoder → top 10) **ran end to end on the smoke data** (CPU; a smoke model was retrained for this and deleted again afterwards). The real cross-encoder was downloaded and tested. On the full data, Systems A and B were queried with the existing indexes; Systems C and D are blocked until full training runs on Colab. Phase 5 review (2026-10-26): approved; D66–D71 accepted.

Phase 4 execution status: negatives **mined on the full data** (CPU); bi-encoder training **smoke-tested only** (CPU, MiniLM, 1 epoch on the 48-resume subset, both runs). Full training has **not run yet** (planned on a Colab T4). Phase 4 review (2026-10-26): D58–D65 accepted, `hard.top_k` kept at 100, cross-encoder fine-tuning stays off. The smoke models (`artifacts/models_smoke/`) were deleted afterwards to free space.

## Frozen corpus and labels: `labels-v1` (frozen 2026-10-26)

Recorded in `data/labels/FROZEN.json`. `prepare_data.py` (and the Phase 4+ training scripts) stop if
either value changes, unless run with `--unfreeze`; see `CLAUDE.md` for the approval rule.

| Item | Value |
|---|---|
| Corpus fingerprint (10,000 jobs) | `31b06e0e7ab1bc1150664e043f6e96ed23a4ce0dba1c7e083b4e3417553aefc3` |
| `configs/labels.yaml` sha256 (LF-normalised) | `0c49250c1c46fa10e366bb69954dd65a46e7e1089c7dd059d9dc5352816150f5` |

## Root

| File | Status | Phase | Notes |
|---|---|---|---|
| `PROJECT_SPEC.md` | provided | – | Source of truth (written by the user) |
| `CLAUDE.md` | implemented | 3 | Working rules, including the approval rule for labels/sampler/corpus changes |
| `MANIFEST.md` | implemented | 2 | This file; updated every phase |
| `README.md` | tested | 2 → 9 | Full 24-section README (spec §16) with Mermaid diagram, measured weak-label results, real screenshots; sections, links and commands checked by `tests/test_docs.py` |
| `LICENSE` | implemented | 9 | MIT for the code only; lists the data and model licences it does not cover (D99) |
| `docs/FINAL_AUDIT.md` | done | 9 | Requirement-to-implementation table (R1–R30), spec §20 acceptance criteria, execution status, Phase 9 consistency checks |
| `docs/images/app_home.png`, `docs/images/app_results.png` | done | 9 | Real captures with headless Edge: the live app, and a System D answer for the synthetic demo resume rendered by `render_html` (D100) |
| `.gitignore` | tested | 2 | Checked with `git check-ignore`: raw data, processed data, artifacts, results, secrets |
| `.env.example` | planned (optional) | – | Only needed for the optional LLM-assisted labelling, which is not implemented (D84); the core needs no keys |
| `requirements.txt` | tested | 2 | Exact versions installed in `.venv` and used for the test run; torch comes from the CPU index |
| `pyproject.toml` | tested | 2 → 9 | Metadata validated by a dry-run editable install; pytest config (markers, paths) used by the test run. Phase 9: `scipy` added to the ranges, `license = "MIT"` (setuptools ≥ 77) |

## Configs

| File | Status | Phase | Notes |
|---|---|---|---|
| `configs/data.yaml` | tested | 2 → 3 | Used by the full and smoke runs of `prepare_data.py`. Smoke output goes to `data/processed_smoke/` |
| `configs/labels.yaml` | tested, **approved 2026-10-26** | 2 → 3 | Version 3: 41 job families, 24-category mapping (AGRICULTURE excluded). Review changes D47–D55. Smoke override: support threshold 1 |
| `configs/skills.yaml` | implemented | 2 → 7 | 185 skills with aliases and matching rules; used by `SkillMatcher` (Phase 7) |
| `configs/training.yaml` | tested | 2 → 4 | Used by the full mining run and both smoke training runs. Phase 4 added `validation`, `trainer.eval_on_start`, and smoke output folders with a 1-epoch smoke run (D64) |
| `configs/retrieval.yaml` | tested | 2 → 5 | Used to build the BM25, pretrained and (smoke) fine-tuned indexes. Smoke indexes go to `artifacts/indexes_smoke/`; smoke System C loads `models_smoke/biencoder_hard/final` |
| `configs/evaluation.yaml` | tested | 2 → 6 | Used by every Phase 6 run. Phase 6 added `labeling.resumes_file` and smoke output folders (`labels_smoke/`, `results/evaluation_smoke/`) |

## Documentation

| File | Status | Phase | Notes |
|---|---|---|---|
| `docs/PHASE1_AUDIT.md` | done | 1 | Requirements checklist, data findings, risks |
| `docs/ARCHITECTURE.md` | implemented | 2 → 8 | Module contracts, schemas, protocols, artifact layout. Updated for Phase 4 (training modules, pair-file columns, model/negatives layout, ablation must report the fallback count), Phase 5 (re-ranker, pipeline API, `fallback_reason`) and Phase 6 (evaluation API, labelling files, report outputs) and Phase 7 (explainability and app API) |
| `docs/DECISIONS.md` | implemented | 2 → 9 | D1–D17, D47–D57, D58–D65 (Phase 4) and D66–D71 (Phase 5) accepted; D18–D46, D72–D75 (Colab notebook) D76–D88 (Phase 6), D89–D94 (Phase 7), D95–D98 (Phase 8) and D99–D100 (Phase 9) proposed |
| `docs/LABEL_MAPPING_REVIEW.md` | tested | 2 → 3 | Regenerated for labels.yaml v3 by `scripts/review_label_mapping.py` |
| `data/README.md` | implemented | 3 → 9 | Sources, versions, licences (verified 2026-11-29: CC0 1.0 and CC BY-SA 4.0), processing steps, measured statistics, privacy |

## Source (`src/`)

| File | Status | Phase | Notes |
|---|---|---|---|
| `src/__init__.py` | implemented | 2 | Package marker and version |
| `src/errors.py` | tested | 3 | *Not in the spec tree* (D39). Shared exception types |
| `src/config.py` | tested | 2 | YAML loading, smoke overrides, storage roots (`tests/test_config.py`) |
| `src/data/__init__.py` | implemented | 2 | |
| `src/data/label_rules.py` | tested | 2 | *Not in the spec tree* (D32). Pure family assignment and grading (`tests/test_labels.py`) |
| `src/data/ingest.py` | tested | 3 | Column mapping, prefixed IDs, lookups, malformed-line reporting (`test_data_validation.py`) |
| `src/data/validate.py` | tested | 3 | Raw and processed validation reports |
| `src/data/preprocess.py` | tested | 3 | Cleaning, HTML stripping, dedup, near-dup audit, stable hash-priority sampling (D53), templates (`test_preprocessing.py`) |
| `src/data/build_labels.py` | tested | 3 | Category × job labels, min-support exclusion, seeded positive pairs (train only) |
| `src/data/prepare.py` | tested | 3 | *Not in the spec tree* (D39). Orchestrates steps 1–4 with skip-if-current and a manifest |
| `src/data/freeze.py` | tested | 3 | *Not in the spec tree* (D56). FROZEN.json read/write and `check_frozen` |
| `src/data/split.py` | tested | 3 | Stratified, group-aware split plus isolation checks (`test_data_splits.py`) |
| `src/retrieval/__init__.py` | implemented | 3 | |
| `src/retrieval/types.py` | tested | 3 → 5 | *Not in the spec tree* (D39). `ScoredJob`, `RankedJob`, `SearchResult` (Phase 5 added the optional `fallback_reason`) |
| `src/retrieval/bm25.py` | tested | 3 | System A. Scores match `rank_bm25` exactly; npz/JSON index (D35–D37) |
| `src/retrieval/biencoder.py` | tested | 3 | SentenceTransformer wrapper giving unit float32 vectors and a weight fingerprint |
| `src/retrieval/faiss_index.py` | tested | 3 | IndexFlatIP with ID map and metadata; verified on load |
| `src/retrieval/pipeline.py` | tested | 3 → 5 | All four systems. System D re-ranks System C's top 50 (D67) with visible fallback (D68), validates every ranking (D69), portable fine-tuned index metadata and training-run check (D70) |
| `src/retrieval/reranker.py` | tested | 5 | Cross-encoder with forced raw logits (D66), stable tie order, unavailable-model reporting. Tested with a fake and with the real `ms-marco-MiniLM-L-6-v2` |
| `src/training/__init__.py` | implemented | 4 | |
| `src/training/pairs.py` | tested | 4 | *Not in the spec tree* (D65). Run configs, training data, positive pairs and their validation, negative eligibility with duplicate groups (D59) |
| `src/training/mine_hard_negatives.py` | tested | 4 | Random and BM25 negatives, training resumes only, persisted with fingerprints. Ran on the full data in about 30 s (CPU). Hard set: 13,576 BM25 + 344 `random_fallback` pairs (2.5%, 43 resumes, mostly ACCOUNTANT; accepted, D60) |
| `src/training/losses.py` | tested | 4 | *Not in the spec tree* (D65). MNRL with in-batch false-negative masking (D24, D58) |
| `src/training/validation.py` | tested | 4 | *Not in the spec tree* (D65). Weak-label NDCG@10 on validation resumes for checkpoint selection (D61) |
| `src/training/train_biencoder.py` | tested | 4 | SentenceTransformerTrainer run: checkpoints, best model, config export, resume (skips incomplete checkpoints, D73), freeze check. Smoke-tested on CPU with MiniLM; full training not run yet |
| `src/training/train_cross_encoder.py` | not implemented (optional) | – | Optional experiment; kept off by the user's decision of 2026-10-26 (`cross_encoder.finetune: false`) |
| `src/evaluation/__init__.py` | implemented | 4 → 6 | |
| `src/evaluation/metrics.py` | tested | 4 → 6 | NDCG@k (both gains), reciprocal rank (threshold, cutoff), recall@k (None when undefined), judged@k; hand-computed tests |
| `src/evaluation/evaluate.py` | tested | 6 | Test resumes only; weak or manual judgments; seeded stratified sampling; per-query metrics incl. the recall ceiling (D77); unbuilt systems reported as `not_run` (D80). Ran on the full data (A, B) and the smoke data (all four) |
| `src/evaluation/latency.py` | tested | 6 | Warm-up then timed passes on the evaluation queries; per-stage mean/median/p95 (D78) |
| `src/evaluation/ablation.py` | tested | 6 | Each training run evaluated as a System-C retriever with its own index (D83); the table reports negative sources incl. the 344 `random_fallback` pairs, best val NDCG@10 and the paired hard − random difference. Ran on smoke (both arms) and the full data (arms not run yet) |
| `src/evaluation/labeling.py` | tested | 6 | Blind pooled export (pool, resume texts, key, meta, instructions) and validated import into `manual_judgments.csv` (D82). Round trip checked on the smoke pool |
| `src/evaluation/reports.py` | tested | 6 | Metrics/per-query/latency/bootstrap CSVs, Markdown tables (N/A for systems not run), plots, config.json, auto report; paired bootstrap (D79) |
| `src/explainability/__init__.py` | implemented | 7 | |
| `src/explainability/skills.py` | tested | 7 | `SkillMatcher`: one regex per case mode over `skills.yaml`, NFKC + separator folding, longest match wins, short terms case-sensitive; vocabulary errors raise `ConfigError` (D89). About 12 ms per job text |
| `src/explainability/match_evidence.py` | tested | 7 | `MatchEvidence` and `explain`: matched/missing skills, skill overlap (D90), score names, plain-language explanation, snippet; fallback labelled |
| `src/app/__init__.py` | implemented | 7 | |
| `src/app/gradio_app.py` | tested | 7 | `MatchingService` (lazy cached pipelines, D91), pure `predict`, escaped `render_html`, `build_app`; synthetic demo resume (D93). Checked in a browser on the full data |
| `src/utils/__init__.py` | implemented | 3 | |
| `src/utils/logging_utils.py` | tested | 3 → 8 | Logger setup; `describe_text` (never logs content). Phase 8: `use_utf8_console`, called by every script (D95) |
| `src/utils/reproducibility.py` | tested | 3 | Seeds, atomic writes, fingerprints, environment info |

## Scripts

| File | Status | Phase | Notes |
|---|---|---|---|
| `scripts/review_label_mapping.py` | tested | 2 | *Not in the spec tree* (D32). Ran on the real data in about 10 s |
| `scripts/prepare_data.py` | tested | 3 | CLI steps 1–4. Ran on the full data (about 1.5 min) and in smoke mode; `--validate-only`, `--force`, `--unfreeze`, skip-if-current. Exits 3 on a freeze mismatch (verified) |
| `scripts/freeze_corpus.py` | tested | 3 | *Not in the spec tree* (D56). Wrote `FROZEN.json` for labels-v1; refuses to overwrite without `--replace` |
| `scripts/build_index.py` | tested | 3 → 5 | Built the BM25 index (10,000 jobs, 85,375 terms) and the pretrained index (10,000 × 384, 525 s CPU encode). Built the smoke fine-tuned index (200 × 384) in Phase 5. The full `finetuned` index waits for Colab training |
| `scripts/train.py` | tested | 4 | CLI steps 7–8: `--mine-only`, `--run <name>\|all`, `--smoke-test`, `--force`, `--unfreeze` (exit 3 on a freeze mismatch). Ran `--mine-only --run all` on the full data and `--smoke-test --run all` (both runs, 1 epoch each, about 40 s each on CPU) |
| `scripts/search.py` | tested | 5 | *Not in the spec tree* (D71). CLI step 10 for single queries: any system, `--demo` / `--resume-file`, `--show-stages`, FALLBACK notice. Ran System D on the smoke data and Systems A and B on the full data |
| `scripts/create_labeling_pool.py` | tested | 6 | CLI step 11: export (`--allow-missing`, `--force`) and `--import <file> --judge <name>`. Ran in smoke mode (export + import) |
| `scripts/evaluate.py` | tested | 6 | CLI steps 10, 12, 14: `--judgments weak\|manual`, `--systems`, `--max-resumes`, `--run-id`, `--smoke-test`, `--unfreeze`. Ran on the full data and in smoke mode |
| `scripts/run_ablation.py` | tested | 6 | CLI step 13; builds missing arm indexes unless `--no-build`. Ran on the full data and in smoke mode |
| `scripts/launch_demo.py` | tested | 7 → 8 | CLI step 15. `--host/--port/--share/--default-system/--preload/--smoke-test`; one request at a time; analytics and flagging off (D92). Phase 8: `--check` answers the demo resume with every system and exits (ran on smoke and full data) |
| `scripts/smoke_pipeline.py` | tested | 8 | *Not in the spec tree.* Runs CLI steps 1–15 in order with `--smoke-test` (`--reuse`, `--from`, `--only`), one subprocess per step, logs to `results/smoke_pipeline/<run_id>/`, stops at the first failure; also fails on a System D fallback or a not-run system (D95) |

## Tests

| File | Status | Phase | Notes |
|---|---|---|---|
| `tests/__init__.py` | implemented | 2 | |
| `tests/conftest.py` | tested | 2 → 5 | Synthetic labels config, synthetic raw dataset files with deliberate defects, fake encoder; Phase 4: a hand-built training world and a tiny local BERT (no download); Phase 5: a fake cross-encoder |
| `tests/test_config.py` | tested | 2 → 4 | *Not in the spec tree* (D32). 9 tests; the smoke check now asserts the 1-epoch smoke run and separate smoke outputs (D64) |
| `tests/test_labels.py` | tested | 2 → 3 | 72 tests: grading rules, config validation, known titles, approved mapping changes, label building, min support, positive pairs (train only) |
| `tests/test_data_validation.py` | tested | 3 | 11 tests: ingestion, malformed lines, missing data and schema errors, validation reports |
| `tests/test_preprocessing.py` | tested | 3 | 11 tests, including sampler stability under a mapping change |
| `tests/test_data_splits.py` | tested | 3 | 8 tests, including an integration test on the real splits |
| `tests/test_bm25.py` | tested | 3 | 7 tests, including exact equality with `rank_bm25` |
| `tests/test_faiss_index.py` | tested | 3 | 8 tests: normalisation, cosine, ID map, persistence, mismatch and missing files |
| `tests/test_hard_negatives.py` | tested | 4 | 18 tests: every exclusion rule (positives, grade 1, uncertain, low confidence, near-duplicate and identical-text groups), BM25 band and ranks, fallback, seeding, refusal of val/test resumes, only training resumes queried, persistence/reuse; 2 integration tests on the real negatives |
| `tests/test_metrics.py` | tested | 4 → 6 | 6 tests: NDCG with both gains, MRR (thresholds, cutoff), recall (incl. undefined), judged@k, all hand-computed |
| `tests/test_training.py` | tested | 4 | *Not in the spec tree* (D65). 13 tests: positive-pair validation, incomplete-checkpoint skipping, val-only evaluator, masked loss (mask, reference value, equality with plain MNRL), dataset and masking tables, end-to-end training with train/val/test isolation, resume and changed-input refusal, freeze enforcement |
| `tests/test_evaluation.py` | tested | 6 | 14 tests: weak evaluation on synthetic data (test resumes only, not-run systems), per-query metrics vs a direct recomputation, recall ceiling, stratified sampling, manual judgments (test-only, provisional, missing file), warm-up/repeat latency, seeded paired bootstrap, report files with N/A cells, ablation (untrained arms, per-arm pipelines, index dirs) |
| `tests/test_labeling.py` | tested | 6 | 9 tests: pool needs every system unless allowed, blind and keyed, test resumes only, deterministic; import validation (grades, edited IDs, unknown/duplicate pairs, train resumes), merge and replace, no overwrite of a graded pool |
| `tests/test_skill_matching.py` | tested | 7 | 23 tests: the documented matching rules (case, boundaries, aliases, longest match, separators, NFKC), spans, vocabulary errors, `case_sensitive`, evidence and explanations (no-skill jobs, BM25, fallback) |
| `tests/test_app.py` | tested | 7 | *Not in the spec tree.* 12 tests: `predict` over the real pipeline on synthetic data (top k with evidence, stage-1 view, empty input, unbuilt/unknown systems, cached pipelines, fallback banner), HTML escaping, demo label, `build_app`, missing processed data |
| `tests/test_pipeline.py` | tested | 3 → 7 | 14 tests: synthetic end-to-end, restart/stale-index handling, empty input; real-data integration for bm25 and pretrained. Phase 5: System D now fails on a missing model before loading the cross-encoder |
| `tests/test_reranker.py` | tested | 5 | *Not in the spec tree* (D71). 12 tests: re-rank order, raw scores and ties; unavailable model; System D vs System C candidates; fallback on load and scoring failures; ID errors never hidden; `fallback: error`; top-k caps; finished-training and fingerprint checks; portable index after moving the artifacts root; ranking validation; real cross-encoder (integration); real System D (integration; uses the configured storage roots, D74; skipped until the full model exists) |
| `tests/test_utils.py` | tested | 3 → 8 | *Not in the spec tree* (D39). 5 tests; Phase 8: UTF-8 console on a cp1252 stream, and every script calls it |
| `tests/test_docs.py` | tested | 9 | *Not in the spec tree.* 7 tests: every `scripts/*.py` flag and `--system` value in README, data/README, ARCHITECTURE and MANIFEST exists; README links resolve; README has sections 1–24 |
| `tests/test_notebooks.py` | tested | 8 | *Not in the spec tree.* 8 tests: notebooks have no outputs and parse; every script and flag they call exists; they never pass `--force`/`--unfreeze`; the smoke pipeline covers CLI steps 1–15 with real flags |
| `tests/test_freeze.py` | tested | 3 | *Not in the spec tree* (D56). 9 tests: FROZEN.json matches labels.yaml and the processed corpus (integration), enforcement in `prepare_data` |

## Notebooks

| File | Status | Phase | Notes |
|---|---|---|---|
| `notebooks/01_data_exploration.ipynb` | not created (optional) | 8 | `data_report.md` and `LABEL_MAPPING_REVIEW.md` cover exploration (D97) |
| `notebooks/02_baseline_retrieval.ipynb` | not created (optional) | 8 | `scripts/search.py` and the evaluation reports cover it (D97) |
| `notebooks/03_biencoder_training.ipynb` | not created (optional) | 8 | Training runs through `scripts/train.py`; both Colab notebooks call it (D97) |
| `notebooks/04_evaluation_and_ablation.ipynb` | not created (optional) | 6 | The scripts are the primary implementation (spec §12); `colab_full_pipeline.ipynb` (Phase 8) will call `evaluate.py` and `run_ablation.py` (D85) |
| `notebooks/colab_train.ipynb` | tested (executed on Colab, 2026-11-29) | 4–5 → 8 | *Not in the spec tree.* Full training on a Colab T4: GPU check, Drive (`MyDrive/rjm/`), clone with optional `GITHUB_TOKEN` secret, venv install that keeps Colab's torch (D72), prepare_data, labels-v1 freeze check, mining, both runs, fine-tuned index, System D demo and test (a skip counts as failure), saved-paths summary, optional export zip. Rerun-safe. Generated as plain-Python cells |
| `notebooks/colab_full_pipeline.ipynb` | tested (executed on Colab in smoke mode, 2026-11-29) | 8 | Spec §14. Reuses `colab_train.ipynb`'s tested cells; adds `SMOKE_TEST` (CPU-friendly), hardware detection (training skipped on CPU for the full data), validation, baseline indexes, evaluation and ablation, optional labelling pool, demo check and optional public link, export zip with results (D96) |

## Data and artifact directories

| Path | Status | Notes |
|---|---|---|
| `data/raw/` | present, git-ignored | This checkout: `resume/Resume.csv` and `linkedin/{job_postings,companies,company_specialities}.csv` (from the user's Drive). `job_skills.csv` is missing, so the full corpus cannot be rebuilt here (see the environment note above) |
| `data/processed/` | restored (git-ignored) | Full run of 2026-10-26, restored from the Drive backup and verified against FROZEN.json; corpus fingerprint `31b06e0e7ab1bc11…` (labels.yaml v3, stable sampler) |
| `data/processed_smoke/` | built (git-ignored) | Smoke run (48 resumes, 200 jobs) |
| `data/labels/.gitkeep` | implemented | Only `manual_judgments.csv` and `FROZEN.json` are committed here |
| `data/labels/FROZEN.json` | implemented | labels-v1 freeze record (committed) |
| `data/labels/manual_judgments.csv` | not created yet | Written by `create_labeling_pool.py --import`; IDs, grades, judge and timestamps only (committed once it exists). The pool files next to it are git-ignored |
| `artifacts/.gitkeep` | implemented | Models, indexes, negatives (git-ignored). Built so far: `indexes/bm25`, `indexes/pretrained`, `negatives/{random,hard}.parquet` (full data, 13,920 rows each), `indexes_smoke/{bm25,pretrained,finetuned}`, `negatives_smoke/*`. `models_smoke/` is absent (retrained for the Phase 5 smoke run, then deleted again); rerun `scripts/train.py --smoke-test` to recreate it (`indexes_smoke/finetuned` needs it before it can be loaded). The cross-encoder lives in the Hugging Face cache, not in `artifacts/`. Nothing under `artifacts/` or `data/` (except the committed `data/labels/` files) is tracked or staged |
| `results/.gitkeep` | implemented | Evaluation outputs (git-ignored). Built: `evaluation/20261129-all-systems-weak/` (all four systems, 484 test resumes, weak labels), `evaluation/20261129-ablation/` (both arms); earlier `20261128-phase6-*` runs (before training) and smoke runs in `evaluation_smoke/` |
