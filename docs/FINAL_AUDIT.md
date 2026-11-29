# Final audit and completion report (Phase 9)

Date: 2026-11-29. This audit checks every requirement from `PROJECT_SPEC.md` against the code, tests and
recorded runs. "Ran" means the step was actually executed and its output inspected; nothing is marked as run
on the strength of code alone.

**Status key**

| Status | Meaning |
|---|---|
| done | Implemented, tested, and executed on the full data |
| done (smoke) | Executed end to end on the smoke subset only |
| open | Implemented but not yet executed, with the reason given |
| not implemented | Optional item, deliberately left out (decision cited) |

## 1. Requirement-to-implementation table

The requirement IDs are the ones defined in `docs/PHASE1_AUDIT.md` §1.

| # | Requirement (spec §) | Implementation | Evidence | Status |
|---|---|---|---|---|
| R1 | Resume ingestion with configurable column mapping (§4.1) | `src/data/ingest.py`, `configs/data.yaml` | `tests/test_data_validation.py` | done |
| R2 | Job ingestion with optional fields (§4.2) | `src/data/ingest.py` (company and function-code lookups) | `tests/test_data_validation.py` | done |
| R3 | Seeded, stratified 5k–10k job sample covering every family (§4.2) | `src/data/preprocess.py: sample_jobs` (10,000 jobs, rare families first, D53) | `tests/test_preprocessing.py`; `data_report.md` | done |
| R4 | Validation, HTML removal, statistics report (§4.3) | `src/data/validate.py`, `preprocess.py` | `tests/test_data_validation.py`, `test_preprocessing.py`; `prepare_data.py --validate-only` ran on the raw files (2026-11-29) | done |
| R5 | Parquet outputs; dataset source, version and licence recorded (§4.3) | `data/processed/*.parquet`; `data/README.md` | Licences read from Kaggle's API on 2026-11-29: Resume CC0 1.0, LinkedIn CC BY-SA 4.0 | done |
| R6 | Stable IDs; canonical fields documented (§4.4) | `make_ids` (source ID, hash fallback); `docs/ARCHITECTURE.md` §3 | `tests/test_data_validation.py` | done |
| R7 | YAML category → family mapping, reviewed (§5) | `configs/labels.yaml` (approved 2026-10-26, frozen as labels-v1) | `docs/LABEL_MAPPING_REVIEW.md`; `tests/test_labels.py`, `test_freeze.py` | done |
| R8 | Weak labels 0/1/2 with source, rule and confidence (§5) | `src/data/build_labels.py`, `label_rules.py` | `tests/test_labels.py` | done |
| R9 | Manual labelling: blind pooled export, validated import (§5) | `src/evaluation/labeling.py`, `scripts/create_labeling_pool.py` | `tests/test_labeling.py`; round trip run on smoke; full pool exported (1,076 pairs, 40 test resumes) | **open**: pool not graded yet, so `manual_judgments.csv` does not exist |
| R10 | Optional LLM-assisted judgments, kept separate (§5) | Not implemented; `llm_assist.enabled: false` | D84 | not implemented (optional) |
| R11 | Resume-level stratified split plus validation subset; seed recorded (§6) | `src/data/split.py` (1,740 / 194 / 484, seed 42) | `tests/test_data_splits.py` (real splits too) | done |
| R12 | Leakage tests: split isolation, training-only mining (§6) | `split.py` isolation checks; `mine_hard_negatives.py` refuses held-out resumes | `tests/test_data_splits.py`, `test_hard_negatives.py`, `test_training.py`, `test_labels.py` | done |
| R13 | Duplicate and near-duplicate audit; policy documented (§6) | Exact dedup; near-duplicate groups (TF-IDF cosine 0.90 / 0.95) kept together in splits and excluded from negatives | `tests/test_preprocessing.py`; `data_report.md`; D59 | done |
| R14 | System A: BM25 over title + description (§8) | `src/retrieval/bm25.py` | `tests/test_bm25.py` (matches `rank_bm25` exactly) | done |
| R15 | System B: pretrained MiniLM, normalised embeddings, `IndexFlatIP` (§7–8) | `biencoder.py`, `faiss_index.py` | `tests/test_faiss_index.py` | done |
| R16 | Index stores embeddings, ID map, model, config and fingerprint; verified on load (§7) | `faiss_index.py`, `pipeline.build_index` | `tests/test_faiss_index.py`, `test_pipeline.py`, `test_reranker.py` (portable index) | done |
| R17 | System C: MNRL fine-tuning with seeds, logs, checkpoints, config export (§8) | `src/training/train_biencoder.py`, `losses.py` (masked MNRL) | `tests/test_training.py`; trained on a Colab T4 (2026-11-29, 435 steps) | done |
| R18 | BM25 hard negatives from training data, with exclusions (§8) | `src/training/mine_hard_negatives.py` | `tests/test_hard_negatives.py` (incl. real negatives); 13,920 pairs, 344 random-filled (D60) | done |
| R19 | System D: top 50 → cross-encoder → top 10, labelled fallback (§7–8) | `src/retrieval/reranker.py`, `pipeline.py` | `tests/test_reranker.py` (incl. real System D); app check 1,311 ms, no fallback | done |
| R20 | Ablation, random vs hard, same budget (§8) | `src/evaluation/ablation.py`, `scripts/run_ablation.py` | `results/evaluation/20261129-ablation/` | done (weak labels) |
| R21 | NDCG@10, MRR, Recall@10/50; latency mean/median/p95 per stage (§9) | `metrics.py`, `latency.py` | `tests/test_metrics.py` (hand-computed), `test_evaluation.py` | done (weak labels) |
| R22 | CSV, Markdown, plots, ablation table, config, report, bootstrap CIs (§9) | `reports.py` | `results/evaluation/20261129-all-systems-weak/` (metrics, per-query, latency, bootstrap, plots, report) | done |
| R23 | Skill vocabulary with aliases, word boundaries; matched and missing evidence (§10) | `configs/skills.yaml` (185 skills), `src/explainability/` | `tests/test_skill_matching.py` | done |
| R24 | Gradio app: system selector, stage view, empty and error states, synthetic demo (§11) | `src/app/gradio_app.py`, `scripts/launch_demo.py` | `tests/test_app.py`; checked in a browser on the full data; screenshots in `docs/images/` | done |
| R25 | CLI for all 15 steps, `--smoke-test`, atomic writes, `--force` (§13) | `scripts/*.py`; `scripts/smoke_pipeline.py` | `tests/test_notebooks.py` (covers steps 1–15); `smoke_pipeline.py` passed all 12 steps (2026-11-29) | done |
| R26 | Colab notebook, full pipeline, artifacts on Drive (§14) | `notebooks/colab_full_pipeline.ipynb`, `colab_train.ipynb` | Full notebook run end to end on Colab in smoke mode; training notebook run on the full data on a T4 | done; full-data mode of the full notebook not run (its training cells are the ones that ran) |
| R27 | pytest suite per §15 with synthetic fixtures and an `integration` marker (§15) | `tests/` (19 modules), `conftest.py` | **277 passed, 0 skipped** (2026-11-29) | done |
| R28 | README (24 sections), Mermaid diagram, licence chosen after the licence check (§16) | `README.md`, `LICENSE` (MIT, code only) | `tests/test_docs.py` (24 sections, links, commands) | done |
| R29 | Privacy: no resume text in logs, no secrets, retention documented, no protected attributes (§17) | `describe_text`; `.gitignore`; README §22 | `tests/test_utils.py`; smoke and app logs grepped for resume text (none found) | done |
| R30 | MANIFEST and DECISIONS kept current (§0, §19) | `MANIFEST.md`, `docs/DECISIONS.md` (D1–D100) | — | done |

## 2. Acceptance criteria (spec §20)

| Criterion | Met | Notes |
|---|---|---|
| Complete modular Python codebase | yes | 32 modules under `src/` (plus package `__init__` files); every module imports (checked 2026-11-29) |
| Dataset ingestion and validation | yes | R1, R2, R4 |
| Reproducible preprocessing and weak labels | yes | Frozen as labels-v1 and verified by fingerprints |
| Leakage-safe resume-level splitting | yes | R11, R12 |
| BM25 baseline | yes | |
| Pretrained bi-encoder baseline | yes | |
| Contrastively fine-tuned bi-encoder | yes | |
| Training-only BM25 hard-negative mining | yes | |
| Random vs hard ablation | yes | No measurable difference on weak labels |
| FAISS index creation and persistence | yes | |
| Top-50 retrieval and top-10 re-ranking | yes | |
| Cross-encoder integration | yes | |
| Matched-skill extraction and evidence | yes | |
| Gradio demo using the actual pipeline | yes | |
| Manual relevance-labelling workflow | yes (workflow) | Implemented and tested; the judgments themselves are not done (R9) |
| NDCG@10, MRR, Recall@10/50, latency | yes | Weak labels so far |
| Evaluation reports and plots | yes | |
| Automated tests | yes | 277 passed |
| Google Colab workflow | yes | |
| Dependency and configuration files | yes | `requirements.txt` (exact pins), `pyproject.toml` (ranges, now incl. `scipy`), `configs/` |
| Complete README and architecture diagram | yes | |
| GitHub-ready repository | yes | No data, models, resume text or secrets tracked (`git ls-files` checked) |
| Setup, training, evaluation, launch instructions | yes | README §15–18 |
| Final requirement-to-implementation audit | yes | This document |
| Honest report of execution status and results | yes | §3 below; weak-label status stated wherever results appear |

**Remaining limitation:** the project shows the whole workflow from raw datasets to the demo, but its primary
evaluation (human judgments) is still to be done. The spec says not to claim that fine-tuning or hard
negatives improved performance before the experiments establish it. The README therefore states the gains
only as measured on weak labels, and reports the hard-negative result as no measurable difference.

## 3. Execution status

| What | Where it ran | Result |
|---|---|---|
| Data preparation (full) | Laptop, Phase 3 (2026-10-26) | Corpus frozen as labels-v1. It cannot be rerun on this laptop now (`job_skills.csv` absent, D86); the verified processed data is used |
| BM25 and pretrained indexes | Laptop CPU | Built and reproduced |
| Negatives (random, hard) | Laptop and Colab | Identical row for row |
| Fine-tuning, both runs | Colab T4 | Val NDCG@10 0.7622 (hard), 0.7576 (random) |
| Weak-label evaluation, 4 systems × 484 resumes | Laptop CPU | README §12 |
| Ablation | Laptop CPU | README §13 |
| Gradio app | Laptop, browser and `--check` | All four systems answered; no fallback |
| Smoke pipeline, CLI steps 1–15 | Laptop CPU | 12 of 12 steps passed |
| `colab_full_pipeline.ipynb` | Colab, smoke mode | Ran end to end; reports for all systems |
| Test suite | Laptop | 277 passed, 0 skipped |
| Manual judgments and primary evaluation | — | **Not run**: the pool (1,076 pairs) awaits grading |
| Fairness audit | — | Not run; listed as future work (spec §17) |

## 4. Consistency checks done in Phase 9

- **Imports vs dependencies:** every third-party import in `src/`, `scripts/` and `tests/` is pinned in
  `requirements.txt`. `scipy` (used by `bm25.py`) was missing from `pyproject.toml`'s ranges and was added.
- **Documented commands vs code:** every `scripts/<name>.py --flag` and `--system` value in the README,
  `data/README.md`, ARCHITECTURE and MANIFEST exists in the code, and every local README link resolves
  (`tests/test_docs.py`).
- **Notebooks vs scripts:** every script and flag the notebooks call exists, and they never pass `--force`
  or `--unfreeze` (`tests/test_notebooks.py`).
- **Licences:** the dataset licences were read from Kaggle's dataset API and the model licences from the
  Hugging Face API. The code licence is MIT and covers the code only (D99).
- **Tracked files:** checked for data, models, resume text and secrets with `git ls-files`. Only code,
  configs, docs, `FROZEN.json` and two synthetic-resume screenshots are tracked.
