# Resume–Job Matching Engine

Two-stage neural retrieval of jobs for a resume. A contrastively fine-tuned bi-encoder retrieves the top 50
jobs from a FAISS index, a cross-encoder re-ranks them, and the top 10 come back with matched-skill evidence.
The engine is evaluated against BM25 and a pretrained bi-encoder, with a random-vs-hard-negative ablation and
a Gradio demo that runs the real pipeline.

> **Status: Phases 1–9 complete; one evaluation step is still open.** Every component is implemented and
> tested, both models were trained on a Colab T4, and all four systems and the ablation have measured results
> on **weak labels**. The **primary evaluation on blind manual judgments has not been run**: the labelling pool
> is generated, but nobody has graded it yet (see [Manual relevance labelling](#10-leakage-prevention-and-relevance-labelling)).
> Until then, every number below measures agreement with the weak labels, not human-judged relevance.

**Contents:** [1 Overview](#1-overview) · [2 Problem](#2-problem-statement) · [3 Objectives](#3-motivation-and-objectives) ·
[4 Features](#4-key-features) · [5 Architecture](#5-system-architecture) · [6 Bi-encoder vs cross-encoder](#6-bi-encoder-retrieval-vs-cross-encoder-re-ranking) ·
[7 Datasets](#7-datasets-schemas-licences-and-download) · [8 Preprocessing and weak labels](#8-data-preprocessing-and-weak-label-generation) ·
[9 Training](#9-training-and-hard-negative-mining) · [10 Leakage and labelling](#10-leakage-prevention-and-relevance-labelling) ·
[11 Evaluation](#11-evaluation-metrics-and-methodology) · [12 Results](#12-results) · [13 Ablation](#13-ablation-random-vs-hard-negatives) ·
[14 Screenshots](#14-screenshots) · [15 Install](#15-local-installation) · [16 Colab](#16-google-colab) ·
[17 Artifacts](#17-models-and-indexes) · [18 Demo](#18-launching-the-gradio-demo) · [19 Repository](#19-repository-structure) ·
[20 Tests](#20-testing) · [21 Limitations](#21-known-limitations) · [22 Ethics](#22-ethics-privacy-and-fairness) ·
[23 Future work](#23-future-improvements) · [24 Licensing](#24-citation-and-licensing)

---

## 1. Overview

Given the text of a resume, the engine ranks 10,000 LinkedIn job postings and returns the ten best matches.
For each match it shows the score, the skills the resume and the job share, the job's skills the resume lacks,
and a plain-language explanation. Four systems are compared on the same held-out resumes:

| System | Stage 1 (top 50) | Stage 2 (top 10) |
|---|---|---|
| **A** BM25 | BM25 keyword scores | — |
| **B** Pretrained bi-encoder | `all-MiniLM-L6-v2` + FAISS | — |
| **C** Fine-tuned bi-encoder | MiniLM fine-tuned with contrastive loss + FAISS | — |
| **D** Two-stage | System C | cross-encoder `ms-marco-MiniLM-L-6-v2` |

## 2. Problem statement

Keyword search matches words, not meaning: a resume describing "pivot tables and month-end close" should
match accounting jobs that never use those exact words. Dense bi-encoders capture meaning and are fast enough
for a whole corpus, but an off-the-shelf model was never trained on resume–job pairs. Cross-encoders read the
resume and the job together and can be more accurate, but they are too slow to score every job. The open
questions are how much fine-tuning, hard negatives and re-ranking each actually help, measured honestly and
without leaking test data.

## 3. Motivation and objectives

- Build a reproducible retrieval pipeline from the raw Kaggle files to a working demo.
- Fine-tune a bi-encoder with contrastive learning on weakly supervised resume–job pairs.
- Test whether BM25 hard negatives beat random negatives with the same training budget.
- Add cross-encoder re-ranking and measure its accuracy and latency cost.
- Show evidence for every result (matched and missing skills), not only a score.
- Report only measured results, including null and negative findings.

## 4. Key features

- **Data pipeline:** validation, HTML cleanup, deduplication, near-duplicate audit, a seeded and stratified 10,000-job corpus, and stable IDs.
- **Weak supervision:** a reviewed YAML mapping from 23 resume categories to job families produces graded labels (0/1/2/uncertain) with a confidence and the rule used.
- **Leakage-safe splits:** resumes are split 72/8/20, train/val/test, by resume, with near-duplicate groups kept together. Negatives are mined from training resumes only.
- **Contrastive fine-tuning:** MultipleNegativesRankingLoss with in-batch false-negative masking, checkpoint selection on validation resumes, and resumable training.
- **Hard-negative mining:** BM25 top-100 jobs that the weak labels mark as confidently irrelevant, excluding positives, partial matches, uncertain jobs and their near-duplicates.
- **Two-stage retrieval:** FAISS exact inner-product search (top 50), then cross-encoder re-ranking (top 10), with a clearly labelled fallback.
- **Evaluation:** NDCG@10, MRR, Recall@10/50 and per-stage latency (mean, p50, p95), with paired-bootstrap 95% intervals, per-category tables and plots.
- **Manual labelling workflow:** a blind pooled export and a validated import of human grades.
- **Explainability:** skill extraction from a curated vocabulary with 185 skills and their aliases; matched and missing skills and skill overlap.
- **Gradio demo:** all four systems, an optional view of the retrieval stage, and a synthetic demo resume. The resume is processed in memory and never stored or logged.
- **Reproducibility:** a frozen corpus and labels (`labels-v1`), fingerprints checked on load, atomic writes, `--smoke-test` on every script, and a one-command end-to-end smoke run.

## 5. System architecture

```mermaid
flowchart LR
    subgraph Offline["Offline (scripts/)"]
        R[(Resume.csv)] --> P[prepare_data<br/>validate · clean · dedup<br/>weak labels · splits]
        J[(job_postings.csv<br/>companies · job_skills)] --> P
        P --> C[(10,000-job corpus<br/>labels-v1, frozen)]
        P --> S[(train / val / test<br/>resume splits)]
        C --> BM[BM25 index<br/>System A]
        C --> PI[Pretrained MiniLM<br/>FAISS index · System B]
        S -- train resumes only --> M[Mine negatives<br/>random · BM25 hard]
        C --> M
        M --> T[Contrastive fine-tuning<br/>masked MNRL · val checkpoint]
        T --> FI[Fine-tuned MiniLM<br/>FAISS index · System C]
    end
    subgraph Online["Query time (src/retrieval/pipeline.py)"]
        Q[Resume text] --> E[Encode]
        E --> K[FAISS top 50]
        FI --> K
        K --> X[Cross-encoder<br/>re-rank · System D]
        X --> TOP[Top 10]
        K -. fallback if the cross-encoder fails .-> TOP
        TOP --> EV[Skill evidence<br/>matched · missing · overlap]
        EV --> UI[Gradio app]
    end
    S -- test resumes only --> EVAL[Evaluation<br/>weak labels · manual judgments]
    TOP --> EVAL
```

Module contracts, data schemas and the artifact layout are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md);
every design choice and its reason is in [docs/DECISIONS.md](docs/DECISIONS.md) (D1–D100).

## 6. Bi-encoder retrieval vs cross-encoder re-ranking

A **bi-encoder** turns the resume and each job into a vector independently. Job vectors are computed once
and stored in a FAISS index, so a query costs one encoding plus a vector search: about 20 ms on CPU here for
10,000 jobs. Vectors are L2-normalised and searched with `IndexFlatIP`, so scores are cosine similarities.

A **cross-encoder** reads the resume and one job together through the full transformer, so attention can
compare them word by word. That is usually more precise but costs one forward pass per job: about 1.5 s on
CPU to score 50 pairs of up to 512 tokens. It would be far too slow for 10,000 jobs.

System D combines the two. The bi-encoder narrows the corpus to 50 candidates and the cross-encoder orders
them. Cross-encoder scores are raw logits, not probabilities (D66). If the cross-encoder cannot load or fails
while scoring, results come back in bi-encoder order, and every result and the UI are labelled as a fallback
(D68). ID-mapping errors are never hidden as a fallback.

## 7. Datasets, schemas, licences and download

| Dataset | Files | Version used | Licence |
|---|---|---|---|
| [Resume Dataset](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset) (Kaggle) | `data/raw/resume/Resume.csv` | 2,484 resumes, 24 categories | CC0 1.0 |
| [LinkedIn Job Postings](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings) (Kaggle) | `data/raw/linkedin/job_postings.csv`, `companies.csv`, `job_skills.csv` | 2023 snapshot, 15,886 postings | CC BY-SA 4.0 |

Licences were read from Kaggle's dataset API on 2026-11-29. **Download the files manually from Kaggle and place
them at the paths above.** The project never downloads datasets or asks for Kaggle credentials. The datasets
are not in this repository: the resumes contain personal information, and both datasets are third-party
content. Column mappings live in `configs/data.yaml`, and [data/README.md](data/README.md) documents every
column, rule and count.

**Canonical schema** (Parquet in `data/processed/`):

- `resumes`: `resume_id`, `source_id`, `resume_text`, `resume_category`, `n_words`, `near_dup_group`, `label_status`.
- `jobs`: `job_id`, `source_id`, `job_title`, `job_description`, `company`, `location`, `employment_type`, `job_category`, `function_codes`, `job_families`, `near_dup_group`, plus optional LinkedIn metadata (salary, experience level, URL). The text that models read is built from `job_title` and `job_description` by a template in `configs/data.yaml`.
- `category_job_labels`: `resume_category`, `job_id`, `grade`, `confidence`, `rule`, `label_source`, `mapping_version`.
- `splits`: `resume_id`, `resume_category`, `near_dup_group`, `split`.

## 8. Data preprocessing and weak-label generation

Measured on the files above (`data/processed/data_report.md`):

| Step | Resumes | Jobs |
|---|---|---|
| Raw rows | 2,484 | 15,886 |
| After cleaning and exact dedup | 2,481 | 13,989 |
| Used | 2,418 (23 categories; AGRICULTURE excluded by config) | 10,000 (seeded sample; rare families kept first) |
| Near-duplicate pairs (audited, not dropped) | 12 | 1,359 |

- **Cleaning:** HTML is stripped, Unicode and whitespace are normalised, short or empty texts are dropped,
  and exact duplicates keep the lowest source ID.
- **Job families:** each job gets one or more families from its title and LinkedIn function codes
  (`configs/labels.yaml`).
- **Weak labels:** each resume category maps to primary and related families, and a job gets a grade from
  that mapping:

  | Grade | Meaning |
  |---|---|
  | 2 | Highly relevant |
  | 1 | Partially relevant |
  | 0 | Not relevant |
  | uncertain | No label; never used as a training negative |

  Each label also records its confidence and the rule that produced it.
- **Review and freeze:** the mapping was reviewed on the real data (counts per category in
  [docs/LABEL_MAPPING_REVIEW.md](docs/LABEL_MAPPING_REVIEW.md)) and frozen as `labels-v1`
  (`data/labels/FROZEN.json`). `prepare_data.py` and every training and evaluation script refuse to run on a
  different corpus or mapping unless the user explicitly passes `--unfreeze`.

## 9. Training and hard-negative mining

| Setting | Value |
|---|---|
| Base model | `sentence-transformers/all-MiniLM-L6-v2` (the same model as System B, so fine-tuning is isolated) |
| Pairs | 13,920 (resume, positive job, negative job) triplets from the 1,740 training resumes, with at most 8 grade-2 positives per resume |
| Loss | MultipleNegativesRankingLoss (scale 20), with in-batch false-negative masking (D24, D58) |
| Optimiser | 1 epoch, batch 32, learning rate 2e-5, 10% warm-up, fp16 on GPU, max length 256 |
| Checkpoint selection | Weak-label NDCG@10 on the 194 validation resumes, every 100 steps |
| Hardware | Colab T4: 435 steps, about 9 minutes per run |

The masking matters because many resumes in a batch of 32 share a category. Plain in-batch negatives would
often be true positives; masking hides every in-batch candidate that the weak labels say is relevant to the
anchor's category.

**Hard negatives:** for each training resume, BM25 searches the corpus (top 100). Eligible negatives are
confident grade-0 jobs, never positives, partially relevant, uncertain, or near-duplicates of those. One
negative is sampled per pair from the top 20 eligible hits, to reduce false negatives. If none are eligible,
a random eligible job is used (344 of 13,920 pairs, 2.5%, D60). The random arm uses the same pairs and
exclusions with uniformly sampled negatives. Both negative files are saved and fingerprinted, and each model
records the exact file it was trained on.

## 10. Leakage prevention and relevance labelling

- **Resume-level split** (seed 42, stratified by category): 1,740 train, 194 validation, 484 test.
  Near-duplicate resumes are grouped and never span splits.
- **Use of each split:**

  | Split | Used for |
  |---|---|
  | Training | Positives, negatives and mining |
  | Validation | Checkpoint selection |
  | Test | Evaluation and the labelling pool only |

  Tests enforce this (`tests/test_data_splits.py`, `tests/test_hard_negatives.py`).
- **The job corpus is shared by all splits.** It is the search space, not the training set.

**Manual relevance labelling (the primary evaluation).** `scripts/create_labeling_pool.py` samples 40 test
resumes, stratified by category, and pools the top 10 of every system. It shuffles the pairs with a seeded
hash and hides which system found each job.

- The grader gives 0/1/2 per pair using the rubric in `configs/evaluation.yaml`, following the instructions in
  `data/labels/labeling_instructions.md`.
- The import (`--import ... --judge <initials>`) checks pair IDs, grades and resume/job IDs, refuses non-test
  resumes, and saves only IDs and grades to `data/labels/manual_judgments.csv`.
- **Current state:** the pool has been generated (1,076 pairs, 17–30 per resume) but **not graded yet**, so no
  manual results exist.

## 11. Evaluation metrics and methodology

| Metric | Definition |
|---|---|
| NDCG@10 | Graded, gain 2^rel − 1; the ideal DCG uses the judged jobs |
| MRR | Reciprocal rank of the first job with rel ≥ 1 over the full list; also reported for rel = 2 |
| Recall@10 / @50 | Share of relevant judged jobs retrieved; undefined when a resume has none (skipped and counted) |
| Latency | Per query and per stage (encode, retrieve, re-rank, end-to-end): mean, p50, p95. 5 warm-up queries; model loading excluded |

- **Same lists for every system:** every system returns 50 jobs, so System D's Recall@50 equals System C's by
  construction (D76).
- **Confidence intervals:** 95% paired-bootstrap intervals over resumes (1,000 resamples, seed 42) for each
  mean and each difference from the reference.
- **Outputs:** CSVs, a Markdown table, plots, `config.json` and an auto-generated report in
  `results/evaluation/<run_id>/`. Systems that are not built are reported as *N/A (not yet run)*, never filled in.

## 12. Results

Measured on 2026-11-29 by `scripts/evaluate.py`:

- 484 held-out test resumes, against the 10,000-job `labels-v1` corpus.
- Both bi-encoders were trained on a Colab T4; every system was evaluated and timed on the same laptop CPU
  (Intel i7-14700HX, Python 3.11).
- **Relevance comes from the weak labels, not from human judgments.** Brackets are 95% paired-bootstrap
  intervals.

| System | NDCG@10 | MRR | Recall@10 | Recall@50 | Mean latency (CPU) |
|---|---:|---:|---:|---:|---:|
| A · BM25 | 0.439 [0.409, 0.469] | 0.690 [0.655, 0.724] | 0.011 | 0.042 | 2.6 ms |
| B · Pretrained bi-encoder | 0.491 [0.459, 0.522] | 0.741 [0.707, 0.775] | 0.012 | 0.047 | 23.0 ms |
| C · Fine-tuned bi-encoder | **0.745** [0.714, 0.774] | **0.851** [0.822, 0.878] | **0.017** | **0.074** | 21.3 ms |
| D · C + cross-encoder | 0.714 [0.683, 0.745] | 0.826 [0.797, 0.856] | 0.015 | 0.074 | 1,565 ms |

What the measurements show:

- **Contrastive fine-tuning is the big gain.**
  - It adds +0.254 NDCG@10 over the same model before fine-tuning, and +0.306 over BM25 (paired interval
    [+0.274, +0.339]).
  - It beats the pretrained model in 22 of 23 categories. The exception is BPO, a noisy category with only 4
    test resumes.
  - Part of this gain is expected under weak-label evaluation, because the model was trained on the same
    category-level labels it is scored on.
- **The off-the-shelf cross-encoder does not help on these labels.**
  - System D is 0.031 NDCG@10 below System C. Per resume it is better for 121, worse for 170 and equal for 193.
  - The MS MARCO model was never trained on resume–job pairs, while the bi-encoder was trained on the very
    labels used here. The manual judgments are needed before drawing a conclusion.
  - It costs about 1.5 s per query on CPU, and no query used the fallback.
- **Weak-label recall looks small** because each test resume has on average 867 weakly relevant jobs. A
  perfect ranking would reach only Recall@10 = 0.026 and Recall@50 = 0.125.

Full reports (regenerate with the commands in [section 15](#15-local-installation)):

- `results/evaluation/20261129-all-systems-weak/`: per-query metrics, latency percentiles, bootstrap
  intervals, per-category tables and plots;
- `results/evaluation/20261129-ablation/`.

**Primary (manual) evaluation:** not run yet, because the labelling pool is not graded. After grading, run
`scripts/create_labeling_pool.py --import data/labels/labeling_pool.csv --judge <initials>` and then
`scripts/evaluate.py --judgments manual`.

## 13. Ablation: random vs hard negatives

Both arms use the same pairs, budget, seed and evaluation, and each is evaluated as a System C retriever with
its own index (`scripts/run_ablation.py`):

| Arm | Val NDCG@10 (checkpoint selection) | Test NDCG@10 | Test MRR | Recall@50 |
|---|---:|---:|---:|---:|
| Random negatives | 0.758 | 0.743 | 0.853 | 0.074 |
| BM25 hard negatives (2.5% random-filled) | 0.762 | 0.745 | 0.851 | 0.074 |

**Hard negatives made no measurable difference here:**

| Difference (hard − random) | Value | 95% interval |
|---|---:|---|
| NDCG@10 | +0.0015 | [−0.004, +0.007] |
| MRR | −0.003 | [−0.011, +0.006] |

Both intervals include zero. One plausible reason is that masked in-batch negatives already supply most of
the useful contrast under category-level labels (D87). This is a weak-label result; the manual judgments may
differ.

## 14. Screenshots

Real captures from this repository, using the synthetic demo resume (not a real person):

**The app** (`scripts/launch_demo.py`, full data):

![Gradio app: resume box, retrieval-method selector and stage toggle](docs/images/app_home.png)

**A System D answer** for the demo resume, as the app renders it: 2.2 s on CPU, no fallback. Each card shows
the raw cross-encoder score, the stage-1 cosine similarity, matched and missing skills, skill overlap and the
explanation. The panel was rendered with the app's own `render_html` and captured with headless Edge.

![Ranked results with skill evidence](docs/images/app_results.png)

Note that a data-analyst resume gets finance-analyst jobs: the training labels have no data-analyst
category (see [Known limitations](#21-known-limitations)).

## 15. Local installation

Requires Python 3.10 or 3.11. Commands use Windows paths; on Linux or macOS use `.venv/bin/python`.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
```

The full workflow (CLI steps 1–15 of the spec). Every script skips work whose outputs are up to date,
`--force` rebuilds, and `--smoke-test` runs on 50 resumes and 200 jobs in separate `*_smoke` folders.

```bash
.venv/Scripts/python scripts/prepare_data.py --validate-only    # 1: validate the raw files
.venv/Scripts/python scripts/prepare_data.py                    # 2-4: clean, weak labels, splits -> data/processed/
.venv/Scripts/python scripts/build_index.py --system bm25       # 5: System A
.venv/Scripts/python scripts/build_index.py --system pretrained # 6: System B (about 9 min on CPU)
.venv/Scripts/python scripts/train.py --mine-only --run all     # 3, 7: training pairs + random/BM25 negatives
.venv/Scripts/python scripts/train.py --run all                 # 8: fine-tune both runs (use a GPU; see Colab)
.venv/Scripts/python scripts/build_index.py --system finetuned  # 9: System C index (System D reuses it)
.venv/Scripts/python scripts/search.py --system finetuned_rerank --demo --show-stages   # 10: two-stage query
.venv/Scripts/python scripts/create_labeling_pool.py            # 11: blind labelling pool (40 test resumes)
.venv/Scripts/python scripts/create_labeling_pool.py --import data/labels/labeling_pool.csv --judge <initials>
.venv/Scripts/python scripts/evaluate.py                        # 12, 14: all systems, weak labels, report + plots
.venv/Scripts/python scripts/evaluate.py --judgments manual     # 12: primary evaluation on your grades
.venv/Scripts/python scripts/run_ablation.py                    # 13: random vs BM25 hard negatives
.venv/Scripts/python scripts/launch_demo.py                     # 15: Gradio app at http://127.0.0.1:7860
.venv/Scripts/python scripts/smoke_pipeline.py                  # all of the above on the smoke subset (~3 min CPU)
```

Exit codes: 2 means missing inputs or bad arguments; 3 means the frozen corpus or labels differ (`FROZEN:`).
Storage can be moved with `RJM_DATA_DIR`, `RJM_ARTIFACTS_DIR` and `RJM_RESULTS_DIR`.

## 16. Google Colab

Two notebooks run the repository's own scripts. They keep everything under `MyDrive/rjm/` and are safe to
rerun: finished steps are skipped, and training resumes from its last checkpoint.

| Notebook | What it does | Executed |
|---|---|---|
| [colab_full_pipeline.ipynb](notebooks/colab_full_pipeline.ipynb) | Every step in order: validation, preparation, baseline indexes, training (T4), fine-tuned index, System D test, evaluation, ablation, optional labelling pool, Gradio demo (optional public link), export zip. `SMOKE_TEST = True` runs it all on a CPU runtime | Yes, end to end in smoke mode (2026-11-29) |
| [colab_train.ipynb](notebooks/colab_train.ipynb) | Full training of both runs, fine-tuned index, System D test, export zip for the laptop | Yes, full data on a T4 (2026-11-29); produced the models above |

**Before running:**
1. Upload your `data/processed/` folder to `MyDrive/rjm/data/processed/` (recommended), or the raw files to
   `MyDrive/rjm/data/raw/`.
2. Pick a T4 runtime for full training.
3. For a private fork, add a `GITHUB_TOKEN` Colab secret. The notebooks never print it.

## 17. Models and indexes

Nothing under `artifacts/` is committed: models, indexes and negatives are rebuilt by the scripts, or copied
back from Colab.

| Artifact | Path | Size and content |
|---|---|---|
| Fine-tuned models | `artifacts/models/biencoder_hard/final/` (Systems C, D), `artifacts/models/biencoder_random/final/` (ablation) | About 90 MB each, plus `meta.json` with the weight fingerprint, negatives hash and metrics |
| Indexes | `artifacts/indexes/{bm25,pretrained,finetuned}/` | Each records its model, corpus fingerprint, text template and sequence length; checked on every load |
| Negatives | `artifacts/negatives/{random,hard}.parquet` | 13,920 rows each |
| Cross-encoder | Hugging Face cache (downloaded on first use) | Not stored under `artifacts/` |

**Copying Colab models to a laptop:**
1. In Colab, run the export cell. It writes `MyDrive/rjm/export/rjm-colab-artifacts.zip`.
2. Download the zip and extract it in the repository root:

   ```powershell
   Expand-Archive rjm-colab-artifacts.zip -DestinationPath . -Force
   ```

3. Check that everything loads:

   ```bash
   .venv/Scripts/python scripts/search.py --system finetuned_rerank --demo
   .venv/Scripts/python -m pytest -m integration
   ```

Indexes store the model path relative to `artifacts/`, so they load on any machine. They still require the
labels-v1 corpus.

## 18. Launching the Gradio demo

```bash
.venv/Scripts/python scripts/launch_demo.py              # http://127.0.0.1:7860, models load on first use
.venv/Scripts/python scripts/launch_demo.py --preload    # load every system before serving
.venv/Scripts/python scripts/launch_demo.py --check      # answer the demo resume with every system and exit
.venv/Scripts/python scripts/launch_demo.py --share      # temporary public gradio.live link (e.g. on Colab)
```

**How to use it:**
1. Paste a resume, or load the synthetic demo resume.
2. Pick a system. The default is the fine-tuned bi-encoder, the best measured.
3. Optionally show the 50 stage-1 candidates next to the final ranking.

Systems that are not built show an error; the others still work. Requests are served one at a time. The
server binds to localhost unless `--host` or `--share` is given.

## 19. Repository structure

```
configs/            data, labels (frozen mapping), training, retrieval, evaluation, skills (YAML)
data/README.md      dataset sources, licences, processing rules and counts
data/labels/        FROZEN.json (labels-v1) and, after grading, manual_judgments.csv (IDs and grades only)
docs/               ARCHITECTURE, DECISIONS (D1-D100), PHASE1_AUDIT, LABEL_MAPPING_REVIEW, FINAL_AUDIT, images/
notebooks/          colab_full_pipeline.ipynb, colab_train.ipynb
scripts/            one CLI per workflow step + smoke_pipeline.py, search.py, freeze_corpus.py, review_label_mapping.py
src/data/           ingest, validate, preprocess, build_labels, label_rules, split, prepare, freeze
src/retrieval/      bm25, biencoder, faiss_index, reranker, pipeline, types
src/training/       pairs, mine_hard_negatives, losses (masked MNRL), train_biencoder, validation
src/evaluation/     metrics, evaluate, latency, reports, ablation, labeling
src/explainability/ skills (vocabulary matcher), match_evidence
src/app/            gradio_app (MatchingService, predict, render_html, build_app)
src/utils/          logging_utils (privacy-safe), reproducibility
tests/              19 test modules (pytest); synthetic fixtures in conftest.py
MANIFEST.md         every file, its status (planned / implemented / tested) and what ran
PROJECT_SPEC.md     the requirements this project implements
```

## 20. Testing

```bash
.venv/Scripts/python -m pytest                    # everything (about 5 min on CPU)
.venv/Scripts/python -m pytest -m "not integration"   # synthetic fixtures only: no data or models needed
.venv/Scripts/python -m pytest -m integration     # real data and trained models; skipped when they are absent
```

**Last run (2026-11-29): 270 passed, 0 skipped**, including the integration tests on the real data and models.

**Covered:**
- schema validation, missing and duplicate records, preprocessing;
- split isolation, weak labels, hard-negative exclusion rules;
- BM25, embedding dimensions and normalisation, FAISS consistency and the ID-to-metadata mapping;
- top-k retrieval;
- NDCG, MRR and recall against hand-computed values;
- skill extraction, empty resumes, missing artifacts;
- end-to-end pipelines, the app's `predict`;
- notebook consistency and the smoke pipeline.

Unit tests use small synthetic fixtures and fake encoders, so no downloads are needed.

## 21. Known limitations

- **No human-judged results yet.** Every number above is measured against weak labels. Fine-tuning was
  trained on the same labels, which flatters System C relative to A, B and D.
- **Labels are category-level.** Every resume in a category shares the same positives, and there is no
  seniority signal. Some mined negatives may still be relevant jobs (false negatives).
- **Missing categories.** The 23 resume categories have no "data analyst" or similar categories, so such
  resumes are pulled toward finance and business jobs (visible in the screenshot above).
- **Thin or noisy categories:**
  - ARTS (half are language-arts teachers) and PUBLIC-RELATIONS (about 64 PR jobs) are weakly mapped.
  - FITNESS (21 grade-2 jobs) and AVIATION (49) are thin.
  - AUTOMOBILE and BPO have noisy headlines, so their per-category metrics are unreliable.
  - INFORMATION-TECHNOLOGY and SALES have about 660 uncertain pairs each.
  - ENGINEERING lists about 1,000 software jobs as related.
  - Details are in [docs/LABEL_MAPPING_REVIEW.md](docs/LABEL_MAPPING_REVIEW.md).
- **The cross-encoder is off the shelf.** It was trained on web search (MS MARCO), not resumes, and is slow
  on CPU (about 1.5 s per query). Fine-tuning it was out of scope (D65).
- **Truncation.** Bi-encoders read the first 256 tokens, and the cross-encoder 512 tokens per pair, so long
  resumes are judged on their beginning.
- **Skill extraction is vocabulary-based.** It finds only the 185 listed skills and their aliases, and can
  match an incidental mention (e.g. "Music" in a finance posting). Skills found are evidence of a term, not
  proof of ability.
- **Fixed snapshot.** The 2023 job corpus is fixed; no live postings.
- **Environment.** Rebuilding `data/processed/` from raw files needs `job_skills.csv`. Pins were tested on
  Python 3.11 locally; Colab ran Python 3.13 successfully.

## 22. Ethics, privacy and fairness

- **Decision support, not a decision.** Rankings measure text similarity to job postings. They are not a
  judgment of a person's worth or employability, and the app says so above every result list.
- **Privacy:**
  - A pasted resume is processed in memory, never written to disk and never logged. Logs record only length
    and a short hash (`describe_text`).
  - Gradio analytics are off, flagging is disabled, and the app binds to localhost by default.
  - Raw datasets, processed data, labelling files with resume text, models and secrets are git-ignored.
  - The labelling pool (resume texts) stays local.
- **No protected attributes.** The system does not use or infer gender, ethnicity, age, health or other
  sensitive characteristics, and ranking uses only the text.
- **Known fairness risks:** the resumes and postings are scraped and US-centred. Embedding models can encode
  social biases, and category-level labels can reproduce occupational stereotypes in the source data.
- **Fairness auditing is future work.** No valid fairness audit has been run, and none is claimed.

## 23. Future improvements

- Grade the labelling pool and report the primary evaluation. Add a second grader to measure agreement.
- Fine-tune the cross-encoder on resume–job pairs, or use a lighter re-ranker (ONNX or quantised, or fewer
  candidates), to make System D worth its cost.
- Route resumes by headline as well as category (e.g. ARTS teachers to teaching jobs) and add seniority to
  the labels.
- Highlight matched skills inside the job text (`SkillMatcher.find` already returns spans).
- Run a fairness audit with an appropriate, ethically sourced evaluation set.
- Continuous integration for the fast tests, and a hosted demo (e.g. Hugging Face Spaces) with a hosting-safe
  corpus.

## 24. Citation and licensing

**Code:** MIT licence ([LICENSE](LICENSE)). It covers the source code only.

**Data and models keep their own terms** and are not redistributed here:

| Asset | Licence | Notes |
|---|---|---|
| Resume Dataset, Kaggle `snehaanbhawal/resume-dataset` | CC0 1.0 | Contains personal information scraped from a public resume site: do not republish resumes or long excerpts |
| LinkedIn Job Postings, Kaggle `arshkon/linkedin-job-postings` | CC BY-SA 4.0 | Content originates from LinkedIn, whose terms also apply; any redistributed derivative data must be ShareAlike |
| `sentence-transformers/all-MiniLM-L6-v2` | Apache-2.0 | Fine-tuned weights derived from it are not published here |
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | Apache-2.0 | Trained on MS MARCO, which has its own terms |

**To cite this project:**

```
Resume–Job Matching Engine: two-stage neural retrieval with contrastive fine-tuning and cross-encoder
re-ranking. GitHub: pariakkaram/resume-job-matching-engine, 2026.
```

**Methods used:**
- Reimers and Gurevych, *Sentence-BERT* (EMNLP 2019);
- Johnson et al., *Billion-scale similarity search with GPUs* (FAISS, 2019);
- Robertson and Zaragoza, *The Probabilistic Relevance Framework: BM25 and Beyond* (2009);
- Nogueira and Cho, *Passage Re-ranking with BERT* (2019).
