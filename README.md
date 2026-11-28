# Resume–Job Matching Engine

Two-stage neural retrieval: given a resume, retrieve the top 50 jobs with a contrastively
fine-tuned bi-encoder over a FAISS index, re-rank them with a cross-encoder, and return the
top 10 with matched-skill evidence. Evaluated against BM25 and a pretrained bi-encoder.

> **Status: under construction (Phase 6 of 9 complete).** Training, cross-encoder re-ranking and the
> evaluation framework are in place. Full training (Colab T4) has not run, so only BM25 and the pretrained
> bi-encoder have measured (weak-label) results; manual judgments do not exist yet. This README will be completed in Phase 9. Until then:
>
> - [PROJECT_SPEC.md](PROJECT_SPEC.md): requirements
> - [MANIFEST.md](MANIFEST.md): every file and its status
> - [docs/PHASE1_AUDIT.md](docs/PHASE1_AUDIT.md): dataset findings and environment
> - [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): module contracts, schemas, protocols
> - [docs/DECISIONS.md](docs/DECISIONS.md): chosen defaults and why
> - [docs/LABEL_MAPPING_REVIEW.md](docs/LABEL_MAPPING_REVIEW.md): what the weak-label mapping produces on the real data

## Setup (local, CPU)

Requires Python 3.10 or 3.11.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu   # Windows path
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pytest
```

The datasets are not included. Place the Kaggle *Resume Dataset* at `data/raw/resume/Resume.csv`
and the Kaggle *LinkedIn Job Postings* (2023) files under `data/raw/linkedin/`. See [data/README.md](data/README.md).

## What runs so far (Phases 1–6)

```bash
.venv/Scripts/python scripts/prepare_data.py                    # validate, clean, label, split -> data/processed/
.venv/Scripts/python scripts/build_index.py --system bm25       # System A index
.venv/Scripts/python scripts/build_index.py --system pretrained # System B index (downloads MiniLM; ~9 min on CPU)
.venv/Scripts/python scripts/train.py --mine-only --run all     # training pairs + random/BM25 negatives (~30 s CPU)
.venv/Scripts/python scripts/train.py --run all                 # fine-tune both ablation runs (meant for a GPU)
.venv/Scripts/python scripts/build_index.py --system finetuned  # System C index (System D reuses it)
.venv/Scripts/python scripts/search.py --system finetuned_rerank --demo --show-stages   # top 50 -> cross-encoder -> top 10
.venv/Scripts/python scripts/evaluate.py                      # all systems on the 484 test resumes, weak labels (secondary)
.venv/Scripts/python scripts/create_labeling_pool.py          # blind pool of 40 test resumes x top 10 of each system
.venv/Scripts/python scripts/create_labeling_pool.py --import data/labels/labeling_pool.csv --judge <initials>
.venv/Scripts/python scripts/evaluate.py --judgments manual   # primary evaluation on your judgments
.venv/Scripts/python scripts/run_ablation.py                  # random vs BM25 hard negatives
.venv/Scripts/python -m pytest                                  # unit + integration tests
```

Add `--smoke-test` to any script for a 50-resume / 200-job run that writes to separate
`*_smoke` folders (training: 1 epoch on CPU). Every script skips work whose outputs are already up
to date; `--force` rebuilds. Training resumes from its latest checkpoint after an interruption.

Training uses only the *training* resumes for positive pairs and negatives; *validation* resumes
pick the checkpoint (weak-label NDCG@10); *test* resumes are never read. Hard negatives are the
top BM25 hits that the weak labels mark as confidently irrelevant, excluding positives, partially
relevant and uncertain jobs and their near-duplicates. Weak labels are imperfect, so some mined
negatives can still be relevant jobs (false negatives).

System D re-ranks the fine-tuned bi-encoder's top 50 with `cross-encoder/ms-marco-MiniLM-L-6-v2` and
returns the top 10. Cross-encoder scores are raw logits, not probabilities. If the cross-encoder
cannot be loaded, results are returned in bi-encoder order and clearly marked as a fallback.

## Results so far (secondary, weak labels)

Measured on 2026-11-28 by `scripts/evaluate.py` on all 484 held-out test resumes against the 10,000-job
`labels-v1` corpus (CPU: Intel, 28 logical cores; Python 3.11.9). Relevance comes from the weak
category → job-family labels, **not** from human judgments, so these numbers measure agreement with the
weak labels. The primary evaluation uses manual judgments, which do not exist yet. Brackets are 95%
paired-bootstrap intervals over resumes.

| System | NDCG@10 | MRR | Recall@10 | Recall@50 | Mean latency |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.439 [0.409, 0.469] | 0.690 [0.655, 0.724] | 0.011 | 0.042 | 5.9 ms |
| Pretrained bi-encoder | 0.491 [0.459, 0.522] | 0.741 [0.707, 0.775] | 0.012 | 0.047 | 35.4 ms |
| Fine-tuned bi-encoder | N/A (not yet run) | N/A (not yet run) | N/A (not yet run) | N/A (not yet run) | N/A (not yet run) |
| Fine-tuned bi-encoder + cross-encoder | N/A (not yet run) | N/A (not yet run) | N/A (not yet run) | N/A (not yet run) | N/A (not yet run) |

The pretrained bi-encoder beats BM25 by +0.052 NDCG@10 (paired interval [+0.028, +0.079]).
Weak-label recall looks small because each test resume has on average 867 weakly relevant jobs: even a
perfect ranking would reach only Recall@10 = 0.026 and Recall@50 = 0.125. MRR counts rel ≥ 1; NDCG uses
gain 2^rel − 1. Latency is per query after 5 warm-up queries, excluding model loading.

## Full training on Colab (T4)

Open [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb) in Colab with a T4 runtime and *Run all*.
It uses your laptop's processed data uploaded as `MyDrive/rjm/data/processed/` (recommended; raw files are
then not needed), or rebuilds it from raw files in `MyDrive/rjm/data/raw/`. Either way it verifies the
labels-v1 freeze on the loaded corpus and keeps everything it builds under `MyDrive/rjm/` (`artifacts/`).
The test-set evaluation runs on the laptop afterwards, so all four systems are timed on the same hardware. It trains both runs and checks System D. Every step is safe to rerun
after a disconnect: finished steps are skipped and training resumes from its last checkpoint. The
notebook's first cell lists what to upload and how to add the `GITHUB_TOKEN` secret for a private repo.

### Copying Colab artifacts back to the laptop

1. In Colab, run the notebook's last section. It writes `MyDrive/rjm/export/rjm-colab-artifacts.zip`
   with both final models (`final/` plus `meta.json`, `training_config.yaml`, `train_log.jsonl`), the
   negatives and the fine-tuned index. Checkpoints are left out: they only matter for resuming training,
   and they stay on Drive.
2. Download the zip (Drive web page or Google Drive for desktop) and extract it **in the repository root**.
   The paths inside start with `artifacts/`:

   ```powershell
   Expand-Archive rjm-colab-artifacts.zip -DestinationPath . -Force
   ```

   This replaces `artifacts/negatives/{random,hard}.parquet` with the Colab copies. That is intended:
   each model's `meta.json` records the exact negatives file it was trained on.
3. Check that everything loads and that System D runs:

   ```bash
   .venv/Scripts/python scripts/search.py --system finetuned_rerank --demo
   .venv/Scripts/python -m pytest -m integration     # the System D test now runs instead of skipping
   ```

The fine-tuned index stores the model as `models/biencoder_hard/final` (relative to `artifacts/`), so it
loads at a different path. It still checks the corpus: your local `data/processed/` must be the labels-v1
corpus, which it is unless it was rebuilt with `--unfreeze`.

## Known limitations of the weak labels

Training labels come from a category → job-family mapping (`configs/labels.yaml`, approved
2026-10-26), not from human judgments. These weaknesses were reviewed and accepted. Counts refer to
the 10,000-job corpus; see `docs/LABEL_MAPPING_REVIEW.md` for the full numbers.

- **ARTS is weakly mapped.** Only about 33 jobs are highly relevant (grade 2), against 650+
  partially relevant ones. About half the ARTS resumes are *language arts teachers*, for whom
  teaching jobs are the right answer but count only as partially relevant.
- **PUBLIC-RELATIONS is thin.** The corpus has only about 64 PR jobs, so weak-label results for
  this category mostly reflect its related families (marketing, digital media).
- **INFORMATION-TECHNOLOGY and SALES have many uncertain pairs (about 660 each).** The LinkedIn IT
  and SALE codes appear on many unrelated titles. Those pairs get no label and are never used as
  training negatives, so these categories have the smallest pools of confident negatives.
- **ENGINEERING lists software jobs as related.** That adds about 1,000 software jobs as partially
  relevant, so weak-label recall for ENGINEERING mostly measures software retrieval.
- **AUTOMOBILE (36 resumes) and BPO (22 resumes) are noisy.** Many headlines are off-topic (claims
  adjusters, ETL developers, network engineers). Per-category metrics for them are unreliable.
- **Some ADVOCATE and APPAREL family matches are strays.** Examples are "Registered Nurse Case
  Manager" and "Social Services Attorney" (advocacy), and grocery merchandisers and beauty advisors
  (apparel). The counts are small.
- **FITNESS is thin (accepted).** It has 21 grade-2 jobs, just above the cutoff of 20, and 24
  related ones. Athletic trainers and therapy aides are related rather than highly relevant (D49).
  The related gym/spa/recreation family is restricted to fitness-type titles (D54).
- **AVIATION is thin (accepted).** It has 49 grade-2 jobs. Every aircraft-maintenance posting in
  the corpus is already matched, so the corpus simply has few of them. Most AVIATION resumes are
  mechanics and supply specialists, while many of the 49 jobs are aerospace engineering, airport
  and pilot roles. About 650 mechanic, maintenance and engineering jobs count as partially relevant.
- **2.5% of hard negatives are random (accepted).** For 344 of the 13,920 training pairs (43 of
  1,740 training resumes, 31 of them ACCOUNTANT, then FINANCE 6 and SALES 3), the BM25 top 100 has no
  job that is confidently irrelevant, because it is filled with related finance and accounting
  postings. Those pairs get a random eligible negative instead (D60). The ablation results report
  this count.
- **All labels are category-level.** Every resume in a category shares the same positives, and
  weak-label errors can produce false negatives during hard-negative mining. That is why the
  primary evaluation uses manually reviewed judgments.

Future work: **route resumes by headline** (e.g. send ARTS resumes headed "... teacher" to the
teaching family) instead of relying on the category alone.

To review the weak-label mapping after editing `configs/labels.yaml`:

```bash
.venv/Scripts/python scripts/review_label_mapping.py
```
