"""Evaluate every retrieval system on the same held-out TEST resumes with one judgment set.

Protocol (``configs/evaluation.yaml``, docs/ARCHITECTURE.md section 6, spec section 9):

* **Queries.** Test resumes only (``splits.parquet``). With manual judgments, the judged test
  resumes; with weak labels, every test resume (or a seeded, category-stratified sample).
* **Judgments.** ``manual`` (primary): ``data/labels/manual_judgments.csv``, pooled and blind
  (``src/evaluation/labeling.py``); unjudged jobs count as 0 and recall is *pooled* recall.
  ``weak`` (secondary): the weak label of the resume's category for every corpus job, uncertain = 0
  (``judgments.unjudged_as``). Weak-label results are always labelled as such.
* **Ranked lists.** Every system returns ``top_k_retrieve`` (50) jobs. For System D the whole
  stage-1 list is re-ranked, so its list is the 50 candidates in cross-encoder order: NDCG@10, MRR
  and Recall@10 measure the re-ranking, and Recall@50 equals System C's by construction.
* **Metrics per query.** NDCG@10, MRR (rel >= 1) and strict MRR (rel = 2) over the full list,
  Recall@10/@50 (rel >= 1), and Judged@10 (judgment coverage). Means are over queries; recall
  skips queries with no relevant judged job and reports how many were skipped.
* **Latency.** Measured on the same queries (``src/evaluation/latency.py``).
* **Missing systems.** A system whose model or index is not built is reported as
  ``not_run`` with the reason; its cells read ``N/A (not yet run)``. Nothing is filled in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.config import ConfigError, resolve_path
from src.data.build_labels import category_grades
from src.data.split import assert_only_splits
from src.errors import IndexMismatchError, LeakageError, MissingArtifactError
from src.evaluation.latency import summarize_latency, timed_search
from src.evaluation.metrics import judged_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from src.retrieval.pipeline import ALL_SYSTEMS, MatchingPipeline, RerankerUnavailableError, system_config
from src.training.pairs import TrainingData, load_training_data
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import environment_info, git_commit, stable_seed, utc_now

log = get_logger(__name__)

TEST_SPLIT = "test"
JUDGMENT_KINDS = ("manual", "weak")
NOT_RUN = "N/A (not yet run)"
METRIC_COLUMNS = ("ndcg@10", "mrr", "mrr_strict", "recall@10", "recall@50", "judged@10")
JUDGMENT_COLUMNS = ("resume_id", "job_id", "grade")

PipelineFactory = Callable[[str, Mapping[str, Mapping[str, Any]]], MatchingPipeline]
Judgments = dict[str, dict[str, float]]  # resume_id -> {job_id: grade}


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------


@dataclass
class SystemOutcome:
    """What happened to one system: evaluated, or not run (with the reason)."""

    system: str
    label: str
    status: str  # "evaluated" | "not_run"
    reason: str | None = None
    rankings: dict[str, list[str]] = field(default_factory=dict)  # resume_id -> ranked job IDs
    fallback_queries: int = 0  # System D queries answered in bi-encoder order (cross-encoder unavailable)
    latency: dict[str, dict[str, float]] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def evaluated(self) -> bool:
        return self.status == "evaluated"


@dataclass
class EvalResult:
    judgments_kind: str  # "manual" | "weak"
    systems: list[SystemOutcome]
    per_query: pd.DataFrame  # one row per (system, resume)
    metrics: pd.DataFrame  # one row per system (not-run systems included, metrics NaN)
    latency_raw: pd.DataFrame  # one row per timed call
    config: dict[str, Any]
    provisional: bool  # fewer judged resumes than judgments.min_judged_resumes
    bootstrap: pd.DataFrame | None = None  # filled by reports.add_bootstrap
    title: str = "Evaluation"


# --------------------------------------------------------------------------------------------
# Queries and judgments
# --------------------------------------------------------------------------------------------


def held_out_resumes(data: TrainingData) -> pd.DataFrame:
    """``resume_id`` and ``resume_category`` of every test resume (sorted by ID)."""
    return data.resumes_in((TEST_SPLIT,))


def sample_resumes(resumes: pd.DataFrame, n: int | None, seed: int) -> pd.DataFrame:
    """A seeded, category-stratified sample of ``n`` resumes (all of them if ``n`` is None or larger).

    Each resume gets a stable priority ``stable_seed(seed, resume_id)``; categories take turns
    (round-robin, in order of their lowest priority) so every category is represented before any
    category gets a second resume.
    """
    if n is None or n >= len(resumes):
        return resumes.reset_index(drop=True)
    if n <= 0:
        raise ValueError("The number of resumes must be positive")
    ranked = resumes.assign(_p=[stable_seed(seed, rid) for rid in resumes["resume_id"]]).sort_values(["_p", "resume_id"])
    ranked["_turn"] = ranked.groupby("resume_category").cumcount()
    chosen = ranked.sort_values(["_turn", "_p", "resume_id"]).head(n)
    return chosen.drop(columns=["_p", "_turn"]).sort_values("resume_id").reset_index(drop=True)


def weak_judgments(data: TrainingData, resumes: pd.DataFrame, unjudged_as: float = 0) -> Judgments:
    """Weak labels for each resume's category over the whole corpus; uncertain counts as ``unjudged_as``."""
    by_category = {cat: category_grades(data.labels, cat) for cat in resumes["resume_category"].unique()}
    return {
        rid: {job: float(unjudged_as if g is None else g) for job, g in by_category[cat].items()}
        for rid, cat in zip(resumes["resume_id"], resumes["resume_category"])
    }


def read_manual_judgments(path: str | Path) -> pd.DataFrame:
    """The imported manual judgments (``resume_id``, ``job_id``, ``grade`` in {0, 1, 2}, ...)."""
    path = Path(path)
    if not path.is_file():
        raise MissingArtifactError(
            f"No manual judgments at {path}. Create the pool with python scripts/create_labeling_pool.py, "
            "grade it, then import it with python scripts/create_labeling_pool.py --import <file>"
        )
    frame = pd.read_csv(path, dtype={"resume_id": str, "job_id": str})
    missing = [c for c in JUDGMENT_COLUMNS if c not in frame]
    if missing:
        raise ValueError(f"{path} lacks columns {missing}")
    if not frame["grade"].isin([0, 1, 2]).all():
        raise ValueError(f"{path} has grades outside 0/1/2")
    if frame.duplicated(["resume_id", "job_id"]).any():
        raise ValueError(f"{path} has duplicate (resume_id, job_id) judgments")
    return frame


def manual_judgments(frame: pd.DataFrame, data: TrainingData) -> Judgments:
    """``{resume_id: {job_id: grade}}`` from imported judgments; every resume must be a test resume."""
    try:
        assert_only_splits(frame, data.splits, (TEST_SPLIT,), "manual judgments")
    except LeakageError as exc:
        raise LeakageError(f"{exc}. Manual judgments must be made on test resumes only.") from exc
    unknown = set(frame["job_id"]) - set(data.corpus.texts.index)
    if unknown:
        raise IndexMismatchError(f"{len(unknown)} judged jobs are not in the corpus, e.g. {sorted(unknown)[0]}")
    out: Judgments = {}
    for rid, job, grade in zip(frame["resume_id"], frame["job_id"], frame["grade"]):
        out.setdefault(rid, {})[job] = float(grade)
    return out


# --------------------------------------------------------------------------------------------
# Per-query metrics
# --------------------------------------------------------------------------------------------


def query_metrics(ranked: Sequence[str], rels: Mapping[str, float], eval_cfg: Mapping[str, Any]) -> dict[str, float]:
    """Every metric of one ranked list (NaN for an undefined recall)."""
    ndcg = eval_cfg["ndcg"]
    mrr = eval_cfg["mrr"]
    recall = eval_cfg["recall"]
    threshold = float(recall.get("relevance_threshold", 1))
    out = {
        f"ndcg@{ndcg['k']}": ndcg_at_k(ranked, rels, int(ndcg["k"]), ndcg.get("gain", "exponential")),
        "mrr": reciprocal_rank(ranked, rels, float(mrr.get("relevance_threshold", 1)), mrr.get("k")),
        "mrr_strict": reciprocal_rank(ranked, rels, 2, mrr.get("k")),
    }
    n_relevant = sum(1 for r in rels.values() if r >= threshold)
    for k in recall.get("ks", [10, 50]):
        value = recall_at_k(ranked, rels, int(k), threshold)
        out[f"recall@{k}"] = np.nan if value is None else value
        # The best any system could score: a top k made only of relevant jobs.
        out[f"max_recall@{k}"] = min(1.0, int(k) / n_relevant) if n_relevant else np.nan
    out["judged@10"] = judged_at_k(ranked, rels, 10)
    out["n_judged"] = len(rels)
    out["n_relevant"] = n_relevant
    out["n_retrieved"] = len(ranked)
    return out


def metric_names(eval_cfg: Mapping[str, Any]) -> list[str]:
    return [f"ndcg@{eval_cfg['ndcg']['k']}", "mrr", "mrr_strict"] + [f"recall@{k}" for k in eval_cfg["recall"].get("ks", [10, 50])] + ["judged@10"]


def per_query_frame(
    outcome: SystemOutcome, judgments: Judgments, categories: Mapping[str, str], eval_cfg: Mapping[str, Any]
) -> pd.DataFrame:
    rows = []
    for rid, ranked in outcome.rankings.items():
        rows.append({"system": outcome.system, "resume_id": rid, "resume_category": categories.get(rid),
                     **query_metrics(ranked, judgments.get(rid, {}), eval_cfg)})
    return pd.DataFrame(rows)


def summarize(outcomes: Sequence[SystemOutcome], per_query: pd.DataFrame, eval_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """One row per system: mean metrics, query counts and latency (NaN for systems not run)."""
    names = metric_names(eval_cfg)
    rows = []
    for o in outcomes:
        row: dict[str, Any] = {"system": o.system, "label": o.label, "status": o.status, "reason": o.reason}
        q = per_query[per_query["system"] == o.system] if not per_query.empty else per_query
        for name in names:
            row[name] = float(q[name].mean()) if o.evaluated and len(q) and q[name].notna().any() else np.nan
        row["n_queries"] = int(len(q)) if o.evaluated else 0
        row["mean_relevant_per_query"] = float(q["n_relevant"].mean()) if o.evaluated and len(q) else np.nan
        for k in eval_cfg["recall"].get("ks", [10, 50]):
            row[f"max_recall@{k}"] = float(q[f"max_recall@{k}"].mean()) if o.evaluated and len(q) else np.nan
            row[f"recall@{k}_undefined_queries"] = int(q[f"recall@{k}"].isna().sum()) if o.evaluated and len(q) else 0
        row["fallback_queries"] = o.fallback_queries
        e2e = o.latency.get("end_to_end", {})
        row["latency_mean_ms"] = e2e.get("mean", np.nan)
        row["latency_p50_ms"] = e2e.get("p50", np.nan)
        row["latency_p95_ms"] = e2e.get("p95", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Running the systems
# --------------------------------------------------------------------------------------------

UNAVAILABLE = (MissingArtifactError, IndexMismatchError, RerankerUnavailableError, ConfigError, FileNotFoundError)


def default_pipeline_factory(corpus=None) -> PipelineFactory:
    return lambda system, configs: MatchingPipeline.from_config(system, configs, corpus=corpus)


def run_system(
    system: str,
    configs: Mapping[str, Mapping[str, Any]],
    queries: Mapping[str, str],
    pipeline_factory: PipelineFactory,
    *,
    label: str | None = None,
) -> SystemOutcome:
    """Answer every query with one system. Unbuilt models or indexes give a ``not_run`` outcome."""
    retrieval_cfg = configs["retrieval"]
    if label is None:
        label = system_config(system, retrieval_cfg).get("label", system) if system in (retrieval_cfg.get("systems") or {}) else system
    try:
        pipeline = pipeline_factory(system, configs)
    except UNAVAILABLE as exc:
        log.warning("%s not evaluated: %s", system, str(exc).splitlines()[0])
        return SystemOutcome(system, label, "not_run", f"{type(exc).__name__}: {str(exc).splitlines()[0]}")
    k = int(retrieval_cfg["top_k_retrieve"])
    results, timings = timed_search(pipeline, queries, configs["evaluation"]["latency"], top_k_retrieve=k, top_k_final=k)
    rankings = {rid: [job.job_id for job in r.results] for rid, r in results.items()}
    fallback = sum(1 for r in results.values() if r.fallback_used)
    if fallback:
        log.warning("%s: %d of %d queries used the bi-encoder fallback", system, fallback, len(results))
    percentiles = configs["evaluation"]["latency"].get("percentiles", [50, 95])
    outcome = SystemOutcome(system, label, "evaluated", None, rankings, fallback, summarize_latency(timings, percentiles))
    outcome.extra["timings"] = timings.assign(system=system)
    return outcome


def evaluation_config(
    configs: Mapping[str, Mapping[str, Any]], data: TrainingData, kind: str, resumes: pd.DataFrame, extra: Mapping[str, Any]
) -> dict[str, Any]:
    """The machine-readable record of what was evaluated, with what, where and when."""
    return {
        "created_at": utc_now(),
        "git_commit": git_commit(),
        "judgments": kind,
        "n_resumes": int(len(resumes)),
        "split": TEST_SPLIT,
        "smoke_test": bool(configs["evaluation"].get("smoke_test")),
        "top_k_retrieve": int(configs["retrieval"]["top_k_retrieve"]),
        "top_k_final": int(configs["retrieval"]["top_k_final"]),
        "dataset": {**data.fingerprints(), "n_jobs": len(data.corpus.job_ids)},
        "models": {
            "biencoder": dict(configs["retrieval"]["biencoder"]["models"]),
            "reranker": configs["retrieval"]["reranker"]["model"],
        },
        "evaluation": {k: v for k, v in configs["evaluation"].items() if k not in ("labeling", "smoke_test")},
        "environment": environment_info(),
        **extra,
    }


def evaluate(
    configs: Mapping[str, Mapping[str, Any]],
    *,
    systems: Sequence[str] | None = None,
    judgments: str = "weak",
    max_resumes: int | None = None,
    data: TrainingData | None = None,
    pipeline_factory: PipelineFactory | None = None,
    labels: Mapping[str, str] | None = None,
    title: str | None = None,
) -> EvalResult:
    """Run ``systems`` (default: all four) on the test resumes and score them with ``judgments``.

    ``pipeline_factory(system, configs)`` builds each system's pipeline (default: from the saved
    indexes); ``labels`` overrides display names, which lets the ablation evaluate arms that are not
    configured systems.
    """
    if judgments not in JUDGMENT_KINDS:
        raise ValueError(f"judgments must be one of {JUDGMENT_KINDS}")
    eval_cfg = configs["evaluation"]
    systems = list(systems or ALL_SYSTEMS)
    data = data or load_training_data(configs["data"])
    resumes = held_out_resumes(data)
    seed = int(eval_cfg.get("labeling", {}).get("seed", 42))

    if judgments == "manual":
        path = resolve_path("data", eval_cfg["labeling"]["import_file"])
        judged = manual_judgments(read_manual_judgments(path), data)
        resumes = resumes[resumes["resume_id"].isin(judged)].reset_index(drop=True)
        resumes = sample_resumes(resumes, max_resumes, seed)
        rels = {rid: judged[rid] for rid in resumes["resume_id"]}
        source = {"judgments_file": str(path), "judged_pairs": int(sum(len(v) for v in rels.values()))}
    else:
        resumes = sample_resumes(resumes, max_resumes, seed)
        rels = weak_judgments(data, resumes, float(eval_cfg["judgments"].get("unjudged_as", 0)))
        source = {"judgments_file": "weak labels (category_job_labels.parquet)"}
    if resumes.empty:
        raise ValueError("No test resumes to evaluate")

    queries = {rid: str(data.resumes.loc[rid, "resume_text"]) for rid in resumes["resume_id"]}
    categories = dict(zip(resumes["resume_id"], resumes["resume_category"]))
    factory = pipeline_factory or default_pipeline_factory(data.corpus)
    log.info("Evaluating %s on %d test resumes with %s judgments", systems, len(queries), judgments)

    outcomes = [run_system(s, configs, queries, factory, label=(labels or {}).get(s)) for s in systems]
    frames = [per_query_frame(o, rels, categories, eval_cfg) for o in outcomes if o.evaluated]
    per_query = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["system", "resume_id", *metric_names(eval_cfg)])
    timings = [o.extra.pop("timings") for o in outcomes if "timings" in o.extra]
    latency_raw = pd.concat(timings, ignore_index=True) if timings else pd.DataFrame()

    min_judged = int(eval_cfg["judgments"].get("min_judged_resumes", 30))
    provisional = judgments == "manual" and len(resumes) < min_judged
    config = evaluation_config(configs, data, judgments, resumes, {
        **source,
        "systems": {o.system: {"status": o.status, "reason": o.reason, "fallback_queries": o.fallback_queries} for o in outcomes},
        "provisional": provisional,
        "resume_categories": {k: int(v) for k, v in resumes["resume_category"].value_counts().sort_index().items()},
    })
    title = title or ("Primary evaluation (manual judgments)" if judgments == "manual" else "Secondary evaluation (weak labels)")
    return EvalResult(judgments, outcomes, per_query, summarize(outcomes, per_query, eval_cfg), latency_raw, config, provisional, title=title)
