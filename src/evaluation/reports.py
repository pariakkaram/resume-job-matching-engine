"""Evaluation outputs: CSVs, Markdown tables, plots, the config record and a short report.

Written to ``results/evaluation/<run_id>/`` (``evaluation.yaml: reports``):

    metrics.csv  per_query.csv  latency.csv  bootstrap.csv  results.md  config.json  report.md
    plots/metrics.png  plots/latency.png          (ablation runs add ablation.md / ablation.csv)

Every number comes from an :class:`~src.evaluation.evaluate.EvalResult`; systems that were not run
appear as ``N/A (not yet run)``, never as a number.

Uncertainty: a **paired bootstrap** over resumes. Each resample draws resumes with replacement and
the SAME draw is used for every system, so differences between systems are paired. The interval is
the percentile interval of the resampled means; for differences against a reference system the
share of resamples where the difference is <= 0 is also reported.
"""

from __future__ import annotations

import math
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.config import resolve_path
from src.evaluation.evaluate import NOT_RUN, EvalResult, metric_names
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import atomic_write, atomic_write_json, atomic_write_text

log = get_logger(__name__)

TABLE_METRICS = ("ndcg@10", "mrr", "recall@10", "recall@50")
TABLE_HEADERS = {"ndcg@10": "NDCG@10", "mrr": "MRR", "mrr_strict": "MRR (rel=2)", "recall@10": "Recall@10",
                 "recall@50": "Recall@50", "judged@10": "Judged@10"}


def output_dir(eval_cfg: Mapping[str, Any], run_id: str | None = None) -> Path:
    """``results/<reports.output_dir>/<run_id>`` (run_id defaults to a timestamp)."""
    reports = eval_cfg.get("reports") or {}
    run_id = run_id or datetime.now().strftime(reports.get("run_id_format", "%Y%m%d-%H%M%S"))
    return resolve_path("results", reports.get("output_dir", "evaluation")) / run_id


# --------------------------------------------------------------------------------------------
# Paired bootstrap
# --------------------------------------------------------------------------------------------


def paired_bootstrap(
    per_query: pd.DataFrame,
    metrics: Sequence[str],
    bootstrap_cfg: Mapping[str, Any],
    reference: str | None = None,
) -> pd.DataFrame:
    """Percentile CIs of each system's mean metric, and of its difference from ``reference``.

    ``per_query`` has columns ``system``, ``resume_id`` and the metrics. Only resumes answered by
    every system are used, so all systems share each resample. NaN values (undefined recall) are
    skipped within a resample. Returns rows ``system, metric, comparison, estimate, ci_low,
    ci_high, share_le_zero, n_resumes, n_resamples`` (``comparison`` is ``mean`` or ``minus <ref>``).
    """
    columns = ["system", "metric", "comparison", "estimate", "ci_low", "ci_high", "share_le_zero", "n_resumes", "n_resamples"]
    if per_query.empty:
        return pd.DataFrame(columns=columns)
    systems = list(dict.fromkeys(per_query["system"]))
    counts = per_query.groupby("resume_id")["system"].nunique()
    shared = sorted(counts[counts == len(systems)].index)
    if not shared:
        return pd.DataFrame(columns=columns)
    n_resamples = int(bootstrap_cfg.get("n_resamples", 1000))
    confidence = float(bootstrap_cfg.get("confidence", 0.95))
    rng = np.random.default_rng(int(bootstrap_cfg.get("seed", 42)))
    draws = rng.integers(0, len(shared), size=(n_resamples, len(shared)))
    lo_q, hi_q = (1 - confidence) / 2 * 100, (1 + confidence) / 2 * 100

    def interval(values: np.ndarray) -> tuple[float, float, np.ndarray]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN resamples (undefined recall)
            means = np.nanmean(values[draws], axis=1)
        valid = means[~np.isnan(means)]
        if not len(valid):
            return math.nan, math.nan, means
        return float(np.percentile(valid, lo_q)), float(np.percentile(valid, hi_q)), means

    rows = []
    for metric in metrics:
        if metric not in per_query:
            continue
        table = per_query.pivot(index="resume_id", columns="system", values=metric).loc[shared, systems]
        for system in systems:
            values = table[system].to_numpy(dtype=float)
            low, high, _ = interval(values)
            rows.append([system, metric, "mean", float(np.nanmean(values)) if np.isfinite(values).any() else math.nan,
                         low, high, math.nan, len(shared), n_resamples])
        if reference is None or reference not in systems:
            continue
        for system in systems:
            if system == reference:
                continue
            diff = table[system].to_numpy(dtype=float) - table[reference].to_numpy(dtype=float)
            low, high, means = interval(diff)
            valid = means[~np.isnan(means)]
            share = float((valid <= 0).mean()) if len(valid) else math.nan
            estimate = float(np.nanmean(diff)) if np.isfinite(diff).any() else math.nan
            rows.append([system, metric, f"minus {reference}", estimate, low, high, share, len(shared), n_resamples])
    return pd.DataFrame(rows, columns=columns)


def add_bootstrap(result: EvalResult, bootstrap_cfg: Mapping[str, Any], reference: str | None = "bm25") -> EvalResult:
    """Attach paired-bootstrap intervals to ``result`` (if enabled in the config)."""
    if not bootstrap_cfg.get("enabled", True):
        return result
    metrics = [m for m in metric_names_from(result) if m != "judged@10"]
    result.bootstrap = paired_bootstrap(result.per_query, metrics, bootstrap_cfg, reference)
    return result


def metric_names_from(result: EvalResult) -> list[str]:
    return metric_names(result.config["evaluation"]) if "evaluation" in result.config else list(TABLE_METRICS)


# --------------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------------


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    return f"{value:.{digits}f}"


def _ci(boot: pd.DataFrame | None, system: str, metric: str, comparison: str = "mean") -> str:
    if boot is None or boot.empty:
        return ""
    row = boot[(boot["system"] == system) & (boot["metric"] == metric) & (boot["comparison"] == comparison)]
    if row.empty or math.isnan(row["ci_low"].iloc[0]):
        return ""
    return f" [{row['ci_low'].iloc[0]:.3f}, {row['ci_high'].iloc[0]:.3f}]"


def results_table(result: EvalResult, metrics: Sequence[str] = TABLE_METRICS, with_ci: bool = True) -> str:
    """The spec section 9 table (plus strict MRR) as Markdown; not-run systems read N/A (not yet run)."""
    shown = list(metrics) + ["mrr_strict"]
    head = "| System | " + " | ".join(TABLE_HEADERS[m] for m in shown) + " | Mean latency (ms) |"
    sep = "|---|" + "---:|" * (len(shown) + 1)
    lines = [head, sep]
    for row in result.metrics.to_dict("records"):
        if row["status"] != "evaluated":
            lines.append(f"| {row['label']} | " + " | ".join([NOT_RUN] * (len(shown) + 1)) + " |")
            continue
        cells = [_fmt(row.get(m)) + (_ci(result.bootstrap, row["system"], m) if with_ci else "") for m in shown]
        lines.append(f"| {row['label']} | " + " | ".join(cells) + f" | {_fmt(row['latency_mean_ms'], 1)} |")
    return "\n".join(lines)


def latency_table(result: EvalResult) -> str:
    lines = ["| System | Stage | Mean (ms) | Median (ms) | p95 (ms) | Calls |", "|---|---|---:|---:|---:|---:|"]
    for o in result.systems:
        if not o.evaluated:
            lines.append(f"| {o.label} | all | {NOT_RUN} | {NOT_RUN} | {NOT_RUN} | – |")
            continue
        for stage, stats in o.latency.items():
            lines.append(f"| {o.label} | {stage} | {_fmt(stats.get('mean'), 1)} | {_fmt(stats.get('p50'), 1)} | "
                         f"{_fmt(stats.get('p95'), 1)} | {stats.get('n', '–')} |")
    return "\n".join(lines)


def difference_table(result: EvalResult, metrics: Sequence[str] = TABLE_METRICS) -> str:
    boot = result.bootstrap
    if boot is None or boot.empty or not boot["comparison"].str.startswith("minus").any():
        return ""
    ref = boot.loc[boot["comparison"].str.startswith("minus"), "comparison"].iloc[0]
    lines = [f"| System ({ref}) | " + " | ".join(TABLE_HEADERS[m] for m in metrics) + " |",
             "|---|" + "---:|" * len(metrics)]
    for system in dict.fromkeys(boot.loc[boot["comparison"] == ref, "system"]):
        cells = []
        for m in metrics:
            row = boot[(boot["system"] == system) & (boot["metric"] == m) & (boot["comparison"] == ref)]
            if row.empty:
                cells.append("–")
                continue
            r = row.iloc[0]
            cells.append(f"{r['estimate']:+.4f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]")
        label = result.metrics.set_index("system").loc[system, "label"]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def per_category_table(result: EvalResult, metric: str = "ndcg@10") -> str:
    """Mean ``metric`` per resume category and system (useful for error analysis)."""
    q = result.per_query
    if q.empty or "resume_category" not in q:
        return ""
    table = q.pivot_table(index="resume_category", columns="system", values=metric, aggfunc="mean")
    counts = q[q["system"] == q["system"].iloc[0]].groupby("resume_category").size()
    labels = result.metrics.set_index("system")["label"]
    systems = list(table.columns)
    lines = ["| Category | Resumes | " + " | ".join(labels.get(s, s) for s in systems) + " |",
             "|---|---:|" + "---:|" * len(systems)]
    for category, row in table.iterrows():
        lines.append(f"| {category} | {counts.get(category, 0)} | " + " | ".join(_fmt(row[s], 3) for s in systems) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------------------------


def plot_metrics(result: EvalResult, path: Path, metrics: Sequence[str] = TABLE_METRICS) -> Path | None:
    """Grouped bar chart of the mean metrics with bootstrap intervals (evaluated systems only)."""
    evaluated = result.metrics[result.metrics["status"] == "evaluated"]
    if evaluated.empty:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.2))
    width = 0.8 / len(evaluated)
    x = np.arange(len(metrics))
    for i, row in enumerate(evaluated.to_dict("records")):
        values = [row[m] for m in metrics]
        err = None
        if result.bootstrap is not None and not result.bootstrap.empty:
            lows, highs = [], []
            for m, v in zip(metrics, values):
                b = result.bootstrap
                hit = b[(b["system"] == row["system"]) & (b["metric"] == m) & (b["comparison"] == "mean")]
                lows.append(v - hit["ci_low"].iloc[0] if len(hit) else 0)
                highs.append(hit["ci_high"].iloc[0] - v if len(hit) else 0)
            err = np.array([lows, highs])
        ax.bar(x + i * width - 0.4 + width / 2, values, width, yerr=err, capsize=3, label=row["label"])
    ax.set_xticks(x, [TABLE_HEADERS[m] for m in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean over test resumes")
    ax.set_title(result.title + (" (provisional)" if result.provisional else ""))
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(path) as tmp:
        fig.savefig(tmp, dpi=150, format="png")
    plt.close(fig)
    return path


def plot_latency(result: EvalResult, path: Path) -> Path | None:
    """Stacked mean stage latency per evaluated system."""
    evaluated = [o for o in result.systems if o.evaluated and o.latency]
    if not evaluated:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 3.6))
    bottoms = np.zeros(len(evaluated))
    for stage in ("encode", "retrieve", "rerank"):
        values = np.array([o.latency.get(stage, {}).get("mean", 0.0) for o in evaluated])
        ax.barh([o.label for o in evaluated], values, left=bottoms, label=stage)
        bottoms += values
    ax.set_xlabel("Mean latency per query (ms)")
    ax.set_title("Latency by stage (" + ("GPU" if result.config["environment"].get("cuda_available") else "CPU") + ")")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(path) as tmp:
        fig.savefig(tmp, dpi=150, format="png")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------------


def hardware_line(env: Mapping[str, Any]) -> str:
    device = f"GPU {env.get('gpu')}" if env.get("cuda_available") else f"CPU ({env.get('processor')}, {env.get('cpu_count')} logical cores)"
    packages = env.get("packages") or {}
    versions = ", ".join(f"{k} {v}" for k, v in packages.items() if v)
    return f"{device}; Python {env.get('python')} on {env.get('platform')}; {versions}"


def report_markdown(result: EvalResult, ablation_md: str | None = None) -> str:
    cfg = result.config
    lat = cfg["evaluation"]["latency"]
    evaluated = [o for o in result.systems if o.evaluated]
    not_run = [o for o in result.systems if not o.evaluated]
    lines = [
        f"# {result.title}",
        "",
        f"Generated automatically on {cfg['created_at']} from commit `{cfg.get('git_commit')}`.",
        "",
    ]
    if cfg.get("smoke_test"):
        lines += ["> **Smoke test.** Tiny subset (CPU). These numbers only show that the pipeline runs; they are not results.", ""]
    if result.judgments_kind == "weak":
        lines += ["> **Weak-label evaluation (secondary).** Relevance comes from the category → job-family rules, not from human "
                  "judgments. Every resume in a category shares the same relevant jobs, so these numbers measure agreement "
                  "with the weak labels, not true relevance.", ""]
    if result.provisional:
        lines += [f"> **Provisional.** Only {cfg['n_resumes']} judged resumes (target ≥ {cfg['evaluation']['judgments']['min_judged_resumes']}).", ""]
    lines += [
        "## Setup",
        "",
        f"- Queries: {cfg['n_resumes']} held-out **test** resumes ({len(cfg.get('resume_categories', {}))} categories).",
        f"- Judgments: {cfg['judgments']} ({cfg.get('judgments_file')})"
        + (f", {cfg['judged_pairs']} judged pairs" if cfg.get("judged_pairs") else "") + ".",
        f"- Corpus: {cfg['dataset']['n_jobs']} jobs, fingerprint `{cfg['dataset']['corpus_fingerprint'][:12]}…`; "
        f"label mapping `{cfg['dataset']['mapping_version'][:12]}…`; splits `{cfg['dataset']['splits_fingerprint'][:12]}…`.",
        f"- Each system returns {cfg['top_k_retrieve']} jobs. System D re-ranks all of them, so its Recall@50 equals System C's.",
        "- NDCG@10 uses gain 2^rel − 1 and IDCG over all judged jobs. MRR counts rel ≥ 1 (strict: rel = 2) over the full list. "
        "Recall counts rel ≥ 1" + (" over the pooled judgments (pooled recall, an upper bound)." if result.judgments_kind == "manual"
                                   else " over every weakly relevant job in the corpus."),
        f"- Latency: {lat.get('warmup_runs')} warm-up queries discarded, {lat.get('repeats')} timed pass(es); model loading, "
        "corpus encoding and index building excluded.",
        f"- Hardware: {hardware_line(cfg['environment'])}.",
        "",
        "## Results",
        "",
        results_table(result),
        "",
    ]
    if result.bootstrap is not None and not result.bootstrap.empty:
        b = cfg["evaluation"]["bootstrap"]
        lines += [f"Brackets: {int(b.get('confidence', 0.95) * 100)}% paired-bootstrap intervals over resumes "
                  f"({b.get('n_resamples')} resamples, seed {b.get('seed')}).", ""]
        diff = difference_table(result)
        if diff:
            lines += ["### Differences from BM25 (paired)", "", diff, ""]
    ceiling = result.metrics[result.metrics["status"] == "evaluated"]
    if len(ceiling) and "max_recall@10" in ceiling:
        first = ceiling.iloc[0]
        lines += [f"Recall ceiling: test resumes have on average {first['mean_relevant_per_query']:.0f} judged-relevant jobs, so even a "
                  f"perfect ranking scores at most Recall@10 = {first['max_recall@10']:.3f} and Recall@50 = {first['max_recall@50']:.3f} "
                  "(mean over resumes). Compare recall between systems, not against 1.", ""]
    for o in evaluated:
        if o.fallback_queries:
            lines += [f"> **{o.label}:** {o.fallback_queries} queries used the bi-encoder fallback (cross-encoder unavailable); "
                      "those rankings are NOT cross-encoder rankings.", ""]
    if not_run:
        lines += ["### Not run", ""] + [f"- **{o.label}**: {o.reason}" for o in not_run] + [""]
    lines += ["## Latency", "", latency_table(result), ""]
    cat = per_category_table(result)
    if cat:
        lines += ["## NDCG@10 by resume category", "", cat, ""]
    if ablation_md:
        lines += ["## Ablation: random vs BM25 hard negatives", "", ablation_md, ""]
    lines += ["## Files", "", "`metrics.csv`, `per_query.csv`, `latency.csv`, `bootstrap.csv`, `results.md`, `config.json`, `plots/`.", ""]
    return "\n".join(lines)


def write_reports(result: EvalResult, out_dir: str | Path, *, plots: bool = True, ablation: pd.DataFrame | None = None,
                  ablation_md: str | None = None) -> dict[str, Path]:
    """Write every output for ``result`` into ``out_dir``; returns the written paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    def csv(name: str, frame: pd.DataFrame) -> None:
        with atomic_write(out / name) as tmp:
            frame.to_csv(tmp, index=False)
        written[name] = out / name

    csv("metrics.csv", result.metrics)
    csv("per_query.csv", result.per_query)
    csv("latency.csv", result.latency_raw)
    if result.bootstrap is not None:
        csv("bootstrap.csv", result.bootstrap)
    atomic_write_json(out / "config.json", result.config)
    written["config.json"] = out / "config.json"
    atomic_write_text(out / "results.md", f"# {result.title}\n\n" + results_table(result) + "\n")
    written["results.md"] = out / "results.md"
    if ablation is not None:
        csv("ablation.csv", ablation)
        atomic_write_text(out / "ablation.md", "# Ablation: random vs BM25 hard negatives\n\n" + (ablation_md or "") + "\n")
        written["ablation.md"] = out / "ablation.md"
    if plots:
        for name, fn in (("metrics.png", plot_metrics), ("latency.png", plot_latency)):
            path = fn(result, out / "plots" / name)
            if path:
                written[f"plots/{name}"] = path
    atomic_write_text(out / "report.md", report_markdown(result, ablation_md))
    written["report.md"] = out / "report.md"
    log.info("Wrote %d evaluation files to %s", len(written), out)
    return written
