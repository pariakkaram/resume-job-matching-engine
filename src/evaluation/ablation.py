"""Ablation: bi-encoder fine-tuned with random negatives vs with BM25-mined hard negatives.

Both arms are the training runs in ``training.yaml: runs`` (``biencoder_random``,
``biencoder_hard``). They share the base model, split, positive pairs, step budget and this
evaluation code; only the explicit negatives differ (spec section 8). Each arm is evaluated as a
System-C-style retriever (fine-tuned bi-encoder + FAISS, no re-ranking) on the same test resumes
with the same judgments, through :func:`src.evaluation.evaluate.evaluate`.

Each arm needs its own FAISS index. The default run (``retrieval.yaml: biencoder.models.finetuned``)
reuses System C's index; other runs get ``<faiss.index_dir>/ablation/<run_name>/finetuned``. Indexes
are built when missing (``build_missing``) and reused while current.

The table also reports each arm's negative sources from ``artifacts/negatives/<mode>.meta.json``,
in particular how many hard-negative pairs were filled at random (``random_fallback``; 344 of
13,920 on labels-v1, D60), and the training run's checkpoint-selection score on validation resumes.
Arms whose model has not been trained are reported as not run.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

from src.config import resolve_path
from src.errors import MissingArtifactError
from src.evaluation.evaluate import NOT_RUN, EvalResult, PipelineFactory, evaluate
from src.retrieval.pipeline import EncoderFactory, MatchingPipeline, build_index, default_encoder_factory
from src.training.pairs import TrainingData, load_training_data, resolve_run_config, run_names
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import read_json

log = get_logger(__name__)

ABLATION_SYSTEM = "finetuned"


def run_model_ref(training_cfg: Mapping[str, Any], run_name: str) -> str:
    """Artifacts-relative path of a run's final model, e.g. ``models/biencoder_hard/final``."""
    run_cfg = resolve_run_config(training_cfg, run_name)
    return f"{run_cfg['trainer'].get('output_dir', 'models')}/{run_name}/final"


def arm_configs(configs: Mapping[str, Mapping[str, Any]], run_name: str) -> dict[str, dict[str, Any]]:
    """Configs whose ``finetuned`` system is ``run_name``'s model, with its own index directory."""
    arm = {k: copy.deepcopy(dict(v)) for k, v in configs.items()}
    retrieval = arm["retrieval"]
    ref = run_model_ref(configs["training"], run_name)
    if retrieval["biencoder"]["models"].get("finetuned") != ref:
        retrieval["biencoder"]["models"]["finetuned"] = ref
        retrieval["faiss"]["index_dir"] = f"{retrieval['faiss']['index_dir']}/ablation/{run_name}"
    return arm


def negatives_info(configs: Mapping[str, Mapping[str, Any]], run_name: str) -> dict[str, Any]:
    """Mode, row count and negative sources of the run's negatives file (empty if not built)."""
    run_cfg = resolve_run_config(configs["training"], run_name)
    mode = run_cfg["negatives"]["mode"]
    meta_path = resolve_path("artifacts", run_cfg["negatives"].get("output_dir", "negatives")) / f"{mode}.meta.json"
    info: dict[str, Any] = {"negatives_mode": mode}
    if meta_path.is_file():
        summary = read_json(meta_path).get("summary", {})
        sources = summary.get("negative_source", {})
        info.update(training_pairs=summary.get("pairs"), negatives_rows=summary.get("rows"),
                    negative_sources=sources, random_fallback=sources.get("random_fallback", 0))
    return info


def training_info(configs: Mapping[str, Mapping[str, Any]], run_name: str) -> dict[str, Any]:
    """Checkpoint-selection score and step count from the run's ``meta.json`` (empty if unfinished)."""
    meta_path = resolve_path("artifacts", run_model_ref(configs["training"], run_name)).parent / "meta.json"
    if not meta_path.is_file():
        return {}
    meta = read_json(meta_path)
    if meta.get("status") != "complete":
        return {}
    return {"val_metric": meta.get("metric_for_best_model"), "val_best": meta.get("best_metric"),
            "global_step": meta.get("global_step"), "best_checkpoint": Path(str(meta.get("best_checkpoint") or "")).name or None}


def arm_label(configs: Mapping[str, Mapping[str, Any]], run_name: str) -> str:
    mode = resolve_run_config(configs["training"], run_name)["negatives"]["mode"]
    return {"random": "Random negatives", "hard": "BM25 hard negatives", "none": "In-batch negatives only"}.get(mode, run_name)


def ablation_pipeline_factory(
    configs: Mapping[str, Mapping[str, Any]],
    *,
    build_missing: bool = True,
    encoder_factory: EncoderFactory = default_encoder_factory,
    corpus=None,
) -> PipelineFactory:
    """Factory that maps an arm (run name) to a System-C pipeline over that run's model and index."""

    def factory(run_name: str, _configs: Mapping[str, Mapping[str, Any]]) -> MatchingPipeline:
        arm = arm_configs(configs, run_name)
        model_dir = resolve_path("artifacts", arm["retrieval"]["biencoder"]["models"]["finetuned"])
        if not model_dir.is_dir():
            raise MissingArtifactError(f"Run '{run_name}' has no trained model at {model_dir}. Train it: python scripts/train.py --run {run_name}")
        if build_missing:
            build_index(ABLATION_SYSTEM, arm, corpus=corpus, encoder_factory=encoder_factory)
        return MatchingPipeline.from_config(ABLATION_SYSTEM, arm, corpus=corpus, encoder_factory=encoder_factory)

    return factory


def run_ablation(
    configs: Mapping[str, Mapping[str, Any]],
    *,
    judgments: str = "weak",
    max_resumes: int | None = None,
    data: TrainingData | None = None,
    pipeline_factory: PipelineFactory | None = None,
    build_missing: bool = True,
) -> tuple[EvalResult, pd.DataFrame]:
    """Evaluate every training run as a System-C retriever; returns the result and the ablation table."""
    data = data or load_training_data(configs["data"])
    runs = run_names(configs["training"])
    factory = pipeline_factory or ablation_pipeline_factory(configs, build_missing=build_missing, corpus=data.corpus)
    labels = {run: arm_label(configs, run) for run in runs}
    result = evaluate(configs, systems=runs, judgments=judgments, max_resumes=max_resumes, data=data,
                      pipeline_factory=factory, labels=labels,
                      title=f"Ablation: random vs BM25 hard negatives ({'manual judgments' if judgments == 'manual' else 'weak labels'})")
    rows = []
    for row in result.metrics.to_dict("records"):
        run = row["system"]
        rows.append({"run": run, **row, **negatives_info(configs, run), **training_info(configs, run)})
    table = pd.DataFrame(rows)
    result.config["ablation"] = {r["run"]: {k: r.get(k) for k in ("negatives_mode", "training_pairs", "random_fallback", "val_best")} for r in rows}
    return result, table


def ablation_markdown(table: pd.DataFrame, bootstrap: pd.DataFrame | None = None, reference: str = "biencoder_random") -> str:
    """The ablation table, the negative sources of each arm, and the paired difference of hard vs random."""
    metrics = ("ndcg@10", "mrr", "recall@10", "recall@50")
    head = "| Arm | Negatives | Training pairs | Random-filled negatives | Val NDCG@10 (best) | NDCG@10 | MRR | Recall@10 | Recall@50 |"
    lines = [head, "|---|---|---:|---:|---:|---:|---:|---:|---:|"]

    def num(v, d=4):
        return "–" if v is None or (isinstance(v, float) and v != v) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))

    for r in table.to_dict("records"):
        pairs = r.get("training_pairs")
        fallback = r.get("random_fallback")
        fb = "–" if fallback is None or pairs is None else (f"{fallback} ({fallback / pairs:.1%})" if r.get("negatives_mode") == "hard" else "all (random arm)")
        if r["status"] != "evaluated":
            cells = [NOT_RUN] * 4
        else:
            cells = [num(r.get(m)) for m in metrics]
        lines.append(f"| {r['label']} (`{r['run']}`) | {r.get('negatives_mode')} | {num(pairs)} | {fb} | {num(r.get('val_best'))} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Same base model, split, positive pairs, step budget and evaluation code; only the explicit negatives differ. "
                 "The hard-negative arm is read as BM25 negatives plus the random-filled share shown above (D60).")
    if bootstrap is not None and not bootstrap.empty:
        ref = f"minus {reference}"
        diff = bootstrap[bootstrap["comparison"] == ref]
        if not diff.empty:
            lines += ["", f"Paired difference (hard − random) with 95% bootstrap intervals:", "",
                      "| Metric | Difference | Interval | Share of resamples ≤ 0 |", "|---|---:|---|---:|"]
            for r in diff.to_dict("records"):
                lines.append(f"| {r['metric']} | {r['estimate']:+.4f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | {r['share_le_zero']:.3f} |")
    not_run = table[table["status"] != "evaluated"]
    if len(not_run):
        lines += [""] + [f"- `{r['run']}` not run: {r['reason']}" for r in not_run.to_dict("records")]
    return "\n".join(lines)
