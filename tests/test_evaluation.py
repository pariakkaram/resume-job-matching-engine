"""Phase 6: the evaluation runner, latency, bootstrap, reports and the ablation, on synthetic data."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, resolve_path
from src.data.prepare import prepare_data
from src.errors import LeakageError, MissingArtifactError
from src.evaluation import ablation as ablation_mod
from src.evaluation.evaluate import (
    NOT_RUN,
    evaluate,
    held_out_resumes,
    manual_judgments,
    query_metrics,
    sample_resumes,
    weak_judgments,
)
from src.evaluation.latency import STAGES, summarize_latency, timed_search
from src.evaluation.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from src.evaluation.reports import add_bootstrap, paired_bootstrap, results_table, write_reports
from src.retrieval.pipeline import MatchingPipeline, build_index
from src.retrieval.types import SearchResult
from src.training.pairs import load_training_data


@pytest.fixture
def eval_env(synthetic_env, fake_encoder_factory):
    """Synthetic processed data with BM25 and 'pretrained' (fake encoder) indexes; no fine-tuned model."""
    configs, _ = synthetic_env
    configs = dict(configs)
    configs["evaluation"] = load_config("evaluation", smoke_test=False)
    configs["evaluation"]["latency"]["warmup_runs"] = 2
    configs["evaluation"]["bootstrap"]["n_resamples"] = 200
    prepare_data(configs)
    for system in ("bm25", "pretrained"):
        build_index(system, configs, encoder_factory=fake_encoder_factory)
    data = load_training_data(configs["data"])

    def factory(system, cfgs):
        return MatchingPipeline.from_config(system, cfgs, corpus=data.corpus, encoder_factory=fake_encoder_factory)

    return configs, data, factory


def test_weak_evaluation_scores_every_test_resume_and_marks_missing_systems(eval_env):
    configs, data, factory = eval_env
    result = evaluate(configs, judgments="weak", data=data, pipeline_factory=factory)
    test_ids = set(held_out_resumes(data)["resume_id"])
    by_system = {o.system: o for o in result.systems}
    assert by_system["bm25"].evaluated and by_system["pretrained"].evaluated
    for system in ("finetuned", "finetuned_rerank"):  # no trained model in the synthetic world
        assert by_system[system].status == "not_run" and "MissingArtifactError" in by_system[system].reason
    for system in ("bm25", "pretrained"):
        rows = result.per_query[result.per_query["system"] == system]
        assert set(rows["resume_id"]) == test_ids  # test resumes only, every one of them
    metrics = result.metrics.set_index("system")
    assert metrics.loc["finetuned", "status"] == "not_run" and math.isnan(metrics.loc["finetuned", "ndcg@10"])
    assert metrics.loc["bm25", "n_queries"] == len(test_ids)
    assert 0 <= metrics.loc["bm25", "ndcg@10"] <= 1
    assert result.config["judgments"] == "weak" and result.config["split"] == "test"
    assert result.config["dataset"]["corpus_fingerprint"] == data.corpus.fingerprint
    assert not result.provisional


def test_per_query_metrics_match_a_direct_recomputation(eval_env):
    configs, data, factory = eval_env
    result = evaluate(configs, systems=["bm25"], judgments="weak", data=data, pipeline_factory=factory)
    rels = weak_judgments(data, held_out_resumes(data))
    pipeline = factory("bm25", configs)
    for row in result.per_query.head(5).to_dict("records"):
        text = str(data.resumes.loc[row["resume_id"], "resume_text"])
        ranked = [j.job_id for j in pipeline.search(text, 50, 50).results]
        r = rels[row["resume_id"]]
        assert row["ndcg@10"] == pytest.approx(ndcg_at_k(ranked, r, 10))
        assert row["mrr"] == pytest.approx(reciprocal_rank(ranked, r, 1))
        assert row["mrr_strict"] == pytest.approx(reciprocal_rank(ranked, r, 2))
        expected = recall_at_k(ranked, r, 10)
        if expected is None:
            assert math.isnan(row["recall@10"])
        else:
            assert row["recall@10"] == pytest.approx(expected)
    assert result.metrics.set_index("system").loc["bm25", "mrr"] == pytest.approx(result.per_query["mrr"].mean())


def test_query_metrics_on_a_hand_built_list():
    cfg = load_config("evaluation", smoke_test=False)
    rels = {"a": 2, "b": 0, "c": 1}
    out = query_metrics(["b", "c", "x", "a"], rels, cfg)
    assert out["mrr"] == pytest.approx(1 / 2) and out["mrr_strict"] == pytest.approx(1 / 4)
    assert out["recall@10"] == pytest.approx(1.0) and out["judged@10"] == pytest.approx(3 / 4)
    assert out["n_relevant"] == 2 and out["n_judged"] == 3 and out["n_retrieved"] == 4
    assert math.isnan(query_metrics(["b"], {"b": 0}, cfg)["recall@50"])  # undefined recall is NaN, not 0
    assert out["max_recall@10"] == 1.0
    many = {f"j{i}": 1 for i in range(40)}  # 40 relevant jobs: a perfect top 10 reaches only 10/40
    assert query_metrics([f"j{i}" for i in range(50)], many, cfg)["max_recall@10"] == pytest.approx(0.25)
    assert query_metrics([f"j{i}" for i in range(50)], many, cfg)["recall@10"] == pytest.approx(0.25)


def test_sample_resumes_is_seeded_stratified_and_stable(eval_env):
    _, data, _ = eval_env
    resumes = held_out_resumes(data)
    n_categories = resumes["resume_category"].nunique()
    sample = sample_resumes(resumes, n_categories, seed=42)
    assert sample["resume_category"].nunique() == n_categories  # one per category before any repeats
    assert sample.equals(sample_resumes(resumes, n_categories, seed=42))
    assert len(sample_resumes(resumes, None, 42)) == len(resumes)
    with pytest.raises(ValueError):
        sample_resumes(resumes, 0, 42)


def test_manual_judgments_must_be_test_resumes(eval_env):
    _, data, _ = eval_env
    test_id = held_out_resumes(data)["resume_id"].iloc[0]
    train_id = data.resumes_in(("train",))["resume_id"].iloc[0]
    job = data.corpus.job_ids[0]
    ok = manual_judgments(pd.DataFrame({"resume_id": [test_id], "job_id": [job], "grade": [2]}), data)
    assert ok == {test_id: {job: 2.0}}
    with pytest.raises(LeakageError):
        manual_judgments(pd.DataFrame({"resume_id": [train_id], "job_id": [job], "grade": [1]}), data)


def test_manual_evaluation_uses_only_judged_resumes_and_is_provisional(eval_env):
    configs, data, factory = eval_env
    resumes = held_out_resumes(data)["resume_id"].iloc[:2].tolist()
    jobs = data.corpus.job_ids[:3]
    rows = [{"resume_id": r, "job_id": j, "grade": g} for r in resumes for j, g in zip(jobs, (2, 1, 0))]
    path = resolve_path("data", configs["evaluation"]["labeling"]["import_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    result = evaluate(configs, systems=["bm25"], judgments="manual", data=data, pipeline_factory=factory)
    assert set(result.per_query["resume_id"]) == set(resumes)
    assert result.provisional and result.config["judged_pairs"] == 6
    assert "manual" in result.title.lower()


def test_manual_evaluation_without_judgments_fails_clearly(eval_env):
    configs, data, factory = eval_env
    with pytest.raises(MissingArtifactError, match="create_labeling_pool"):
        evaluate(configs, systems=["bm25"], judgments="manual", data=data, pipeline_factory=factory)


class _StubPipeline:
    def __init__(self):
        self.calls = 0

    def search(self, text, top_k_retrieve=None, top_k_final=None):
        self.calls += 1
        return SearchResult("stub", [], [], timings_ms={"encode": 1.0, "retrieve": 2.0, "rerank": 0.0, "end_to_end": 3.0 + self.calls})


def test_timed_search_discards_warmups_and_repeats_passes():
    stub = _StubPipeline()
    results, timings = timed_search(stub, {"q1": "a", "q2": "b"}, {"warmup_runs": 3, "repeats": 2})
    assert stub.calls == 3 + 2 * 2
    assert len(timings) == 4 and set(timings["repeat"]) == {0, 1} and set(results) == {"q1", "q2"}
    assert timings["end_to_end"].min() == 3.0 + 4  # warm-up calls (1-3) were not recorded
    summary = summarize_latency(timings, (50, 95))
    assert set(summary) == set(STAGES) and summary["encode"]["mean"] == 1.0 and summary["end_to_end"]["n"] == 4


def test_paired_bootstrap_is_seeded_paired_and_brackets_the_mean():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(60):
        base = rng.uniform(0, 1)
        rows.append({"system": "a", "resume_id": f"R{i}", "m": base})
        rows.append({"system": "b", "resume_id": f"R{i}", "m": base + 0.1})  # b is always exactly 0.1 better
    frame = pd.DataFrame(rows)
    cfg = {"n_resamples": 300, "confidence": 0.95, "seed": 7}
    boot = paired_bootstrap(frame, ["m"], cfg, reference="a")
    assert boot.equals(paired_bootstrap(frame, ["m"], cfg, reference="a"))  # seeded
    mean_a = boot[(boot.system == "a") & (boot.comparison == "mean")].iloc[0]
    assert mean_a.ci_low <= mean_a.estimate <= mean_a.ci_high
    diff = boot[(boot.system == "b") & (boot.comparison == "minus a")].iloc[0]
    # Paired: the per-resume difference is constant, so the interval collapses to it.
    assert diff.estimate == pytest.approx(0.1) and diff.ci_low == pytest.approx(0.1) and diff.ci_high == pytest.approx(0.1)
    assert diff.share_le_zero == 0.0


def test_reports_write_every_file_and_never_invent_numbers(eval_env, tmp_path):
    configs, data, factory = eval_env
    result = evaluate(configs, judgments="weak", data=data, pipeline_factory=factory)
    add_bootstrap(result, configs["evaluation"]["bootstrap"], reference="bm25")
    written = write_reports(result, tmp_path / "run")
    for name in ("metrics.csv", "per_query.csv", "latency.csv", "bootstrap.csv", "results.md", "config.json", "report.md",
                 "plots/metrics.png", "plots/latency.png"):
        assert name in written and written[name].is_file(), name
    table = results_table(result)
    finetuned_line = next(line for line in table.splitlines() if line.startswith("| Fine-tuned bi-encoder |"))
    assert finetuned_line.count(NOT_RUN) == 6  # five metric columns + latency, all N/A
    report = written["report.md"].read_text(encoding="utf-8")
    assert "Weak-label evaluation (secondary)" in report and "Not run" in report
    config = json.loads(written["config.json"].read_text(encoding="utf-8"))
    assert config["systems"]["finetuned"]["status"] == "not_run" and config["environment"]["python"]
    assert set(pd.read_csv(written["per_query.csv"])["system"]) == {"bm25", "pretrained"}


def test_ablation_reports_untrained_arms(eval_env):
    configs, data, _ = eval_env
    result, table = ablation_mod.run_ablation(configs, data=data, build_missing=False)
    assert set(table["run"]) == {"biencoder_random", "biencoder_hard"}
    assert (table["status"] == "not_run").all()  # no trained models in the synthetic world
    md = ablation_mod.ablation_markdown(table)
    assert md.count(NOT_RUN) == 8 and "not run" in md


def test_ablation_evaluates_each_arm_with_its_own_pipeline(eval_env):
    configs, data, factory = eval_env
    seen = []

    def arm_factory(run, cfgs):  # stand-in: each arm searched with a different retriever
        seen.append(run)
        return factory("bm25" if run == "biencoder_hard" else "pretrained", cfgs)

    result, table = ablation_mod.run_ablation(configs, data=data, pipeline_factory=arm_factory)
    assert seen == ["biencoder_random", "biencoder_hard"]
    assert (table["status"] == "evaluated").all()
    assert set(table["label"]) == {"Random negatives", "BM25 hard negatives"}
    assert set(result.per_query["system"]) == {"biencoder_random", "biencoder_hard"}
    add_bootstrap(result, configs["evaluation"]["bootstrap"], reference="biencoder_random")
    assert "hard − random" in ablation_mod.ablation_markdown(table, result.bootstrap)


def test_arm_configs_give_non_default_runs_their_own_index():
    configs = {name: load_config(name, smoke_test=False) for name in ("data", "retrieval", "training", "evaluation")}
    hard = ablation_mod.arm_configs(configs, "biencoder_hard")
    rand = ablation_mod.arm_configs(configs, "biencoder_random")
    assert hard["retrieval"]["faiss"]["index_dir"] == configs["retrieval"]["faiss"]["index_dir"]  # reuses System C's index
    assert rand["retrieval"]["biencoder"]["models"]["finetuned"] == "models/biencoder_random/final"
    assert rand["retrieval"]["faiss"]["index_dir"].endswith("ablation/biencoder_random")
    assert configs["retrieval"]["biencoder"]["models"]["finetuned"] == "models/biencoder_hard/final"  # input untouched
