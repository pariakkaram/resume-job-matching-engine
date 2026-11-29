"""Phase 7: the Gradio app's core prediction function and HTML rendering (no browser, no downloads)."""

import pytest

from src.app.gradio_app import DEMO_RESUME, MatchingService, build_app, predict, render_html
from src.config import load_config
from src.data.prepare import prepare_data
from src.errors import MissingArtifactError
from src.retrieval.pipeline import MatchingPipeline, build_index, load_corpus
from src.retrieval.reranker import CrossEncoderReranker

from .conftest import FakeCrossEncoder

IT_RESUME = "Software engineer. Python, Java, Linux servers, cloud database work, SQL and helpdesk code."


@pytest.fixture
def service(synthetic_env, fake_encoder_factory):
    configs, _ = synthetic_env
    prepare_data(configs)
    for system in ("bm25", "pretrained"):
        build_index(system, configs, encoder_factory=fake_encoder_factory)
    configs = {**configs, "skills": load_config("skills")}
    corpus = load_corpus(configs["data"])

    def factory(system, cfgs):
        return MatchingPipeline.from_config(system, cfgs, corpus=corpus, encoder_factory=fake_encoder_factory)

    return MatchingService(configs, corpus=corpus, pipeline_factory=factory)


def test_predict_returns_top_k_with_evidence_from_the_real_pipeline(service):
    out = predict(IT_RESUME, "bm25", False, service)
    assert out["status"] == "ok" and out["system"] == "bm25" and not out["fallback_used"]
    k = service.configs["retrieval"]["top_k_final"]
    assert [r["rank"] for r in out["results"]] == list(range(1, min(k, out["n_candidates"]) + 1))
    assert {"Python", "SQL", "Linux"} <= set(out["resume_skills"])
    first = out["results"][0]
    assert first["job_id"] in service.corpus.jobs.index and first["title"]
    assert set(first["matched_skills"]) <= set(out["resume_skills"])
    assert not set(first["missing_skills"]) & set(out["resume_skills"])
    assert first["retrieval_score_name"] == "BM25 score" and first["rerank_score"] is None
    assert out["stage1"] == [] and set(out["timings_ms"]) == {"encode", "retrieve", "rerank", "end_to_end"}


def test_predict_can_show_the_retrieval_stage(service):
    out = predict(IT_RESUME, "pretrained", True, service)
    assert out["show_stages"] and len(out["stage1"]) == out["n_candidates"]
    assert [r["rank"] for r in out["stage1"]] == list(range(1, len(out["stage1"]) + 1))
    assert "Stage 1: retrieval candidates" in render_html(out)


@pytest.mark.parametrize("text", ["", "   \n", None])
def test_empty_input_gives_a_message_not_results(service, text):
    out = predict(text, "bm25", False, service)
    assert out["status"] == "empty" and "Paste a resume" in out["message"]
    assert "rjm-banner" in render_html(out)


def test_unbuilt_and_unknown_systems_give_errors(service):
    out = predict(IT_RESUME, "finetuned", False, service)  # no trained model in the synthetic world
    assert out["status"] == "error" and "not available" in out["message"]
    assert predict(IT_RESUME, "no_such_system", False, service)["status"] == "error"
    assert "Error." in render_html(out)


def test_pipelines_are_loaded_once_and_cached(service):
    calls = []
    original = service._factory
    service._factory = lambda s, c: calls.append(s) or original(s, c)
    predict(IT_RESUME, "bm25", False, service)
    predict(IT_RESUME, "bm25", False, service)
    assert calls == ["bm25"]
    assert service.preload()["finetuned"].startswith("MissingArtifactError")


class _BrokenCrossEncoder(FakeCrossEncoder):
    def __init__(self):
        super().__init__(fail_with=RuntimeError("out of memory"))


def test_fallback_is_shown_prominently(service, fake_encoder_factory):
    configs = service.configs

    def factory(system, cfgs):  # System D over the 'pretrained' index, with a cross-encoder that fails
        spec = {**cfgs["retrieval"]["systems"]["finetuned_rerank"], "model": "pretrained"}
        retrieval = {**cfgs["retrieval"], "systems": {**cfgs["retrieval"]["systems"], "finetuned_rerank": spec}}
        return MatchingPipeline.from_config(
            system, {**cfgs, "retrieval": retrieval}, corpus=service.corpus, encoder_factory=fake_encoder_factory,
            reranker_factory=lambda cfg: CrossEncoderReranker(cfg["model"], model=_BrokenCrossEncoder()),
        )

    service._factory = factory
    out = predict(IT_RESUME, "finetuned_rerank", False, service)
    assert out["status"] == "ok" and out["fallback_used"] and "out of memory" in out["fallback_reason"]
    assert all(r["ranking_stage"] == "biencoder_fallback" for r in out["results"])
    html = render_html(out)
    assert "FALLBACK" in html and "not cross-encoder order" in html


def test_render_html_escapes_everything():
    evil = "<script>alert(1)</script>"
    prediction = {
        "status": "ok", "system_label": evil, "n_candidates": 1, "fallback_used": False, "resume_skills": [evil],
        "timings_ms": {}, "show_stages": False, "stage1": [],
        "results": [{"rank": 1, "job_id": "J1", "title": evil, "company": evil, "location": None, "employment_type": None,
                     "url": 'javascript:"x', "ranking_stage": "bm25", "retrieval_score": 1.0, "retrieval_score_name": "BM25 score",
                     "rerank_score": None, "matched_skills": [evil], "missing_skills": [], "job_skill_count": 1,
                     "skill_overlap": 1.0, "explanation": evil, "snippet": evil}],
    }
    html = render_html(prediction)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert render_html({"status": "error", "message": evil}).count("<script>") == 0


def test_demo_resume_is_labelled_synthetic():
    assert DEMO_RESUME.startswith("DEMO RESUME (synthetic example")


def test_build_app_constructs_the_ui_without_launching(service):
    app = build_app(service, default_system="bm25")
    assert app is not None and type(app).__name__ == "Blocks"


def test_service_requires_processed_data(synthetic_env):
    configs, _ = synthetic_env  # prepare_data not run
    with pytest.raises(MissingArtifactError):
        MatchingService({**configs, "skills": load_config("skills")})


def test_launch_demo_check_answers_with_every_system_without_serving(service, capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "launch_demo.py"
    spec = importlib.util.spec_from_file_location("launch_demo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.check(service, systems=("bm25", "pretrained")) == 0
    assert module.check(service, systems=("bm25", "finetuned")) == 1  # no trained model in the synthetic world
    out = capsys.readouterr().out
    assert "bm25: ok" in out and "finetuned: ERROR" in out and "DEMO RESUME" not in out
