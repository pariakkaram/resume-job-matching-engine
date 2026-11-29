"""Gradio demo: paste a resume, get the top 10 jobs with scores and skill evidence (spec section 11).

The UI is a thin layer. Everything it shows comes from :func:`predict`, a plain function over a
:class:`MatchingService` (the saved indexes, models and job corpus) that is unit-tested without
Gradio, and from :func:`render_html`, which turns a prediction into HTML.

Behaviour:

* Every system can be selected (BM25, pretrained, fine-tuned, fine-tuned + cross-encoder). Models are
  loaded on first use and kept; a system whose model or index is not built shows an error, not results.
* "Show the retrieval stage" adds stage 1 (the candidates before re-ranking) next to the final list.
* Empty input, unbuilt systems and errors produce a clear message. If the cross-encoder cannot be
  used, the results say FALLBACK and why, and are labelled as bi-encoder order.
* Privacy: the resume is processed in memory only. It is never logged (only its length and a hash),
  never written to disk, and Gradio flagging and analytics are off. Skill overlap is a share of
  vocabulary terms, never a probability of fit or of being hired.
"""

from __future__ import annotations

import html
import os
from typing import Any, Callable, Mapping

from src.config import ConfigError, load_config
from src.errors import EmptyInputError, IndexMismatchError, MissingArtifactError
from src.explainability.match_evidence import EVIDENCE_NOTE, explain
from src.explainability.skills import SkillMatcher
from src.retrieval.pipeline import ALL_SYSTEMS, Corpus, MatchingPipeline, RerankerUnavailableError, load_corpus
from src.utils.logging_utils import describe_text, get_logger

log = get_logger(__name__)

CONFIG_NAMES = ("data", "retrieval", "skills")
DEFAULT_SYSTEM = "finetuned"
UNAVAILABLE = (MissingArtifactError, IndexMismatchError, RerankerUnavailableError, ConfigError, FileNotFoundError)

# A synthetic demo resume written for this project (not taken from the dataset).
DEMO_RESUME = """DEMO RESUME (synthetic example, not a real person)

Data analyst with five years of experience turning business data into decisions.

Experience
- Built SQL pipelines and Tableau dashboards for sales and finance teams; automated weekly reporting in Python (pandas).
- Ran A/B tests and regression analysis to measure marketing campaigns; presented results to stakeholders.
- Maintained Excel models (pivot tables, VLOOKUP) for budgeting and forecasting.
- Trained a machine learning model (scikit-learn) to predict customer churn.

Skills: SQL, Python, Tableau, Power BI, Excel, statistics, data visualization, stakeholder management, Agile.
Education: BSc in Economics.
"""

SYSTEM_NOTES = {
    "bm25": "keyword match; fastest",
    "pretrained": "off-the-shelf embeddings",
    "finetuned": "fine-tuned embeddings; best measured so far",
    "finetuned_rerank": "fine-tuned + cross-encoder; slow on CPU (about 1.5 s)",
}

PipelineFactory = Callable[[str, Mapping[str, Mapping[str, Any]]], MatchingPipeline]


class MatchingService:
    """The saved corpus, skill vocabulary and (lazily loaded, cached) pipelines the app uses."""

    def __init__(
        self,
        configs: Mapping[str, Mapping[str, Any]],
        *,
        corpus: Corpus | None = None,
        matcher: SkillMatcher | None = None,
        pipeline_factory: PipelineFactory | None = None,
    ) -> None:
        self.configs = configs
        self.corpus = corpus or load_corpus(configs["data"])
        self.matcher = matcher or SkillMatcher.from_config(configs["skills"])
        self._factory = pipeline_factory or (lambda system, cfgs: MatchingPipeline.from_config(system, cfgs, corpus=self.corpus))
        self._pipelines: dict[str, MatchingPipeline] = {}
        systems = configs["retrieval"].get("systems") or {}
        self.systems = [s for s in ALL_SYSTEMS if s in systems]
        self.labels = {s: systems[s].get("label", s) for s in self.systems}

    @classmethod
    def from_config(cls, smoke_test: bool = False) -> "MatchingService":
        return cls({name: load_config(name, smoke_test=smoke_test) for name in CONFIG_NAMES})

    def pipeline(self, system: str) -> MatchingPipeline:
        if system not in self.systems:
            raise ConfigError(f"Unknown retrieval method {system!r}; choose one of {self.systems}")
        if system not in self._pipelines:
            self._pipelines[system] = self._factory(system, self.configs)
        return self._pipelines[system]

    def preload(self) -> dict[str, str]:
        """Load every system now; returns ``{system: "ready" | error message}``."""
        status = {}
        for system in self.systems:
            try:
                self.pipeline(system)
                status[system] = "ready"
            except UNAVAILABLE as exc:
                status[system] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        return status

    def job_record(self, job_id: str, pipeline: MatchingPipeline) -> dict[str, Any]:
        record = pipeline.job_metadata(job_id)
        record["job_description"] = self.corpus.jobs.loc[job_id].get("job_description")
        return record


def predict(resume_text: str | None, system: str, show_stages: bool, service: MatchingService) -> dict[str, Any]:
    """Run one query. Returns a JSON-friendly dict with ``status`` = ok | empty | error.

    ``ok`` results hold ``results`` (top-k evidence dicts), ``stage1`` (candidate list, if requested),
    ``resume_skills``, scores, timings and any fallback reason. Nothing here stores the resume.
    """
    if resume_text is None or not str(resume_text).strip():
        return {"status": "empty", "message": "Paste a resume (or load the demo resume) and press Find matching jobs."}
    label = service.labels.get(system, system)
    try:
        pipeline = service.pipeline(system)
    except UNAVAILABLE as exc:
        return {"status": "error", "system": system, "system_label": label,
                "message": f"{label} is not available: {str(exc).splitlines()[0]}"}
    try:
        result = pipeline.search(resume_text)
    except EmptyInputError as exc:
        return {"status": "empty", "message": str(exc)}
    except (IndexMismatchError, RerankerUnavailableError) as exc:
        return {"status": "error", "system": system, "system_label": label, "message": f"{label} failed: {exc}"}

    resume_skills = service.matcher.extract(resume_text)
    evidence = [
        explain(resume_skills, service.job_record(job.job_id, pipeline), str(service.corpus.texts.loc[job.job_id]), job, service.matcher).to_dict()
        for job in result.results
    ]
    stage1 = []
    if show_stages:
        for job in result.candidates:
            meta = pipeline.job_metadata(job.job_id)
            stage1.append({"rank": job.rank, "job_id": job.job_id, "title": meta.get("job_title"),
                           "company": meta.get("company"), "retrieval_score": float(job.retrieval_score)})
    log.info("app query %s via %s -> %d results", describe_text(resume_text), system, len(evidence))
    return {
        "status": "ok",
        "system": system,
        "system_label": label,
        "fallback_used": result.fallback_used,
        "fallback_reason": result.fallback_reason,
        "n_candidates": len(result.candidates),
        "resume_skills": sorted(resume_skills, key=str.casefold),
        "results": evidence,
        "stage1": stage1,
        "show_stages": bool(show_stages),
        "timings_ms": {k: round(v, 1) for k, v in result.timings_ms.items()},
    }


# --------------------------------------------------------------------------------------------
# HTML rendering (pure; escaped)
# --------------------------------------------------------------------------------------------

CSS = """
.rjm-banner {padding: 10px 14px; border-radius: 8px; margin: 6px 0 12px; border: 1px solid var(--border-color-primary);}
.rjm-warn {border-color: #d97706; background: rgba(217, 119, 6, 0.10);}
.rjm-error {border-color: #dc2626; background: rgba(220, 38, 38, 0.08);}
.rjm-card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 12px 14px; margin: 10px 0;
           background: var(--background-fill-secondary);}
.rjm-title {font-size: 1.05em; font-weight: 600;}
.rjm-meta, .rjm-scores, .rjm-note {color: var(--body-text-color-subdued); font-size: 0.9em;}
.rjm-chip {display: inline-block; padding: 1px 8px; margin: 2px 3px 2px 0; border-radius: 999px; font-size: 0.85em;
           border: 1px solid var(--border-color-primary);}
.rjm-have {border-color: #16a34a; background: rgba(22, 163, 74, 0.12);}
.rjm-miss {border-color: #d97706; background: rgba(217, 119, 6, 0.10);}
.rjm-table {width: 100%; border-collapse: collapse; font-size: 0.9em;}
.rjm-table td, .rjm-table th {border-bottom: 1px solid var(--border-color-primary); padding: 4px 6px; text-align: left;}
"""


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _chips(names: list[str], css: str) -> str:
    return "".join(f'<span class="rjm-chip {css}">{_e(n)}</span>' for n in names) or '<span class="rjm-note">none</span>'


def _card(item: Mapping[str, Any]) -> str:
    meta = " · ".join(_e(v) for v in (item.get("company"), item.get("location"), item.get("employment_type")) if v)
    scores = f"{_e(item['retrieval_score_name'])}: {item['retrieval_score']:.3f}"
    if item.get("rerank_score") is not None:
        scores = f"cross-encoder (raw score, not a probability): {item['rerank_score']:+.2f} · stage 1 {scores}"
    if item.get("skill_overlap") is not None:
        n_match = len(item["matched_skills"])
        overlap = (f"Skill overlap: {n_match} of {item['job_skill_count']} job skills "
                   f"({item['skill_overlap']:.0%} of the skill terms detected in the job description)")
    else:
        overlap = "Skill overlap: no vocabulary skill detected in this job description"
    link = f' · <a href="{_e(item["url"])}" target="_blank" rel="noopener noreferrer">posting</a>' if item.get("url") else ""
    return (
        f'<div class="rjm-card"><div class="rjm-title">#{item["rank"]} {_e(item.get("title") or item["job_id"])}</div>'
        f'<div class="rjm-meta">{meta}{" · " if meta else ""}{_e(item["job_id"])}{link}</div>'
        f'<div class="rjm-scores">{scores}</div>'
        f'<div><b>Matched skills:</b> {_chips(item["matched_skills"], "rjm-have")}</div>'
        f'<div><b>In the job, not detected in the resume:</b> {_chips(item["missing_skills"], "rjm-miss")}</div>'
        f'<div class="rjm-note">{_e(overlap)}</div>'
        f'<p>{_e(item["explanation"])}</p>'
        f'<details><summary>Job description excerpt</summary><p class="rjm-note">{_e(item.get("snippet"))}</p></details></div>'
    )


def render_html(prediction: Mapping[str, Any]) -> str:
    """HTML for a prediction (every value escaped)."""
    status = prediction.get("status")
    if status == "empty":
        return f'<div class="rjm-banner">{_e(prediction.get("message"))}</div>'
    if status == "error":
        return f'<div class="rjm-banner rjm-error"><b>Error.</b> {_e(prediction.get("message"))}</div>'
    parts = []
    t = prediction.get("timings_ms", {})
    parts.append(
        f'<div class="rjm-banner"><b>{_e(prediction["system_label"])}</b>: top {len(prediction["results"])} of '
        f'{prediction["n_candidates"]} candidates · {t.get("end_to_end", 0):.0f} ms '
        f'(encode {t.get("encode", 0):.0f}, retrieve {t.get("retrieve", 0):.0f}, re-rank {t.get("rerank", 0):.0f})</div>'
    )
    if prediction.get("fallback_used"):
        parts.append(
            '<div class="rjm-banner rjm-warn"><b>FALLBACK:</b> the cross-encoder could not be used, so these results are in '
            f'bi-encoder order, not cross-encoder order. Reason: {_e(prediction.get("fallback_reason"))}</div>'
        )
    parts.append(f'<div><b>Skills detected in the resume ({len(prediction["resume_skills"])}):</b> '
                 f'{_chips(prediction["resume_skills"], "")}</div>')
    parts.append(f'<p class="rjm-note">{_e(EVIDENCE_NOTE)} Rankings are decision support, not a judgment of a person.</p>')
    parts += [_card(item) for item in prediction["results"]]
    if prediction.get("show_stages") and prediction.get("stage1"):
        rows = "".join(
            f'<tr><td>{r["rank"]}</td><td>{_e(r.get("title"))}</td><td>{_e(r.get("company"))}</td>'
            f'<td>{r["retrieval_score"]:.3f}</td><td>{_e(r["job_id"])}</td></tr>' for r in prediction["stage1"]
        )
        parts.append(
            f'<details open><summary><b>Stage 1: retrieval candidates ({len(prediction["stage1"])}), before re-ranking</b></summary>'
            f'<table class="rjm-table"><tr><th>#</th><th>Title</th><th>Company</th><th>Stage-1 score</th><th>Job ID</th></tr>{rows}</table></details>'
        )
    return "\n".join(parts)


# --------------------------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------------------------


def build_app(service: MatchingService, default_system: str = DEFAULT_SYSTEM):
    """The Gradio Blocks UI. All logic lives in :func:`predict` and :func:`render_html`."""
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    import gradio as gr

    if default_system not in service.systems:
        default_system = service.systems[0]
    choices = [(f"{service.labels[s]} ({SYSTEM_NOTES.get(s, '')})", s) for s in service.systems]

    def run(text: str, system: str, show_stages: bool) -> str:
        return render_html(predict(text, system, show_stages, service))

    with gr.Blocks(title="Resume–Job Matching Engine", analytics_enabled=False) as app:
        gr.Markdown(
            "# Resume–Job Matching Engine\n"
            "Paste a resume to retrieve the 50 most similar jobs from a fixed corpus of 10,000 LinkedIn postings and "
            "see the top 10 with scores and skill evidence. The resume is processed in memory and not stored. "
            "Results are decision support, not a hiring decision."
        )
        with gr.Row():
            with gr.Column(scale=3):
                resume = gr.Textbox(label="Resume text", lines=16, max_lines=40,
                                    placeholder="Paste the resume here (plain text).")
                with gr.Row():
                    find = gr.Button("Find matching jobs", variant="primary")
                    demo = gr.Button("Load demo resume (synthetic)")
                    clear = gr.Button("Clear")
            with gr.Column(scale=2):
                system = gr.Radio(choices=choices, value=default_system, label="Retrieval method")
                stages = gr.Checkbox(value=False, label="Show the retrieval stage (top 50) separately from the final ranking")
                gr.Markdown(
                    "Scores are model outputs, not probabilities. *Skill overlap* is the share of skill terms detected in "
                    "the job description that also appear in the resume. Skills are extracted terms, not proof of a skill."
                )
        output = gr.HTML(render_html({"status": "empty", "message": "Results appear here."}))
        find.click(run, inputs=[resume, system, stages], outputs=output, show_progress="full")
        resume.submit(run, inputs=[resume, system, stages], outputs=output, show_progress="full")
        demo.click(lambda: DEMO_RESUME, outputs=resume)
        clear.click(lambda: ("", render_html({"status": "empty", "message": "Results appear here."})), outputs=[resume, output])
    return app
