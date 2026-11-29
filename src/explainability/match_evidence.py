"""Per-result ranking evidence for a recommended job (spec section 10).

For every recommended job the evidence lists the job's metadata, its scores, the skills detected in
both the resume and the job description, the job's skills not detected in the resume, and a short
explanation. Definitions:

* **Skill overlap** = (job skills also detected in the resume) / (skills detected in the job
  description). It is a share of vocabulary terms, shown as e.g. "4 of 7 job skills", never a
  probability of fit or of being hired. It is None when the job description has no vocabulary skill.
* **Scores** are reported as the model produced them: BM25 score, cosine similarity (bi-encoder) and
  the cross-encoder's raw logit. None of them is calibrated.

Skill matches are extracted evidence that a term appears in a document, not proof that the candidate
has the skill; the explanation says so.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Collection, Mapping

from src.explainability.skills import SkillMatcher
from src.retrieval.types import RankedJob

EVIDENCE_NOTE = "Skills are terms detected in the text (extracted evidence), not proof that the candidate has them."
STAGE_LABELS = {
    "bm25": "BM25 keyword retrieval",
    "biencoder": "bi-encoder similarity",
    "cross_encoder": "cross-encoder re-ranking",
    "biencoder_fallback": "bi-encoder similarity (cross-encoder unavailable: fallback)",
}
RETRIEVAL_SCORE_NAMES = {"bm25": "BM25 score", "biencoder": "cosine similarity"}
MAX_LISTED = 8  # skills named in the one-line explanation; the full lists are in the fields


@dataclass(frozen=True)
class MatchEvidence:
    job_id: str
    rank: int
    title: str | None
    company: str | None
    location: str | None
    employment_type: str | None
    url: str | None
    ranking_stage: str
    retrieval_score: float
    retrieval_score_name: str
    rerank_score: float | None
    matched_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)  # in the job description, not detected in the resume
    job_skill_count: int = 0
    skill_overlap: float | None = None
    explanation: str = ""
    snippet: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _list(names: list[str]) -> str:
    shown = ", ".join(names[:MAX_LISTED])
    return shown + (f" and {len(names) - MAX_LISTED} more" if len(names) > MAX_LISTED else "")


def explanation_text(rank: int, stage: str, retrieval_score: float, score_name: str, rerank_score: float | None,
                     matched: list[str], missing: list[str]) -> str:
    """One short paragraph: why the job is at this rank, and what the skill evidence shows."""
    parts = [f"Ranked #{rank} by {STAGE_LABELS.get(stage, stage)}"]
    if rerank_score is not None:
        parts[0] += f" (raw cross-encoder score {rerank_score:+.2f}; stage-1 {score_name} {retrieval_score:.3f})."
    else:
        parts[0] += f" ({score_name} {retrieval_score:.3f})."
    n_job = len(matched) + len(missing)
    if n_job == 0:
        parts.append("No skill from the vocabulary was detected in the job description, so the ranking rests on the overall text similarity.")
    else:
        if matched:
            parts.append(f"{len(matched)} of {n_job} skills detected in the job description also appear in the resume: {_list(matched)}.")
        else:
            parts.append(f"None of the {n_job} skills detected in the job description was found in the resume; the match comes from the wider text.")
        if missing:
            parts.append(f"Not detected in the resume: {_list(missing)}.")
    parts.append(EVIDENCE_NOTE)
    return " ".join(parts)


def _clean(value: Any) -> Any:
    if value is None:
        return None
    try:
        import pandas as pd

        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def explain(
    resume_skills: Collection[str],
    job: Mapping[str, Any],
    job_text: str,
    ranked: RankedJob,
    matcher: SkillMatcher,
    snippet_chars: int = 280,
) -> MatchEvidence:
    """Evidence for one ranked job. ``job`` is its metadata (``MatchingPipeline.job_metadata``)."""
    job_skills = matcher.extract(job_text)
    resume_skills = set(resume_skills)
    matched = sorted(job_skills & resume_skills, key=str.casefold)
    missing = sorted(job_skills - resume_skills, key=str.casefold)
    stage = ranked.ranking_stage
    score_name = RETRIEVAL_SCORE_NAMES["bm25" if stage == "bm25" else "biencoder"]
    description = str(_clean(job.get("job_description")) or job_text)
    snippet = description[:snippet_chars].rstrip() + ("…" if len(description) > snippet_chars else "")
    return MatchEvidence(
        job_id=ranked.job_id,
        rank=ranked.rank,
        title=_clean(job.get("job_title")),
        company=_clean(job.get("company")),
        location=_clean(job.get("location")),
        employment_type=_clean(job.get("employment_type")),
        url=_clean(job.get("job_posting_url")),
        ranking_stage=stage,
        retrieval_score=float(ranked.retrieval_score),
        retrieval_score_name=score_name,
        rerank_score=None if ranked.rerank_score is None else float(ranked.rerank_score),
        matched_skills=matched,
        missing_skills=missing,
        job_skill_count=len(job_skills),
        skill_overlap=(len(matched) / len(job_skills)) if job_skills else None,
        explanation=explanation_text(ranked.rank, stage, float(ranked.retrieval_score), score_name,
                                     ranked.rerank_score, matched, missing),
        snippet=snippet,
    )
