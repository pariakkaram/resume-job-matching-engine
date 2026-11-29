"""Phase 7: vocabulary skill extraction and per-result match evidence."""

import pytest

from src.config import ConfigError, load_config
from src.explainability.match_evidence import EVIDENCE_NOTE, explain
from src.explainability.skills import SkillMatcher, normalize
from src.retrieval.types import RankedJob


@pytest.fixture(scope="module")
def matcher():
    return SkillMatcher.from_config(load_config("skills"))


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Built CNN models in PyTorch; wrote SQL and Python.", {"Deep learning", "PyTorch", "SQL", "Python"}),
        ("python, PYTHON and Python", {"Python"}),  # long terms are case-insensitive
        ("Skilled in CSS and C#", {"CSS", "C#"}),  # 'C' must not match inside CSS or C#
        ("JavaScript developer", {"JavaScript"}),  # 'Java' must not match inside JavaScript
        ("Go to the store. R is a letter. C grade.", set()),  # ambiguous names never match on their own
        ("Golang services and R programming", {"Go", "R"}),  # ... only through their aliases
        ("Google Analytics reports", {"Google Analytics"}),  # longest match wins: not also 'analytics'
        ("CI/CD with Jenkins; CI-CD; ci cd", {"CI/CD"}),  # '/', '-' fold to spaces; case-insensitive
        ("e-learning and eLearning", {"Instructional design"}),
        ("AP clerk", {"Accounts payable"}),  # short terms match case-sensitively as written ...
        ("ap clerk, a pr person", set()),  # ... so lower-case 'ap' and 'pr' do not
        ("C++ and C++11", {"C++"}),
        ("Registered   Nurse", {"Nursing"}),  # any whitespace inside a term
        ("Ｐｙｔｈｏｎ", {"Python"}),  # NFKC: full-width letters
        ("", set()),
    ],
)
def test_extract_follows_the_documented_rules(matcher, text, expected):
    assert matcher.extract(text) == expected


def test_find_reports_non_overlapping_spans_with_canonical_names(matcher):
    spans = matcher.find("Microsoft Excel and Google Analytics")
    assert [name for _, _, name in spans] == ["Excel", "Google Analytics"]
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))


def test_normalize_keeps_one_character_per_folded_character():
    assert normalize("a-b_c/d") == "a b c d"


def test_vocabulary_errors_are_reported():
    with pytest.raises(ConfigError, match="defined twice"):
        SkillMatcher([{"name": "SQL"}, {"name": "SQL"}])
    with pytest.raises(ConfigError, match="two skills"):
        SkillMatcher([{"name": "Lending", "aliases": ["loans"]}, {"name": "Credit", "aliases": ["Loans"]}])
    with pytest.raises(ConfigError, match="never match"):
        SkillMatcher([{"name": "R", "match_name": False}])
    with pytest.raises(ConfigError):
        SkillMatcher.from_config({"skills": []})


def test_case_sensitive_flag_forces_case():
    m = SkillMatcher([{"name": "Spark", "case_sensitive": True}])
    assert m.extract("Spark jobs") == {"Spark"} and m.extract("a spark of joy") == set()


def _ranked(stage="cross_encoder", rerank=2.5):
    return RankedJob("J1", 1, 0.71, rerank, stage)


def test_explain_lists_matched_and_missing_skills_with_a_defined_overlap(matcher):
    job = {"job_title": "Reporting Specialist", "company": "Acme", "location": "Remote", "job_description": "SQL, Python, Tableau and AWS."}
    ev = explain({"SQL", "Python", "Excel"}, job, "Reporting Specialist. SQL, Python, Tableau and AWS.", _ranked(), matcher)
    assert ev.matched_skills == ["Python", "SQL"]
    assert ev.missing_skills == ["AWS", "Tableau"]  # in the job, not in the resume; Excel is not listed
    assert ev.job_skill_count == 4 and ev.skill_overlap == pytest.approx(0.5)
    assert "2 of 4 skills" in ev.explanation and "raw cross-encoder score +2.50" in ev.explanation
    assert EVIDENCE_NOTE in ev.explanation
    assert ev.title == "Reporting Specialist" and ev.rerank_score == 2.5 and ev.retrieval_score_name == "cosine similarity"


def test_explain_handles_jobs_without_skills_and_bm25_scores(matcher):
    ev = explain({"Python"}, {"job_title": "Mystery role", "job_description": "Great team."}, "Mystery role. Great team.",
                 _ranked("bm25", None), matcher)
    assert ev.skill_overlap is None and ev.matched_skills == [] and ev.missing_skills == []
    assert "No skill from the vocabulary" in ev.explanation and "BM25 score" in ev.explanation


def test_explain_labels_the_fallback(matcher):
    ev = explain(set(), {"job_description": "Python"}, "Python", _ranked("biencoder_fallback", None), matcher)
    assert "fallback" in ev.explanation and ev.rerank_score is None


def test_real_vocabulary_loads_with_unique_terms(matcher):
    assert len(matcher.skills) == len(load_config("skills")["skills"])
    assert matcher.category("Python") == "programming"
