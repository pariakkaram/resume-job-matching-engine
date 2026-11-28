"""Ranking metrics against hand-computed values: NDCG (Phase 4), MRR, recall and coverage (Phase 6)."""

import math

import pytest

from src.evaluation.metrics import judged_at_k, ndcg_at_k, recall_at_k, reciprocal_rank, relevant_ids

RELS = {"a": 0, "b": 2, "c": 1, "d": 2}


def test_ndcg_exponential_gain_hand_computed():
    # DCG  = (2^0-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4)
    # IDCG = (2^2-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4)   (ideal order d/b, b/d, c)
    dcg = 0 + 3 / math.log2(3) + 1 / 2
    idcg = 3 + 3 / math.log2(3) + 1 / 2
    assert ndcg_at_k(["a", "b", "c"], RELS, 3) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(["a", "b", "c"], RELS, 3) == pytest.approx(2.392789 / 5.392789, abs=1e-6)  # = 0.443702


def test_ndcg_linear_gain_hand_computed():
    dcg = 2 / math.log2(3) + 1 / 2
    idcg = 2 + 2 / math.log2(3) + 1 / 2
    assert ndcg_at_k(["a", "b", "c"], RELS, 3, gain="linear") == pytest.approx(dcg / idcg)


def test_ndcg_edge_cases():
    assert ndcg_at_k(["d", "b", "c"], RELS, 3) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y"], {"x": 0}, 10) == 0.0  # no relevant judged job
    assert ndcg_at_k(["unjudged", "b"], RELS, 1) == 0.0  # unjudged counts as 0; only rank 1 counted
    # IDCG uses every judged job, not only the retrieved ones: a short list cannot reach 1.
    assert ndcg_at_k(["b"], RELS, 10) == pytest.approx(3 / (3 + 3 / math.log2(3) + 1 / 2))
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], RELS, 0)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], RELS, 3, gain="cubic")


# ---- Phase 6: MRR, recall and judgment coverage ------------------------------------------------


def test_reciprocal_rank_thresholds_and_cutoff():
    ranked = ["a", "x", "c", "b"]  # a=0, x unjudged, c=1, b=2
    assert reciprocal_rank(ranked, RELS) == pytest.approx(1 / 3)  # first rel >= 1 is c at rank 3
    assert reciprocal_rank(ranked, RELS, threshold=2) == pytest.approx(1 / 4)  # strict: b at rank 4
    assert reciprocal_rank(ranked, RELS, k=2) == 0.0  # nothing relevant in the top 2
    assert reciprocal_rank(["d"], RELS) == 1.0
    assert reciprocal_rank([], RELS) == 0.0
    with pytest.raises(ValueError):
        reciprocal_rank(ranked, RELS, k=0)


def test_recall_hand_computed_and_undefined_without_relevant_jobs():
    assert relevant_ids(RELS) == {"b", "c", "d"}  # rel >= 1
    assert recall_at_k(["b", "a", "c", "x"], RELS, 2) == pytest.approx(1 / 3)
    assert recall_at_k(["b", "a", "c", "x"], RELS, 10) == pytest.approx(2 / 3)
    assert recall_at_k(["b", "a", "c", "d"], RELS, 4, threshold=2) == pytest.approx(1.0)  # b and d
    assert recall_at_k(["a"], {"a": 0}, 10) is None  # no relevance universe: undefined, not 0
    assert recall_at_k([], RELS, 5) == 0.0


def test_judged_at_k_counts_judgment_coverage():
    assert judged_at_k(["a", "x", "b", "y"], RELS, 4) == pytest.approx(0.5)
    assert judged_at_k(["a", "x"], RELS, 10) == pytest.approx(0.5)  # short list: share of what was returned
    assert judged_at_k([], RELS, 10) == 0.0
