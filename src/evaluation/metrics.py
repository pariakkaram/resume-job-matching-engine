"""Pure ranking-metric functions (docs/ARCHITECTURE.md section 6, ``configs/evaluation.yaml``).

Every function scores ONE ranked list of job IDs against ``rels``, a mapping from judged job IDs to
graded relevance (0, 1 or 2). Job IDs missing from ``rels`` are unjudged and count as 0.

* NDCG@k: gain 2^rel - 1 (``exponential``, default) or rel (``linear``); IDCG uses every judged job
  for the query, not only the retrieved ones (``evaluation.yaml: ndcg.ideal: judged``).
* Reciprocal rank: 1 / rank of the first job with rel >= ``threshold`` (default 1; the strict
  variant uses 2), 0 if there is none within the first ``k`` (``k=None`` = the whole list).
* Recall@k: retrieved relevant jobs in the top k / every judged relevant job (rel >= threshold).
  With pooled manual judgments this is *pooled* recall, an upper bound on true recall.
* Judged@k: the share of the top k that has a judgment (coverage of the judgment pool).
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

GAINS = ("exponential", "linear")


def gain_value(rel: float, gain: str = "exponential") -> float:
    """Gain of one graded relevance value: 2^rel - 1 (``exponential``) or rel (``linear``)."""
    if gain == "exponential":
        return 2.0**rel - 1.0
    if gain == "linear":
        return float(rel)
    raise ValueError(f"Unknown gain {gain!r}; expected one of {GAINS}")


def dcg(rels: Sequence[float], gain: str = "exponential") -> float:
    """Discounted cumulative gain of relevance values in rank order (rank 1 has discount log2(2) = 1)."""
    return sum(gain_value(rel, gain) / math.log2(rank + 1) for rank, rel in enumerate(rels, start=1))


def _check_k(k: int | None, allow_none: bool = False) -> None:
    if k is None and allow_none:
        return
    if k is None or k <= 0:
        raise ValueError("k must be positive")


def ndcg_at_k(
    ranked: Sequence[str], rels: Mapping[str, float], k: int, gain: str = "exponential"
) -> float:
    """NDCG@k of one ranked list of IDs.

    ``rels`` maps judged IDs to graded relevance; IDs missing from it count as 0. The ideal ranking
    sorts every judged ID by relevance, so IDCG uses all judged jobs for the query, not only the
    retrieved ones. Returns 0.0 when no judged ID has positive relevance.
    """
    _check_k(k)
    ideal = dcg(sorted((r for r in rels.values() if r > 0), reverse=True)[:k], gain)
    if ideal == 0:
        return 0.0
    return dcg([rels.get(job_id, 0) for job_id in list(ranked)[:k]], gain) / ideal


def reciprocal_rank(
    ranked: Sequence[str], rels: Mapping[str, float], threshold: float = 1, k: int | None = None
) -> float:
    """1 / rank of the first ID with relevance >= ``threshold`` within the first ``k`` (None = all);
    0.0 if there is none."""
    _check_k(k, allow_none=True)
    for rank, job_id in enumerate(list(ranked)[:k] if k else ranked, start=1):
        if rels.get(job_id, 0) >= threshold:
            return 1.0 / rank
    return 0.0


def relevant_ids(rels: Mapping[str, float], threshold: float = 1) -> set[str]:
    """The relevance universe of one query: judged IDs with relevance >= ``threshold``."""
    return {job_id for job_id, rel in rels.items() if rel >= threshold}


def recall_at_k(
    ranked: Sequence[str], rels: Mapping[str, float], k: int, threshold: float = 1
) -> float | None:
    """Share of the query's relevant judged IDs that appear in the first ``k``.

    Returns None when the query has no relevant judged ID (recall is undefined there; averages skip
    such queries and report how many were skipped).
    """
    _check_k(k)
    universe = relevant_ids(rels, threshold)
    if not universe:
        return None
    return len(universe.intersection(list(ranked)[:k])) / len(universe)


def judged_at_k(ranked: Sequence[str], rels: Mapping[str, float], k: int) -> float:
    """Share of the first ``k`` ranked IDs that have a judgment (0.0 for an empty list)."""
    _check_k(k)
    top = list(ranked)[:k]
    if not top:
        return 0.0
    return sum(job_id in rels for job_id in top) / len(top)
