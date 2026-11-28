"""Per-stage latency of a retrieval system, measured on the evaluation queries themselves.

Protocol (``evaluation.yaml: latency``, spec section 9):

* ``warmup_runs`` queries are answered first and discarded (model warm-up, caches, lazy init).
* Then the queries are answered ``repeats`` times; every timed call contributes one row with the
  stage timings that ``MatchingPipeline.search`` records: ``encode``, ``retrieve``, ``rerank``,
  ``end_to_end`` (milliseconds). ``end_to_end`` includes query preprocessing.
* Excluded by construction: model loading, corpus encoding and index building (they happen before
  the first call), and evaluation bookkeeping.
* Measurements are only comparable between systems run on the same hardware in the same process;
  the report records the hardware and never mixes CPU and GPU runs.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src.retrieval.types import SearchResult

STAGES = ("encode", "retrieve", "rerank", "end_to_end")


def timed_search(
    pipeline: Any,
    queries: Mapping[str, str],
    latency_cfg: Mapping[str, Any],
    *,
    top_k_retrieve: int | None = None,
    top_k_final: int | None = None,
) -> tuple[dict[str, SearchResult], pd.DataFrame]:
    """Answer every query with warm-up and repeats; return the last pass's results and all timings.

    Returns ``(results, timings)``: ``results`` maps query ID to the ``SearchResult`` of the final
    timed pass; ``timings`` has one row per timed call with ``query_id``, ``repeat`` and one column
    per stage in milliseconds.
    """
    ids = list(queries)
    if not ids:
        return {}, pd.DataFrame(columns=["query_id", "repeat", *STAGES])
    warmup = int(latency_cfg.get("warmup_runs", 0))
    repeats = max(1, int(latency_cfg.get("repeats", 1)))
    for i in range(warmup):
        pipeline.search(queries[ids[i % len(ids)]], top_k_retrieve, top_k_final)

    results: dict[str, SearchResult] = {}
    rows = []
    for repeat in range(repeats):
        for query_id in ids:
            result = pipeline.search(queries[query_id], top_k_retrieve, top_k_final)
            results[query_id] = result
            rows.append({"query_id": query_id, "repeat": repeat, **{s: float(result.timings_ms.get(s, 0.0)) for s in STAGES}})
    return results, pd.DataFrame(rows)


def summarize_latency(timings: pd.DataFrame, percentiles: Sequence[float] = (50, 95)) -> dict[str, dict[str, float]]:
    """``{stage: {mean, p50, p95, ..., n}}`` in milliseconds over every timed call."""
    summary: dict[str, dict[str, float]] = {}
    for stage in STAGES:
        if stage not in timings or timings.empty:
            continue
        values = timings[stage].to_numpy(dtype=float)
        stats = {"mean": float(values.mean()), "n": int(len(values))}
        for p in percentiles:
            stats[f"p{int(p)}"] = float(np.percentile(values, p))
        summary[stage] = stats
    return summary
