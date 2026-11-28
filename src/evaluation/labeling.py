"""Pooled, blind manual relevance labelling (spec section 5, ``evaluation.yaml: labeling``).

Export (:func:`create_pool`)
  1. Sample ``n_resumes`` TEST resumes, stratified by category and seeded.
  2. Ask every system in ``labeling.systems`` for its top ``pool_depth`` jobs per resume.
  3. Pool the union of (resume, job) pairs, shuffle each resume's jobs with a seeded hash and number
     them, so neither the order nor the ID reveals which system found a job.
  4. Write, under the data root (all git-ignored except the imported judgments):
       * ``labeling_pool.csv``          one row per pair: ``pair_id``, IDs, job title, company,
                                         location, job text, and empty ``grade`` / ``notes`` columns;
       * ``labeling_pool_resumes.csv``  the resume texts, once per resume (personal data: keep local);
       * ``labeling_pool_key.csv``      which systems retrieved each pair at which rank (do NOT open
                                         it while labelling);
       * ``labeling_pool.meta.json`` and ``labeling_instructions.md`` (the rubric).

Import (:func:`import_judgments`)
  Validates the graded file against the pool (known pair IDs, matching resume and job IDs, grades in
  {0, 1, 2} or blank, no duplicates, test resumes only) and merges the grades into
  ``manual_judgments.csv`` (IDs and grades only, no text; this file is committed). Re-importing a pair
  replaces its grade. Blank grades are skipped and counted.

LLM-assisted candidate judgments (``labeling.llm_assist``) are optional and not implemented; the
core workflow needs no API key. If added, they must go to ``llm_judgments.csv``, never into the
manual file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from src.config import resolve_path
from src.data.split import assert_only_splits
from src.errors import LeakageError, MissingArtifactError
from src.evaluation.evaluate import TEST_SPLIT, UNAVAILABLE, PipelineFactory, default_pipeline_factory, held_out_resumes, sample_resumes
from src.training.pairs import TrainingData
from src.utils.logging_utils import get_logger
from src.utils.reproducibility import atomic_write, atomic_write_json, atomic_write_text, read_json, stable_seed, utc_now

log = get_logger(__name__)

POOL_COLUMNS = ["pair_id", "resume_id", "job_id", "job_title", "company", "location", "job_text", "grade", "notes"]
KEY_COLUMNS = ["pair_id", "resume_id", "job_id", "system", "rank"]
JUDGMENT_FILE_COLUMNS = ["resume_id", "job_id", "grade", "judge", "label_source", "pool_created_at", "imported_at"]
VALID_GRADES = (0, 1, 2)


class LabelingError(ValueError):
    """The labelling pool or a graded file is inconsistent."""


@dataclass(frozen=True)
class LabelingPaths:
    pool: Path
    resumes: Path
    key: Path
    meta: Path
    instructions: Path
    judgments: Path

    @classmethod
    def from_config(cls, labeling_cfg: Mapping[str, Any]) -> "LabelingPaths":
        pool = resolve_path("data", labeling_cfg["export_file"])
        resumes = resolve_path("data", labeling_cfg.get("resumes_file", "labels/labeling_pool_resumes.csv"))
        return cls(
            pool=pool,
            resumes=resumes,
            key=resolve_path("data", labeling_cfg["key_file"]),
            meta=pool.with_suffix(".meta.json"),
            instructions=pool.parent / "labeling_instructions.md",
            judgments=resolve_path("data", labeling_cfg["import_file"]),
        )


# --------------------------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------------------------


def _has_grades(path: Path) -> bool:
    if not path.is_file():
        return False
    frame = pd.read_csv(path, dtype=str)
    return "grade" in frame and frame["grade"].fillna("").str.strip().ne("").any()


def instructions_markdown(labeling_cfg: Mapping[str, Any], n_resumes: int, n_pairs: int) -> str:
    rubric = labeling_cfg.get("rubric") or {}
    lines = [
        "# Labelling instructions",
        "",
        f"The pool has {n_pairs} (resume, job) pairs for {n_resumes} test resumes.",
        "",
        "1. Open `labeling_pool_resumes.csv` to read a resume, and `labeling_pool.csv` for its jobs (same `resume_id`).",
        "2. Fill the `grade` column with 0, 1 or 2 using the rubric below. Leave it blank to skip a pair. `notes` is optional and is not imported.",
        "3. Do not open `labeling_pool_key.csv`: it says which system found each job.",
        "4. Do not change `pair_id`, `resume_id` or `job_id`. The order of rows does not matter.",
        "5. Import: `python scripts/create_labeling_pool.py --import data/labels/labeling_pool.csv --judge <your initials>`",
        "",
        "## Rubric",
        "",
    ]
    for grade in (2, 1, 0):
        lines.append(f"- **{grade}**: {rubric.get(grade, rubric.get(str(grade), ''))}")
    lines += ["", "Judge the fit of the job to the resume's field and level. Grades are decision support for evaluation only, "
              "not a judgment of the person."]
    return "\n".join(lines) + "\n"


def create_pool(
    configs: Mapping[str, Mapping[str, Any]],
    data: TrainingData,
    *,
    pipeline_factory: PipelineFactory | None = None,
    allow_missing: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Export the blind labelling pool; returns a summary. Refuses to overwrite a graded pool unless ``force``."""
    cfg = configs["evaluation"]["labeling"]
    paths = LabelingPaths.from_config(cfg)
    if _has_grades(paths.pool) and not force:
        raise LabelingError(f"{paths.pool} already contains grades. Import them first, or pass --force to overwrite the pool.")
    seed = int(cfg.get("seed", 42))
    depth = int(cfg.get("pool_depth", 10))
    systems: Sequence[str] = list(cfg.get("systems") or [])
    resumes = sample_resumes(held_out_resumes(data), int(cfg.get("n_resumes", 40)), seed)
    assert_only_splits(resumes, data.splits, (TEST_SPLIT,), "labelling pool")
    factory = pipeline_factory or default_pipeline_factory(data.corpus)

    key_rows, missing = [], {}
    for system in systems:
        try:
            pipeline = factory(system, configs)
        except UNAVAILABLE as exc:
            missing[system] = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
            continue
        for rid in resumes["resume_id"]:
            result = pipeline.search(str(data.resumes.loc[rid, "resume_text"]), max(depth, 1), depth)
            if result.fallback_used:
                raise LabelingError(f"{system} used the bi-encoder fallback ({result.fallback_reason}); fix the cross-encoder before pooling.")
            key_rows += [{"resume_id": rid, "job_id": job.job_id, "system": system, "rank": job.rank} for job in result.results]
    if missing and not allow_missing:
        reasons = "; ".join(f"{s}: {r}" for s, r in missing.items())
        raise MissingArtifactError(
            f"Cannot pool every system ({reasons}). Build the missing systems first, or pass --allow-missing to pool "
            "the available ones (judgments then do not cover the missing systems' results)."
        )
    if not key_rows:
        raise LabelingError("No system produced results to pool")

    key = pd.DataFrame(key_rows)
    pairs = key[["resume_id", "job_id"]].drop_duplicates()
    pairs = pairs.assign(_order=[stable_seed(seed, f"{r}|{j}") for r, j in zip(pairs["resume_id"], pairs["job_id"])])
    pairs = pairs.sort_values(["resume_id", "_order"]).reset_index(drop=True)
    pairs["pair_id"] = [f"P{i:05d}" for i in range(1, len(pairs) + 1)]
    key = key.merge(pairs[["resume_id", "job_id", "pair_id"]], on=["resume_id", "job_id"])[KEY_COLUMNS]
    key = key.sort_values(["pair_id", "system"]).reset_index(drop=True)

    jobs = data.corpus.jobs
    def field(job: str, name: str) -> Any:
        value = jobs.loc[job, name] if name in jobs.columns else None
        return None if value is None or (isinstance(value, float) and value != value) else value

    pool = pd.DataFrame({
        "pair_id": pairs["pair_id"],
        "resume_id": pairs["resume_id"],
        "job_id": pairs["job_id"],
        "job_title": [field(j, "job_title") for j in pairs["job_id"]],
        "company": [field(j, "company") for j in pairs["job_id"]],
        "location": [field(j, "location") for j in pairs["job_id"]],
        "job_text": [data.job_text(j) for j in pairs["job_id"]],
        "grade": "",
        "notes": "",
    })[POOL_COLUMNS]
    resume_texts = pd.DataFrame({"resume_id": resumes["resume_id"],
                                 "resume_text": [str(data.resumes.loc[r, "resume_text"]) for r in resumes["resume_id"]]})

    for path, frame in ((paths.pool, pool), (paths.resumes, resume_texts), (paths.key, key)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with atomic_write(path) as tmp:
            frame.to_csv(tmp, index=False, encoding="utf-8")
    meta = {
        "created_at": utc_now(),
        "n_resumes": int(len(resumes)),
        "n_pairs": int(len(pool)),
        "pool_depth": depth,
        "seed": seed,
        "systems": [s for s in systems if s not in missing],
        "missing_systems": missing,
        "pairs_per_system": {s: int(n) for s, n in key.groupby("system").size().items()},
        "overlap": {"mean_systems_per_pair": float(key.groupby("pair_id").size().mean())},
        **data.fingerprints(),
    }
    atomic_write_json(paths.meta, meta)
    atomic_write_text(paths.instructions, instructions_markdown(cfg, len(resumes), len(pool)))
    log.info("Labelling pool: %d pairs for %d test resumes -> %s", len(pool), len(resumes), paths.pool)
    return {**meta, "paths": {k: str(v) for k, v in paths.__dict__.items()}}


# --------------------------------------------------------------------------------------------
# Import
# --------------------------------------------------------------------------------------------


def parse_grade(value: Any) -> int | None:
    """0, 1 or 2 from a cell ('2', 2, 2.0); None for a blank cell; LabelingError otherwise."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError as exc:
        raise LabelingError(f"grade {text!r} is not a number") from exc
    if number not in VALID_GRADES:
        raise LabelingError(f"grade {text!r} is not 0, 1 or 2")
    return int(number)


def validate_graded(graded: pd.DataFrame, pool: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``graded`` with a grade, checked against ``pool``; returns ``pair_id, resume_id, job_id, grade``."""
    for column in ("pair_id", "resume_id", "job_id", "grade"):
        if column not in graded:
            raise LabelingError(f"The graded file lacks the '{column}' column")
    graded = graded.copy()
    graded["pair_id"] = graded["pair_id"].astype(str).str.strip()
    dup = graded[graded["pair_id"].duplicated()]
    if len(dup):
        raise LabelingError(f"pair_id {dup['pair_id'].iloc[0]} appears more than once")
    known = pool.set_index("pair_id")
    unknown = graded.loc[~graded["pair_id"].isin(known.index), "pair_id"]
    if len(unknown):
        raise LabelingError(f"{len(unknown)} pair IDs are not in the pool, e.g. {unknown.iloc[0]}")
    for column in ("resume_id", "job_id"):
        expected = graded["pair_id"].map(known[column])
        wrong = graded[graded[column].astype(str).str.strip() != expected]
        if len(wrong):
            raise LabelingError(f"{column} of {wrong['pair_id'].iloc[0]} does not match the pool (was the row edited?)")
    errors = []
    grades = []
    for pair_id, value in zip(graded["pair_id"], graded["grade"]):
        try:
            grades.append(parse_grade(value))
        except LabelingError as exc:
            errors.append(f"{pair_id}: {exc}")
            grades.append(None)
    if errors:
        raise LabelingError(f"{len(errors)} invalid grades, e.g. " + "; ".join(errors[:3]))
    graded["grade"] = grades
    out = graded[graded["grade"].notna()][["pair_id", "resume_id", "job_id", "grade"]].copy()
    out["grade"] = out["grade"].astype(int)
    out["resume_id"] = out["resume_id"].astype(str).str.strip()
    out["job_id"] = out["job_id"].astype(str).str.strip()
    return out.reset_index(drop=True)


def import_judgments(
    configs: Mapping[str, Mapping[str, Any]],
    data: TrainingData,
    graded_path: str | Path,
    *,
    judge: str = "user",
) -> dict[str, Any]:
    """Validate a graded pool file and merge its grades into ``manual_judgments.csv``; returns a summary."""
    paths = LabelingPaths.from_config(configs["evaluation"]["labeling"])
    if not paths.pool.is_file():
        raise MissingArtifactError(f"No labelling pool at {paths.pool}. Create it first: python scripts/create_labeling_pool.py")
    graded_path = Path(graded_path)
    if not graded_path.is_file():
        raise MissingArtifactError(f"Graded file not found: {graded_path}")
    pool = pd.read_csv(paths.pool, dtype=str)
    graded = pd.read_csv(graded_path, dtype=str, keep_default_na=False)
    rows = validate_graded(graded, pool)
    try:
        assert_only_splits(rows, data.splits, (TEST_SPLIT,), "graded pairs")
    except LeakageError as exc:
        raise LeakageError(f"{exc}. Manual judgments must be made on test resumes only.") from exc

    meta = read_json(paths.meta) if paths.meta.is_file() else {}
    if meta and meta.get("corpus_fingerprint") not in (None, data.corpus.fingerprint):
        raise LabelingError("The labelling pool was built on a different job corpus than the current one")
    now = utc_now()
    new = rows.drop(columns="pair_id").assign(judge=judge, label_source="manual",
                                              pool_created_at=meta.get("created_at"), imported_at=now)[JUDGMENT_FILE_COLUMNS]
    replaced = 0
    if paths.judgments.is_file():
        old = pd.read_csv(paths.judgments, dtype={"resume_id": str, "job_id": str})
        keys = set(zip(new["resume_id"], new["job_id"]))
        overlap = old.apply(lambda r: (r["resume_id"], r["job_id"]) in keys, axis=1) if len(old) else pd.Series(dtype=bool)
        replaced = int(overlap.sum()) if len(old) else 0
        merged = pd.concat([old[~overlap] if len(old) else old, new], ignore_index=True)
    else:
        merged = new
    merged = merged.sort_values(["resume_id", "job_id"]).reset_index(drop=True)
    paths.judgments.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(paths.judgments) as tmp:
        merged[JUDGMENT_FILE_COLUMNS].to_csv(tmp, index=False)

    per_resume = pool.groupby("resume_id").size()
    graded_per_resume = rows.groupby("resume_id").size()
    complete = int(sum(graded_per_resume.get(r, 0) == n for r, n in per_resume.items()))
    summary = {
        "graded_in_file": int(len(rows)),
        "blank_in_file": int(len(graded) - len(rows)),
        "grade_counts": {int(g): int(n) for g, n in rows["grade"].value_counts().sort_index().items()},
        "replaced_existing": replaced,
        "total_judgments": int(len(merged)),
        "judged_resumes": int(merged["resume_id"].nunique()),
        "fully_graded_pool_resumes": complete,
        "pool_resumes": int(len(per_resume)),
        "judgments_file": str(paths.judgments),
    }
    log.info("Imported %d manual judgments (%d blank skipped) -> %s", summary["graded_in_file"], summary["blank_in_file"], paths.judgments)
    return summary
