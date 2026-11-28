"""Phase 6: the pooled, blind manual-labelling workflow (export and import) on synthetic data."""

import pandas as pd
import pytest

from src.config import load_config
from src.data.prepare import prepare_data
from src.errors import LeakageError, MissingArtifactError
from src.evaluation.labeling import (
    POOL_COLUMNS,
    LabelingError,
    LabelingPaths,
    create_pool,
    import_judgments,
    parse_grade,
)
from src.retrieval.pipeline import MatchingPipeline, build_index
from src.training.pairs import load_training_data


@pytest.fixture
def label_env(synthetic_env, fake_encoder_factory):
    configs, _ = synthetic_env
    configs = dict(configs)
    configs["evaluation"] = load_config("evaluation", smoke_test=False)
    configs["evaluation"]["labeling"].update(n_resumes=4, pool_depth=3, systems=["bm25", "pretrained", "finetuned"])
    prepare_data(configs)
    for system in ("bm25", "pretrained"):
        build_index(system, configs, encoder_factory=fake_encoder_factory)
    data = load_training_data(configs["data"])

    def factory(system, cfgs):
        return MatchingPipeline.from_config(system, cfgs, corpus=data.corpus, encoder_factory=fake_encoder_factory)

    return configs, data, factory


def test_pool_needs_every_system_unless_allowed(label_env):
    configs, data, factory = label_env
    with pytest.raises(MissingArtifactError, match="--allow-missing"):
        create_pool(configs, data, pipeline_factory=factory)  # 'finetuned' is not trained


def test_pool_is_blind_test_only_and_keyed(label_env):
    configs, data, factory = label_env
    summary = create_pool(configs, data, pipeline_factory=factory, allow_missing=True)
    paths = LabelingPaths.from_config(configs["evaluation"]["labeling"])
    pool = pd.read_csv(paths.pool, dtype=str, keep_default_na=False)
    key = pd.read_csv(paths.key, dtype=str)
    resumes = pd.read_csv(paths.resumes, dtype=str)

    assert list(pool.columns) == POOL_COLUMNS
    assert "system" not in pool.columns and "rank" not in pool.columns  # no system identity in the pool
    assert pool["grade"].eq("").all()
    test_ids = set(data.resumes_in(("test",))["resume_id"])
    assert set(pool["resume_id"]) <= test_ids and len(set(pool["resume_id"])) == 4
    assert set(resumes["resume_id"]) == set(pool["resume_id"])
    assert not pool.duplicated(["resume_id", "job_id"]).any()
    # The pool is the union of each available system's top 3, and the key says who found what.
    assert set(key["system"]) == {"bm25", "pretrained"}
    assert key.groupby(["resume_id", "system"]).size().eq(3).all()
    assert set(zip(key["resume_id"], key["job_id"])) == set(zip(pool["resume_id"], pool["job_id"]))
    assert summary["missing_systems"].keys() == {"finetuned"} and summary["n_pairs"] == len(pool)
    assert paths.instructions.is_file() and "Rubric" in paths.instructions.read_text(encoding="utf-8")
    # Order within a resume follows a seeded hash, not system rank: rebuilding gives the same pool.
    create_pool(configs, data, pipeline_factory=factory, allow_missing=True)
    assert pd.read_csv(paths.pool, dtype=str, keep_default_na=False).equals(pool)


def _graded_pool(configs, data, factory):
    create_pool(configs, data, pipeline_factory=factory, allow_missing=True)
    paths = LabelingPaths.from_config(configs["evaluation"]["labeling"])
    pool = pd.read_csv(paths.pool, dtype=str, keep_default_na=False)
    return paths, pool


def test_import_validates_and_merges_grades(label_env, tmp_path):
    configs, data, factory = label_env
    paths, pool = _graded_pool(configs, data, factory)
    graded = pool.copy()
    graded.loc[0, "grade"] = "2"
    graded.loc[1, "grade"] = "1.0"
    graded.loc[2, "grade"] = "0"  # the rest stay blank
    graded.to_csv(tmp_path / "graded.csv", index=False)

    summary = import_judgments(configs, data, tmp_path / "graded.csv", judge="PA")
    assert summary["graded_in_file"] == 3 and summary["blank_in_file"] == len(pool) - 3
    assert summary["grade_counts"] == {0: 1, 1: 1, 2: 1}
    saved = pd.read_csv(paths.judgments, dtype={"resume_id": str, "job_id": str})
    assert set(saved.columns) == {"resume_id", "job_id", "grade", "judge", "label_source", "pool_created_at", "imported_at"}
    assert "job_text" not in saved.columns and "notes" not in saved.columns  # IDs and grades only
    assert (saved["label_source"] == "manual").all() and (saved["judge"] == "PA").all()

    graded.loc[0, "grade"] = "1"  # a correction replaces the earlier grade
    graded.loc[3, "grade"] = "2"
    graded.to_csv(tmp_path / "graded.csv", index=False)
    summary = import_judgments(configs, data, tmp_path / "graded.csv")
    assert summary["replaced_existing"] == 3 and summary["total_judgments"] == 4
    saved = pd.read_csv(paths.judgments, dtype={"resume_id": str, "job_id": str})
    first = saved[(saved["resume_id"] == pool.loc[0, "resume_id"]) & (saved["job_id"] == pool.loc[0, "job_id"])]
    assert first["grade"].tolist() == [1]


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda g: g.__setitem__("grade", ["3"] + [""] * (len(g) - 1)), "invalid grades"),
        (lambda g: g.__setitem__("grade", ["good"] + [""] * (len(g) - 1)), "invalid grades"),
        (lambda g: g.loc.__setitem__((0, "job_id"), "J999999"), "does not match the pool"),
        (lambda g: g.loc.__setitem__((0, "pair_id"), "P99999"), "not in the pool"),
    ],
)
def test_import_rejects_bad_files(label_env, tmp_path, edit, message):
    configs, data, factory = label_env
    _, pool = _graded_pool(configs, data, factory)
    graded = pool.copy()
    edit(graded)
    graded.to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(LabelingError, match=message):
        import_judgments(configs, data, tmp_path / "bad.csv")


def test_import_rejects_duplicates_and_pool_edited_to_train_resumes(label_env, tmp_path):
    configs, data, factory = label_env
    paths, pool = _graded_pool(configs, data, factory)
    pd.concat([pool.head(1), pool.head(1)]).to_csv(tmp_path / "dup.csv", index=False)
    with pytest.raises(LabelingError, match="more than once"):
        import_judgments(configs, data, tmp_path / "dup.csv")
    # Even a tampered pool cannot smuggle a training resume into the manual judgments.
    train_id = data.resumes_in(("train",))["resume_id"].iloc[0]
    tampered = pool.copy()
    tampered.loc[0, "resume_id"] = train_id
    tampered.loc[0, "grade"] = "2"
    tampered.to_csv(paths.pool, index=False)
    tampered.to_csv(tmp_path / "tampered.csv", index=False)
    with pytest.raises(LeakageError, match="test resumes only"):
        import_judgments(configs, data, tmp_path / "tampered.csv")


def test_pool_with_grades_is_not_overwritten_without_force(label_env):
    configs, data, factory = label_env
    paths, pool = _graded_pool(configs, data, factory)
    pool.loc[0, "grade"] = "2"
    pool.to_csv(paths.pool, index=False)
    with pytest.raises(LabelingError, match="already contains grades"):
        create_pool(configs, data, pipeline_factory=factory, allow_missing=True)
    create_pool(configs, data, pipeline_factory=factory, allow_missing=True, force=True)


def test_parse_grade():
    assert [parse_grade(v) for v in ("0", "1", "2", 2, 1.0, "", "  ", None, float("nan"))] == [0, 1, 2, 2, 1, None, None, None, None]
    for bad in ("3", "-1", "0.5", "yes"):
        with pytest.raises(LabelingError):
            parse_grade(bad)
