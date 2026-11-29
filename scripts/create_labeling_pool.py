"""CLI step 11: export the blind labelling pool, or import the completed grades.

Usage:
    python scripts/create_labeling_pool.py                      # export the pool (needs all four systems)
    python scripts/create_labeling_pool.py --allow-missing      # pool only the systems that are built
    python scripts/create_labeling_pool.py --import data/labels/labeling_pool.csv --judge PA
    add --smoke-test for the tiny subset

Export writes data/labels/labeling_pool.csv (pairs to grade), labeling_pool_resumes.csv (resume
texts), labeling_pool_key.csv (which system found what: do not open while labelling),
labeling_pool.meta.json and labeling_instructions.md. All of these stay local (git-ignored).
Import validates the grades (0/1/2 or blank) and merges them into data/labels/manual_judgments.csv
(IDs and grades only; this file is committed). Only TEST resumes are pooled.
Exit codes: 2 = missing inputs or invalid grades, 3 = frozen corpus/labels mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging_utils import use_utf8_console  # noqa: E402

use_utf8_console()

from src.config import ConfigError, load_config  # noqa: E402
from src.data.freeze import FrozenArtifactError  # noqa: E402
from src.errors import IndexMismatchError, LeakageError, MissingArtifactError  # noqa: E402
from src.evaluation.labeling import LabelingError, create_pool, import_judgments  # noqa: E402
from src.training.pairs import load_training_data  # noqa: E402
from src.training.train_biencoder import check_training_freeze  # noqa: E402

CONFIGS = ("data", "retrieval", "training", "evaluation")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--import", dest="import_file", type=Path, default=None, help="graded pool CSV to import")
    parser.add_argument("--judge", default="user", help="who graded the file (stored with each judgment)")
    parser.add_argument("--allow-missing", action="store_true", help="pool the available systems if some are not built")
    parser.add_argument("--force", action="store_true", help="overwrite a pool that already has grades")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--unfreeze", action="store_true")
    args = parser.parse_args(argv)

    configs = {name: load_config(name, smoke_test=args.smoke_test) for name in CONFIGS}
    try:
        data = load_training_data(configs["data"])
        check_training_freeze(configs, data, unfreeze=args.unfreeze)
        if args.import_file:
            summary = import_judgments(configs, data, args.import_file, judge=args.judge)
        else:
            summary = create_pool(configs, data, allow_missing=args.allow_missing, force=args.force)
    except FrozenArtifactError as exc:
        print(f"FROZEN: {exc}", file=sys.stderr)
        return 3
    except (MissingArtifactError, IndexMismatchError, LeakageError, LabelingError, ConfigError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
