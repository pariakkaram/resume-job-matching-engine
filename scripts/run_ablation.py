"""CLI step 13: the random-negative vs hard-negative ablation.

Usage:
    python scripts/run_ablation.py                       # weak labels, every test resume
    python scripts/run_ablation.py --judgments manual    # on the imported manual judgments
    add --smoke-test for the tiny CPU subset, --no-build to skip building missing arm indexes

Evaluates every run in training.yaml: runs (biencoder_random, biencoder_hard) as a fine-tuned
bi-encoder retriever on the same test resumes, with the same judgments and code. Arm indexes are
built from the trained models when missing (artifacts/indexes/ablation/<run>/; the default run reuses
System C's index). Untrained arms are reported as "N/A (not yet run)". Writes
results/evaluation/<run_id>-ablation/ including ablation.md and ablation.csv.
Exit codes: 2 = missing inputs or bad arguments, 3 = frozen corpus/labels mismatch.
"""

from __future__ import annotations

import argparse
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
from src.evaluation.ablation import ablation_markdown, run_ablation  # noqa: E402
from src.evaluation.evaluate import JUDGMENT_KINDS  # noqa: E402
from src.evaluation.reports import add_bootstrap, output_dir, write_reports  # noqa: E402
from src.training.pairs import load_training_data, run_names  # noqa: E402
from src.training.train_biencoder import check_training_freeze  # noqa: E402

CONFIGS = ("data", "retrieval", "training", "evaluation")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--judgments", choices=JUDGMENT_KINDS, default="weak")
    parser.add_argument("--max-resumes", type=int, default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--no-build", action="store_true", help="do not build missing arm indexes")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--unfreeze", action="store_true")
    args = parser.parse_args(argv)

    configs = {name: load_config(name, smoke_test=args.smoke_test) for name in CONFIGS}
    try:
        data = load_training_data(configs["data"])
        check_training_freeze(configs, data, unfreeze=args.unfreeze)
        result, table = run_ablation(configs, judgments=args.judgments, max_resumes=args.max_resumes, data=data,
                                     build_missing=not args.no_build)
        runs = run_names(configs["training"])
        reference = next((r for r in runs if "random" in r), runs[0])
        add_bootstrap(result, configs["evaluation"]["bootstrap"], reference=reference)
        markdown = ablation_markdown(table, result.bootstrap, reference=reference)
        out = output_dir(configs["evaluation"], args.run_id)
        out = out.with_name(out.name + "-ablation")
        write_reports(result, out, plots=not args.no_plots, ablation=table, ablation_md=markdown)
    except FrozenArtifactError as exc:
        print(f"FROZEN: {exc}", file=sys.stderr)
        return 3
    except (MissingArtifactError, IndexMismatchError, LeakageError, ConfigError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(markdown)
    print(f"Report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
