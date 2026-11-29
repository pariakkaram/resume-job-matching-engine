"""CLI steps 10, 12 and 14: run every system on the held-out test resumes, score and report.

Usage:
    python scripts/evaluate.py                          # all four systems, weak labels (secondary)
    python scripts/evaluate.py --judgments manual       # primary evaluation (imported manual judgments)
    python scripts/evaluate.py --systems bm25 pretrained --max-resumes 100
    add --smoke-test for the tiny CPU subset (outputs in results/evaluation_smoke/)

Writes results/evaluation/<run_id>/: metrics.csv, per_query.csv, latency.csv, bootstrap.csv,
results.md, config.json, report.md and plots/. Systems whose model or index is not built yet are
reported as "N/A (not yet run)" with the reason; nothing is filled in. Test resumes are read only
here and by the labelling pool. Resume text is never printed.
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
from src.evaluation.evaluate import JUDGMENT_KINDS, evaluate  # noqa: E402
from src.evaluation.reports import add_bootstrap, output_dir, results_table, write_reports  # noqa: E402
from src.retrieval.pipeline import ALL_SYSTEMS  # noqa: E402
from src.training.pairs import load_training_data  # noqa: E402
from src.training.train_biencoder import check_training_freeze  # noqa: E402

CONFIGS = ("data", "retrieval", "training", "evaluation")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--systems", nargs="+", choices=ALL_SYSTEMS, default=list(ALL_SYSTEMS))
    parser.add_argument("--judgments", choices=JUDGMENT_KINDS, default="weak",
                        help="manual = primary (imported judgments); weak = secondary (weak labels)")
    parser.add_argument("--max-resumes", type=int, default=None, help="seeded, category-stratified subset of the test resumes")
    parser.add_argument("--run-id", default=None, help="output folder name (default: timestamp)")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--unfreeze", action="store_true", help="evaluate although labels/corpus differ from FROZEN.json")
    args = parser.parse_args(argv)

    configs = {name: load_config(name, smoke_test=args.smoke_test) for name in CONFIGS}
    try:
        data = load_training_data(configs["data"])
        check_training_freeze(configs, data, unfreeze=args.unfreeze)
        result = evaluate(configs, systems=args.systems, judgments=args.judgments, max_resumes=args.max_resumes, data=data)
        add_bootstrap(result, configs["evaluation"]["bootstrap"], reference="bm25" if "bm25" in args.systems else None)
        out = output_dir(configs["evaluation"], args.run_id)
        write_reports(result, out, plots=not args.no_plots and configs["evaluation"]["reports"].get("plots", True))
    except FrozenArtifactError as exc:
        print(f"FROZEN: {exc}", file=sys.stderr)
        return 3
    except (MissingArtifactError, IndexMismatchError, LeakageError, ConfigError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"{result.title}: {result.config['n_resumes']} test resumes" + (" (PROVISIONAL)" if result.provisional else ""))
    print(results_table(result, with_ci=False))
    for o in result.systems:
        if not o.evaluated:
            print(f"  not run: {o.system}: {o.reason}")
        elif o.fallback_queries:
            print(f"  WARNING: {o.system}: {o.fallback_queries} queries used the bi-encoder fallback")
    print(f"Report: {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
