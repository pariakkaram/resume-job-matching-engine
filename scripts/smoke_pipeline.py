"""Phase 8: run every CLI step in order on the smoke subset, as a real user would, and report each step.

Usage:
    python scripts/smoke_pipeline.py                 # all steps from the raw files, rebuilding everything
    python scripts/smoke_pipeline.py --reuse         # skip steps whose outputs are up to date (no --force)
    python scripts/smoke_pipeline.py --from train    # start at a step (earlier outputs must exist)
    python scripts/smoke_pipeline.py --only search app

Every step runs as its own subprocess with ``--smoke-test``, so outputs go to the *_smoke folders
(data/processed_smoke, artifacts/*_smoke, results/evaluation_smoke) and never touch the full data.
Each step's output is saved to results/smoke_pipeline/<run_id>/<step>.log. The run stops at the first
failing step. Exit code: 0 if every selected step passed, 1 otherwise.

The smoke corpus is not the frozen labels-v1 corpus (check_corpus is off in smoke mode), so this run
never needs ``--unfreeze`` and never changes frozen artifacts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logging_utils import use_utf8_console  # noqa: E402

use_utf8_console()

from src.config import storage_root  # noqa: E402

# (name, CLI step numbers from spec section 13, script, arguments, takes --force)
STEPS = [
    ("validate", "1", "prepare_data.py", ["--validate-only"], False),
    ("prepare", "2-4", "prepare_data.py", [], True),
    ("index_bm25", "5", "build_index.py", ["--system", "bm25"], True),
    ("index_pretrained", "6", "build_index.py", ["--system", "pretrained"], True),
    ("mine", "3, 7", "train.py", ["--mine-only", "--run", "all"], True),
    ("train", "8", "train.py", ["--run", "all"], True),
    ("index_finetuned", "9", "build_index.py", ["--system", "finetuned"], True),
    ("search", "10", "search.py", ["--system", "finetuned_rerank", "--demo", "--show-stages"], False),
    ("evaluate", "12, 14", "evaluate.py", ["--run-id", "smoke-pipeline"], False),
    ("labeling_pool", "11", "create_labeling_pool.py", [], True),
    ("ablation", "13", "run_ablation.py", ["--run-id", "smoke-pipeline-ablation"], False),
    ("app", "15", "launch_demo.py", ["--check"], False),
]
STEP_NAMES = [s[0] for s in STEPS]


def command(script: str, args: list[str], force: bool) -> list[str]:
    return [sys.executable, str(PROJECT_ROOT / "scripts" / script), *args, "--smoke-test", *(["--force"] if force else [])]


def problem(name: str, output: str) -> str | None:
    """Failures a zero exit code would hide."""
    if name == "search" and "FALLBACK" in output:
        return "System D fell back to bi-encoder order"
    if name in ("evaluate", "ablation") and "N/A (not yet run)" in output:
        return "a system or arm was not run"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reuse", action="store_true", help="do not pass --force; reuse up-to-date outputs")
    parser.add_argument("--from", dest="start", choices=STEP_NAMES, help="first step to run")
    parser.add_argument("--only", nargs="+", choices=STEP_NAMES, help="run only these steps (in pipeline order)")
    args = parser.parse_args(argv)

    selected = STEPS[STEP_NAMES.index(args.start):] if args.start else STEPS
    if args.only:
        selected = [s for s in selected if s[0] in args.only]
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = storage_root("results") / "smoke_pipeline" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    rows, ok = [], True
    for name, cli_step, script, step_args, takes_force in selected:
        cmd = command(script, step_args, takes_force and not args.reuse)
        print(f"[{name}] {' '.join(Path(c).name if i < 2 else c for i, c in enumerate(cmd))}", flush=True)
        start = time.perf_counter()
        proc = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        seconds = time.perf_counter() - start
        output = proc.stdout + proc.stderr
        (log_dir / f"{name}.log").write_text(output, encoding="utf-8")
        issue = f"exit code {proc.returncode}" if proc.returncode else problem(name, output)
        rows.append({"step": name, "cli_step": cli_step, "status": "FAILED" if issue else "ok",
                     "seconds": round(seconds, 1), "issue": issue})
        print(f"[{name}] {'FAILED: ' + issue if issue else 'ok'} ({seconds:.1f} s)", flush=True)
        if issue:
            print("\n".join(output.strip().splitlines()[-15:]), flush=True)
            ok = False
            break

    (log_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\n{'step':<18}{'CLI':<8}{'status':<8}{'seconds':>8}")
    for r in rows:
        print(f"{r['step']:<18}{r['cli_step']:<8}{r['status']:<8}{r['seconds']:>8}")
    skipped = [s[0] for s in selected][len(rows):]
    if skipped:
        print("not run:", ", ".join(skipped))
    print(f"logs: {log_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
