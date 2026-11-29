"""CLI step 15: launch the Gradio demo over the saved indexes, models and job corpus.

Usage:
    python scripts/launch_demo.py                      # http://127.0.0.1:7860
    python scripts/launch_demo.py --preload            # load every system before serving (slower start)
    python scripts/launch_demo.py --share              # temporary public gradio.live link (e.g. on Colab)
    add --smoke-test for the tiny smoke corpus and models, --port / --host to change the address

Systems whose model or index is not built show an error in the UI instead of results. The resume is
processed in memory and never logged or stored; Gradio flagging and analytics are off.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from src.app.gradio_app import CSS, DEFAULT_SYSTEM, MatchingService, build_app  # noqa: E402
from src.errors import MissingArtifactError  # noqa: E402
from src.retrieval.pipeline import ALL_SYSTEMS  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument("--default-system", choices=ALL_SYSTEMS, default=DEFAULT_SYSTEM)
    parser.add_argument("--preload", action="store_true", help="load every system before serving")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args(argv)

    try:
        service = MatchingService.from_config(smoke_test=args.smoke_test)
    except MissingArtifactError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if args.preload:
        for system, status in service.preload().items():
            print(f"  {system}: {status}")
    app = build_app(service, default_system=args.default_system)
    app.queue(default_concurrency_limit=1)
    app.launch(server_name=args.host, server_port=args.port, share=args.share, css=CSS, show_error=True, footer_links=[])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
