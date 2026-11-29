"""Phase 8: the Colab notebooks stay consistent with the scripts they call (they cannot run off Colab)."""

import ast
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
SCRIPT_CALL = re.compile(r'"scripts/(\w+\.py)"(.*?)\]', re.S)


def code_cells(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_full_pipeline_notebook_exists():
    assert ROOT / "notebooks" / "colab_full_pipeline.ipynb" in NOTEBOOKS


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_clean_and_parses(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None  # committed without outputs
            ast.parse("".join(cell["source"]))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_calls_existing_scripts_with_existing_flags(path):
    calls = [m for cell in code_cells(path) for m in SCRIPT_CALL.findall(cell)]
    assert calls, "no script calls found"
    for script, rest in calls:
        source = (ROOT / "scripts" / script).read_text(encoding="utf-8")
        for flag in re.findall(r'"(--[\w-]+)"', rest):
            assert f'"{flag}"' in source, f"{path.name}: {script} has no {flag}"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_never_forces_or_unfreezes(path):
    text = "\n".join(code_cells(path))
    assert '"--unfreeze"' not in text and '"--force"' not in text


def test_smoke_pipeline_covers_every_cli_step_with_real_flags():
    import importlib.util

    spec = importlib.util.spec_from_file_location("smoke_pipeline", ROOT / "scripts" / "smoke_pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    covered = set()
    for _, cli_steps, script, args, takes_force in module.STEPS:
        source = (ROOT / "scripts" / script).read_text(encoding="utf-8")
        for flag in [a for a in args if a.startswith("--")] + ["--smoke-test"] + (["--force"] if takes_force else []):
            assert f'"{flag}"' in source, f"{script} has no {flag}"
        covered |= {int(n) for n in re.findall(r"\d+", cli_steps.replace("-", " "))}
    covered |= set(range(2, 5))  # prepare_data covers steps 2-4 ("2-4")
    assert covered == set(range(1, 16))  # spec section 13: CLI steps 1-15
    assert module.problem("search", "FALLBACK: x") and module.problem("evaluate", "N/A (not yet run)")
    assert module.problem("search", "ok") is None
