"""Phase 9: documented commands and links match the code (spec Phase 9: "documented commands match the code")."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "data/README.md", "docs/ARCHITECTURE.md", "MANIFEST.md"]
COMMAND = re.compile(r"scripts/(\w+\.py)((?:[ \t]+(?!#)[^\s`|]+)*)")


def commands(doc):
    text = (ROOT / doc).read_text(encoding="utf-8")
    return [(m.group(1), m.group(2).split()) for m in COMMAND.finditer(text)]


@pytest.mark.parametrize("doc", DOCS)
def test_documented_scripts_and_flags_exist(doc):
    for script, args in commands(doc):
        path = ROOT / "scripts" / script
        assert path.is_file(), f"{doc}: scripts/{script} does not exist"
        source = path.read_text(encoding="utf-8")
        for arg in args:
            flag = arg.split("=")[0]
            if flag.startswith("--"):
                assert f'"{flag}"' in source, f"{doc}: scripts/{script} has no {flag}"


def test_documented_system_names_are_real():
    from src.retrieval.pipeline import ALL_SYSTEMS

    for doc in DOCS:
        for _, args in commands(doc):
            for flag, value in zip(args, args[1:]):
                if flag == "--system":
                    assert value in (*ALL_SYSTEMS, "all"), f"{doc}: unknown system {value}"


def test_readme_local_links_and_images_exist():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
    local = [t for t in targets if not t.startswith(("http://", "https://", "mailto:"))]
    assert local
    missing = [t for t in local if not (ROOT / t).exists()]
    assert not missing, f"README links to missing files: {missing}"


def test_readme_has_the_24_required_sections():
    headings = re.findall(r"^## (\d+)\. ", (ROOT / "README.md").read_text(encoding="utf-8"), re.M)
    assert [int(h) for h in headings] == list(range(1, 25))
