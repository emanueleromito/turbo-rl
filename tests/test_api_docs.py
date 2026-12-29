"""The API reference covers every module, and every public class and function has a docstring."""

import ast
from pathlib import Path

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"
DEF = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _modules():
    for path in sorted((SRC / "turbo_rl").rglob("*.py")):
        if path.name != "__init__.py":
            yield ".".join(path.relative_to(SRC).with_suffix("").parts), path


def test_every_module_is_in_the_reference():
    pages = (ROOT / "docs/reference/python").glob("*.md")
    listed = {line[4:].strip() for p in pages for line in p.read_text(encoding="utf-8").splitlines()
              if line.startswith("::: ")}
    # the commands are described in docs/reference/cli.md
    assert listed == {name for name, _ in _modules()} - {"turbo_rl.cli"}


def test_every_command_is_in_the_reference():
    from turbo_rl.cli import app

    text = (ROOT / "docs/reference/cli.md").read_text(encoding="utf-8")
    names = [c.name or c.callback.__name__ for c in app.registered_commands]
    assert [n for n in names if f"## turbo-rl {n}\n" not in text] == []


def test_public_classes_and_functions_have_docstrings():
    missing = []
    for name, path in _modules():
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            # config classes are described key by key in docs/reference/config.md
            if (isinstance(node, DEF) and not node.name.startswith("_")
                    and name != "turbo_rl.config" and not ast.get_docstring(node)):
                missing.append(f"{name}.{node.name}")
    assert missing == []
