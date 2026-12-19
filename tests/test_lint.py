"""Lint rules for the repo's own source files.

Imports go at the start of a .py file, and in the first code cell of a notebook.
A line marked `# noqa: E402` is exempt (for imports that must follow setup code).
"""
import ast
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def tracked(pattern):
    out = subprocess.check_output(["git", "ls-files", pattern], cwd=ROOT, text=True)
    return [ROOT / f for f in out.split()]


def is_import(source_line):
    s = source_line.strip()
    return s.startswith("import ") or (s.startswith("from ") and " import " in s)


def misplaced_imports(source):
    """Line numbers of imports that come after other code or sit inside a block."""
    tree = ast.parse(source)
    lines = source.splitlines()
    header = set()
    for i, node in enumerate(tree.body):
        is_docstring = (
            i == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        )
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            header.add(node)
        elif not is_docstring:
            break
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        and node not in header
        and "E402" not in lines[node.lineno - 1].partition("# noqa")[2]
    ]


def test_python_imports_at_top_of_file():
    errors = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in tracked("*.py")
        for line in misplaced_imports(path.read_text())
    ]
    assert not errors, "imports must be at the start of the file:\n" + "\n".join(errors)


def test_notebook_imports_in_first_code_cell():
    errors = []
    for path in tracked("*.ipynb"):
        code_cells = [c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"]
        for n, cell in enumerate(code_cells[1:], start=2):
            for line in cell["source"]:
                if is_import(line):
                    errors.append(f"{path.relative_to(ROOT)} code cell {n}: {line.strip()}")
    assert not errors, "imports must be in the first code cell:\n" + "\n".join(errors)
