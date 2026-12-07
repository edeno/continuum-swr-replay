"""The model series' stored objects are read only by their loader.

A pickle names each class by its module, and ``runs.stored_objects.load``
finds a class that moved through the table ``runs.stored_objects.MOVED``.
A direct ``pickle.load`` would not, so this test parses every module that
reads a series' stored objects (``analysis/replay_models/``,
``runs/series_pieces.py``, ``reported/``, ``visualization/``) with ``ast``
and fails on a call of ``pickle.load``, ``pickle.loads``, ``joblib.load`` or
``read_pickle``.

:data:`ALLOWED` lists the calls that read no stored object of a series, each
with its reason, by (file, enclosing function). It only shrinks: an entry
whose call is gone fails the test.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "continuum_swr_replay"

#: The modules checked: folders and single files under the package.
CHECKED = (
    "analysis/replay_models",
    "runs/series_pieces.py",
    "reported",
    "visualization",
)

#: (file relative to the package, enclosing function) -> why the call is
#: not the loader's.
ALLOWED: dict[tuple[str, str], str] = {
    (
        "analysis/replay_models/mpfc/family.py",
        "real_day_rows",
    ): "reads a decode frame (``data_over_time``: a pandas frame of library "
    "types), not a series' stored object",
    (
        "visualization/covariate_stretch.py",
        "read_decode_frame",
    ): "reads a decode's environment (a non_local_detector object), not a "
    "series' stored object",
    (
        "visualization/events_figure_inputs.py",
        "read_figure03_content_inputs",
    ): "reads a decode's environment (the track Figure 3e draws), not a "
    "series' stored object",
}


def _direct_reads(path: Path) -> list[tuple[str, int, str]]:
    """``(enclosing function, line, call)`` of each direct unpickling call."""
    found: list[tuple[str, int, str]] = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = (
                child.name
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
                and function == "<module>"
                else function
            )
            if isinstance(child, ast.Call):
                func = child.func
                call = None
                if isinstance(func, ast.Attribute):
                    owner = func.value.id if isinstance(func.value, ast.Name) else ""
                    if (owner, func.attr) in {
                        ("pickle", "load"),
                        ("pickle", "loads"),
                        ("joblib", "load"),
                    } or func.attr == "read_pickle":
                        call = f"{owner}.{func.attr}".lstrip(".")
                elif isinstance(func, ast.Name) and func.id == "read_pickle":
                    call = "read_pickle"
                if call:
                    found.append((function, child.lineno, call))
            visit(child, inner)

    visit(ast.parse(path.read_text(), filename=str(path)), "<module>")
    return found


def _checked_files() -> list[Path]:
    files: list[Path] = []
    for entry in CHECKED:
        target = PACKAGE / entry
        files.extend(sorted(target.rglob("*.py")) if target.is_dir() else [target])
    return files


def test_the_scan_finds_every_kind_of_call(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        "import pickle, joblib\n"
        "import pandas as pd\n"
        "a = pickle.load(f)\n"
        "def reader(path):\n"
        "    def inner():\n"
        "        return pd.read_pickle(path)\n"
        "    return pickle.loads(b), joblib.load(path), read_pickle(path)\n"
        "stored_objects.load(path)\n"
    )
    assert _direct_reads(sample) == [
        ("<module>", 3, "pickle.load"),
        ("reader", 6, "pd.read_pickle"),
        ("reader", 7, "pickle.loads"),
        ("reader", 7, "joblib.load"),
        ("reader", 7, "read_pickle"),
    ]


def test_series_objects_are_read_by_the_loader():
    found = {
        (str(path.relative_to(PACKAGE)), function): f"line {line}: {call}"
        for path in _checked_files()
        for function, line, call in _direct_reads(path)
    }
    offenders = {key: call for key, call in found.items() if key not in ALLOWED}
    assert not offenders, (
        f"direct unpickling: {offenders}. Read a series' stored object with "
        "continuum_swr_replay.runs.stored_objects.load, which finds a class that "
        "moved (MOVED); a call that reads no such object goes in ALLOWED with "
        "its reason."
    )
    gone = sorted(set(ALLOWED) - set(found))
    assert not gone, f"ALLOWED entries whose call is gone (remove them): {gone}"
