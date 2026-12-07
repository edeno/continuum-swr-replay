"""No module of the rate or content series writes or reads a pickle.

The two series store their cohorts and fits in open formats
(``analysis/replay_models/series_io.py``;
``docs/design/2026-12-06-stored-fits-without-pickles.md``). This test parses
each of their modules with ``ast`` and fails on any pickle call or name:
``pickle``, ``joblib``, ``read_pickle``, ``to_pickle``, the old loader
``runs.stored_objects`` and the writer ``series_pieces.write_pickle``.

The modules checked (:data:`CHECKED`): every module under
``analysis/replay_models/`` but the mPFC series' (``mpfc/``, which still
stores pickles until its own change), and ``runs/series_pieces.py`` and
``visualization/covariate_stretch.py``, which read the series' cohorts, and
the two series' scripts. :data:`ALLOWED` lists the uses that store or read no
object of the rate or content series, each with its reason; it only shrinks.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "continuum_swr_replay"

#: The modules of the rate and content series, relative to the repository.
CHECKED = (
    "src/continuum_swr_replay/analysis/replay_models",
    "src/continuum_swr_replay/runs/series_pieces.py",
    "src/continuum_swr_replay/visualization/covariate_stretch.py",
    "scripts/replay_models/rate",
    "scripts/replay_models/content",
    "scripts/replay_models/launch_series.py",
)

#: Folders under a checked folder that are not of the two series.
NOT_CHECKED = ("src/continuum_swr_replay/analysis/replay_models/mpfc",)

#: The names that are a pickle's: a module, a function or an attribute.
PICKLE_NAMES = frozenset(
    {
        "pickle",
        "joblib",
        "read_pickle",
        "to_pickle",
        "stored_objects",
        "write_pickle",
        "cloudpickle",
        "dill",
    }
)

#: (file relative to the repository, enclosing function) -> why the use stores
#: or reads no object of the rate or content series.
ALLOWED: dict[tuple[str, str], str] = {
    (
        "src/continuum_swr_replay/runs/series_pieces.py",
        "write_pickle",
    ): "the writer of the mPFC series' cohorts and held-out full fits, until "
    "its own change; no rate or content module calls it",
    (
        "src/continuum_swr_replay/visualization/covariate_stretch.py",
        "read_decode_frame",
    ): "reads a decode's environment (a non_local_detector object), not a "
    "series' stored object",
}


def _uses(path: Path) -> list[tuple[str, int, str]]:
    """``(enclosing top-level function, line, name)`` of each pickle name
    used: imported, called, or read as an attribute."""
    found: list[tuple[str, int, str]] = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            inner = (
                child.name
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef)
                and function == "<module>"
                else function
            )
            names: list[str] = []
            if isinstance(child, ast.Import):
                names = [alias.name.split(".")[-1] for alias in child.names]
            elif isinstance(child, ast.ImportFrom):
                names = [(child.module or "").split(".")[-1]] + [
                    alias.name for alias in child.names
                ]
            elif isinstance(child, ast.Attribute):
                names = [child.attr]
            elif isinstance(child, ast.Name):
                names = [child.id]
            elif isinstance(child, ast.FunctionDef) and child.name in PICKLE_NAMES:
                names = [child.name]
            for name in names:
                if name in PICKLE_NAMES:
                    found.append((inner, child.lineno, name))
            visit(child, inner)

    visit(ast.parse(path.read_text(), filename=str(path)), "<module>")
    return found


def _checked_files() -> list[Path]:
    files: list[Path] = []
    for entry in CHECKED:
        target = REPO / entry
        found = sorted(target.rglob("*.py")) if target.is_dir() else [target]
        files.extend(
            f
            for f in found
            if not any(f.is_relative_to(REPO / skip) for skip in NOT_CHECKED)
        )
    return files


def test_the_scan_finds_every_kind_of_use(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        "import pickle\n"
        "from continuum_swr_replay.runs import stored_objects\n"
        "from continuum_swr_replay.runs.series_pieces import write_pickle\n"
        "def reader(path):\n"
        "    return pd.read_pickle(path), frame.to_pickle(path)\n"
    )
    assert _uses(sample) == [
        ("<module>", 1, "pickle"),
        ("<module>", 2, "stored_objects"),
        ("<module>", 3, "write_pickle"),
        ("reader", 5, "read_pickle"),
        ("reader", 5, "to_pickle"),
    ]


def test_the_checked_modules_are_found():
    files = {str(f.relative_to(REPO)) for f in _checked_files()}
    for module in (
        "src/continuum_swr_replay/analysis/replay_models/series_io.py",
        "src/continuum_swr_replay/analysis/replay_models/series_runner.py",
        "src/continuum_swr_replay/analysis/replay_models/rate/io.py",
        "src/continuum_swr_replay/analysis/replay_models/rate/family.py",
        "src/continuum_swr_replay/analysis/replay_models/content/family.py",
        "src/continuum_swr_replay/analysis/replay_models/visit_cohort.py",
        "scripts/replay_models/rate/fit_rate_series.py",
        "scripts/replay_models/content/fit_content_series.py",
    ):
        assert module in files
    assert not any("/mpfc/" in f for f in files)


def test_no_module_of_the_rate_or_content_series_uses_a_pickle():
    found = {
        (str(path.relative_to(REPO)), function): f"line {line}: {name}"
        for path in _checked_files()
        for function, line, name in _uses(path)
    }
    offenders = {key: use for key, use in found.items() if key not in ALLOWED}
    assert not offenders, (
        f"a pickle in the rate or content series: {offenders}. Store a cohort or "
        "a fit with replay_models.series_io (parquet, netCDF, JSON); a use that "
        "stores or reads no object of the series goes in ALLOWED with its reason."
    )
    gone = sorted(set(ALLOWED) - set(found))
    assert not gone, f"ALLOWED entries whose use is gone (remove them): {gone}"
