"""No module of the model series (rate, content and mPFC) writes or reads a
pickle.

The three series store their cohorts and fits in open formats
(``analysis/replay_models/series_io.py``, ``runs/stored_pieces.py``, ``mpfc/io.py``, ``mpfc/family.py``;
``docs/design/2026-12-06-stored-fits-without-pickles.md``). This test parses
each of their modules with ``ast`` and fails on any pickle call or name:
``pickle``, ``joblib``, ``read_pickle`` and ``to_pickle``. (The old loader of
the series' pickles, ``runs.stored_objects``, was deleted on 2026-12-14, once no
pinned run held a pickle.)

The modules checked (:data:`CHECKED`): every module under
``analysis/replay_models/``, ``runs/series_pieces.py``, ``runs/stored_pieces.py`` and
``visualization/covariate_stretch.py``, which read the series' cohorts, the
three series' scripts, and the mPFC series' readers (``reported/mpfc``,
Figure 7 and its panels). :data:`ALLOWED` lists the uses that store or read
no object of a series, each with its reason; it only shrinks.
"""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src" / "continuum_swr_replay"

#: The modules of the three series, relative to the repository.
CHECKED = (
    "src/continuum_swr_replay/analysis/replay_models",
    "src/continuum_swr_replay/runs/series_pieces.py",
    "src/continuum_swr_replay/runs/stored_pieces.py",
    "src/continuum_swr_replay/visualization/covariate_stretch.py",
    "src/continuum_swr_replay/visualization/mpfc_series_panels.py",
    "src/continuum_swr_replay/reported/mpfc",
    "scripts/replay_models/rate",
    "scripts/replay_models/content",
    "scripts/replay_models/mpfc",
    "scripts/replay_models/launch_series.py",
    "scripts/figures/generate_figure07.py",
)

#: The names that are a pickle's: a module, a function or an attribute.
PICKLE_NAMES = frozenset(
    {
        "pickle",
        "joblib",
        "read_pickle",
        "to_pickle",
        "cloudpickle",
        "dill",
    }
)

#: (file relative to the repository, enclosing function) -> why the use stores
#: or reads no object of a series.
ALLOWED: dict[tuple[str, str], str] = {
    # the decodes' data_over_time frames are pickles of the decoding stage,
    # out of scope of the store without pickles (the design document's "Not in
    # scope"); this function reads one per epoch to make the mPFC day's rows
    (
        "src/continuum_swr_replay/analysis/replay_models/mpfc/family.py",
        "real_day_rows",
    ): "reads a decode's data_over_time frame (the decodes' store), not a "
    "series' stored object",
    (
        "src/continuum_swr_replay/visualization/covariate_stretch.py",
        "read_decode_frame",
    ): "reads a decode's environment (a non_local_detector object), not a "
    "series' stored object",
    (
        "scripts/replay_models/content/draw_content_maps.py",
        "collect",
    ): "reads a decode's environment and data_over_time frame (the decodes' "
    "store), not a series' stored object",
    (
        "scripts/replay_models/content/draw_content_maps.py",
        "main",
    ): "writes the values the content maps drew (working views, nothing "
    "fitted), not a series' cohort or fit",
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
        files.extend(sorted(target.rglob("*.py")) if target.is_dir() else [target])
    return files


def test_the_scan_finds_every_kind_of_use(tmp_path):
    sample = tmp_path / "sample.py"
    sample.write_text(
        "import pickle\n"
        "from pandas import read_pickle\n"
        "def reader(path):\n"
        "    return pd.read_pickle(path), frame.to_pickle(path)\n"
    )
    assert _uses(sample) == [
        ("<module>", 1, "pickle"),
        ("<module>", 2, "read_pickle"),
        ("reader", 4, "read_pickle"),
        ("reader", 4, "to_pickle"),
    ]


def test_the_checked_modules_are_found():
    files = {str(f.relative_to(REPO)) for f in _checked_files()}
    for module in (
        "src/continuum_swr_replay/analysis/replay_models/series_io.py",
        "src/continuum_swr_replay/runs/stored_pieces.py",
        "src/continuum_swr_replay/analysis/replay_models/series_runner.py",
        "src/continuum_swr_replay/analysis/replay_models/rate/io.py",
        "src/continuum_swr_replay/analysis/replay_models/rate/family.py",
        "src/continuum_swr_replay/analysis/replay_models/content/family.py",
        "src/continuum_swr_replay/analysis/replay_models/visit_cohort.py",
        "scripts/replay_models/rate/fit_rate_series.py",
        "scripts/replay_models/content/fit_content_series.py",
        "src/continuum_swr_replay/analysis/replay_models/mpfc/io.py",
        "src/continuum_swr_replay/analysis/replay_models/mpfc/family.py",
        "src/continuum_swr_replay/analysis/replay_models/mpfc/stages.py",
        "scripts/replay_models/mpfc/fit_mpfc_series.py",
        "scripts/figures/generate_figure07.py",
    ):
        assert module in files


def test_no_module_of_a_series_uses_a_pickle():
    found = {
        (str(path.relative_to(REPO)), function): f"line {line}: {name}"
        for path in _checked_files()
        for function, line, name in _uses(path)
    }
    offenders = {key: use for key, use in found.items() if key not in ALLOWED}
    assert not offenders, (
        f"a pickle in a model series: {offenders}. Store a cohort or a fit with "
        "replay_models.series_io or mpfc.io (parquet, netCDF, JSON); a use that "
        "stores or reads no object of a series goes in ALLOWED with its reason."
    )
    gone = sorted(set(ALLOWED) - set(found))
    assert not gone, f"ALLOWED entries whose use is gone (remove them): {gone}"
