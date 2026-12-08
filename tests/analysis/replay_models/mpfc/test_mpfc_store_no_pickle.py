"""No module of the mPFC series writes or reads a pickle of a cohort or a fit.

The series stores its cohorts and fits in open formats (``mpfc.io``,
``mpfc.family``; ``docs/design/2026-12-06-stored-fits-without-pickles.md``).
This test parses its modules, scripts and the figure and summary code that
read its runs with ``ast`` (the scan of
``tests/repository/test_rate_and_content_series_store_no_pickle.py``, which
does not yet check the mPFC series) and fails on any pickle call or name.
:data:`ALLOWED` lists the uses that read no object of the series, each with
its reason; it only shrinks.
"""

from __future__ import annotations

from pathlib import Path

from tests.repository.test_rate_and_content_series_store_no_pickle import _uses

REPO = Path(__file__).resolve().parents[4]

#: The mPFC series' code, relative to the repository.
CHECKED = (
    "src/continuum_swr_replay/analysis/replay_models/mpfc",
    "scripts/replay_models/mpfc",
    "src/continuum_swr_replay/reported/mpfc",
    "scripts/figures/generate_figure07.py",
    "src/continuum_swr_replay/visualization/mpfc_series_panels.py",
)

#: (file relative to the repository, enclosing function) -> why the use reads
#: no stored object of the series.
ALLOWED: dict[tuple[str, str], str] = {
    (
        "src/continuum_swr_replay/analysis/replay_models/mpfc/family.py",
        "real_day_rows",
    ): "reads a decode's data_over_time frame (the decodes' store, not in scope "
    "of the store without pickles)",
}


def _files() -> list[Path]:
    out: list[Path] = []
    for entry in CHECKED:
        target = REPO / entry
        out += sorted(target.rglob("*.py")) if target.is_dir() else [target]
    return out


def test_the_checked_files_exist():
    files = {str(f.relative_to(REPO)) for f in _files()}
    for module in (
        "src/continuum_swr_replay/analysis/replay_models/mpfc/io.py",
        "src/continuum_swr_replay/analysis/replay_models/mpfc/family.py",
        "src/continuum_swr_replay/analysis/replay_models/mpfc/stages.py",
        "scripts/replay_models/mpfc/fit_mpfc_series.py",
        "scripts/figures/generate_figure07.py",
    ):
        assert module in files


def test_no_module_of_the_mpfc_series_writes_or_reads_a_pickle():
    found = []
    used = set()
    for path in _files():
        name = str(path.relative_to(REPO))
        for function, line, what in _uses(path):
            if (name, function) in ALLOWED:
                used.add((name, function))
                continue
            found.append(f"{name}:{line} ({function}): {what}")
    assert not found, "a pickle in the mPFC series:\n" + "\n".join(found)
    assert used == set(ALLOWED), f"allowed uses that are gone: {set(ALLOWED) - used}"
