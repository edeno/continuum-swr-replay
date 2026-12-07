"""The interval-coverage script runs and writes one row per setting and scheme;
the committed tables say what the fitter's doc says."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.validation import interval_coverage

_SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts/checks/simulate_interval_coverage.py"
)
_spec = importlib.util.spec_from_file_location("simulate_interval_coverage", _SCRIPT)
coverage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(coverage)


def test_quick_run_writes_the_table(tmp_path: Path) -> None:
    out = tmp_path / "coverage.csv"
    bands = tmp_path / "bands.csv"
    coverage.main(["--out", str(out), "--band-out", str(bands), "--quick"])
    table = pd.read_csv(out)
    assert list(table.columns) == [
        "setting",
        "scheme",
        "coverage",
        "mean_width",
        "coverage_se",
        "n_sets",
        "n_draws",
    ]
    assert len(table) == len(interval_coverage.SETTINGS) * len(
        interval_coverage.SCHEMES
    )
    assert table.coverage.between(0, 1).all() and (table.mean_width > 0).all()
    assert (table.n_sets == 40).all() and (table.n_draws == 200).all()
    band_table = pd.read_csv(bands)
    assert list(band_table.columns) == [
        "setting",
        "whole_curve_coverage",
        "point_coverage",
        "mean_width",
        "mean_critical",
        "coverage_se",
        "n_sets",
        "n_draws",
        "n_points",
        "n_animals",
        "checked",
    ]
    assert len(band_table) == len(interval_coverage.BAND_SETTINGS) + len(
        interval_coverage.BAND_HARD_SETTINGS
    )


_DATA = Path(__file__).resolve().parent / "data"


def test_the_committed_tables_say_what_the_fitter_doc_says() -> None:
    """docs/design/regression_fitter.md and bands.py quote these tables: the
    two-level rule covers at least 95 % in every setting and the third level is
    up to 40 % wider; the band holds the whole curve in 0.950 to 0.997 of the
    data sets in the checked settings, in only 0.91 to 0.92 in the hard
    five-animal ones, always with three animals at a critical value about 40,
    and covers 0.997 to 1.0 at a single point."""
    table = pd.read_csv(_DATA / "interval_coverage_full.csv")
    two_level = table[table.scheme == "animals_sessions"].set_index("setting")
    three_level = table[table.scheme == "animals_days_sessions"].set_index("setting")
    assert (two_level.coverage >= 0.95).all()
    ratio = three_level.mean_width / two_level.mean_width
    assert round(ratio.max() - 1, 2) == 0.40
    assert three_level.coverage.max() == 1.0
    bands = pd.read_csv(_DATA / "band_coverage_full.csv").set_index("setting")
    names = [
        s.name
        for s in (
            *interval_coverage.BAND_SETTINGS,
            *interval_coverage.BAND_HARD_SETTINGS,
        )
    ]
    assert list(bands.index) == names
    checked = bands[bands.checked]
    assert list(checked.index) == [s.name for s in interval_coverage.BAND_SETTINGS]
    assert round(checked.whole_curve_coverage.min(), 3) == 0.950
    assert round(checked.whole_curve_coverage.max(), 3) == 0.997
    hard = bands[~bands.checked & (bands.n_animals == 5)]
    assert len(hard) == 3
    assert (hard.whole_curve_coverage < 0.95).all()
    assert round(hard.whole_curve_coverage.min(), 2) == 0.91
    assert round(hard.whole_curve_coverage.max(), 2) == 0.92
    assert round(hard.coverage_se.mean(), 3) == 0.016
    three = bands[bands.n_animals == 3]
    assert len(three) == 1 and three.whole_curve_coverage.iloc[0] == 1.0
    assert round(three.mean_critical.iloc[0], -1) == 40
    assert round(bands.point_coverage.min(), 3) == 0.997
