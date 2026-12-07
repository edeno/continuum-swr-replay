"""The interval-coverage simulation's cohort, and the band's coverage in the
settings where it is checked."""

from __future__ import annotations

import pytest

from continuum_swr_replay.analysis.validation import interval_coverage as coverage


def test_the_cohort_has_the_shape_of_the_real_one() -> None:
    animal, day = coverage.cohort()
    assert len(set(animal)) == 5
    assert len(set(day)) == sum(coverage.DAYS_PER_ANIMAL)
    assert 200 <= animal.size <= 300


@pytest.mark.slow
def test_the_band_holds_the_whole_curve_in_the_checked_settings() -> None:
    """300 data sets of each checked band setting: whole-curve coverage at
    least 0.93. The hard settings are a record of where the band is weak; their
    level is not asserted (the committed table holds them)."""
    for setting in coverage.BAND_SETTINGS:
        row = coverage.simulate_band(setting, 300, 1000).iloc[0]
        assert row.whole_curve_coverage >= 0.93, (setting.name, row)
