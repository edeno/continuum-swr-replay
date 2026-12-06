"""What the series figures refuse to draw, and how a mean curve that leaves
its axis is marked: ``visualization.series_figure_standards``, on the
made-up tables of ``tests/support/_rate_series_summaries.py``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.rate import (
    models as rate_models,
)
from continuum_swr_replay.visualization import (
    series_figure_standards as sfs,
)
from tests.support._rate_series_summaries import summary_tables

CLOCK = "clock_curves"
CLOCK_OVER = "clock_curves__over_animals__animal"


@pytest.fixture
def tables():
    return summary_tables()


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def _arrival(ax, tables, kind="SWR"):
    sfs.draw_curve(ax, tables, CLOCK, "point", kind, "k", term=rate_models.ARRIVAL_TERM)


# --- A drawn curve or value is the summary's, over all its animals --------------


def test_the_complete_made_up_curve_is_drawn(ax, tables):
    _arrival(ax, tables)


def test_a_curve_with_an_animal_dropped_is_refused(ax, tables):
    units = tables[CLOCK]
    tables[CLOCK] = units[units["animal"] != "a2"]
    with pytest.raises(ValueError, match=f"'{CLOCK}'.*2 animals.*3"):
        _arrival(ax, tables)


def test_a_curve_with_a_nan_in_the_summary_estimate_is_refused(ax, tables):
    over = tables[CLOCK_OVER]
    row = over.index[
        (over["kind"] == "SWR") & (over["term"] == rate_models.ARRIVAL_TERM)
    ][2]
    over.loc[row, "estimate"] = np.nan
    with pytest.raises(ValueError, match=f"'{CLOCK_OVER}'.*not finite"):
        _arrival(ax, tables)


def test_a_curve_with_a_nan_in_a_band_bound_is_refused(ax, tables):
    over = tables[CLOCK_OVER]
    row = over.index[
        (over["kind"] == "SWR") & (over["term"] == rate_models.ARRIVAL_TERM)
    ][0]
    over.loc[row, "high"] = np.inf
    with pytest.raises(ValueError, match="not finite"):
        _arrival(ax, tables)


def test_a_curve_with_a_nan_in_an_animal_estimate_is_refused(ax, tables):
    units = tables[CLOCK]
    row = units.index[
        (units["kind"] == "SWR")
        & (units["fit_by"] == "animal")
        & (units["animal"] == "a1")
        & (units["term"] == rate_models.ARRIVAL_TERM)
    ][0]
    units.loc[row, "estimate"] = np.nan
    with pytest.raises(ValueError, match=f"'{CLOCK}'.*not finite"):
        _arrival(ax, tables)


def test_a_curve_with_units_without_a_value_is_refused(ax, tables):
    tables[CLOCK_OVER]["n_units_without_value"] = 1
    with pytest.raises(ValueError, match="without a value"):
        _arrival(ax, tables)


def test_the_complete_made_up_values_are_drawn(ax, tables):
    sfs.draw_values(ax, tables, rate_models.UNCERTAINTY, "per_visit_sd", "joint")


def test_values_with_an_animal_dropped_are_refused(ax, tables):
    values = tables["values"]
    tables["values"] = values[
        ~((values["animal"] == "a3") & (values["kind"] == "No SWR"))
    ]
    with pytest.raises(ValueError, match="2 animals.*3"):
        sfs.draw_values(ax, tables, rate_models.UNCERTAINTY, "per_visit_sd", "joint")


def test_values_with_a_nan_in_an_animal_value_are_refused(ax, tables):
    values = tables["values"]
    row = values.index[
        (values["estimand_id"] == rate_models.UNCERTAINTY)
        & (values["kind"] == "SWR")
        & (values["fit_by"] == "animal")
    ][0]
    values.loc[row, "estimate"] = np.nan
    with pytest.raises(ValueError, match="'values'.*not finite"):
        sfs.draw_values(ax, tables, rate_models.UNCERTAINTY, "per_visit_sd", "joint")


def test_values_with_a_nan_in_the_summary_interval_are_refused(ax, tables):
    name = "values__over_animals__animal__joint"
    over = tables[name]
    over.loc[over["estimand_id"] == rate_models.UNCERTAINTY, "low"] = np.nan
    with pytest.raises(ValueError, match=f"'{name}'.*not finite"):
        sfs.draw_values(ax, tables, rate_models.UNCERTAINTY, "per_visit_sd", "joint")


# --- A mean curve that leaves its axis is marked at the edge --------------------


def _mean_line(ax, y, kind="SWR", color="C1"):
    x = np.geomspace(0.1, 20, 30)
    ax.plot(x, y, color=color, gid=f"{kind}|over animals")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 20)


def _marks(ax):
    return [line for line in ax.lines if (line.get_gid() or "").endswith("|off axis")]


def test_a_mean_curve_below_the_floor_is_marked_at_the_bottom_edge(ax):
    y = np.geomspace(1e-5, 3, 30)
    _mean_line(ax, y)
    low, high = sfs.decade_ratio_axis(ax, floor=1e-3)
    assert (low, high) == (1e-3, 10)
    (mark,) = _marks(ax)
    assert mark.get_gid() == "SWR|off axis"
    assert mark.get_color() == "C1"
    assert mark.get_ydata()[0] == low
    assert mark.get_marker() == "v"
    assert not mark.get_clip_on()
    # at the curve's lowest point in the axis' x range
    assert mark.get_xdata()[0] == pytest.approx(0.1)


def test_a_mean_curve_inside_the_axis_is_not_marked(ax):
    _mean_line(ax, np.geomspace(0.05, 3, 30))
    assert sfs.decade_ratio_axis(ax, floor=1e-3) == (0.01, 10)
    assert _marks(ax) == []
    labeled = [t for t in ax.get_yticks() if 0.01 <= t <= 10]
    assert len(labeled) <= 4


def test_a_mean_curve_above_a_fixed_axis_is_marked_at_the_top_edge(ax):
    y = np.ones(30)
    y[10:14] = 50.0
    _mean_line(ax, y, kind="No SWR", color="C0")
    sfs.ratio_axis(ax, 0.5, 2, [0.5, 1, 2])
    (mark,) = _marks(ax)
    assert mark.get_gid() == "No SWR|off axis"
    assert mark.get_ydata()[0] == 2
    assert mark.get_marker() == "^"


def test_points_beyond_the_x_limits_are_not_marked(ax):
    y = np.ones(30)
    y[-3:] = 1e-6  # beyond x = 12, outside the axis' x range set below
    _mean_line(ax, y)
    ax.set_xlim(0.1, 10)
    sfs.ratio_axis(ax, 0.5, 2, [0.5, 1, 2])
    assert _marks(ax) == []


# --- the observed panels' axis: the means' range ----------------------------------


def _observed(ax, mean, animals):
    x = np.arange(len(mean), dtype=float)
    for name, y in animals.items():
        ax.plot(
            x, y, color="C1", lw=sfs.ANIMAL_LW, alpha=sfs.ANIMAL_ALPHA,
            gid=f"SWR|all|{name}",
        )  # fmt: skip
    ax.plot(x, mean, color="C1", lw=sfs.MEAN_LW, gid="SWR|all|mean")
    ax.set_xlim(0, len(mean) - 1)


def test_the_observed_axis_spans_the_means_and_marks_each_animal_excursion(ax):
    """The axis runs from 0 to the headroom above the largest mean, not to an
    animal's outlier; each stretch of an animal's line above it gets one
    small mark at its highest point, in the line's color; a line inside it
    none; the line is kept whole."""
    mean = np.array([0.1, 0.2, 0.5, 0.4, 0.3, 0.2])
    spiky = np.array([1.0, 0.2, 0.3, 0.9, 0.95, 0.1])  # two excursions
    _observed(ax, mean, {"a1": spiky, "a2": mean * 0.9})
    other = plt.figure().add_subplot()
    _observed(other, mean / 2, {"a3": mean / 2})
    low, high = sfs.observed_axis([ax, other], 1.08)
    assert (low, high) == (0.0, pytest.approx(1.08 * 0.5))
    assert ax.get_ylim() == other.get_ylim() == (0.0, pytest.approx(0.54))
    marks = _marks(ax)
    assert sorted(m.get_xdata()[0] for m in marks) == [0.0, 4.0]
    assert {m.get_gid() for m in marks} == {"SWR|all|a1|off axis"}
    assert all(m.get_marker() == "^" and m.get_ydata()[0] == high for m in marks)
    assert all(m.get_markersize() < sfs.OFF_AXIS_MARKER_SIZE for m in marks)
    assert _marks(other) == []
    line = next(li for li in ax.lines if li.get_gid() == "SWR|all|a1")
    np.testing.assert_allclose(line.get_ydata(), spiky)
    plt.close(other.figure)


def test_a_log_floor_is_kept_and_a_zero_or_a_dip_below_it_is_not_marked(ax):
    mean = np.array([0.01, 0.1, 0.2, 0.2])
    _observed(ax, mean, {"a1": np.array([0.0, 0.001, 0.1, 0.9])})
    ax.set_yscale("log")
    low, high = sfs.observed_axis([ax], 3.0, low=0.005)
    assert (low, high) == (0.005, pytest.approx(0.6))
    (mark,) = _marks(ax)
    assert mark.get_xdata()[0] == 3.0
