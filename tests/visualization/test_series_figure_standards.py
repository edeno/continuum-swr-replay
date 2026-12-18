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


def _with_difference_interval(tables, low, high):
    """The made-up tables with the interval (as ratios) of the kinds' ratio
    of the uncertainty coefficient set."""
    name = sfs.values_over_animals("joint")
    over = tables[name].copy()
    row = (
        (over["estimand_id"] == rate_models.UNCERTAINTY)
        & (over["scale"] == "per_visit_sd")
        & (over["tested"] == sfs.DIFFERENCE)
    )
    assert row.sum() == 1
    over.loc[row, ["estimate", "low", "high"]] = np.log(
        [np.sqrt(low * high), low, high]
    )
    return {**tables, name: over}


@pytest.mark.parametrize(
    ("low", "high", "marked"),
    [(0.5, 0.9, True), (1.1, 40.0, True), (0.9, 1.1, False), (1.0, 2.0, False)],
)
def test_a_ratio_of_the_kinds_is_marked_when_its_interval_excludes_1(
    ax, tables, low, high, marked
):
    """The mark stands over the ratio group, at its highest point (the
    interval's upper end, or an animal's ratio above it), and only when 1 is
    outside the interval; an interval that ends at 1 includes it."""
    changed = _with_difference_interval(tables, low, high)
    sfs.draw_values(ax, changed, rate_models.UNCERTAINTY, "per_visit_sd", "joint")
    marks = [t for t in ax.texts if t.get_gid() == sfs.DIFFERENCE_MARK_GID]
    assert len(marks) == int(marked)
    if marked:
        (mark,) = marks
        animals = sfs.ratio_from_log(
            sfs.animal_values(
                changed["values"],
                rate_models.UNCERTAINTY,
                "per_visit_sd",
                "joint",
                sfs.DIFFERENCE,
            )
        )
        assert mark.get_text() == sfs.DIFFERENCE_MARK
        assert mark.xy[0] == len(sfs.VALUE_GROUPS) - 1
        assert mark.xy[1] == pytest.approx(max(high, float(np.max(animals))))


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


# --- The held-out gains' difference column (Figure 5h) ------------------------


def _held_out_gains():
    """Three animals' gains of one comparison, SWR 0.03, 0.04 and 0.05 and
    No SWR 0.02 each (differences 0.01, 0.02 and 0.03), and their summary
    (``series_comparison.gain_summary``)."""
    import pandas as pd

    from continuum_swr_replay.analysis.replay_models import series_comparison as sc

    rows = []
    for kind, values in (("SWR", (0.03, 0.04, 0.05)), ("No SWR", (0.02,) * 3)):
        for animal, value in zip(("a1", "a2", "a3"), values, strict=True):
            rows.append(
                {
                    "fit_by": "animal", "kind": kind, "n_folds": 5,
                    "block_visits": 5, "penalties": "reml",
                    "comparison": "B1 against B0", "reading": "step",
                    "question_model": "B1", "question": "q", "model": "B1",
                    "against": "B0", "animal": animal, "session_date": "",
                    "epoch": "", "gain_per_event": value, "why_no_gain": "",
                    "n_events": 10.0, "n_session_folds": 5,
                    "n_session_folds_with_gain": 5,
                    "n_session_folds_without_gain": 0, "n_not_common": 0,
                    "n_train_not_common": 0,
                }
            )  # fmt: skip
    gains = pd.DataFrame(rows)
    columns = sc.GainColumns(
        same=("n_events",),
        gain=(("n_events", float),),
        summary=(("n_events", float),),
        not_common=("n_not_common", "n_train_not_common"),
        no_gain_kinds=sc.NO_GAIN_KINDS,
    )
    return gains, sc.gain_summary(gains, columns, n_draws=0, seed=0)


def _dots(ax, gid):
    (dots,) = [c for c in ax.collections if c.get_gid() == f"{gid}|animals"]
    return dots


def test_the_difference_column_draws_each_animals_difference_after_swr(ax):
    """With ``difference``: each animal's SWR gain less its No SWR gain, by
    hand 0.01, 0.02 and 0.03, in dark gray right of SWR, the summary's row of
    SWR minus No SWR in black beside them, named in the panel's key."""
    from matplotlib.colors import to_rgba

    gains, summary = _held_out_gains()
    sfs.draw_term_gains(
        ax, gains, summary, [("Term", "B1 against B0")], ["a1", "a2", "a3"],
        difference=True,
    )  # fmt: skip
    dots = _dots(ax, "Term|SWR minus No SWR")
    np.testing.assert_allclose(sorted(dots.get_offsets()[:, 1]), [0.01, 0.02, 0.03])
    assert tuple(dots.get_facecolors()[0]) == to_rgba(sfs.DIFFERENCE_COLOR)
    x = {k: _dots(ax, f"Term|{k}").get_offsets()[:, 0].mean() for k in sfs.KINDS}
    assert x["No SWR"] < x["SWR"] < dots.get_offsets()[:, 0].mean()
    (mean,) = [
        line for line in ax.lines
        if line.get_gid() == "Term|SWR minus No SWR|over animals"
    ]  # fmt: skip
    (row,) = summary[summary["kind"] == "SWR minus No SWR"].itertuples()
    assert list(mean.get_ydata()) == pytest.approx([row.estimate]) == [0.02]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [sfs.DIFFERENCE_KEY]


def test_without_the_option_there_is_no_difference_column(ax):
    gains, summary = _held_out_gains()
    sfs.draw_term_gains(
        ax, gains, summary, [("Term", "B1 against B0")], ["a1", "a2", "a3"]
    )
    assert not [c for c in ax.collections if "SWR minus No SWR" in (c.get_gid() or "")]
    assert ax.get_legend() is None


def test_a_difference_outside_the_held_out_axis_is_refused(ax):
    gains, summary = _held_out_gains()
    row = summary.index[summary["kind"] == "SWR minus No SWR"]
    summary.loc[row, "low"] = 2 * sfs.HELDOUT_AXIS[1][0]
    with pytest.raises(ValueError, match="outside the axis"):
        sfs.draw_term_gains(
            ax, gains, summary, [("Term", "B1 against B0")], ["a1", "a2", "a3"],
            difference=True,
        )  # fmt: skip


def test_the_held_out_axis_labels_its_decades_and_zero_only(ax):
    gains, summary = _held_out_gains()
    sfs.draw_term_gains(
        ax, gains, summary, [("Term", "B1 against B0")], ["a1", "a2", "a3"]
    )
    ax.figure.canvas.draw()
    labels = {
        t: label.get_text()
        for t, label in zip(ax.get_yticks(), ax.get_yticklabels(), strict=True)
    }
    assert list(labels) == list(sfs.HELDOUT_AXIS[2])
    assert labels[-0.001] == labels[0.001] == ""
    assert [labels[t] for t in sfs.HELDOUT_LABELED_TICKS] == [
        "-0.1",
        "-0.01",
        "0",
        "0.01",
        "0.1",
    ]


@pytest.mark.parametrize(
    ("low", "high", "axis", "at", "va"),
    [
        (5.0, 40.0, (0.25, 4.0), 4.0, "top"),
        (0.5, 0.9, (50.0, 100.0), 50.0, "bottom"),
    ],
)
def test_the_mark_of_a_ratio_off_the_axis_stays_at_the_axis_edge(
    ax, tables, low, high, axis, at, va
):
    """A ratio group that ends above the axis has its mark at the axis' top,
    inside the cell; one wholly below the axis, at its bottom."""
    changed = _with_difference_interval(tables, low, high)
    sfs.draw_values(ax, changed, rate_models.UNCERTAINTY, "per_visit_sd", "joint")
    sfs.ratio_axis(ax, *axis, axis)
    (mark,) = [t for t in ax.texts if t.get_gid() == sfs.DIFFERENCE_MARK_GID]
    assert mark.xy[1] == at
    assert mark.get_va() == va
