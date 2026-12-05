"""What Figure 4 and its supplement refuse to draw, and how a mean curve that
leaves its axis is marked: ``visualization.rate_series_panels``, on the
made-up tables of ``tests/support/_rate_series_summaries.py``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.analysis.replay_models.rate import (  # noqa: E402
    visit_rate as vr,
)
from continuum_swr_replay.visualization import rate_series_panels as rsp  # noqa: E402
from tests.support._rate_series_summaries import (  # noqa: E402
    RUN_PLAN,
    assert_support,
    assert_wells,
    heldout_scores,
    summary_tables,
    write_heldout,
    write_plan,
    write_run,
)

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
    rsp.draw_curve(ax, tables, CLOCK, "point", kind, "k", term=vr.ARRIVAL_TERM)


# --- The reader refuses a run that was not read whole ---------------------------


def test_the_complete_made_up_run_is_read(tmp_path, tables):
    run = write_run(tmp_path / "run", tables)
    assert set(rsp.read_summaries(run, tables)) == set(tables)


def test_a_table_marked_partial_is_refused_by_name(tmp_path, tables):
    tables[CLOCK_OVER]["partial"] = True
    run = write_run(tmp_path / "run", tables)
    with pytest.raises(ValueError, match=f"'{CLOCK_OVER}'.*partial"):
        rsp.read_summaries(run, tables)


def test_a_table_missing_a_planned_animal_is_refused_by_name(tmp_path, tables):
    tables["lag_curves"]["animals_read"] = "a1,a3"
    run = write_run(tmp_path / "run", tables)
    with pytest.raises(ValueError, match="'lag_curves'.*a2"):
        rsp.read_summaries(run, tables)


def test_a_table_without_the_completeness_columns_is_refused(tmp_path, tables):
    tables["values"] = tables["values"].drop(columns="partial")
    run = write_run(tmp_path / "run", tables)
    with pytest.raises(ValueError, match="partial"):
        rsp.read_summaries(run, tables)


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
    row = over.index[(over["kind"] == "SWR") & (over["term"] == vr.ARRIVAL_TERM)][2]
    over.loc[row, "estimate"] = np.nan
    with pytest.raises(ValueError, match=f"'{CLOCK_OVER}'.*not finite"):
        _arrival(ax, tables)


def test_a_curve_with_a_nan_in_a_band_bound_is_refused(ax, tables):
    over = tables[CLOCK_OVER]
    row = over.index[(over["kind"] == "SWR") & (over["term"] == vr.ARRIVAL_TERM)][0]
    over.loc[row, "high"] = np.inf
    with pytest.raises(ValueError, match="not finite"):
        _arrival(ax, tables)


def test_a_curve_with_a_nan_in_an_animal_estimate_is_refused(ax, tables):
    units = tables[CLOCK]
    row = units.index[
        (units["kind"] == "SWR")
        & (units["fit_by"] == "animal")
        & (units["animal"] == "a1")
        & (units["term"] == vr.ARRIVAL_TERM)
    ][0]
    units.loc[row, "estimate"] = np.nan
    with pytest.raises(ValueError, match=f"'{CLOCK}'.*not finite"):
        _arrival(ax, tables)


def test_a_curve_with_units_without_a_value_is_refused(ax, tables):
    tables[CLOCK_OVER]["n_units_without_value"] = 1
    with pytest.raises(ValueError, match="without a value"):
        _arrival(ax, tables)


def test_the_complete_made_up_values_are_drawn(ax, tables):
    rsp.draw_values(ax, tables, vr.UNCERTAINTY, "per_visit_sd", "joint")


def test_values_with_an_animal_dropped_are_refused(ax, tables):
    values = tables["values"]
    tables["values"] = values[
        ~((values["animal"] == "a3") & (values["kind"] == "No SWR"))
    ]
    with pytest.raises(ValueError, match="2 animals.*3"):
        rsp.draw_values(ax, tables, vr.UNCERTAINTY, "per_visit_sd", "joint")


def test_values_with_a_nan_in_an_animal_value_are_refused(ax, tables):
    values = tables["values"]
    row = values.index[
        (values["estimand_id"] == vr.UNCERTAINTY)
        & (values["kind"] == "SWR")
        & (values["fit_by"] == "animal")
    ][0]
    values.loc[row, "estimate"] = np.nan
    with pytest.raises(ValueError, match="'values'.*not finite"):
        rsp.draw_values(ax, tables, vr.UNCERTAINTY, "per_visit_sd", "joint")


def test_values_with_a_nan_in_the_summary_interval_are_refused(ax, tables):
    name = "values__over_animals__animal__joint"
    over = tables[name]
    over.loc[over["estimand_id"] == vr.UNCERTAINTY, "low"] = np.nan
    with pytest.raises(ValueError, match=f"'{name}'.*not finite"):
        rsp.draw_values(ax, tables, vr.UNCERTAINTY, "per_visit_sd", "joint")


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
    low, high = rsp.decade_ratio_axis(ax, floor=1e-3)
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
    assert rsp.decade_ratio_axis(ax, floor=1e-3) == (0.01, 10)
    assert _marks(ax) == []
    labeled = [t for t in ax.get_yticks() if 0.01 <= t <= 10]
    assert len(labeled) <= 4


def test_a_mean_curve_above_a_fixed_axis_is_marked_at_the_top_edge(ax):
    y = np.ones(30)
    y[10:14] = 50.0
    _mean_line(ax, y, kind="No SWR", color="C0")
    rsp.ratio_axis(ax, 0.5, 2, [0.5, 1, 2])
    (mark,) = _marks(ax)
    assert mark.get_gid() == "No SWR|off axis"
    assert mark.get_ydata()[0] == 2
    assert mark.get_marker() == "^"


def test_points_beyond_the_x_limits_are_not_marked(ax):
    y = np.ones(30)
    y[-3:] = 1e-6  # beyond x = 12, outside the axis' x range set below
    _mean_line(ax, y)
    ax.set_xlim(0.1, 10)
    rsp.ratio_axis(ax, 0.5, 2, [0.5, 1, 2])
    assert _marks(ax) == []


# --- Where the reward effect rests on events of both reward states ---------------

REWARD = "reward_effect_curves"
ARRIVAL = "time_since_arrival_s"


def _support(ax, tables):
    rsp.draw_both_kinds(ax, tables, REWARD, ARRIVAL)
    ax.set_xscale("log")
    rsp.mark_support(ax, tables, REWARD, ARRIVAL)


def test_the_support_marks_the_hand_counted_points(ax, tables):
    _support(ax, tables)
    assert_support(ax, tables)


def test_support_counts_with_an_animal_dropped_are_refused(ax, tables):
    units = tables[REWARD]
    tables[REWARD] = units[
        ~((units["kind"] == "SWR given an event") & (units["animal"] == "a2"))
    ]
    with pytest.raises(ValueError, match="counts.*a2"):
        _support(ax, tables)


def test_support_counts_that_are_not_finite_are_refused(ax, tables):
    units = tables[REWARD]
    row = units.index[
        (units["kind"] == "SWR given an event") & (units["fit_by"] == "animal")
    ][3]
    units.loc[row, "swr_events_omission"] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        _support(ax, tables)


# --- The wells ------------------------------------------------------------------


def test_the_wells_are_drawn_as_each_animals_levels(ax, tables):
    rsp.draw_wells(ax, tables)
    assert_wells(ax, tables)


def test_wells_with_an_animal_missing_are_refused(ax, tables):
    values = tables["values"]
    tables["values"] = values[
        ~(
            values["estimand_id"].str.startswith("well_level_")
            & (values["animal"] == "a3")
        )
    ]
    with pytest.raises(ValueError, match="a3"):
        rsp.draw_wells(ax, tables)


def test_wells_with_a_level_missing_are_refused(ax, tables):
    values = tables["values"]
    tables["values"] = values[
        ~((values["estimand_id"] == "well_level_4") & (values["animal"] == "a1"))
    ]
    with pytest.raises(ValueError, match="not finite"):
        rsp.draw_wells(ax, tables)


def test_wells_with_a_non_finite_level_are_refused(ax, tables):
    values = tables["values"]
    row = values.index[
        (values["estimand_id"] == "well_level_2")
        & (values["kind"] == "SWR")
        & (values["fit_by"] == "animal")
    ][0]
    values.loc[row, "estimate"] = np.inf
    with pytest.raises(ValueError, match="not finite"):
        rsp.draw_wells(ax, tables)


# --- The held-out stage: its scores, and the plan of its fits ------------------------


def test_the_heldout_scores_of_a_run_read_whole_are_read(tmp_path):
    folder = write_heldout(tmp_path / "run", heldout_scores())
    scores = rsp.read_heldout_scores(folder)
    assert len(scores) == len(heldout_scores())


def test_heldout_scores_marked_partial_or_missing_are_refused(tmp_path):
    scores = heldout_scores()
    scores["partial"] = True
    folder = write_heldout(tmp_path / "run", scores)
    with pytest.raises(ValueError, match="partial"):
        rsp.read_heldout_scores(folder)
    with pytest.raises(FileNotFoundError, match="no held-out scores"):
        rsp.read_heldout_scores(tmp_path / "elsewhere")


def test_runs_with_the_same_fits_pass(tmp_path):
    """Two runs that differ only in what does not define the fits (the run
    id, the commit, when the inputs were hashed) are the same fits."""
    other = {
        **RUN_PLAN,
        "run_id": "other",
        "commit": "x",
        "inputs": {"event_table": {"sha256": "abc", "hashed_at": "now"}},
    }
    rsp.check_same_fits(write_plan(tmp_path / "a"), write_plan(tmp_path / "b", other))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("sessions", {"a1": [["a1", "20200101", "02_r1"]]}),
        ("kinds", ["swr", "no_swr"]),
        ("models", ["B0", "joint"]),
        ("settings", {"weak_prior_sd": 3.0}),
        ("inputs", {"event_table": {"sha256": "def", "hashed_at": "then"}}),
    ],
)
def test_a_heldout_stage_of_other_fits_is_refused_naming_what_differs(
    tmp_path, key, value
):
    run = write_plan(tmp_path / "a")
    other = write_plan(tmp_path / "b", {**RUN_PLAN, key: value})
    with pytest.raises(ValueError, match=f"differ in {key}"):
        rsp.check_same_fits(run, other)


def test_a_plan_without_a_key_that_defines_the_fits_is_refused(tmp_path):
    plan = {k: v for k, v in RUN_PLAN.items() if k != "models"}
    with pytest.raises(ValueError, match="models"):
        rsp.check_same_fits(
            write_plan(tmp_path / "a"), write_plan(tmp_path / "b", plan)
        )


# --- the observed panels' axis: the means' range ----------------------------------


def _observed(ax, mean, animals):
    x = np.arange(len(mean), dtype=float)
    for name, y in animals.items():
        ax.plot(
            x, y, color="C1", lw=rsp.ANIMAL_LW, alpha=rsp.ANIMAL_ALPHA,
            gid=f"SWR|all|{name}",
        )  # fmt: skip
    ax.plot(x, mean, color="C1", lw=rsp.MEAN_LW, gid="SWR|all|mean")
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
    low, high = rsp.observed_axis([ax, other], 1.08)
    assert (low, high) == (0.0, pytest.approx(1.08 * 0.5))
    assert ax.get_ylim() == other.get_ylim() == (0.0, pytest.approx(0.54))
    marks = _marks(ax)
    assert sorted(m.get_xdata()[0] for m in marks) == [0.0, 4.0]
    assert {m.get_gid() for m in marks} == {"SWR|all|a1|off axis"}
    assert all(m.get_marker() == "^" and m.get_ydata()[0] == high for m in marks)
    assert all(m.get_markersize() < rsp.OFF_AXIS_MARKER_SIZE for m in marks)
    assert _marks(other) == []
    line = next(li for li in ax.lines if li.get_gid() == "SWR|all|a1")
    np.testing.assert_allclose(line.get_ydata(), spiky)
    plt.close(other.figure)


def test_a_log_floor_is_kept_and_a_zero_or_a_dip_below_it_is_not_marked(ax):
    mean = np.array([0.01, 0.1, 0.2, 0.2])
    _observed(ax, mean, {"a1": np.array([0.0, 0.001, 0.1, 0.9])})
    ax.set_yscale("log")
    low, high = rsp.observed_axis([ax], 3.0, low=0.005)
    assert (low, high) == (0.005, pytest.approx(0.6))
    (mark,) = _marks(ax)
    assert mark.get_xdata()[0] == 3.0


def test_a_run_with_one_heldout_settings_folder_gives_it(tmp_path):
    run_dir = tmp_path / "run"
    settings = run_dir / "heldout" / "folds5_block5_reml_models0"
    settings.mkdir(parents=True)
    (run_dir / "heldout" / "models.json").write_text("{}")  # a file is not a setting
    assert rsp.only_heldout_dir(run_dir) == settings


def test_a_run_without_one_heldout_settings_folder_is_refused(tmp_path):
    run_dir = tmp_path / "run"
    with pytest.raises(FileNotFoundError, match="has 0 held-out settings"):
        rsp.only_heldout_dir(run_dir)
    for name in ("folds5_block5_held_models0", "folds5_block5_reml_models0"):
        (run_dir / "heldout" / name).mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="has 2 held-out settings"):
        rsp.only_heldout_dir(run_dir)


# --- A figure's record names the commit of every run table it read --------------


def test_a_figure_record_refuses_a_run_table_without_its_provenance(tmp_path, tables):
    """A run's summary table is written by a stage, with a provenance sidecar: a
    table without one was not made by the run, and a figure does not record it
    with no commit."""
    from continuum_swr_replay.runs.fit_provenance import fit_provenance_path

    run = write_run(tmp_path / "run", tables)
    fit_provenance_path(run / "summaries" / f"{CLOCK}.parquet").unlink(missing_ok=True)
    with pytest.raises(FileNotFoundError, match=CLOCK):
        rsp.figure_record(run, [CLOCK], "a script")
