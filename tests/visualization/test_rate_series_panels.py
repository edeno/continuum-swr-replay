"""Where the reward effect rests on events of both reward states, and the
wells: ``visualization.rate_series_panels``, on the made-up tables of
``tests/support/_rate_series_summaries.py``."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from continuum_swr_replay.visualization import rate_series_panels as rsp  # noqa: E402
from continuum_swr_replay.visualization import (  # noqa: E402
    series_figure_standards as sfs,
)
from tests.support._rate_series_summaries import (  # noqa: E402
    assert_support,
    assert_wells,
    summary_tables,
)


@pytest.fixture
def tables():
    return summary_tables()


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


# --- Where the reward effect rests on events of both reward states ---------------

REWARD = "reward_effect_curves"
ARRIVAL = "time_since_arrival_s"


def _support(ax, tables):
    sfs.draw_both_kinds(ax, tables, REWARD, ARRIVAL)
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
