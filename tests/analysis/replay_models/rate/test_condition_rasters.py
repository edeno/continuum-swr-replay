"""Hand tests of the event rasters by condition (``rate.condition_rasters``):
tables small enough to check every number by hand."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import condition_rasters as cr
from continuum_swr_replay.analysis.replay_models.series_form import (
    ARRIVAL,
    LEAVING,
    PAST_OUTCOME_COLUMNS,
    REWARD,
    TRIAL,
    UNIT,
    VISIT_REWARDED,
    WELL,
)
from continuum_swr_replay.analysis.replay_models.visit_cohort import (
    EXPOSURE,
    OTHER_KIND_LAGS,
    RESPONSE,
    SAME_KIND_LAGS,
    CohortRows,
    lag_lists,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    BEFORE_PATCH_SWITCH,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    UNCERTAINTY,
    UNTIL_PATCH_SWITCH,
    VALUE,
)

KEY = ("a1", "20200101", "02_r1")
#: The end (recording clock, s) of visit 1's SWR event, which starts at 100.005.
SWR_END = 100.025


def _bins() -> pd.DataFrame:
    """Two visits of one session, bins of 20 ms.

    Visit 1 (rewarded, arrival at 100 s, 0.1 s long): an SWR start in bin 0
    at 100.005 s (5 ms at risk before it), the event ending at 100.025 s;
    bin 1 at risk from 100.027 s (13 ms), bins 2 and 3 whole, and a No SWR
    start in bin 4 at 100.09 s (10 ms at risk before it). Bins 1 to 4 have
    the SWR event in their history. Visit 2 (unrewarded, arrival at 200 s,
    one bin of 20 ms): an SWR start at 200.01 s (10 ms at risk).
    """
    start = np.array([100.0, 100.02, 100.04, 100.06, 100.08, 200.0])
    risk = np.array([100.0, 100.027, 100.04, 100.06, 100.08, 200.0])
    exposure = np.array([0.005, 0.013, 0.02, 0.02, 0.01, 0.01])
    arrival = np.array([100.0] * 5 + [200.0])
    length = np.array([0.1] * 5 + [0.02])
    since = start + 0.01 - arrival
    lags = [[]] + [[r - SWR_END] for r in risk[1:5]] + [[]]
    rows = pd.DataFrame(
        {
            "animal": KEY[0],
            "session_date": KEY[1],
            "epoch": KEY[2],
            UNIT: pd.array([1] * 5 + [2], dtype="Int64"),
            "bin_start_s": start,
            "bin_end_s": start + 0.02,
            "risk_start_s": risk,
            EXPOSURE: exposure,
            ARRIVAL: since,
            LEAVING: length - since,
            REWARD: [0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            VISIT_REWARDED: [1.0] * 5 + [0.0],
            WELL: [2] * 5 + [3],
            TRIAL: [1.0] * 5 + [2.0],
            SINCE_RULE_CHANGE: 4.0,
            AFTER_RULE_CHANGE: 1.0,
            SINCE_PATCH_SWITCH: [0.0] * 5 + [1.0],
            AFTER_PATCH_SWITCH: 1.0,
            UNTIL_PATCH_SWITCH: [1.0] * 5 + [0.0],
            BEFORE_PATCH_SWITCH: 1.0,
            VALUE: [0.7] * 5 + [0.3],
            UNCERTAINTY: [0.02] * 5 + [0.05],
            **{c: [0.5] * 5 + [0.5] for c in PAST_OUTCOME_COLUMNS[:3]},
        }
    )
    rows[SAME_KIND_LAGS] = lag_lists(
        np.concatenate([np.asarray(x, float) for x in lags]), [len(x) for x in lags]
    )
    rows[OTHER_KIND_LAGS] = lag_lists(np.zeros(0), [0] * len(rows))
    return rows


def _cohorts(rows=None):
    """Each kind's cohort of :func:`_bins` (or ``rows``), keyed by its session."""
    rows = _bins() if rows is None else rows
    key = (rows["animal"].iloc[0], *KEY[1:])
    swr = rows.assign(**{RESPONSE: [1.0, 0, 0, 0, 0, 1.0]})
    no_swr = rows.assign(**{RESPONSE: [0, 0, 0, 0, 1.0, 0]})
    return {key: CohortRows("SWR", swr, {})}, {key: CohortRows("No SWR", no_swr, {})}


@pytest.fixture(scope="module")
def tables():
    return cr.join_animals([cr.animal_tables(*_cohorts())])


class TestTheTables:
    def test_visits_and_events(self, tables):
        visits, events = tables["visits"], tables["events"]
        assert visits["v"].tolist() == [0, 1]
        np.testing.assert_allclose(visits["length_s"], [0.1, 0.02])
        np.testing.assert_allclose(visits["pump_s"], [0.03, np.nan])
        np.testing.assert_allclose(visits["at_risk_s"], [0.068, 0.01])
        assert visits["rewarded"].tolist() == [1.0, 0.0]
        assert visits["epoch_id"].tolist() == ["a120200101_02_r1"] * 2
        # by visit, then time since arrival; each start at its bin's clocks
        assert events["kind"].tolist() == ["SWR", "No SWR", "SWR"]
        assert events["v"].tolist() == [0, 0, 1]
        np.testing.assert_allclose(events["since_s"], [0.01, 0.09, 0.01])

    def test_the_lags_of_four_bins_are_one_past_event(self, tables):
        past = tables["after_event_references"]
        assert len(past) == 1
        row = past.iloc[0]
        assert (row["kind"], row["v"]) == ("SWR", 0)
        # the event's end on the arrival clock, and what is left of the visit
        assert row["ended_since_s"] == pytest.approx(0.025)
        assert row["left_s"] == pytest.approx(0.075)

    def test_a_start_after_a_past_event_is_a_pair(self, tables):
        pairs = tables["after_event_pairs"]
        assert pairs["kind"].tolist() == ["No SWR"]
        # lag at the bin's first at-risk instant plus its seconds before the start
        assert pairs["lag_s"].iloc[0] == pytest.approx(0.055 + 0.01)
        assert pairs["start"].iloc[0] == 4

    def test_the_seconds_after_a_past_event_and_the_expected_starts(self, tables):
        after = tables["after_event_exposure"].set_index(["reference_kind", "cell"])
        swr = after.loc["SWR"]
        # cell 0 (0 to 50 ms): bins 1, 2 and 15 ms of bin 3; cell 1: 5 ms of
        # bin 3 and bin 4
        np.testing.assert_allclose(swr[EXPOSURE], [0.048, 0.015])
        # each kind's rate on the rewarded visits in the first 0.5 s after
        # arrival: one start of each kind in 0.068 s; visit 2's rate (an SWR
        # start in 0.01 s) is of the unrewarded visits and not read
        np.testing.assert_allclose(swr["expected_swr"], [0.048 / 0.068, 0.015 / 0.068])
        np.testing.assert_allclose(swr["expected_no_swr"], swr["expected_swr"])
        assert "No SWR" not in after.index.get_level_values(0)

    def test_the_animals_are_numbered_on(self):
        part = cr.animal_tables(*_cohorts())
        second = _bins().assign(animal="a2")
        two = cr.join_animals([part, cr.animal_tables(*_cohorts(second))])
        assert two["visits"]["v"].tolist() == [0, 1, 2, 3]
        assert two["events"]["event"].tolist() == list(range(6))
        assert two["after_event_references"]["reference"].tolist() == [0, 1]
        assert two["after_event_references"]["v"].tolist() == [0, 2]
        # a start is numbered over every animal's bins (six each)
        assert two["after_event_pairs"]["start"].tolist() == [4, 10]

    def test_the_kinds_must_share_their_bins(self):
        swr, no_swr = _cohorts()
        shifted = no_swr[KEY].rows.assign(
            **{EXPOSURE: no_swr[KEY].rows[EXPOSURE] + 1e-9}
        )
        with pytest.raises(ValueError, match="one set of bins"):
            cr.animal_tables(swr, {KEY: CohortRows("No SWR", shifted, {})})

    def test_a_session_key_that_is_not_its_rows_is_refused(self):
        swr, no_swr = _cohorts()
        other = ("a2", *KEY[1:])
        with pytest.raises(ValueError, match="do not match"):
            cr.animal_tables({other: swr[KEY]}, {other: no_swr[KEY]})

    def test_a_covariate_that_changes_within_a_visit_is_refused(self):
        rows = _bins()
        rows.loc[2, VALUE] = 0.1
        with pytest.raises(ValueError, match="changes within the visit"):
            cr.animal_tables(*_cohorts(rows))


class TestPastEventEnds:
    def test_ends_within_rounding_are_one_event(self):
        visit = np.array([0, 0, 0, 1])
        ended = np.array([10.0 + 1e-6, 10.0, 10.3, 10.0])
        order, new = cr.past_event_ends(visit, ended)
        np.testing.assert_array_equal(order, [1, 0, 2, 3])
        # one event seen twice, a later one, and the same end in another visit
        np.testing.assert_array_equal(new, [True, False, True, True])

    def test_two_ends_closer_than_an_event_are_refused(self):
        with pytest.raises(ValueError, match="end within"):
            cr.past_event_ends(np.array([0, 0]), np.array([10.0, 10.005]))


class TestLagCells:
    def test_a_bin_across_a_cell_edge_is_split(self):
        cell, part, pair = cr.lag_cells(
            np.array([0.04, 0.0]), np.array([0.015, 0.02]), 60
        )
        got = sorted(zip(pair.tolist(), cell.tolist(), part.tolist(), strict=True))
        assert [g[:2] for g in got] == [(0, 0), (0, 1), (1, 0)]
        np.testing.assert_allclose([g[2] for g in got], [0.01, 0.005, 0.02])

    def test_seconds_past_the_last_cell_are_left_out(self):
        cell, part, _ = cr.lag_cells(np.array([2.99]), np.array([0.015]), 60)
        assert cell.tolist() == [59]
        np.testing.assert_allclose(part, [0.01])


class TestConditions:
    def test_mean_of_animals_needs_every_animal(self):
        rates = np.array([[1.0, np.nan, 0.0], [3.0, 4.0, np.inf]])
        np.testing.assert_array_equal(cr.mean_of_animals(rates), [2.0, np.nan, np.nan])

    def test_thirds_are_within_each_animal(self):
        values = np.array([5.0, 1.0, 3.0, np.nan, 100.0, 200.0, 300.0, 1.0, 1.0])
        animal = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0])
        low, middle, high = cr.within_animal_parts(values, 3, np.ones(9, bool), animal)
        # rank r of N goes to part floor(3 r / N): animal 0 has five finite
        # values (ties in their order: visits 1, 7, 8), animal 1 three
        assert np.flatnonzero(low).tolist() == [1]
        assert np.flatnonzero(middle).tolist() == [4, 7, 8]
        assert np.flatnonzero(high).tolist() == [0, 2, 5, 6]
        assert not (low | middle | high)[3]

    def test_the_sample_is_fixed_by_its_seed(self):
        visits = pd.DataFrame(
            {"animal": ["a"] * 10 + ["b"] * 3, "length_s": np.arange(13.0)[::-1]}
        )
        mask = np.ones(13, bool)
        first = cr.sample_visits(visits, mask, np.random.default_rng(3), 4)
        again = cr.sample_visits(visits, mask, np.random.default_rng(3), 4)
        np.testing.assert_array_equal(first, again)
        # four of a, every one of b, from the shortest
        assert len(first) == 7 and set(range(10, 13)) <= set(first.tolist())
        assert np.all(np.diff(visits["length_s"].to_numpy()[first]) >= 0)

    def test_condition_rates_and_the_mean_of_animals(self, tables):
        rows = _bins().assign(animal="a2")
        two = cr.join_animals(
            [cr.animal_tables(*_cohorts()), cr.animal_tables(*_cohorts(rows))]
        )
        only_a1 = (two["visits"]["animal"] == "a1").to_numpy()
        x, rates = cr.condition_rates(two, only_a1, "arrival", 1.0)
        np.testing.assert_allclose(x, [0.25, 0.75])
        # a1: the first 0.5 s holds 0.078 s at risk, two SWR starts and one No SWR
        np.testing.assert_allclose(rates["SWR"][0], [2 / 0.078, np.nan])
        np.testing.assert_allclose(rates["No SWR"][0], [1 / 0.078, np.nan])
        # a2 has no visit in the condition: no rate, so no mean of animals
        assert np.isnan(rates["SWR"][1]).all()
        assert np.isnan(cr.mean_of_animals(rates["SWR"])).all()

    def test_the_pages_masks(self, tables):
        pages = {page.name: page for page in cr.condition_pages(tables["visits"])}
        assert len(pages) == 11
        reward = dict(pages["reward"].conditions)
        assert reward["rewarded visits"].tolist() == [True, False]
        switch = dict(pages["patch_switch"].conditions)
        assert switch["first visit\nafter the move"].tolist() == [True, False]
        assert switch["second visit\nafter the move"].tolist() == [False, True]
        wells = dict(pages["wells"].conditions)
        assert wells["well 3"].tolist() == [False, True]
        assert pages["patch_switch"].ends_s()["arrival"] == 8.0
