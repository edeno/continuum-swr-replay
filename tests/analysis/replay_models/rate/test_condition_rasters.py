"""Hand tests of the event rasters by condition (``rate.condition_rasters``):
tables small enough to check every number by hand."""

from __future__ import annotations

import re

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
            "split_at_risk": False,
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


def _sparse_visit(unit, arrival, length, bins, *, rewarded=1.0, swr_ends=()):
    """One visit's rows of 20 ms bins, each wholly at risk (0.02 s).

    ``bins`` holds each bin's (start in time since arrival, SWR starts, No
    SWR starts); ``swr_ends`` the ends (recording clock) of the visit's past
    SWR events, which each later bin's lags read. Columns ``swr`` and
    ``no_swr`` hold the starts (:func:`_cohorts_of`).
    """
    since0 = np.array([b[0] for b in bins])
    start = arrival + since0
    rows = _bins().iloc[[0] * len(bins)].reset_index(drop=True)
    since = since0 + 0.01
    lags = [[r - e for e in swr_ends if e <= r] for r in start]
    rows = rows.assign(
        **{
            UNIT: pd.array([unit] * len(bins), dtype="Int64"),
            "bin_start_s": start,
            "bin_end_s": start + 0.02,
            "risk_start_s": start,
            EXPOSURE: 0.02,
            ARRIVAL: since,
            LEAVING: length - since,
            REWARD: 0.0,
            VISIT_REWARDED: rewarded,
            "swr": [float(b[1]) for b in bins],
            "no_swr": [float(b[2]) for b in bins],
        }
    )
    rows[SAME_KIND_LAGS] = lag_lists(
        np.asarray([x for lag in lags for x in lag], float), [len(x) for x in lags]
    )
    rows[OTHER_KIND_LAGS] = lag_lists(np.zeros(0), [0] * len(rows))
    return rows


def _cohorts_of(rows):
    """Each kind's cohort of ``rows`` (starts in ``swr`` and ``no_swr``), a
    session each, in the rows' order."""
    swr, no_swr = {}, {}
    for key, of in rows.groupby(["animal", "session_date", "epoch"], sort=False):
        of = of.reset_index(drop=True)
        swr[key] = CohortRows("SWR", of.assign(**{RESPONSE: of["swr"]}), {})
        no_swr[key] = CohortRows("No SWR", of.assign(**{RESPONSE: of["no_swr"]}), {})
    return swr, no_swr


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


@pytest.fixture(scope="module")
def two_animals():
    """:func:`_bins` of animal a1 and a copy of it of animal a2."""
    second = _bins().assign(animal="a2")
    return cr.join_animals(
        [cr.animal_tables(*_cohorts()), cr.animal_tables(*_cohorts(second))]
    )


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

    def test_the_animals_are_numbered_on(self, two_animals):
        two = two_animals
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
        # animal 0: five finite values, ranked 1 to 5 as visits 1, 7, 8 (the
        # ties of 1.0 in their order), 2, 0; rank r in part (r - 1) 3 // 5:
        # 0, 0, 1, 1, 2. Animal 1: three values, one in each part
        assert np.flatnonzero(low).tolist() == [1, 4, 7]
        assert np.flatnonzero(middle).tolist() == [2, 5, 8]
        assert np.flatnonzero(high).tolist() == [0, 6]
        assert not (low | middle | high)[3]

    @pytest.mark.parametrize(
        ("n_visits", "n", "sizes"),
        [(10, 2, [5, 5]), (12, 2, [6, 6]), (9, 3, [3, 3, 3]), (3, 3, [1, 1, 1]),
         (1000, 3, [334, 333, 333]), (6, 4, [2, 1, 2, 1]), (2, 3, [1, 1, 0]),
         (1, 2, [1, 0])],
    )  # fmt: skip
    def test_the_sizes_of_the_parts(self, n_visits, n, sizes):
        values = np.random.default_rng(0).permutation(n_visits).astype(float)
        parts = cr.within_animal_parts(
            values, n, np.ones(n_visits, bool), np.zeros(n_visits, int)
        )
        assert [int(p.sum()) for p in parts] == sizes
        # each part's values lie above the part before
        edges = [values[p] for p in parts if p.any()]
        assert all(a.max() < b.min() for a, b in zip(edges, edges[1:], strict=False))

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

    def test_condition_rates_and_the_mean_of_animals(self, two_animals):
        two = two_animals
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


class TestRefusals:
    """Each refusal of :func:`condition_rasters.animal_tables` names the session
    and the visit."""

    WHERE = "session a1 20200101 02_r1, well visit"

    def test_a_cohort_of_another_kind(self):
        swr, no_swr = _cohorts()
        with pytest.raises(ValueError, match="'SWR' only: 1 sessions"):
            cr.animal_tables(no_swr, no_swr)

    def test_a_missing_column(self):
        swr, no_swr = _cohorts(_bins().drop(columns="split_at_risk"))
        with pytest.raises(ValueError, match="split_at_risk"):
            cr.animal_tables(swr, no_swr)

    def test_rows_of_two_animals(self):
        rows = _bins()
        rows.loc[5, "animal"] = "a2"
        with pytest.raises(ValueError, match="one animal, not 2"):
            cr.animal_tables(*_cohorts(rows))

    def test_two_starts_in_a_bin(self):
        swr, no_swr = _cohorts()
        rows = no_swr[KEY].rows.copy()
        rows.loc[4, RESPONSE] = 2.0
        with pytest.raises(
            ValueError, match=f"{self.WHERE} 1: .*two starts of 'No SWR'"
        ):
            cr.animal_tables(swr, {KEY: CohortRows("No SWR", rows, {})})

    def test_a_bin_at_risk_in_two_pieces(self):
        rows = _bins()
        rows.loc[5, "split_at_risk"] = True
        with pytest.raises(
            ValueError, match=f"{self.WHERE} 2: .*in two pieces .*1 bins"
        ):
            cr.animal_tables(*_cohorts(rows))

    def test_a_reward_that_is_not_0_or_1(self):
        rows = _bins()
        rows[VISIT_REWARDED] = rows[VISIT_REWARDED].astype(float)
        rows.loc[5, VISIT_REWARDED] = np.nan
        with pytest.raises(ValueError, match=f"{self.WHERE} 2: .*not 0 or 1"):
            cr.animal_tables(*_cohorts(rows))

    def test_a_covariate_that_changes_names_it(self):
        rows = _bins()
        rows.loc[2, VALUE] = 0.1
        with pytest.raises(
            ValueError, match=f"{self.WHERE} 1: .*{re.escape(repr(VALUE))} .*1 visits"
        ):
            cr.animal_tables(*_cohorts(rows))

    def test_a_past_event_before_arrival(self):
        rows = _bins()
        # bin 1's lag reaches back to 99.9 s, before the arrival at 100 s
        rows[SAME_KIND_LAGS] = lag_lists(
            np.array([100.027 - 99.9, 0.015, 0.035, 0.055]), [0, 1, 1, 1, 1, 0]
        )
        with pytest.raises(ValueError, match=f"{self.WHERE} 1: .*before its visit's"):
            cr.animal_tables(*_cohorts(rows))

    def test_two_past_events_too_close(self):
        rows = _bins()
        # bin 2 sees a second SWR end 5 ms after the first
        rows[SAME_KIND_LAGS] = lag_lists(
            np.array([0.002, 0.015, 0.010, 0.035, 0.055]), [0, 1, 2, 1, 1, 0]
        )
        with pytest.raises(ValueError, match=f"{self.WHERE} 1: two past events end"):
            cr.animal_tables(*_cohorts(rows))

    def test_a_page_of_another_progression(self):
        with pytest.raises(ValueError, match="darkest is one of"):
            cr.RasterPage("p", "t", (), darkest="middle")  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("clock", "end_s"),
        [("leaving", 8.1), ("leaving", 8.25), ("leaving", 9.0), ("arrival", 15.5),
         ("arrival", 0.0)],
    )  # fmt: skip
    def test_an_axis_end_off_the_stored_rate_cells(self, tables, clock, end_s):
        mask = np.ones(len(tables["visits"]), bool)
        with pytest.raises(ValueError, match="whole number of 0.5 s cells"):
            cr.condition_rates(tables, mask, clock, end_s)


class TestTheOrderOfTheRows:
    def test_permuted_rows_give_the_same_tables(self):
        rows = pd.concat(
            [
                _sparse_visit(1, 100.0, 1.0, [(0.0, 1, 0), (0.04, 0, 0), (0.6, 0, 1)],
                              swr_ends=[100.03]),
                _sparse_visit(2, 200.0, 2.0, [(0.0, 0, 1), (1.0, 1, 0)], rewarded=0.0),
                _sparse_visit(1, 50.0, 1.0, [(0.1, 1, 1)]).assign(epoch="04_r2"),
            ],
            ignore_index=True,
        )  # fmt: skip
        ordered = cr.animal_tables(*_cohorts_of(rows))
        shuffled = rows.iloc[np.random.default_rng(0).permutation(len(rows))]
        permuted = cr.animal_tables(*_cohorts_of(shuffled))
        assert ordered.n_bins == permuted.n_bins == len(rows)
        for name in cr.TABLES:
            pd.testing.assert_frame_equal(
                ordered.tables[name], permuted.tables[name], check_exact=True
            )


@pytest.fixture(scope="module")
def strata():
    """A rewarded visit with bins before and after 0.5 s since arrival, a past
    SWR event in it, and an unrewarded visit with a bin 500 s after arrival.

    Visit 1 (arrival 100 s, 1 s long): bins at 0, 0.04, 0.6 and 0.8 s, an SWR
    start in the first (ending at 100.03 s) and a No SWR start in the last.
    Visit 2 (arrival 1000 s, 600 s long): an SWR start in a bin at 500 s.
    """
    rows = pd.concat(
        [
            _sparse_visit(1, 100.0, 1.0,
                          [(0.0, 1, 0), (0.04, 0, 0), (0.6, 0, 0), (0.8, 0, 1)],
                          swr_ends=[100.03]),
            _sparse_visit(2, 1000.0, 600.0, [(500.0, 1, 0)], rewarded=0.0),
        ],
        ignore_index=True,
    )  # fmt: skip
    return cr.join_animals([cr.animal_tables(*_cohorts_of(rows))])


class TestTheExpectedRate:
    def test_the_expected_starts_read_the_cell_of_the_time_since_arrival(self, strata):
        after = strata["after_event_exposure"].set_index("cell")
        # lags 0.01, 0.57 and 0.77 s: lag cells 0, 11 and 15, 0.02 s each
        assert after.index.tolist() == [0, 11, 15]
        np.testing.assert_allclose(after[EXPOSURE], 0.02)
        # rewarded, 0 to 0.5 s: one SWR start in 0.04 s; 0.5 to 1 s: one No
        # SWR start in 0.04 s; the unrewarded visit's start 500 s after its
        # arrival is in neither
        np.testing.assert_allclose(after["expected_swr"], [0.5, 0.0, 0.0])
        np.testing.assert_allclose(after["expected_no_swr"], [0.0, 0.5, 0.5])

    def test_the_past_event_and_its_pair(self, strata):
        past = strata["after_event_references"]
        assert len(past) == 1
        assert past["ended_since_s"].iloc[0] == pytest.approx(0.03)
        assert past["left_s"].iloc[0] == pytest.approx(0.97)
        pairs = strata["after_event_pairs"]
        assert pairs["kind"].tolist() == ["No SWR"]
        np.testing.assert_allclose(pairs["lag_s"], [0.79])
        assert pairs["start"].tolist() == [3]


class TestTheLeavingClock:
    @pytest.fixture(scope="class")
    def leaving(self):
        """A visit 1 s long (bins at 0, 0.3, 0.6, 0.9 s, an SWR start in the
        last) and one 9 s long (a bin 8.99 s before leaving)."""
        rows = pd.concat(
            [
                _sparse_visit(1, 100.0, 1.0,
                              [(0.0, 0, 0), (0.3, 0, 0), (0.6, 0, 0), (0.9, 1, 0)]),
                _sparse_visit(2, 200.0, 9.0, [(0.0, 0, 1)]),
            ],
            ignore_index=True,
        )  # fmt: skip
        return cr.join_animals([cr.animal_tables(*_cohorts_of(rows))])

    def test_the_cells_before_leaving(self, leaving):
        exposure = leaving["exposure_leaving"]
        # until leaving 0.99, 0.69, 0.39, 0.09 s: cells 3, 2, 1, 0 of 0.25 s;
        # visit 2's bin, 8.99 s before leaving, is past the stored 8 s
        assert exposure["v"].tolist() == [0, 0, 0, 0]
        assert exposure["cell"].tolist() == [0, 1, 2, 3]
        np.testing.assert_allclose(exposure[EXPOSURE], 0.02)
        # on the arrival clock both visits are stored
        assert leaving["exposure_arrival"]["v"].tolist() == [0, 0, 0, 0, 1]

    def test_the_rates_before_leaving(self, leaving):
        mask = np.ones(2, bool)
        x, rates = cr.condition_rates(leaving, mask, "leaving", 1.0)
        np.testing.assert_allclose(x, [-0.25, -0.75])
        np.testing.assert_allclose(rates["SWR"][0], [1 / 0.04, 0.0])
        # visit 2's No SWR start, 8.99 s before leaving, is past the axis
        np.testing.assert_allclose(rates["No SWR"][0], [0.0, 0.0])

    def test_count_starts_on_both_clocks(self, tables):
        events, every = tables["events"], np.ones(2, bool)
        # SWR starts: since arrival 0.01 and 0.01 s; until leaving 0.09 and 0.01 s
        assert cr.count_starts(events, every, "SWR", "arrival", 0.05) == 2
        assert cr.count_starts(events, every, "SWR", "leaving", 0.05) == 1
        assert (
            cr.count_starts(events, np.array([True, False]), "SWR", "arrival", 1) == 1
        )
        # the No SWR start: 0.09 s since arrival, 0.01 s before leaving
        assert cr.count_starts(events, every, "No SWR", "arrival", 0.05) == 0
        assert cr.count_starts(events, every, "No SWR", "leaving", 0.05) == 1


def _after_event_tables():
    """Two animals; animal a has seconds after a past SWR event in lag cells 0
    to 3 and four SWR starts after it, b none; a pair after a No SWR event."""
    return {
        "visits": pd.DataFrame({"animal": ["a", "b"]}),
        "after_event_references": pd.DataFrame(
            {"reference": [0, 1], "animal": "a", "kind": ["SWR", "No SWR"]}
        ),
        "after_event_pairs": pd.DataFrame(
            {
                "animal": "a",
                "reference": [0, 0, 0, 0, 1],
                "lag_s": [0.01, 0.06, 0.12, 0.149, 0.01],
                "kind": ["SWR", "SWR", "SWR", "No SWR", "SWR"],
                "start": [0, 1, 2, 3, 4],
            }
        ),
        "after_event_exposure": pd.DataFrame(
            {
                "reference_kind": "SWR",
                "cell": [0, 1, 2, 3],
                EXPOSURE: [1.0, 2.0, 3.0, 4.0],
                "expected_no_swr": [0.1, 0.2, 0.3, 0.4],
                "expected_swr": [0.5, 0.5, 1.0, 1.0],
                "animal": "a",
            }
        ),
    }


class TestAfterAnEvent:
    def test_the_pairs_of_a_kind_after_a_kind(self):
        pairs = cr.after_event_pairs_of(_after_event_tables(), "SWR", "SWR")
        assert pairs["start"].tolist() == [0, 1, 2]
        other = cr.after_event_pairs_of(_after_event_tables(), "No SWR", "SWR")
        assert other["start"].tolist() == [4]

    def test_lag_cells_pair_into_rate_cells(self):
        got = cr.after_event_rates(_after_event_tables(), "SWR")
        np.testing.assert_allclose(got.x[:2], [0.05, 0.15])
        # cells 0 and 1 make the first rate cell (3 s), 2 and 3 the second (7 s)
        np.testing.assert_allclose(got.at_risk[0, :3], [3.0, 7.0, 0.0])
        np.testing.assert_allclose(got.rates["SWR"][0, :2], [2 / 3, 1 / 7])
        np.testing.assert_allclose(got.rates["No SWR"][0, :2], [0.0, 1 / 7])
        np.testing.assert_allclose(got.expected["SWR"][0, :2], [1.0 / 3, 2.0 / 7])
        np.testing.assert_allclose(got.expected["No SWR"][0, :2], [0.3 / 3, 0.7 / 7])
        # no time at risk: no rate
        assert np.isnan(got.rates["SWR"][0, 2]) and np.isnan(got.rates["SWR"][1]).all()

    def test_the_sample_of_past_events(self):
        references = pd.DataFrame(
            {
                "reference": np.arange(8),
                "animal": ["a"] * 5 + ["b"] * 3,
                "kind": ["SWR"] * 4 + ["No SWR"] + ["SWR"] * 3,
                "left_s": [5.0, 1.0, 4.0, 2.0, 0.5, 3.0, 0.1, 6.0],
            }
        )
        first = cr.sample_past_events(references, "SWR", np.random.default_rng(1), 2)
        again = cr.sample_past_events(references, "SWR", np.random.default_rng(1), 2)
        np.testing.assert_array_equal(first, again)
        # two of each animal's SWR events, from the least time left
        assert len(first) == 4
        assert len(set(first) & {0, 1, 2, 3}) == 2 and len(set(first) & {5, 6, 7}) == 2
        assert np.all(np.diff(references["left_s"].to_numpy()[first]) >= 0)
        every = cr.sample_past_events(references, "SWR", np.random.default_rng(1), 10)
        assert every.tolist() == [6, 1, 3, 5, 2, 0, 7]
        no_swr = cr.sample_past_events(
            references, "No SWR", np.random.default_rng(1), 2
        )
        assert no_swr.tolist() == [4]
        none = cr.sample_past_events(
            references[references["kind"] == "SWR"],
            "No SWR",
            np.random.default_rng(1),
            2,
        )
        assert none.shape == (0,)


def _visits_of_one_epoch() -> pd.DataFrame:
    """Eight visits of one epoch and the single visit of another, by hand.

    Visit 0 is the epoch's first (no previous visit); visit 3 has no expected
    reward (no behavioral-model row: its value, uncertainty and trials since
    a rule change are missing). Visits 0 and 1 come before the session's first
    move between patches, visits 6 and 7 are of its last patch.
    """
    return pd.DataFrame(
        {
            "animal": "a",
            "epoch_id": ["a1_02_r1"] * 8 + ["a1_04_r2"],
            "visit_index": [0.0, 1, 2, 3, 4, 5, 6, 7, 0],
            "rewarded": [1.0, 0, 1, 0, 1, 0, 1, 0, 1],
            "previous_reward_1": [0.0, 0.5, -0.5, 0.5, -0.5, 0.5, -0.5, 0.5, 0.0],
            "value": [0.1, 0.2, 0.3, np.nan, 0.5, 0.6, 0.7, 0.8, 0.9],
            "uncertainty": [0.9, 0.8, 0.7, np.nan, 0.5, 0.4, 0.3, 0.2, 0.1],
            "trials_since_rule_change": [0.0, 4, 5, np.nan, 14, 15, 29, 30, 0],
            "after_first_rule_change": [0.0, 1, 1, np.nan, 1, 1, 1, 1, 0],
            "visits_since_switch": [0.0, 1, 0, 1, 2, 3, 0, 1, 0],
            "after_first_switch": [0.0, 0, 1, 1, 1, 1, 1, 1, 0],
            "visits_until_switch": [1.0, 0, 3, 2, 1, 0, 1, 0, 0],
            "before_a_switch": [1.0, 1, 1, 1, 1, 1, 0, 0, 0],
            "well": [0, 1, 2, 3, 2, 3, 4, 5, 0],
        }
    )


class TestThePagesMasks:
    @pytest.fixture(scope="class")
    def pages(self):
        return {
            page.name: dict(page.conditions)
            for page in cr.condition_pages(_visits_of_one_epoch())
        }

    def test_the_previous_reward(self, pages):
        on = np.any(list(pages["previous_reward"].values()), axis=0)
        # the epochs' first visits have no previous visit
        assert np.flatnonzero(~on).tolist() == [0, 8]
        rows = pages["previous_reward"]
        after_none = rows["previous visit unrewarded\nthis visit rewarded"]
        assert np.flatnonzero(after_none).tolist() == [2, 4, 6]
        after_one = rows["previous visit rewarded\nthis visit unrewarded"]
        assert np.flatnonzero(after_one).tolist() == [1, 3, 5, 7]

    @pytest.mark.parametrize(
        "name", ["value", "uncertainty", "surprise", "rule_change"]
    )
    def test_no_expected_reward_is_on_no_row(self, pages, name):
        on = np.any(list(pages[name].values()), axis=0)
        assert np.flatnonzero(~on).tolist() == [3]

    def test_the_value_thirds_and_the_surprise_halves(self, pages):
        # eight finite values of one animal: rank r in part (r - 1) 3 // 8,
        # sizes 3, 3, 2; in halves (r - 1) 2 // 8, sizes 4, 4
        low, middle, high = pages["value"].values()
        assert np.flatnonzero(low).tolist() == [0, 1, 2]
        assert np.flatnonzero(middle).tolist() == [4, 5, 6]
        assert np.flatnonzero(high).tolist() == [7, 8]
        # below the median: visits 0, 1, 2, 4; above: 5, 6, 7, 8
        got = {
            title: np.flatnonzero(mask).tolist()
            for title, mask in pages["surprise"].items()
        }
        assert got == {
            "unrewarded,\nexpected reward low": [1],
            "unrewarded,\nexpected reward high": [5, 7],
            "rewarded,\nexpected reward low": [0, 2, 4],
            "rewarded,\nexpected reward high": [6, 8],
        }

    def test_the_quarters_of_the_visit_numbers(self, pages):
        first, second, third, last = pages["session"].values()
        # progress visit_index / 7; the single visit of an epoch is in the first
        assert np.flatnonzero(first).tolist() == [0, 1, 8]
        assert np.flatnonzero(second).tolist() == [2, 3]
        assert np.flatnonzero(third).tolist() == [4, 5]
        assert np.flatnonzero(last).tolist() == [6, 7]  # progress 1 is kept

    def test_the_steps_after_a_rule_change(self, pages):
        steps = [np.flatnonzero(m).tolist() for m in pages["rule_change"].values()]
        assert steps == [[0, 8], [1], [2, 4], [5, 6], [7]]

    def test_the_moves_between_patches(self, pages):
        after = [np.flatnonzero(m).tolist() for m in pages["patch_switch"].values()]
        # visits 0, 1 and 8 come before the first move
        assert after == [[2, 6], [3, 7], [4, 5]]
        before = [np.flatnonzero(m).tolist() for m in pages["before_switch"].values()]
        # visits 6, 7 and 8 are of the last patch; the last visit has until 0
        assert before == [[2, 3], [0, 4], [1, 5]]

    def test_the_visits_on_no_row(self):
        pages = {p.name: p for p in cr.condition_pages(_visits_of_one_epoch())}
        assert {name: p.n_on_no_row() for name, p in pages.items()} == {
            "over_visit": 0, "reward": 0, "previous_reward": 2, "value": 1,
            "surprise": 1, "uncertainty": 1, "session": 0, "rule_change": 1,
            "patch_switch": 3, "before_switch": 3, "wells": 0,
        }  # fmt: skip


class TestValueSteps:
    def test_the_bounds(self):
        values = np.array([4.0, 5.0, 14.0, 15.0, np.nan, 30.0])
        among = np.array([True, True, True, True, True, False])
        steps = cr.value_steps(values, [(0, 5), (5, 15), (15, np.inf)], among)
        got = [np.flatnonzero(m).tolist() for m in steps]
        # lower bound included, upper excluded; NaN and visits outside among on none
        assert got == [[0], [1, 2], [3]]


class TestTheSample:
    def test_only_visits_of_the_mask(self):
        visits = pd.DataFrame(
            {"animal": ["a"] * 6 + ["b"] * 4, "length_s": np.arange(10.0)[::-1]}
        )
        mask = np.array(
            [True, False, True, False, True, True, False, True, False, True]
        )
        shown = cr.sample_visits(visits, mask, np.random.default_rng(0), 2)
        assert set(shown.tolist()) <= set(np.flatnonzero(mask).tolist())
        assert len(set(shown.tolist()) & {0, 2, 4, 5}) == 2
        assert {7, 9} <= set(shown.tolist())
        assert np.all(np.diff(visits["length_s"].to_numpy()[shown]) >= 0)
        empty = cr.sample_visits(
            visits, np.zeros(10, bool), np.random.default_rng(0), 2
        )
        assert empty.shape == (0,)
