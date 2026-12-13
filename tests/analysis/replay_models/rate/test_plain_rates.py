"""Plain rates of each kind (``rate/plain_rates.py``).

Every number here is of made-up or synthetic rows; no real event is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
    plain_rates,
    summarize_plain_rates,
    summarize_rate_ratio,
)
from continuum_swr_replay.analysis.replay_models.visit_design import KIND_GIVEN_AN_EVENT


def _rows(counts: list[float], exposure: list[float], visits: list[int]):
    return pd.DataFrame(
        {
            rate_models.RESPONSE: np.asarray(counts, dtype=float),
            rate_models.EXPOSURE: np.asarray(exposure, dtype=float),
            rate_models.UNIT: visits,
        }
    )


def _hand_cohort(kind: str = "SWR") -> dict:
    """Two sessions on one day and one on another day of rat0; one session
    of rat1; and an empty session of rat1."""
    rows = {
        ("rat0", "20200101", "02_r1"): _rows([1, 0, 2], [0.5, 0.5, 1.0], [0, 0, 1]),
        ("rat0", "20200101", "04_r2"): _rows([3, 1], [1.0, 1.0], [0, 1]),
        ("rat0", "20200102", "02_r1"): _rows([0, 0], [2.0, 2.0], [5, 6]),
        ("rat1", "20200101", "02_r1"): _rows([4], [2.0], [0]),
        ("rat1", "20200103", "02_r1"): _rows([], [], []),
    }
    return {key: rate_models.CohortRows(kind, r, {}) for key, r in rows.items()}


def test_plain_rates_by_hand() -> None:
    """A unit's rate is its events over its at-risk seconds, with its
    events, at-risk seconds, visits and bins; a day and an animal sum their
    sessions; a unit with no at-risk second stays, with NaN."""
    rates = plain_rates(_hand_cohort()).set_index(
        ["fit_by", "animal", "session_date", "epoch"]
    )
    assert set(rates["kind"]) == {"SWR"}
    expected = {
        ("session", "rat0", "20200101", "02_r1"): (3, 2.0, 2, 3),
        ("session", "rat0", "20200101", "04_r2"): (4, 2.0, 2, 2),
        ("session", "rat0", "20200102", "02_r1"): (0, 4.0, 2, 2),
        ("session", "rat1", "20200101", "02_r1"): (4, 2.0, 1, 1),
        ("session", "rat1", "20200103", "02_r1"): (0, 0.0, 0, 0),
        ("day", "rat0", "20200101", ""): (7, 4.0, 4, 5),
        ("day", "rat0", "20200102", ""): (0, 4.0, 2, 2),
        ("day", "rat1", "20200101", ""): (4, 2.0, 1, 1),
        ("day", "rat1", "20200103", ""): (0, 0.0, 0, 0),
        ("animal", "rat0", "", ""): (7, 8.0, 6, 7),
        ("animal", "rat1", "", ""): (4, 2.0, 1, 1),
    }
    assert len(rates) == len(expected)
    for key, (events, at_risk, visits, bins) in expected.items():
        row = rates.loc[key]
        assert row["events"] == events and row["visits"] == visits, key
        assert row["at_risk_s"] == pytest.approx(at_risk) and row["bins"] == bins
        if at_risk > 0:
            assert row["rate"] == pytest.approx(events / at_risk), key
        else:
            assert np.isnan(row["rate"]), key


def test_the_mean_over_animals_and_its_interval_by_hand() -> None:
    """Over animals: the mean of the animals' rates with the t interval over
    the animals, the totals beside it."""
    cohort = {}
    animal_rates = [1.0, 2.0, 4.0]
    for a, rate in enumerate(animal_rates):
        key = (f"rat{a}", "20200101", "02_r1")
        cohort[key] = rate_models.CohortRows("SWR", _rows([rate * 2.0], [2.0], [0]), {})
    summary = summarize_plain_rates(plain_rates(cohort), n_draws=10, seed=0)
    row = summary.set_index("kind").loc["SWR"]
    mean = np.mean(animal_rates)
    half = student_t.ppf(0.975, 2) * np.std(animal_rates, ddof=1) / np.sqrt(3)
    assert row["estimate"] == pytest.approx(mean)
    assert row["low"] == pytest.approx(mean - half)
    assert row["high"] == pytest.approx(mean + half)
    assert row["n_animals"] == 3 and row["fit_by"] == "animal"
    assert row["events"] == 14 and row["at_risk_s"] == pytest.approx(6.0)
    assert row["n_units_without_value"] == 0


def _two_kinds(no_swr: list[float], swr: list[float]) -> pd.DataFrame:
    """The plain rates of one session per animal, 10 at-risk seconds each."""
    return pd.concat(
        [
            plain_rates(
                {
                    (f"rat{a}", "20200101", "02_r1"): rate_models.CohortRows(
                        kind, _rows([n], [10.0], [0]), {}
                    )
                    for a, n in enumerate(counts)
                }
            )
            for kind, counts in (("No SWR", no_swr), ("SWR", swr))
        ],
        ignore_index=True,
    )


def test_the_ratio_of_the_two_kinds_is_within_each_animal_by_hand() -> None:
    """Each animal's own ratio, on the log scale: 2, 2 and 1/4 have the
    geometric mean 1, whatever the animals' rates are."""
    rates = _two_kinds([2.0, 40.0, 5.0], [1.0, 20.0, 20.0])
    logs = np.log([2.0, 2.0, 0.25])
    half = student_t.ppf(0.975, 2) * np.std(logs, ddof=1) / np.sqrt(3)
    got = summarize_rate_ratio(rates)
    assert got["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert (got["low"], got["high"]) == pytest.approx((-half, half))
    assert (got["n_animals"], got["n_units_without_value"]) == (3, 0)


def test_an_animal_without_events_of_a_kind_has_no_ratio_and_is_counted() -> None:
    got = summarize_rate_ratio(_two_kinds([2.0, 4.0, 0.0], [1.0, 2.0, 3.0]))
    assert got["estimate"] == pytest.approx(np.log(2.0))
    assert (got["n_animals"], got["n_units_without_value"]) == (2, 1)


def test_the_ratio_refuses_kinds_over_other_animals() -> None:
    with pytest.raises(ValueError, match="same animals"):
        summarize_rate_ratio(_two_kinds([2.0, 4.0], [1.0]))


def test_a_unit_without_at_risk_time_is_counted_not_dropped() -> None:
    """A day with no at-risk second has no rate and is counted beside the
    summary; its animal's other days enter."""
    summary = summarize_plain_rates(
        plain_rates(_hand_cohort()), fit_by="day", n_draws=50, seed=0
    ).set_index("kind")
    assert summary.loc["SWR", "n_units_without_value"] == 1
    assert summary.loc["SWR", "n_without_value_no_at_risk_time"] == 1
    assert summary.loc["SWR", "n_units"] == 3


def test_the_summary_refuses_a_bad_unit() -> None:
    rates = plain_rates(_hand_cohort())
    with pytest.raises(ValueError):
        summarize_plain_rates(rates, fit_by="week", n_draws=10, seed=0)


def test_the_rate_of_a_session_is_the_baseline_of_b0(make_visit_rows, cohort_of):
    """A session's plain rate is exp of its baseline in B0, which has no
    penalty (simulation: synthetic rows, counts drawn at a constant rate)."""
    rng = np.random.default_rng(3)
    cohort = {}
    for i in range(2):
        key = (f"rat{i}", "20200101", "02_r1")
        rows = make_visit_rows(key, n_visits=30, seed=10 + i, bin_s=0.1)
        rows[rate_models.RESPONSE] = rng.poisson(
            0.4 * rows[rate_models.EXPOSURE]
        ).astype(float)
        cohort[key] = cohort_of(rows, "No SWR")
    fit = rate_fit.fit_visit_rate(
        cohort,
        model="B0",
        kind="No SWR",
        settings=rate_models.VisitRateSettings(fit_by="session"),
    )
    rates = plain_rates(cohort)
    rates = rates[rates["fit_by"] == "session"].set_index("animal")
    for record in fit.records:
        j = record.coef_names.index(rate_models.BASELINE[0])
        assert np.exp(record.coef[j]) == pytest.approx(
            rates.loc[record.animal, "rate"], rel=1e-6
        )


def test_a_kind_with_no_unit_is_in_the_summary_with_no_value() -> None:
    """The summary has a row for each kind; a kind with no unit of the level
    has NaN and no unit, not an error."""
    summary = summarize_plain_rates(
        plain_rates(_hand_cohort("SWR")), n_draws=10, seed=0
    ).set_index("kind")
    assert set(summary.index) == {"SWR", "No SWR"}
    assert np.isnan(summary.loc["No SWR", "estimate"])
    assert summary.loc["No SWR", "n_units"] == 0
    assert summary.loc["No SWR", "events"] == 0
    # Every entry of the summary is there, as for a kind with units.
    assert summary.loc["No SWR", "n_animals_same_sign"] == 0
    assert np.isnan(summary.loc["No SWR", "day_p"])
    assert summary.loc["No SWR", "n_without_value_no_at_risk_time"] == 0


def test_rows_that_are_not_bins_of_an_event_kind_are_refused() -> None:
    """The cohort rows check their kind, their design rows and their counts;
    the plain rates refuse the rows of the kind given an event (event rows:
    one bin's at-risk seconds would be counted once per event)."""
    rows = _rows([1, 0], [0.5, 0.5], [0, 0])
    with pytest.raises(ValueError, match="kind must be one of"):
        rate_models.CohortRows("bogus", rows, {})
    with pytest.raises(ValueError, match="design_rows"):
        rate_models.CohortRows("SWR", rows, {}, design_rows=rows)
    with pytest.raises(ValueError, match="design_rows"):
        rate_models.CohortRows(KIND_GIVEN_AN_EVENT, rows, {})
    with pytest.raises(ValueError, match="must be a count"):
        rate_models.CohortRows("SWR", rows, {"bins_selected": 2.5})
    with pytest.raises(ValueError, match="must be a count"):
        rate_models.CohortRows("SWR", rows, {"nested": {"events": np.nan}})
    events = rate_models.CohortRows(
        KIND_GIVEN_AN_EVENT, rows, {"rows": 2}, design_rows=rows
    )
    with pytest.raises(ValueError, match="event kind"):
        plain_rates({("rat0", "20200101", "02_r1"): events})


def test_the_plain_rate_on_the_decode_grid_is_unbiased_with_one_sample_of_dead_time() -> (
    None
):
    """Events drawn on the decode grid (``forward_draw.draw_events``) at a
    constant 10 per s of each kind: each sample that can start an event does
    so with the probability ``1 - exp(-20 dt)``, so the starts of a kind per
    at-risk second are ``(1 - exp(-20 dt)) / (2 dt)``, 9.80 per s. With one
    sample of dead time (the design's), every start is counted and the plain
    rate of each kind is within 3 standard errors of 9.80 (simulation, seed
    21: SWR 9.69 and No SWR 9.57 per s, SE 0.11; over eight other seeds the
    total rate was 19.54 +/- 0.06 against 19.61). With no
    dead time the at-risk time holds the sample after each end, which cannot
    start an event, and the rate is low by about ``20 dt``, 4 % (9.34 and
    9.22).
    With two samples of dead time the starts at exactly two samples after an
    end are not counted, nor is their sample's time: the rate is unbiased but
    loses those starts (9.70 and 9.56, with 273 and 282 starts not
    counted)."""
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        select_analyzed_events,
    )
    from continuum_swr_replay.analysis.replay_models.visit_design import (
        visit_timebins,
    )
    from continuum_swr_replay.parameters import DECODE_SAMPLE_S
    from tests.support._event_history_simulation import Planted, simulate_session

    dt = DECODE_SAMPLE_S
    target = -np.expm1(-20.0 * dt) / (2 * dt)
    s = simulate_session(
        ("rat", "20200101", "02_r1"),
        n_visits=300,
        seed=21,
        planted=Planted(log_rate={"SWR": np.log(10.0), "No SWR": np.log(10.0)}),
        duration=(0.03, 0.3),
    )

    def _rate(kind: str, dead: float):
        bins = visit_timebins(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
            dead_time_s=dead,
        )
        rows = select_analyzed_events(bins)
        n, at_risk = rows["count"].sum(), rows["exposure"].sum()
        return n / at_risk, np.sqrt(n) / at_risk, bins.attrs["n_starts_not_at_risk"]

    for kind in ("SWR", "No SWR"):
        rates = {dead: _rate(kind, dead) for dead in (0.0, dt, 2 * dt)}
        rate, se, lost = rates[dt]
        assert lost == 0
        assert abs(rate - target) < 3 * se, (rate, se)
        # with the sample after each end counted as at risk: low
        assert rates[0.0][0] < target - 3 * rates[0.0][1]
        # with two samples: the starts at the minimum gap are lost
        assert rates[2 * dt][2] > 0
        assert abs(rates[2 * dt][0] - target) < 3 * rates[2 * dt][1]


# --- Observed rates by reward state, from the cohort rows ----------------------


def _bins(rows: list[tuple]) -> pd.DataFrame:
    """Cohort rows (bins) from tuples (time since arrival, time until
    leaving, ``rew``, visit rewarded, at-risk seconds, starts, visit)."""
    columns = [
        rate_models.ARRIVAL,
        rate_models.LEAVING,
        rate_models.REWARD,
        rate_models.VISIT_REWARDED,
        rate_models.EXPOSURE,
        rate_models.RESPONSE,
        rate_models.UNIT,
    ]
    return pd.DataFrame(rows, columns=columns)


def _observed_cohort(kind: str = "SWR") -> dict:
    """a1: an omission visit's two bins in the first arrival cell (0 to
    0.5 s; 2 starts in 20 s), a rewarded visit's bin after the pump in the
    second (4 starts in 20 s, 0.1 s before leaving) and before the pump in
    the first (no start in 5 s), and a bin past both clocks' ranges (the
    open-ended cells). a2, in two sessions: a rewarded bin after the pump in
    the first arrival cell (3 starts in 10 s, 1.1 s before leaving)."""
    a1 = _bins(
        [
            (0.2, 4.0, 0, 0, 10.0, 1, 0),
            (0.3, 3.9, 0, 0, 10.0, 1, 0),
            (0.7, 0.1, 1, 1, 20.0, 4, 1),
            (0.4, 0.3, 0, 1, 5.0, 0, 1),
            (12.0, 6.0, 1, 1, 30.0, 3, 2),
        ]
    )
    a2 = _bins([(0.2, 1.1, 1, 1, 6.0, 2, 0)])
    a2b = _bins([(0.1, 1.2, 1, 1, 4.0, 1, 0)])
    rows = {
        ("a1", "20200101", "02_r1"): a1,
        ("a2", "20200101", "02_r1"): a2,
        ("a2", "20200102", "02_r1"): a2b,
    }
    return {key: rate_models.CohortRows(kind, r, {}) for key, r in rows.items()}


def _observed(**kwargs):
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        observed_rates,
    )

    return observed_rates(_observed_cohort(), **kwargs)


def test_observed_rates_by_hand() -> None:
    """A rate is the starts over the at-risk seconds of a state in a cell of
    0.5 s after arrival: rewarded is after the pump, unrewarded an omission,
    and the time before the pump is its own state (0 starts in 5 s: a rate
    of 0). No threshold by default; a cell with no at-risk time has none and
    says why; the open-ended last cell has no rate, its counts kept. Each
    point is its cell's middle."""
    rates = _observed().set_index(["animal", "state", "cell"])
    expected = {
        ("a1", "unrewarded", 0): (2, 20, 0.1, 1),
        ("a1", "rewarded", 1): (4, 20, 0.2, 1),
        ("a1", "rewarded before the pump", 0): (0, 5, 0.0, 1),
        ("a2", "rewarded", 0): (3, 10, 0.3, 2),
    }
    for key, (events, at_risk, rate, visits) in expected.items():
        row = rates.loc[key]
        assert (row["events"], row["at_risk_s"], row["visits"]) == (
            events,
            at_risk,
            visits,
        ), key
        assert row["rate"] == pytest.approx(rate), key
        assert row["why_no_rate"] == "", key
    gap = rates.loc[("a1", "rewarded", 0)]
    assert gap["at_risk_s"] == 0 and np.isnan(gap["rate"])
    assert gap["why_no_rate"] == "no at-risk time"
    row = rates.loc[("a1", "rewarded", 1)]
    assert (row["cell_start_s"], row["cell_end_s"], row["point"]) == (0.5, 1.0, 0.75)
    last = rates.loc[("a1", "rewarded", 20)]
    assert (last["events"], last["at_risk_s"]) == (3, 30)
    assert last["why_no_rate"] == "open-ended cell" and np.isnan(last["rate"])
    assert np.isinf(last["cell_end_s"]) and np.isnan(last["point"])
    # 2 animals x 4 states (3 and every visit) x 21 cells (20 of 0.5 s to 10 s,
    # one open-ended)
    assert len(rates) == 2 * 4 * 21
    assert set(rates["kind"]) == {"SWR"} and set(rates["axis"]) == {"arrival"}


def test_the_leaving_clock_counts_down_in_cells_of_a_quarter_second() -> None:
    """On the time until leaving: a1's rewarded bin 0.1 s before leaving is
    in the first cell, a2's 1.1 and 1.2 s in the fifth (1 to 1.25 s), the
    bin 6 s before leaving in the open-ended cell beyond 5 s."""
    rates = _observed(axis="leaving").set_index(["animal", "state", "cell"])
    assert rates.loc[("a1", "rewarded", 0), "rate"] == pytest.approx(0.2)
    assert rates.loc[("a2", "rewarded", 4), "rate"] == pytest.approx(0.3)
    assert rates.loc[("a2", "rewarded", 4), "point"] == pytest.approx(1.125)
    assert rates.loc[("a1", "rewarded", 20), "why_no_rate"] == "open-ended cell"
    assert len(rates) == 2 * 4 * 21


def test_the_threshold_is_the_one_setting() -> None:
    """At 8 s every animal's 10 s and 20 s cells have a rate; at 15 s a2's
    10 s cell has none, and says why."""
    low = _observed(min_at_risk_s=8).set_index(["animal", "state", "cell"])
    assert low.loc[("a2", "rewarded", 0), "rate"] == pytest.approx(0.3)
    high = _observed(min_at_risk_s=15).set_index(["animal", "state", "cell"])
    assert np.isnan(high.loc[("a2", "rewarded", 0), "rate"])
    assert high.loc[("a2", "rewarded", 0), "why_no_rate"] == (
        "fewer than 15 at-risk seconds"
    )


def test_the_mean_over_animals_is_over_the_animals_with_a_rate() -> None:
    """The mean of the rates of the animals that have one, with the t
    interval over them (none with one animal); the animals without a rate
    counted and named; no mean where no animal has a rate; the open-ended
    cell kept, with no mean."""
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        observed_rates,
        summarize_observed_rates,
    )

    cohort = _observed_cohort()
    # a second animal's omission bin beside a1's in the first cell
    cohort[("a2", "20200103", "02_r1")] = rate_models.CohortRows(
        "SWR", _bins([(0.25, 2.0, 0, 0, 10.0, 3, 0)]), {}
    )
    summary = summarize_observed_rates(observed_rates(cohort)).set_index(
        ["state", "cell"]
    )
    row = summary.loc[("unrewarded", 0)]  # a1 0.1, a2 0.3
    half = student_t.ppf(0.975, 1) * np.std([0.1, 0.3], ddof=1) / np.sqrt(2)
    assert row["estimate"] == pytest.approx(0.2)
    assert row["low"] == pytest.approx(0.2 - half)
    assert row["high"] == pytest.approx(0.2 + half)
    assert row["n_animals_with_value"] == 2 and row["n_animals_without_rate"] == 0
    assert row["events"] == 5 and row["at_risk_s"] == 30
    one = summary.loc[("rewarded", 0)]  # a2 only: a1 has no at-risk time
    assert one["estimate"] == pytest.approx(0.3) and np.isnan(one["low"])
    assert one["n_animals_with_value"] == 1 and one["animals_without_rate"] == "a1"
    none = summary.loc[("rewarded", 5)]
    assert np.isnan(none["estimate"]) and none["animals_without_rate"] == "a1,a2"
    open_ended = summary.loc[("rewarded", 20)]
    assert np.isnan(open_ended["estimate"]) and np.isnan(open_ended["point"])
    assert len(summary) == 4 * 21


def test_observed_rates_refuse_rows_that_are_not_one_event_kind() -> None:
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        observed_rates,
    )

    cohort = _observed_cohort()
    cohort[("a3", "20200101", "02_r1")] = rate_models.CohortRows(
        "No SWR", _bins([(0.2, 1.0, 0, 0, 1.0, 0, 0)]), {}
    )
    with pytest.raises(ValueError, match="one event kind"):
        observed_rates(cohort)
    with pytest.raises(ValueError, match="axis"):
        observed_rates(_observed_cohort(), axis="length")


def test_the_observed_cells_are_equal_on_a_linear_axis() -> None:
    """``series_form.observed_cells``: 0.5 s to 10 s after arrival and 0.25 s
    to 5 s before leaving, each point its cell's middle, and one open-ended
    cell with no point."""
    from continuum_swr_replay.analysis.replay_models import series_form as sf

    for clock, end, width in (
        (rate_models.ARRIVAL, 10.0, 0.5),
        (rate_models.LEAVING, 5.0, 0.25),
    ):
        points, edges = sf.observed_cells(clock)
        n = round(end / width)
        np.testing.assert_allclose(edges[:-1], np.arange(n + 1) * width)
        assert np.isinf(edges[-1]) and edges.size == n + 2
        np.testing.assert_allclose(points[:-1], (np.arange(n) + 0.5) * width)
        assert np.isnan(points[-1])


def test_every_visit_together_pools_the_states_counting_each_visit_once() -> None:
    """The state ``all``: an animal's starts over its at-risk seconds of
    every state in the cell. a1's first cell: the omission visit's 2 starts in
    20 s and the rewarded visit's 0 in 5 s before its pump, 2 in 25 s, two
    visits; a2's first cell: 3 starts in 10 s over two sessions' visits."""
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        ALL_VISITS,
    )

    rates = _observed().set_index(["animal", "state", "cell"])
    first = rates.loc[("a1", ALL_VISITS, 0)]
    assert (first["events"], first["at_risk_s"], first["visits"]) == (2, 25, 2)
    assert first["rate"] == pytest.approx(0.08)
    assert rates.loc[("a1", ALL_VISITS, 1), "rate"] == pytest.approx(0.2)
    second = rates.loc[("a2", ALL_VISITS, 0)]
    assert (second["events"], second["at_risk_s"], second["visits"]) == (3, 10, 2)
    assert rates.loc[("a1", ALL_VISITS, 20), "why_no_rate"] == "open-ended cell"


def _cell_rows(kind: str, animal: str, axis: str, cells: list[tuple]) -> list[dict]:
    """Observed rate rows of one animal: each cell (start, end, events, at-risk s)."""
    return [
        {
            "animal": animal,
            "kind": kind,
            "axis": axis,
            "state": "all",
            "cell": j,
            "cell_start_s": start,
            "cell_end_s": end,
            "events": events,
            "at_risk_s": at_risk,
            "rate": events / at_risk if at_risk > 0 else np.nan,
        }
        for j, (start, end, events, at_risk) in enumerate(cells)
    ]


def _window_table() -> pd.DataFrame:
    rows = []
    for kind in ("SWR", "No SWR"):
        # rat0: 2 events in 4 s over the first second; rat1: 3 in 2 s
        rows += _cell_rows(
            kind,
            "rat0",
            "arrival",
            [(0.0, 0.5, 0, 1.0), (0.5, 1.0, 2, 3.0), (1.0, 1.5, 9, 1.0)],
        )
        rows += _cell_rows(
            kind,
            "rat1",
            "arrival",
            [(0.0, 0.5, 1, 1.0), (0.5, 1.0, 2, 1.0), (1.0, 1.5, 0, 1.0)],
        )
    return pd.DataFrame(rows)


def test_a_window_rate_is_each_animals_events_over_its_seconds_then_the_mean():
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        window_rates,
    )

    got = window_rates(_window_table(), "arrival", "all", 0.0, 1.0)
    row = got.set_index("kind").loc["SWR"]
    # rat0 2 / 4 = 0.5, rat1 3 / 2 = 1.5: the mean of the two, not 5 / 6
    assert row["estimate"] == pytest.approx(1.0)
    half_width = student_t.ppf(0.975, 1) * np.std([0.5, 1.5], ddof=1) / np.sqrt(2)
    assert row["high"] - row["estimate"] == pytest.approx(half_width)
    assert (row["n_animals"], row["events"], row["at_risk_s"]) == (2, 5.0, 6.0)


def test_a_window_that_cuts_a_cell_refuses():
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        window_rates,
    )

    with pytest.raises(ValueError, match="whole cells"):
        window_rates(_window_table(), "arrival", "all", 0.0, 0.75)


def test_the_cell_ratios_give_the_lowest_and_highest_animal():
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        cell_rate_ratios,
    )

    rows = []
    for animal, last, earlier in (
        ("rat0", 1.0, 4.0),
        ("rat1", 3.0, 2.0),
        ("rat2", 1, 0),
    ):
        rows += _cell_rows(
            "SWR",
            animal,
            "leaving",
            [(0.0, 0.25, last, 1.0), (0.25, 0.5, 7, 1.0), (0.5, 0.75, earlier, 1.0)],
        )
    got = cell_rate_ratios(
        pd.DataFrame(rows), "leaving", "all", (0.0, 0.25), (0.5, 0.75)
    ).iloc[0]
    # rat0 1/4, rat1 3/2; rat2 has no rate in the reference cell to divide by
    assert (got["lowest"], got["highest"]) == (0.25, 1.5)
    assert (got["lowest_animal"], got["highest_animal"]) == ("rat0", "rat1")
    assert (got["n_animals"], got["n_animals_below_one"]) == (2, 1)
    with pytest.raises(ValueError, match="not one cell"):
        cell_rate_ratios(pd.DataFrame(rows), "leaving", "all", (0.0, 0.5), (0.5, 0.75))


def test_the_visits_at_risk_are_a_cell_s_visits_over_the_first_cell_s():
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        visits_at_risk_shares,
    )

    rows = pd.DataFrame(
        [
            {"animal": a, "kind": "SWR", "axis": "arrival", "state": "all",
             "cell": j, "cell_start_s": 0.5 * j, "cell_end_s": 0.5 * j + 0.5,
             "visits": v}
            for a, visits in (("rat0", (10, 6, 2)), ("rat1", (30, 10, 0)))
            for j, v in enumerate(visits)
        ]
    )  # fmt: skip
    got = visits_at_risk_shares(rows, "arrival", "all", (0.5, 1.0))
    assert got["share"].tolist() == pytest.approx([16 / 40, 2 / 40])
    with pytest.raises(ValueError, match="start of one cell"):
        visits_at_risk_shares(rows, "arrival", "all", (0.75,))


def _count_cohort(kind: str = "SWR") -> dict:
    """a1, one session: visit 0 before the session's first patch switch (its
    count's curve does not apply), visit 1 the first after it (0 visits since
    the switch; 2 starts in 10 s over two bins), visit 2 the next (1 since;
    1 start in 5 s). a2: visit 0 the first after a switch (3 starts in 6 s),
    and visit 1 with no known count (missing)."""
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        AFTER_PATCH_SWITCH,
        SINCE_PATCH_SWITCH,
    )

    def bins(rows):
        return pd.DataFrame(
            rows,
            columns=[
                rate_models.UNIT, rate_models.EXPOSURE, rate_models.RESPONSE,
                SINCE_PATCH_SWITCH, AFTER_PATCH_SWITCH,
            ],
        )  # fmt: skip

    rows = {
        ("a1", "20200101", "02_r1"): bins(
            [
                (0, 7.0, 4, 3.0, 0.0),
                (1, 4.0, 1, 0.0, 1.0),
                (1, 6.0, 1, 0.0, 1.0),
                (2, 5.0, 1, 1.0, 1.0),
            ]
        ),
        ("a2", "20200101", "02_r1"): bins(
            [(0, 6.0, 3, 0.0, 1.0), (1, 2.0, 1, np.nan, 1.0)]
        ),
    }
    return {key: rate_models.CohortRows(kind, r, {}) for key, r in rows.items()}


def test_observed_count_rates_by_hand() -> None:
    """A count's rate is the starts over the at-risk seconds of the visits at
    that count, every bin of the visit together, over the visits its curve is
    about: the visit before the session's first switch and the visit with no
    known count are left out; over the animals, the mean of the animals with
    a rate and the summed counts."""
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        observed_count_rates,
        summarize_observed_count_rates,
    )
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        SINCE_PATCH_SWITCH,
    )

    rates = observed_count_rates(_count_cohort(), SINCE_PATCH_SWITCH)
    got = rates.set_index(["animal", "n"])
    assert sorted(got.index) == [("a1", 0.0), ("a1", 1.0), ("a2", 0.0)]
    assert got.loc[("a1", 0.0), ["events", "at_risk_s", "visits"]].tolist() == [
        2,
        10,
        1,
    ]
    assert got.loc[("a1", 0.0), "rate"] == pytest.approx(0.2)
    assert got.loc[("a1", 1.0), "rate"] == pytest.approx(0.2)
    assert got.loc[("a2", 0.0), "rate"] == pytest.approx(0.5)
    assert set(rates["count"]) == {SINCE_PATCH_SWITCH} and set(rates["kind"]) == {"SWR"}
    summary = summarize_observed_count_rates(rates).set_index("n")
    assert summary.loc[0.0, "estimate"] == pytest.approx(0.35)
    assert summary.loc[0.0, "n_animals_with_value"] == 2
    assert summary.loc[0.0, ["events", "at_risk_s"]].tolist() == [5, 16]
    assert summary.loc[1.0, "estimate"] == pytest.approx(0.2)
