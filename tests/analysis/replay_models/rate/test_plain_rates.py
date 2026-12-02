"""Plain rates of each kind (``rate/plain_rates.py``).

Every number here is of made-up or synthetic rows; no real event is read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student_t

from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
    plain_rates,
    summarize_plain_rates,
)


def _rows(counts: list[float], exposure: list[float], visits: list[int]):
    return pd.DataFrame(
        {
            vr.RESPONSE: np.asarray(counts, dtype=float),
            vr.EXPOSURE: np.asarray(exposure, dtype=float),
            vr.UNIT: visits,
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
    return {key: vr.CohortRows(kind, r, {}) for key, r in rows.items()}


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
        cohort[key] = vr.CohortRows("SWR", _rows([rate * 2.0], [2.0], [0]), {})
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
        rows[vr.RESPONSE] = rng.poisson(0.4 * rows[vr.EXPOSURE]).astype(float)
        cohort[key] = cohort_of(rows, "No SWR")
    fit = vr.fit_visit_rate(
        cohort,
        model="B0",
        kind="No SWR",
        settings=vr.VisitRateSettings(fit_by="session"),
    )
    rates = plain_rates(cohort)
    rates = rates[rates["fit_by"] == "session"].set_index("animal")
    for record in fit.records:
        j = record.coef_names.index(vr.BASELINE[0])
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
        vr.CohortRows("bogus", rows, {})
    with pytest.raises(ValueError, match="design_rows"):
        vr.CohortRows("SWR", rows, {}, design_rows=rows)
    with pytest.raises(ValueError, match="design_rows"):
        vr.CohortRows(vr.KIND_GIVEN_AN_EVENT, rows, {})
    with pytest.raises(ValueError, match="must be a count"):
        vr.CohortRows("SWR", rows, {"bins_selected": 2.5})
    with pytest.raises(ValueError, match="must be a count"):
        vr.CohortRows("SWR", rows, {"nested": {"events": np.nan}})
    events = vr.CohortRows(vr.KIND_GIVEN_AN_EVENT, rows, {"rows": 2}, design_rows=rows)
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
        select_visit_context,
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
        rows = select_visit_context(bins)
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


# --- Observed rates by reward state, from the stored counts ---------------------

#: A three-cell grid for the hand tables: cell j is [EDGES[j], EDGES[j + 1]),
#: the last open-ended.
POINTS, EDGES = np.array([1.0, 2.0, 3.0]), np.array([0.5, 1.5, 2.5, np.inf])

#: The at-risk seconds of each animal and state by cell, and the events of each
#: kind and state by cell (made up).
_AT_RISK = {
    "a1": {"omission": [40, 50, 1000], "rewarded_after_pump": [100, 100, 500]},
    "a2": {"omission": [60, 20, 900], "rewarded_after_pump": [30, 40, 400]},
}
_EVENTS = {
    ("a1", "swr_events"): {"omission": [4, 5, 1], "rewarded_after_pump": [10, 20, 5]},
    ("a2", "swr_events"): {"omission": [6, 2, 9], "rewarded_after_pump": [6, 8, 4]},
    ("a1", "no_swr_events"): {"omission": [8, 5, 1], "rewarded_after_pump": [1, 2, 5]},
    ("a2", "no_swr_events"): {"omission": [3, 0, 9], "rewarded_after_pump": [3, 4, 4]},
}


def _count_table(animals=("a1", "a2")) -> pd.DataFrame:
    """The columns of ``reward_effect_curves`` the observed rates read: the
    at-risk seconds on the SWR and No SWR rows, the events on the rows of the
    kind given an event, NaN elsewhere; and a day fit and another model, far
    off, that must not be read. No second before the pump but 10 s at cell 0
    with one SWR event there."""
    rows = []
    for animal in animals:
        for kind in ("SWR", "No SWR", vr.KIND_GIVEN_AN_EVENT):
            for fit_by, model, scale in (
                ("animal", "joint", 1.0),
                ("day", "joint", 7.0),
                ("animal", "B3", 7.0),
            ):
                for j, point in enumerate(POINTS):
                    row = {
                        "animal": animal,
                        "fit_by": fit_by,
                        "model": model,
                        "kind": kind,
                        "time_since_arrival_s": point,
                        "animals_planned": ",".join(animals),
                    }
                    for state in vr.STATES:
                        at_risk = _AT_RISK[animal].get(state, [10, 0, 0])[j]
                        on_bins = kind != vr.KIND_GIVEN_AN_EVENT
                        row[f"at_risk_s_{state}"] = (
                            at_risk * scale if on_bins else np.nan
                        )
                        for prefix in ("swr_events", "no_swr_events"):
                            events = _EVENTS[(animal, prefix)].get(state, [1, 0, 0])[j]
                            row[f"{prefix}_{state}"] = (
                                np.nan if on_bins else events * scale
                            )
                    rows.append(row)
    return pd.DataFrame(rows)


def _observed(table=None, **kwargs):
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        observed_rates,
    )

    table = _count_table() if table is None else table
    return observed_rates(table, cells=(POINTS, EDGES), **kwargs)


def test_observed_rates_by_hand() -> None:
    """A rate is the events of a kind over the at-risk seconds of its state
    in the cell: rewarded is after the pump, unrewarded an omission, and the
    time before the pump is its own state. No threshold by default: any
    at-risk time gives a rate (a2's unrewarded cell 1, 20 s; a1's 10 s before
    the pump); a cell with no at-risk time has none, and the reason is kept;
    the last, open-ended cell has no rate."""
    rates = _observed().set_index(["animal", "kind", "state", "cell"])
    expected = {
        ("a1", "SWR", "rewarded", 0): (10, 100, 0.1),
        ("a2", "SWR", "rewarded", 0): (6, 30, 0.2),
        ("a1", "SWR", "rewarded", 1): (20, 100, 0.2),
        ("a1", "SWR", "unrewarded", 0): (4, 40, 0.1),
        ("a2", "SWR", "unrewarded", 1): (2, 20, 0.1),
        ("a1", "No SWR", "unrewarded", 0): (8, 40, 0.2),
        ("a2", "No SWR", "unrewarded", 0): (3, 60, 0.05),
        ("a1", "SWR", "rewarded before the pump", 0): (1, 10, 0.1),
        ("a1", "SWR", "rewarded before the pump", 1): (0, 0, np.nan),
        ("a1", "SWR", "rewarded", 2): (5, 500, np.nan),
    }
    for key, (events, at_risk, rate) in expected.items():
        row = rates.loc[key]
        assert row["events"] == events and row["at_risk_s"] == at_risk, key
        np.testing.assert_allclose(row["rate"], rate, err_msg=str(key))
    assert rates.loc[("a2", "SWR", "unrewarded", 1), "why_no_rate"] == ""
    assert rates.loc[("a1", "SWR", "rewarded before the pump", 1), "why_no_rate"] == (
        "no at-risk time"
    )
    # with a threshold of 30 s, a2's 20 s cell has none, and says why
    high = _observed(min_at_risk_s=30).set_index(["animal", "kind", "state", "cell"])
    assert high.loc[("a2", "SWR", "unrewarded", 1), "why_no_rate"] == (
        "fewer than 30 at-risk seconds"
    )
    assert rates.loc[("a1", "SWR", "rewarded", 2), "why_no_rate"] == ("open-ended cell")
    assert rates.loc[("a1", "SWR", "rewarded", 0), "why_no_rate"] == ""
    row = rates.loc[("a1", "SWR", "rewarded", 1)]
    assert (row["cell_start_s"], row["cell_end_s"]) == (1.5, 2.5)
    assert row["time_since_arrival_s"] == 2.0
    assert np.isinf(rates.loc[("a1", "SWR", "rewarded", 2), "cell_end_s"])
    # 2 animals x 2 kinds x 3 states x 3 cells; no day fit, no other model.
    assert len(rates) == 36


def test_the_threshold_is_the_one_setting() -> None:
    """At 15 s a2's 20 s cell has a rate; at 50 s a1's 40 s cell has none."""
    low = _observed(min_at_risk_s=15).set_index(["animal", "kind", "state", "cell"])
    assert low.loc[("a2", "SWR", "unrewarded", 1), "rate"] == pytest.approx(0.1)
    high = _observed(min_at_risk_s=50).set_index(["animal", "kind", "state", "cell"])
    assert np.isnan(high.loc[("a1", "SWR", "unrewarded", 0), "rate"])
    assert high.loc[("a1", "SWR", "unrewarded", 0), "why_no_rate"] == (
        "fewer than 50 at-risk seconds"
    )


def test_the_mean_over_animals_is_over_the_animals_with_a_rate() -> None:
    """The mean of the rates of the animals that have one, with the t
    interval over them (none with one animal); the animals without a rate
    counted and named; no mean where no animal has a rate."""
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        summarize_observed_rates,
    )

    summary = summarize_observed_rates(_observed()).set_index(["kind", "state", "cell"])
    row = summary.loc[("SWR", "rewarded", 0)]
    half = student_t.ppf(0.975, 1) * np.std([0.1, 0.2], ddof=1) / np.sqrt(2)
    assert row["estimate"] == pytest.approx(0.15)
    assert row["low"] == pytest.approx(0.15 - half)
    assert row["high"] == pytest.approx(0.15 + half)
    assert row["n_animals"] == 2 and row["n_animals_without_rate"] == 0
    assert row["events"] == 16 and row["at_risk_s"] == 130
    both = summary.loc[("SWR", "unrewarded", 1)]  # a1 5/50, a2 2/20
    assert both["estimate"] == pytest.approx(0.1) and both["n_animals_with_value"] == 2
    none = summary.loc[("SWR", "rewarded before the pump", 1)]
    assert np.isnan(none["estimate"]) and none["animals_without_rate"] == "a1,a2"
    # at 30 s a2's 20 s cell has no rate: the mean is a1's alone
    high = summarize_observed_rates(_observed(min_at_risk_s=30)).set_index(
        ["kind", "state", "cell"]
    )
    gap = high.loc[("SWR", "unrewarded", 1)]
    assert gap["estimate"] == pytest.approx(0.1) and np.isnan(gap["low"])
    assert gap["n_animals_with_value"] == 1 and gap["n_animals_without_rate"] == 1
    assert gap["animals_without_rate"] == "a2"
    open_ended = summary.loc[("No SWR", "rewarded", 2)]
    assert np.isnan(open_ended["estimate"])
    assert open_ended["animals_without_rate"] == "a1,a2"
    assert len(summary) == 18


def test_observed_rates_refuse_unequal_at_risk_seconds() -> None:
    """The SWR and No SWR rows hold the same at-risk seconds (the shared risk
    set); a table where they differ is refused."""
    table = _count_table()
    table.loc[
        (table["kind"] == "No SWR") & (table["fit_by"] == "animal"),
        "at_risk_s_omission",
    ] += 1.0
    with pytest.raises(ValueError, match="at-risk seconds.*differ"):
        _observed(table)


def test_observed_rates_refuse_a_missing_animal() -> None:
    table = _count_table()
    table = table[
        ~((table["animal"] == "a2") & (table["kind"] == vr.KIND_GIVEN_AN_EVENT))
    ]
    with pytest.raises(ValueError, match="a2"):
        _observed(table)


def test_observed_rates_refuse_a_grid_other_than_the_cells() -> None:
    table = _count_table()
    table["time_since_arrival_s"] *= 1.1
    with pytest.raises(ValueError, match="grid"):
        _observed(table)


def test_the_default_cells_are_the_arrival_clocks() -> None:
    """With no cells given, the arrival clock's cells of the series' settings
    (``visit_rate.clock_cells``), whose last cell also holds the time beyond
    the clock's range."""
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        arrival_cells,
    )

    points, edges = arrival_cells()
    expected_points, expected_edges = vr.clock_cells(vr.ARRIVAL, vr.VisitRateSettings())
    np.testing.assert_array_equal(points, expected_points)
    np.testing.assert_array_equal(edges[:-1], expected_edges[:-1])
    assert np.isinf(edges[-1])
