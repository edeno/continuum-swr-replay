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


@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_the_plain_rate_of_a_constant_rate_with_the_dead_time_is_unbiased(
    kind: str,
) -> None:
    """Events drawn in continuous time at a constant rate of 10 per at-risk
    second of each kind, no start in the dead time after each end (4 ms,
    ``parameters.NON_LOCAL_DEAD_TIME_S``): the dead time is about 8 % of the
    at-risk time (20 ends per at-risk second). The plain rate (starts per
    second of time in which a start can be recorded) is within 3 standard
    errors of 10 (simulation, seed 21: SWR 9.81 and No SWR 10.21 per s, SE
    0.13 and 0.14, over 542.8 at-risk s). With the dead time counted as at
    risk (the rule before it was taken out) the same draws gave 9.09 and 9.47
    per s over 585.3 at-risk s: low by the dead time's share, 7.3 % (4 to 7
    SE)."""
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        select_visit_context,
    )
    from tests.support._continuous_time_simulation import (
        simulate_continuous_session,
    )

    session = simulate_continuous_session(
        ("rat", "20200101", "02_r1"), n_visits=400, seed=21, rate=10.0, a=0.0
    )
    cohort = {
        session.key: vr.cohort_rows(
            session.stop_table,
            session.events,
            session.port_experiences,
            kind=kind,
            excluded_intervals=session.excluded_intervals,
        )
    }
    (rate,) = plain_rates(cohort).query("fit_by == 'session'").itertuples()
    se = np.sqrt(rate.events) / rate.at_risk_s
    assert rate.events > 4000
    # only starts within 1e-5 s of the end of a dead time (the time
    # tolerance) are not counted: about 20 per s x 1e-5 s of the starts
    assert cohort[session.key].counts["starts_not_at_risk"] < 1e-3 * rate.events
    in_visit = select_visit_context(session.events)
    ends_per_s = len(in_visit) / rate.at_risk_s
    assert ends_per_s * 0.004 > 0.07  # the dead time's share of at-risk time
    assert abs(rate.rate - 10.0) < 3 * se, (rate.rate, se)
