"""The event-history terms of the visit rate series (``rate/event_history.py``).

The cohort step's join runs on the hand-built session of ``test_visit_design``;
the fits run on sessions whose events are drawn forward in time with a
planted history (``tests/support/_event_history_simulation.py``) and go
through the real cohort step. Every fitted number here is a simulation number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.terms import build_design
from continuum_swr_replay.analysis.replay_models.rate import event_history as eh
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    history_curve_band,
    history_curves,
)
from tests.analysis.replay_models.test_visit_design import (
    BIN_S,
    EXCLUDED,
    _events,
    _port_experiences,
    _stop_table,
)
from tests.support._event_history_simulation import (
    Planted,
    simulate_session,
    simulated_cohort,
)

ANIMAL_FIT = vr.VisitRateSettings(fit_by="animal")
TERMS = (vr.HISTORY_SELF_TERM, vr.HISTORY_OTHER_TERM)


def _lags(rows: pd.DataFrame, start: float, column: str) -> list[float]:
    row = rows[np.isclose(rows["bin_start_s"], start)]
    assert len(row) == 1, start
    return list(np.asarray(row[column].iloc[0], dtype=float))


@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_the_cohort_rows_carry_the_lags_of_the_visits_past_events(kind) -> None:
    """Each in-visit bin carries the lags (s from each end) of the past events
    of its visit, of the kind modeled and of the other kind, oldest first."""
    rows = vr.cohort_rows(
        _stop_table(),
        _events(),
        _port_experiences(),
        kind=kind,
        excluded_intervals=EXCLUDED,
        bin_s=BIN_S,
    ).rows
    swr = {11.0: [], 11.9: [0.45], 20.4: [0.05]}
    no_swr = {11.0: [0.7], 11.9: [1.6, 0.3], 20.4: []}
    same, other = (swr, no_swr) if kind == "SWR" else (no_swr, swr)
    for start in swr:
        np.testing.assert_allclose(_lags(rows, start, eh.SAME_KIND_LAGS), same[start])
        np.testing.assert_allclose(_lags(rows, start, eh.OTHER_KIND_LAGS), other[start])


def _session_rows(model: str, seed: int = 3, n_visits: int = 40) -> pd.DataFrame:
    session = simulate_session(
        ("rat", "20200101", "02_r1"), n_visits=n_visits, seed=seed
    )
    (rows,) = simulated_cohort([session], "SWR").values()
    return vr.model_rows(rows.rows, model, ANIMAL_FIT)[0]


def test_a_bin_with_two_past_events_gets_the_sum_of_the_two_curve_values() -> None:
    """The history term of a bin is the sum of the curve over its past events:
    a bin with two has the sum of the two one-event rows; a bin with none has
    zero, the level the curve is read against."""
    rows = _session_rows("B6")
    design = build_design(
        vr.model_terms("B6", ANIMAL_FIT), rows, intercept=True, baseline=vr.BASELINE
    )
    X = design.build(rows).X
    rng = np.random.default_rng(0)
    beta = rng.normal(size=X.shape[1])
    for term, column in zip(TERMS, eh.LOG_COLUMNS, strict=True):
        cols = design.by_name[term].columns
        lengths = rows[column].map(len).to_numpy()
        two = np.flatnonzero(lengths == 2)[0]
        lags = np.asarray(rows[column].iloc[two], dtype=float)
        C = vr.history_curve_rows(design, term, lags, ANIMAL_FIT)
        np.testing.assert_allclose(X[two, cols], C.sum(axis=0)[cols], atol=1e-12)
        assert X[two, cols] @ beta[cols] == pytest.approx(float((C @ beta).sum()))
        none = np.flatnonzero(lengths == 0)
        assert none.size and not np.any(X[np.ix_(none, cols)])


def test_the_history_curve_is_on_the_log_lag_axis_to_5_s() -> None:
    """Knots even on ``log(lag + c)`` from lag 0 to 5 s, no constraint, the
    REML start penalty; the constant is the setting."""
    for c in (eh.HISTORY_AXIS_CONSTANT_S, *eh.HISTORY_AXIS_CONSTANT_SENSITIVITY_S):
        settings = vr.VisitRateSettings(history_axis_constant_s=c)
        terms = vr.terms_of(("s(lag, by = H_self)",), settings)
        (term,) = terms[1:]
        assert (term.lo, term.hi) == pytest.approx((np.log(c), np.log(5.0 + c)))
        points, edges = eh.history_cells(c)
        np.testing.assert_allclose(
            np.diff(np.log(edges + c)), np.diff(np.log(edges + c))[0]
        )
        assert edges[0] == 0.0 and edges[-1] == eh.MAX_LAG_S
        assert np.all((points > edges[:-1]) & (points < edges[1:]))
    with pytest.raises(ValueError, match="history_axis_constant_s"):
        vr.VisitRateSettings(history_axis_constant_s=0.0)


def test_counts_along_the_lag_axis_by_hand() -> None:
    """Two past events in visit 0 of one session (ends 0.9 and 1.2 s) and a
    bin of another session with three: the pairs, bins, at-risk seconds,
    visits and past events of each cell, and the bins by their number of
    past events."""
    c = eh.HISTORY_AXIS_CONSTANT_S
    _, edges = eh.history_cells(c)
    cell = {
        lag: int(np.searchsorted(edges, lag, side="right") - 1)
        for lag in (0.1, 0.115, 0.2, 0.3, 0.4, 0.415)
    }
    assert cell == {0.1: 10, 0.115: 11, 0.2: 13, 0.3: 15, 0.4: 17, 0.415: 17}

    def _frame(starts, exposure, visits, lags):
        return pd.DataFrame(
            {
                "bin_start_s": starts,
                "exposure": exposure,
                "well_visit_id": visits,
                eh.SAME_KIND_LAGS: eh.lag_lists(
                    np.concatenate([np.asarray(x, float) for x in lags]),
                    [len(x) for x in lags],
                ),
            }
        )

    first = _frame(
        [1.0, 1.3, 1.315, 3.0],
        [0.015, 0.01, 0.015, 0.015],
        [0, 0, 0, 1],
        [[0.1], [0.4, 0.1], [0.415, 0.115], []],
    )
    second = _frame([2.0], [0.012], [0], [[0.3, 0.2, 0.1]])
    counted = eh.history_counts([first, second], eh.SAME_KIND_LAGS, c)
    expected = {
        "pairs": {10: 3, 11: 1, 13: 1, 15: 1, 17: 2},
        "bins": {10: 3, 11: 1, 13: 1, 15: 1, 17: 2},
        "at_risk_s": {10: 0.037, 11: 0.015, 13: 0.012, 15: 0.012, 17: 0.025},
        "visits": {10: 2, 11: 1, 13: 1, 15: 1, 17: 1},
        "past_events": {10: 3, 11: 1, 13: 1, 15: 1, 17: 1},
    }
    for measure, by_cell in expected.items():
        values = np.zeros(eh.HISTORY_GRID_POINTS)
        for j, v in by_cell.items():
            values[j] = v
        np.testing.assert_allclose(counted[measure]["all"], values, err_msg=measure)
    assert counted["bins_by_past_events"] == {"0": 1, "1": 1, "2": 2, "3_or_more": 1}
    np.testing.assert_allclose(
        list(counted["at_risk_s_by_past_events"].values()),
        [0.015, 0.015, 0.025, 0.012],
    )


# --- Fits on events drawn forward ------------------------------------------------


def _dip(lag):
    """A refractory dip of the same kind."""
    return -1.5 * np.exp(-np.asarray(lag) / 0.3)


def _excitation(lag):
    """An excitation by the other kind."""
    return 1.0 * np.exp(-np.asarray(lag) / 0.15)


def _cohort(planted=None, *, seed: int, n_visits: int = 150, animals=("rat",)):
    sessions = [
        simulate_session(
            (animal, f"2020010{day}", "02_r1"),
            n_visits=n_visits,
            seed=1000 * seed + 10 * a + day,
            planted=planted,
        )
        for a, animal in enumerate(animals)
        for day in range(2)
    ]
    return simulated_cohort(sessions, "SWR")


def _fit(cohort, model="B6", settings=ANIMAL_FIT):
    fit = vr.fit_visit_rate(cohort, model=model, kind="SWR", settings=settings)
    assert all(r.status == CONVERGED and not r.no_fit for r in fit.records)
    return fit


@pytest.mark.slow
def test_a_planted_dip_and_excitation_are_recovered() -> None:
    """A refractory dip of the same kind and an excitation by the other kind
    are within the curves' simultaneous bands at every point of the grid, and
    the bands exclude zero at the short lags where the planted effects are
    large."""
    planted = Planted(
        log_rate={"SWR": np.log(1.0), "No SWR": np.log(1.0)},
        self_kernel={"SWR": _dip, "No SWR": _dip},
        cross_kernel={"SWR": _excitation, "No SWR": _excitation},
    )
    curves = history_curves(_fit(_cohort(planted, seed=1)), seed=0)
    for term, truth in zip(TERMS, (_dip, _excitation), strict=True):
        curve = curves[curves["term"] == term]
        lag = curve["lag_s"].to_numpy()
        planted_values = truth(lag)
        assert np.all(curve["low"] <= planted_values), term
        assert np.all(planted_values <= curve["high"]), term
        short = lag < 0.15
        excludes = (curve["high"] < 0) if term == TERMS[0] else (curve["low"] > 0)
        assert excludes[short].all(), term
        assert (curve["pairs"] > 0).all()


#: The seeds of the null fits, chosen before they were run.
NULL_SEEDS = (11, 12, 13, 14, 15)


@pytest.mark.slow
def test_with_nothing_planted_the_curves_are_flat() -> None:
    """With no history planted, both curves' simultaneous bands hold zero over
    the grid in most data sets (each curve's band has a nominal 5 % chance not
    to), and the curve of the other kind shows no dip at the shortest lags:
    the shared risk set (no start while an event of either kind is ongoing)
    does not make one. Over the five data sets 0 of 10 bands left zero when
    this test was written."""
    outside = 0
    shortest = []
    for seed in NULL_SEEDS:
        curves = history_curves(_fit(_cohort(seed=seed)), seed=0)
        for term in TERMS:
            curve = curves[curves["term"] == term]
            outside += int(((curve["low"] > 0) | (curve["high"] < 0)).any())
        other = curves[curves["term"] == TERMS[1]]
        short = other[other["lag_s"] < 0.05]
        shortest.append(short["estimate"].mean() / short["se"].mean())
    assert outside <= 2
    # the mean of the five z-values at the shortest lags is not a dip
    assert np.mean(shortest) > -2.0 / np.sqrt(len(NULL_SEEDS))


@pytest.mark.slow
def test_a_units_history_fit_does_not_depend_on_other_units() -> None:
    """An animal's B5 fit is the same alone and beside another animal."""
    both = _cohort(seed=2, n_visits=60, animals=("rat", "mouse"))
    alone = {k: v for k, v in both.items() if k[0] == "rat"}
    together = {r.animal: r for r in _fit(both, "B5").records}
    (single,) = _fit(alone, "B5").records
    np.testing.assert_allclose(together["rat"].coef, single.coef, rtol=1e-8, atol=1e-10)
    assert (
        together["rat"].log_penalty[vr.HISTORY_SELF_TERM]
        == single.log_penalty[vr.HISTORY_SELF_TERM]
    )


@pytest.mark.slow
def test_a_day_holds_its_animals_history_penalties() -> None:
    """A day's B6 fit holds each history curve's penalty at the value its
    animal's fit chose by REML, and keeps its own coefficients."""
    cohort = _cohort(seed=3, n_visits=60)
    animal = _fit(cohort, "B6")
    days = _fit(cohort, "B6", vr.VisitRateSettings(fit_by="day"))
    (chosen,) = animal.records
    assert len(days.records) == 2
    for record in days.records:
        for term in TERMS:
            entry = record.log_penalty[term]
            assert chosen.log_penalty[term]["set"] == "reml"
            assert entry["set"] == "held from the animal's fit"
            assert entry["log_penalty"] == chosen.log_penalty[term]["log_penalty"]
    assert not np.allclose(days.records[0].coef[:5], days.records[1].coef[:5])


@pytest.mark.slow
def test_the_history_curves_join_their_counts_and_band() -> None:
    """Each point of a curve carries its cell's counts as the record holds
    them, and the curve across units has a band."""
    cohort = _cohort(seed=4, n_visits=60, animals=("rat", "mouse"))
    fit = _fit(cohort, "B6")
    curves = history_curves(fit, seed=0)
    assert len(curves) == 2 * len(TERMS) * eh.HISTORY_GRID_POINTS
    for record in fit.records:
        for term in TERMS:
            mine = curves[
                (curves["animal"] == record.animal) & (curves["term"] == term)
            ]
            held = record.cohort_counts[vr.AXIS_COUNTS][term]
            np.testing.assert_allclose(mine["pairs"], held["pairs"]["all"])
            np.testing.assert_allclose(mine["lag_s"], held["grid"])
    band = history_curve_band(curves, vr.HISTORY_SELF_TERM, n_draws=50, seed=0)
    assert band.estimate.shape == (eh.HISTORY_GRID_POINTS,)
