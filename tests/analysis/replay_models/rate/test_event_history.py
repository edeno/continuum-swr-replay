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

from continuum_swr_replay.analysis.behavior.design_constants import RATE_BIN_S
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.reml import SessionData, select_penalties
from continuum_swr_replay.analysis.regression.terms import Offset, build_design
from continuum_swr_replay.analysis.replay_models.rate import event_history as eh
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    curve_over_animals,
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
    REAL_MIN_GAP_S,
    Planted,
    session_tables,
    simulate_session,
    simulated_cohort,
    starts_not_at_risk,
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


def _rows_of(session) -> pd.DataFrame:
    (rows,) = simulated_cohort([session], "SWR").values()
    return rows.rows


def test_history_does_not_reach_another_visit_in_the_same_stop() -> None:
    """Two visits 1 s apart in one stop (10 - 12 s and 13 - 15 s); the first
    visit has events at 11.0 and 11.5 s. The second visit's bins have no
    past event until its own event (14.0 - 14.05 s) ends, though the first
    visit's events ended less than 5 s before them."""
    session = session_tables(
        ("rat", "20200101", "02_r1"),
        [10.0, 13.0],
        [12.0, 15.0],
        [False, True],
        [(11.0, 11.1, True, 0), (11.5, 11.6, False, 0), (14.0, 14.05, True, 1)],
        stops=[(10.0, 15.5, 1)],
    )
    rows = _rows_of(session)
    second = rows[rows["well_visit_id"] == 1]
    lengths = {c: second[c].map(len).to_numpy() for c in eh.LOG_COLUMNS}
    before = second["bin_start_s"].to_numpy() < 14.05 - 1e-5
    assert before.sum() > 60
    for column in eh.LOG_COLUMNS:
        assert (lengths[column][before] == 0).all(), column
    assert (lengths[eh.OTHER_KIND_LAGS] == 0).all()
    assert (lengths[eh.SAME_KIND_LAGS][~before] == 1).all()
    # the first visit's later bins do see its events
    first = rows[(rows["well_visit_id"] == 0) & (rows["bin_start_s"] > 11.7)]
    assert (first[eh.SAME_KIND_LAGS].map(len) == 1).all()
    assert (first[eh.OTHER_KIND_LAGS].map(len) == 1).all()


def test_history_stops_at_5_s() -> None:
    """In a visit of 8 s with an event ending at 20.6 s, a bin whose left edge
    is at most 5 s after it carries its lag; a later bin carries none."""
    session = session_tables(
        ("rat", "20200101", "02_r1"), [20.0], [28.0], [True], [(20.5, 20.6, True, 0)]
    )
    rows = _rows_of(session)
    lag = rows["bin_start_s"].to_numpy() - 20.6
    n = rows[eh.SAME_KIND_LAGS].map(len).to_numpy()
    assert (n[(lag >= 0) & (lag <= 5.0 - 1e-5)] == 1).all()
    assert (n[lag > 5.0 + 1e-5] == 0).all() and (lag > 5.0 + 1e-5).sum() > 100
    within = rows.loc[(lag >= 4.9) & (lag <= 5.0 - 1e-5), eh.SAME_KIND_LAGS]
    assert len(within) and all(0 < x[0] <= eh.MAX_LAG_S for x in within)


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
    """Knots even on ``log(lag + c)`` from lag 0 to 5 s, held at zero at 5
    s, the REML start penalty; the constant is the setting."""
    for c in (eh.HISTORY_AXIS_CONSTANT_S, *eh.HISTORY_AXIS_CONSTANT_SENSITIVITY_S):
        settings = vr.VisitRateSettings(history_axis_constant_s=c)
        terms = vr.terms_of(("s(lag, by = H_self)",), settings)
        (term,) = terms[1:]
        assert (term.lo, term.hi) == pytest.approx((np.log(c), np.log(5.0 + c)))
        assert term.zero_at == term.hi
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
                "risk_start_s": starts,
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


# --- The zero at 5 s, on the term alone -------------------------------------------


def _term_fit(effect, seed: int = 7, n: int = 60000):
    """A Poisson fit of one history curve alone (with an intercept) by REML,
    on rows with 0 to 4 past events at lags uniform on the log axis and
    counts drawn from ``effect`` summed over each row's lags; the curve and
    its pointwise standard error at :data:`FAR_GRID`."""
    c = eh.HISTORY_AXIS_CONSTANT_S
    rng = np.random.default_rng(seed)
    k = np.minimum(rng.poisson(0.8, n), 4)
    lag = np.exp(rng.uniform(np.log(c), np.log(eh.MAX_LAG_S + c), k.sum())) - c
    eta = np.bincount(np.repeat(np.arange(n), k), weights=effect(lag), minlength=n)
    exposure = np.full(n, 0.015)
    y = rng.poisson(np.exp(eta) * exposure).astype(float)
    frame = pd.DataFrame({"h": eh.lag_lists(np.log(lag + c), k), "exposure": exposure})
    term = eh.history_smooth("h", c, 0.0)
    design = build_design([term, Offset("exposure")], frame, intercept=True)
    result = select_penalties(
        Poisson(),
        [SessionData(design.build(frame).X, y, np.log(exposure))],
        list(design.blocks),
    )
    fitted = result.sessions[0]
    probe = pd.DataFrame(
        {"h": eh.lag_lists(np.log(FAR_GRID + c), np.ones(FAR_GRID.size, int))}
    ).assign(exposure=1.0)
    G = design.build(probe).X[:, design.blocks[0].columns]
    cols = design.blocks[0].columns
    estimate = G @ fitted.fit.beta[cols]
    se = np.sqrt(np.einsum("ij,jk,ik->i", G, fitted.covariance[np.ix_(cols, cols)], G))
    return estimate, se


FAR_GRID = np.array([0.0, 0.05, 0.3, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0])


def test_a_short_effect_gives_no_signed_far_end() -> None:
    """A short excitation (0.8 exp(-lag / 0.3)): the curve is held at zero at
    5 s and its pointwise band at 4 to 5 s holds zero. Without the zero at
    5 s the unpenalized straight line on the log axis turned it into an
    effect of the other sign there (-0.24 at 5 s, the band excluding zero;
    the same in mgcv)."""
    estimate, se = _term_fit(lambda lag: 0.8 * np.exp(-lag / 0.3))
    assert estimate[-1] == pytest.approx(0.0, abs=1e-10) and se[-1] < 1e-8
    far = FAR_GRID >= 4.0
    assert np.all(np.abs(estimate[far]) <= 1.96 * se[far] + 1e-12)
    np.testing.assert_allclose(estimate[0], 0.8, atol=1.96 * se[0])


def test_an_effect_that_lasts_to_5_s_is_pulled_to_zero_there() -> None:
    """The cost of the zero at 5 s: a constant effect of 0.5 at every lag up
    to 5 s is recovered at short and middle lags and pulled to zero near
    5 s (simulation, seed 7: 0.51 at 2 s, 0.36 at 3 s, 0.18 at 4 s, 0 at
    5 s)."""
    estimate, se = _term_fit(lambda lag: np.full_like(lag, 0.5))
    middle = (FAR_GRID >= 0.05) & (FAR_GRID <= 2.0)
    assert np.all(np.abs(estimate[middle] - 0.5) <= 1.96 * se[middle])
    assert estimate[FAR_GRID == 4.0][0] + 1.96 * se[FAR_GRID == 4.0][0] < 0.5
    assert estimate[-1] == pytest.approx(0.0, abs=1e-10)


# --- Fits on events drawn forward ------------------------------------------------


def _dip(lag):
    """A refractory dip of the same kind."""
    return -1.5 * np.exp(-np.asarray(lag) / 0.3)


def _excitation(lag):
    """An excitation by the other kind."""
    return 1.0 * np.exp(-np.asarray(lag) / 0.15)


def _cohort(
    planted=None,
    *,
    seed: int,
    n_visits: int = 150,
    animals=("rat",),
    kind: str = "SWR",
    **draw,
):
    sessions = [
        simulate_session(
            (animal, f"2020010{day}", "02_r1"),
            n_visits=n_visits,
            seed=1000 * seed + 10 * a + day,
            planted=planted,
            **draw,
        )
        for a, animal in enumerate(animals)
        for day in range(2)
    ]
    return simulated_cohort(sessions, kind)


def _fit(cohort, model="B6", settings=ANIMAL_FIT, kind="SWR"):
    fit = vr.fit_visit_rate(cohort, model=model, kind=kind, settings=settings)
    assert all(r.status == CONVERGED and not r.no_fit for r in fit.records)
    return fit


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_a_planted_dip_and_excitation_are_recovered(kind) -> None:
    """A refractory dip of the same kind and an excitation by the other kind
    (planted on both kinds) are within the curves' simultaneous bands at
    every point of the grid, in the rate model of each kind, and the bands
    exclude zero at the short lags where the planted effects are large. The
    visits are 0.5 to 3 s apart, so history that crossed visits would reach
    the next visit."""
    planted = Planted(
        log_rate={"SWR": np.log(1.0), "No SWR": np.log(1.0)},
        self_kernel={"SWR": _dip, "No SWR": _dip},
        cross_kernel={"SWR": _excitation, "No SWR": _excitation},
    )
    cohort = _cohort(planted, seed=1, gap_s=(0.5, 3.0), kind=kind)
    assert starts_not_at_risk(cohort) <= MAX_LOST_STARTS  # a bounded rate
    curves = history_curves(_fit(cohort, kind=kind), seed=0)
    assert (curves["kind"] == kind).all()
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


#: The history term alone with the session baselines: the term whose design
#: (the basis and its zero at 5 s) the unit tests read, without the clock
#: curves, whose independence of other units is bound at B3
#: (``test_visit_rate.py::test_an_animals_fit_does_not_depend_on_the_other_animals``).
HISTORY_ONLY = vr.SeriesModel(
    "history only", "base", "", ("session", "s(lag, by = H_self)"), None
)


def test_a_units_history_fit_does_not_depend_on_other_units() -> None:
    """An animal's fit of the history term (a planted dip, so its penalty is
    chosen inside the bounds) is the same alone and beside another animal:
    its coefficients and its chosen penalty."""
    planted = Planted(self_kernel={"SWR": _dip})
    both = _cohort(planted, seed=2, n_visits=40, animals=("rat", "mouse"))
    alone = {k: v for k, v in both.items() if k[0] == "rat"}
    together = {r.animal: r for r in _fit(both, HISTORY_ONLY).records}
    (single,) = _fit(alone, HISTORY_ONLY).records
    assert not single.log_penalty[vr.HISTORY_SELF_TERM]["at_boundary"]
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
    over = curve_over_animals(curves, n_draws=50, seed=0)
    of_self = over[over["term"] == vr.HISTORY_SELF_TERM]
    assert len(of_self) == eh.HISTORY_GRID_POINTS
    assert of_self["pairs"].to_numpy() == pytest.approx(
        curves[curves["term"] == vr.HISTORY_SELF_TERM].groupby("lag_s")["pairs"].sum()
    )


def _sharp(lag):
    """A sharp excitation of the same kind, fading within a few bins."""
    return 1.5 * np.exp(-np.asarray(lag) / 0.05)


def _excite(lag):
    """An excitation of the same kind, large at lag 0, fading over 0.3 s."""
    return 1.0 * np.exp(-np.asarray(lag) / 0.3)


#: The most event starts a planted setting of these tests may lose for want
#: of at-risk time before them (a start within 1e-5 s of an end). A setting
#: whose rate runs away in bursts loses tens per session; a bounded one none
#: or a few.
MAX_LOST_STARTS = 2


def test_a_runaway_setting_loses_starts_unless_a_gap_follows_each_end() -> None:
    """``1.5 exp(-lag / 0.3)`` on a base of 0.6 per s runs away in bursts
    (tens of past events in one bin): starts that follow an end within 1e-5 s
    have no at-risk time before them and are not counted. The real events
    are never closer than 4 ms to the end before them; with that gap
    (``min_gap_s``) no start is lost."""
    planted = Planted(
        log_rate={"SWR": np.log(0.6), "No SWR": np.log(0.6)},
        self_kernel={"SWR": _runaway, "No SWR": _runaway},
    )
    for gap, lost in ((0.0, True), (REAL_MIN_GAP_S, False)):
        session = simulate_session(
            ("rat", "20200101", "02_r1"),
            n_visits=150,
            seed=100,
            planted=planted,
            min_gap_s=gap,
        )
        n = starts_not_at_risk(simulated_cohort([session], "SWR"))
        assert (n > MAX_LOST_STARTS) if lost else n == 0, gap


def _runaway(lag):
    return 1.5 * np.exp(-np.asarray(lag) / 0.3)


def _fine_curve(kernel, n_sessions: int, rate: float):
    """The same-kind curve of a B6 fit at the animal, on events drawn in 1 ms
    steps (a past event acts from its end, nearly in continuous time), and its
    error against ``kernel``; the cohort loses at most
    :data:`MAX_LOST_STARTS` starts."""
    planted = Planted(
        log_rate={"SWR": np.log(rate), "No SWR": np.log(rate)},
        self_kernel={"SWR": kernel, "No SWR": kernel},
    )
    sessions = [
        simulate_session(
            ("rat", f"2020010{day}", "02_r1"),
            n_visits=150,
            seed=100 + day,
            planted=planted,
            step_s=0.001,
        )
        for day in range(n_sessions)
    ]
    cohort = simulated_cohort(sessions, "SWR")
    assert starts_not_at_risk(cohort) <= MAX_LOST_STARTS
    curves = history_curves(_fit(cohort), seed=0)
    curve = curves[curves["term"] == TERMS[0]]
    lag = curve["lag_s"].to_numpy()
    return lag, curve, curve["estimate"].to_numpy() - kernel(lag)


@pytest.mark.slow
def test_an_excitation_is_recovered_with_fine_draws() -> None:
    """The history is read at each bin's first at-risk instant, so the event
    that ends inside a bin acts on that bin's at-risk tail at lag 0, as it
    does in continuous time. With events drawn in 1 ms steps and an
    excitation large at lag 0 (``1.0 exp(-lag / 0.3)`` on a base of 0.5 per
    s, a bounded rate: at most about 10 past events in a bin, no start lost)
    the curve is recovered at the shortest lags: mean error under 15 ms
    -0.19, -0.04 and -0.01 over seeds 1 to 3 (standard error about 0.1). In
    this bounded setting the earlier left-edge rule gave -0.06, -0.00 and
    -0.06: this measure does not tell the two rules apart (the evidence for
    the rule is the calibration with the true coefficients); the earlier
    contrast (-0.62 against -0.04) came from a setting whose rate ran away.
    The test asks for the mean error under 15 ms within 2.5 standard errors,
    and the planted curve inside the simultaneous band from 0.1 s on."""
    lag, curve, error = _fine_curve(_excite, 6, 0.5)
    shortest = lag < 0.015
    se = curve["se"].to_numpy()
    assert abs(error[shortest].mean()) <= 2.5 * se[shortest].mean()
    # from 0.1 s on the planted curve is inside the simultaneous band
    later = lag > 0.1
    truth = curve["estimate"].to_numpy()[later] - error[later]
    assert np.all(
        (curve["low"].to_numpy()[later] <= truth)
        & (truth <= curve["high"].to_numpy()[later])
    )


@pytest.mark.slow
def test_a_sharp_kernel_is_resolved_to_the_bin_with_fine_draws() -> None:
    """What remains of the 15 ms bins: a bin's history is fixed over its
    at-risk time, so a kernel that changes within a bin (``1.5 exp(-lag /
    0.05)``, which falls by a quarter in 15 ms) is averaged over the bin. With
    events drawn in 1 ms steps the mean error under 15 ms was -0.31, -0.31 and
    -0.07 over seeds 1 to 3 (standard error about 0.09), against +0.04,
    -0.08 and -0.01 with draws in the model's own bins; the curve stays
    positive and is recovered from 0.1 s on (inside the simultaneous band).
    The bin's average predicts the error: at each grid lag ``l`` under 15 ms,
    ``log`` of the mean of ``exp(k(l + u))`` over ``u`` in one bin (the
    at-risk time taken as the whole bin) is below ``k(l)`` by 0.15 to 0.19
    (mean 0.17). The test asks for the mean error against that average under
    15 ms within 2.5 standard errors (one seed: 6 sessions of 150 visits; the
    bound is in the fit's own standard errors, not a fixed interval)."""
    lag, curve, error = _fine_curve(_sharp, 6, 0.6)
    shortest = lag < 0.015
    u = np.linspace(0.0, RATE_BIN_S, 301)
    averaged = np.log(np.exp(_sharp(lag[shortest, None] + u)).mean(axis=1))
    against = curve["estimate"].to_numpy()[shortest] - averaged
    se = curve["se"].to_numpy()[shortest]
    assert abs(against.mean()) <= 2.5 * se.mean(), (against, se)
    assert (curve["estimate"].to_numpy()[shortest] > 0.5).all()
    later = lag > 0.1
    truth = curve["estimate"].to_numpy()[later] - error[later]
    assert np.all(
        (curve["low"].to_numpy()[later] <= truth)
        & (truth <= curve["high"].to_numpy()[later])
    )
