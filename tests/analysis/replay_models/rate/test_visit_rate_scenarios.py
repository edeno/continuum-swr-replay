"""The visit rate series' planted scenarios of step B2
(``rate/visit_rate_scenarios.py``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate_scenarios as scenarios,
)

KEY = ("rat", "20200101", "02_r1")
#: Linear clock curves.
LINEAR = scenarios.PlantedClocks(
    arrival=lambda s: 0.4 * np.asarray(s), leaving=lambda u: -2.0 * np.asarray(u)
)


@pytest.fixture
def rows(make_visit_rows) -> pd.DataFrame:
    return make_visit_rows(KEY, n_visits=40, seed=3, length_s=(1.5, 12.0))


COEF = scenarios.ESTIMAND


def test_planted_values_are_the_hand_values(rows) -> None:
    planted = scenarios.no_effect(rows, LINEAR)
    assert planted.pooled == pytest.approx({COEF: 0.0}, abs=1e-9)
    assert planted._fields == ("expected", "pooled")
    s, u = rows[vr.ARRIVAL].to_numpy(), rows[vr.LEAVING].to_numpy()
    expected = rows[vr.EXPOSURE].to_numpy() * np.exp(0.4 * s - 2.0 * u)
    assert planted.expected == pytest.approx(expected)


def test_a_constant_ratio_and_the_session_total(rows) -> None:
    planted = scenarios.constant_ratio(rows, LINEAR, log_ratio=0.5, total=250.0)
    base = scenarios.no_effect(rows, LINEAR, total=250.0)
    assert planted.expected.sum() == pytest.approx(250.0)
    # A constant effect is the coefficient.
    assert planted.pooled == pytest.approx({COEF: 0.5}, abs=1e-9)
    ratio = planted.expected / base.expected
    rewarded = rows[vr.REWARD].to_numpy() == 1.0
    assert np.ptp(ratio[rewarded]) == pytest.approx(0.0, abs=1e-12)
    assert ratio[rewarded][0] / ratio[~rewarded][0] == pytest.approx(np.exp(0.5))


def test_a_fading_ratio(rows) -> None:
    """``g`` is the full log ratio before the fade, 0 after it. The
    coefficient's projection lies between 0 and the full ratio; with no bin
    in the fade it is the full ratio."""
    planted = scenarios.fading_ratio(
        rows, LINEAR, log_ratio=0.8, fade_start_s=3.0, fade_end_s=6.0
    )
    base = scenarios.no_effect(rows, LINEAR).expected
    s = rows[vr.ARRIVAL].to_numpy()
    rewarded = rows[vr.REWARD].to_numpy() == 1.0
    g = np.log(planted.expected / base)
    assert g[rewarded & (s <= 3.0)] == pytest.approx(0.8)
    assert g[rewarded & (s >= 6.0)] == pytest.approx(0.0, abs=1e-12)
    assert g[~rewarded] == pytest.approx(0.0, abs=1e-12)
    assert 0.0 < planted.pooled[COEF] < 0.8
    never = scenarios.fading_ratio(
        rows, LINEAR, log_ratio=0.8, fade_start_s=50.0, fade_end_s=60.0
    )
    assert never.pooled == pytest.approx({COEF: 0.8}, abs=1e-9)


def test_a_ratio_that_differs_between_sessions_and_animals(make_visit_rows) -> None:
    sessions = pd.DataFrame(
        [(f"rat{a}", f"2020010{d}", "02_r1") for a in range(5) for d in range(4)],
        columns=["animal", "session_date", "epoch"],
    )
    ratios = scenarios.session_log_ratios(
        sessions, mean=0.9, animal_sd=0.2, session_sd=0.3, seed=7
    )
    assert ratios == scenarios.session_log_ratios(
        sessions, mean=0.9, animal_sd=0.2, session_sd=0.3, seed=7
    )
    assert len(ratios) == 20 and len(set(ratios.values())) == 20
    key = ("rat2", "20200103", "02_r1")
    rows = make_visit_rows(key, n_visits=20, seed=1)
    planted = scenarios.differing_ratio(rows, LINEAR, log_ratios=ratios)
    assert planted.pooled[COEF] == pytest.approx(ratios[key])
    constant = scenarios.constant_ratio(rows, LINEAR, log_ratio=ratios[key])
    assert planted.expected == pytest.approx(constant.expected)


def _poisson_steps(
    rows: pd.DataFrame, expected: np.ndarray, *, edges: np.ndarray
) -> tuple[dict, float]:
    """An independent maximum-likelihood fit by Newton's method of
    ``expected`` on indicators of the arrival cells of ``edges``, ``rew``,
    the intercept and the offset ``log(exposure)``: each arrival cell's step
    and the coefficient of ``rew``."""
    reward = rows[vr.REWARD].to_numpy().astype(float)
    a_cell = np.searchsorted(edges, rows[vr.ARRIVAL].to_numpy(), side="right") - 1
    a_levels = sorted(set(a_cell))
    columns = [np.ones(len(rows))]
    columns += [(a_cell == level).astype(float) for level in a_levels[1:]]
    columns.append(reward)
    X = np.column_stack(columns)
    offset = np.log(rows[vr.EXPOSURE].to_numpy())
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(expected.sum() / np.exp(offset).sum())
    for _ in range(100):
        mu = np.exp(offset + X @ beta)
        step = np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (expected - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-12:
            break
    arrival = dict(zip(a_levels, [0.0, *beta[1 : len(a_levels)]], strict=True))
    return arrival, float(beta[-1])


def test_the_projection_cells_are_even_on_the_log_axis() -> None:
    """The arrival cells of the projection are even on ``log(t + c)`` from
    0 to 20 s, with one cell beyond, so a fast rise after arrival has cells
    in its first tenth of a second."""
    edges = scenarios.arrival_cell_edges()
    assert edges[0] == 0.0 and edges[-2] == 20.0 and np.isinf(edges[-1])
    steps = np.diff(np.log(edges[:-1] + vr.AXIS_CONSTANT_S))
    np.testing.assert_allclose(steps, steps[0])
    assert (edges < 0.1).sum() >= 5


def test_a_rate_table_truth(make_visit_rows) -> None:
    """A table whose rates change with both clocks and ``rew``: the truth
    equals an independent Poisson fit of the planted expected counts on
    B2's form (arrival cell indicators and ``rew``), and so do the
    projection's arrival steps."""
    rows = make_visit_rows(KEY, n_visits=80, seed=4, length_s=(1.5, 6.0))
    arrival_edges = np.array([0.0, 0.6, 2.5, 3.5, np.inf])
    leaving_edges = np.array([0.0, 0.2, 1.2, np.inf])
    rates = np.random.default_rng(0).uniform(0.2, 3.0, (2, 4, 3))
    table = scenarios.RateTable(rates, arrival_edges, leaving_edges)
    planted = scenarios.rate_table_truth(rows, table, arrival_cells=12)
    edges = scenarios.arrival_cell_edges(12)
    outcome, a, u = table.cells(rows)
    expected = rows[vr.EXPOSURE].to_numpy() * rates[outcome, a, u]
    assert planted.expected == pytest.approx(expected)
    arrival, beta = _poisson_steps(rows, expected, edges=edges)
    assert planted.pooled == pytest.approx({COEF: beta}, abs=1e-8)
    projection = scenarios.poisson_projection(
        rows, expected, rows[vr.EXPOSURE].to_numpy(), arrival_cells=12
    )
    first = min(arrival)
    for cell, step in arrival.items():
        got = projection.arrival[cell] - projection.arrival[first]
        assert got == pytest.approx(step, abs=1e-8)
    assert projection.beta == pytest.approx(beta, abs=1e-8)
    scaled = scenarios.rate_table_truth(rows, table, total=100.0, arrival_cells=12)
    assert scaled.expected.sum() == pytest.approx(100.0)
    assert scaled.pooled == pytest.approx(planted.pooled, abs=1e-8)
    rebuilt = scenarios.rate_table_from_bins(
        rows.assign(count=planted.expected),
        arrival_edges,
        leaving_edges,
        shrink_s=1e-12,
        floor=0.0,
    )
    occupied = np.zeros(rates.shape, dtype=bool)
    occupied[outcome, a, u] = True
    assert rebuilt.rates[occupied] == pytest.approx(rates[occupied])
    floored = scenarios.rate_table_from_bins(
        rows, arrival_edges, leaving_edges, shrink_s=50.0, floor=5e-4
    )
    assert (floored.rates == 5e-4).all()
