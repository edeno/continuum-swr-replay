"""The test simulators of non-local events, checked on their own.

The history checks and fits are only as good as the events they are given:
here each simulator's base rate (with nothing planted) and the direction of
one planted kernel are checked against what was asked for, on the rows of
the real cohort step (``visit_cohort.cohort_rows``: the at-risk seconds of each
bin and its past events). Simulation numbers only.
"""

from __future__ import annotations

import numpy as np
import pytest

from continuum_swr_replay.analysis.replay_models.rate import event_history as eh
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._continuous_time_simulation import (
    continuous_cohort,
    simulate_continuous_session,
)
from tests.support._event_history_simulation import (
    Planted,
    simulate_session,
    simulated_cohort,
)

KEY = ("rat", "20200101", "02_r1")

#: A count is within this many Poisson SDs of its expected value: two-sided,
#: about 6e-5 of correct draws fall outside.
N_SD = 4.0


def _rows(session, kind: str = "SWR"):
    return simulated_cohort([session], kind)[session.key]


def _ct_rows(session, kind: str = "SWR"):
    """The rows of a continuous-time session, with its own 2 ms dead time and
    minimum gap (``continuous_cohort``)."""
    return continuous_cohort([session], kind)[session.key]


def _starts_and_at_risk(rows, where=None) -> tuple[float, float]:
    where = np.ones(len(rows), bool) if where is None else where
    return float(rows.loc[where, rate_models.RESPONSE].sum()), float(
        rows.loc[where, rate_models.EXPOSURE].sum()
    )


def _assert_poisson(n: float, rate: float, at_risk_s: float) -> None:
    expected = rate * at_risk_s
    assert abs(n - expected) < N_SD * np.sqrt(expected), (n, expected)


def _most_recent(rows, column: str) -> np.ndarray:
    """Each bin's lag of its most recent past event in ``column`` (inf with
    none)."""
    values, lengths = eh.flat(rows[column])
    last = np.full(len(rows), np.inf)
    has = lengths > 0
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    if values.size:
        last[has] = np.minimum.reduceat(values, starts[has])
    return last


@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_the_bin_grid_simulator_gives_its_base_rate(kind):
    """Nothing planted (each kind at 0.6 per at-risk s): the starts of each
    kind over the at-risk seconds the cohort step counts are a Poisson count
    at that rate, within :data:`N_SD` SDs; every start is at risk."""
    cohort = _rows(simulate_session(KEY, n_visits=300, seed=1), kind)
    n, at_risk = _starts_and_at_risk(cohort.rows)
    assert cohort.counts["starts_not_at_risk"] == 0
    _assert_poisson(n, 0.6, at_risk)


@pytest.mark.parametrize("kind", ["SWR", "No SWR"])
def test_the_continuous_time_simulator_gives_its_base_rate(kind):
    """Nothing planted (``a = b = 0``, each kind at 0.5 per at-risk s): as
    for the bin-grid simulator."""
    session = simulate_continuous_session(
        KEY, n_visits=400, seed=2, rate=0.5, a=0.0, b=0.0
    )
    cohort = _ct_rows(session, kind)
    n, at_risk = _starts_and_at_risk(cohort.rows)
    assert cohort.counts["starts_not_at_risk"] == 0
    _assert_poisson(n, 0.5, at_risk)


def test_a_planted_inhibition_lowers_the_rate_after_an_event_on_the_bin_grid():
    """Self-inhibition ``-1.0 exp(-lag / 0.3)`` of the SWR: in the bins whose
    most recent SWR ended under 0.3 s before, the rate per at-risk second is
    below the base rate (0.6 per s; the kernel there is -0.37 to -1.0 on the
    log rate), beyond :data:`N_SD` SDs; in the bins with no past event of
    either kind it is the base rate."""
    planted = Planted(self_kernel={"SWR": lambda lag: -np.exp(-np.asarray(lag) / 0.3)})
    rows = _rows(simulate_session(KEY, n_visits=300, seed=3, planted=planted)).rows
    same = _most_recent(rows, eh.SAME_KIND_LAGS)
    other = _most_recent(rows, eh.OTHER_KIND_LAGS)
    n, at_risk = _starts_and_at_risk(rows, same < 0.3)
    assert n + N_SD * np.sqrt(n) < 0.6 * at_risk
    n, at_risk = _starts_and_at_risk(rows, np.isinf(same) & np.isinf(other))
    _assert_poisson(n, 0.6, at_risk)


def test_a_planted_cross_kind_excitation_raises_the_rate_after_the_other_kind():
    """Continuous time, cross-kind excitation ``1.5 exp(-lag / 0.3)`` (no
    self kernel), base rate 0.3 per s: the SWR rate in the bins whose most
    recent No SWR event ended under 0.3 s before (and no SWR in 5 s) is
    above the base rate (the kernel there is 0.55 to 1.5 on the log rate),
    beyond :data:`N_SD` SDs. With no self kernel, the No SWR rate after a
    No SWR event (and no SWR in 5 s) is the base rate."""
    session = simulate_continuous_session(
        KEY, n_visits=600, seed=4, rate=0.3, a=0.0, b=1.5
    )
    rows = _ct_rows(session).rows
    same = _most_recent(rows, eh.SAME_KIND_LAGS)
    other = _most_recent(rows, eh.OTHER_KIND_LAGS)
    n, at_risk = _starts_and_at_risk(rows, (other < 0.3) & np.isinf(same))
    assert n - N_SD * np.sqrt(n) > 0.3 * at_risk
    no_swr = _ct_rows(session, "No SWR").rows
    own = _most_recent(no_swr, eh.SAME_KIND_LAGS)
    swr = _most_recent(no_swr, eh.OTHER_KIND_LAGS)
    n, at_risk = _starts_and_at_risk(no_swr, (own < 0.3) & np.isinf(swr))
    _assert_poisson(n, 0.3, at_risk)


@pytest.mark.parametrize("a, b", [(-0.5, 0.0), (0.0, -0.5)])
def test_the_continuous_time_simulator_refuses_an_inhibition(a, b):
    """Its thinning bound (the intensity at the last event's end) holds only
    for kernels that fall with the lag."""
    with pytest.raises(ValueError, match="thinning bound"):
        simulate_continuous_session(KEY, n_visits=2, seed=0, rate=0.5, a=a, b=b)
