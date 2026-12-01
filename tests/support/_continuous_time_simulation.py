"""A bounded continuous-time source of non-local events, for the checks of
the history models.

Events are drawn by thinning in continuous time (no grid), so a past event
acts from its end at every instant; they then go through the project's tables
(``_event_history_simulation.session_tables``) and the real cohort step. Two
kinds (SWR, No SWR) with a shared risk set, each with base rate ``rate``
(per s). After an event's end the hazard runs again from the end of the dead
time (``parameters.NON_LOCAL_DEAD_TIME_S``, 2 ms), and a crossing before the
minimum gap (``parameters.NON_LOCAL_MIN_GAP_S``, 4 ms) is recorded at the
minimum gap, as the decode grid records a crossing at the next sample: so the
truth has the design's dead time and the design's exposure agrees with it
(up to where a crossing falls inside those 2 ms). The log rate of a kind adds
``a exp(-lag / tau)`` for each past event of its own kind and
``b exp(-lag / tau_cross)`` for each past event of the other kind, ``lag``
from the past event's END, over the past events of the same visit within
5 s. Durations log-normal, median 60 ms, log-SD 0.5, at least 12 ms; visits
log-normal, median 3 s, log-SD 0.5, at least 0.2 s, 5 to 15 s apart. The
generator does not share the model's bin grid, so it checks the history rule
from outside.

Bounded settings: with ``b = 0``, ``(a, rate)`` = (1.0, 0.5) or (1.5, 0.3)
and ``tau`` = 0.3 s give about 1 event per s; larger kernels run away. The
cross-kind settings of ``docs/rate_models.md`` ("Calibration of the history
models"), ``rate`` 0.3 with ``(a, b)`` = (0.0, 2.0), (0.5, 1.5) or (1.0, 1.5)
and ``tau = tau_cross`` 0.3 s, are bounded in the same sense (0.8 to 1.1
events per s; simulation, before the dead time was drawn). Every start has at-risk time before it, so the cohort step counts every
start (``starts_not_at_risk`` is 0).

The thinning bound is the intensity at the end of the last event's dead time
(or at the visit's start): it holds only when every kernel falls with the lag, so
``a`` and ``b`` must be 0 or more (an inhibition is refused, not drawn).
"""

from __future__ import annotations

import numpy as np

from continuum_swr_replay.analysis.replay_models.rate.event_history import MAX_LAG_S
from continuum_swr_replay.parameters import NON_LOCAL_DEAD_TIME_S, NON_LOCAL_MIN_GAP_S

from ._event_history_simulation import SimulatedSession, session_tables

__all__ = ["simulate_continuous_session"]


def _kernel_sum(t: float, ends: list[float], weight: float, tau: float) -> float:
    """``weight * sum exp(-lag / tau)`` over the ends at most 5 s before ``t``."""
    if not ends or weight == 0.0:
        return 0.0
    lag = t - np.asarray(ends)
    lag = lag[(lag >= 0) & (lag <= MAX_LAG_S)]
    return weight * float(np.exp(-lag / tau).sum())


def _rates(t: float, ends, rate: float, a: float, tau: float, b: float, tau_cross):
    """Each kind's intensity at ``t`` (SWR, then No SWR)."""
    return [
        rate
        * np.exp(
            _kernel_sum(t, ends[k], a, tau) + _kernel_sum(t, ends[1 - k], b, tau_cross)
        )
        for k in (0, 1)
    ]


def _visit(
    rng, arrival, departure, rate, a, tau, b, tau_cross
) -> list[tuple[float, float, bool]]:
    """One visit's events by thinning: between events every intensity only
    falls (``a, b >= 0``), so the value at the end of the last event's dead
    time (or at the visit's start) bounds it."""
    events: list[tuple[float, float, bool]] = []
    ends: tuple[list[float], list[float]] = ([], [])
    t = arrival
    while True:
        bound = sum(_rates(t, ends, rate, a, tau, b, tau_cross))
        t_next = t + rng.exponential(1 / bound)
        if t_next >= departure:
            break
        now = _rates(t_next, ends, rate, a, tau, b, tau_cross)
        u = rng.random() * bound
        t = t_next
        if u < now[0] + now[1]:
            k = 0 if u < now[0] else 1
            if events:  # a crossing before the minimum gap is recorded there
                t = max(t, events[-1][1] + NON_LOCAL_MIN_GAP_S)
                if t >= departure:
                    break
            length = max(0.06 * np.exp(0.5 * rng.standard_normal()), 0.012)
            events.append((t, t + length, k == 0))
            ends[k].append(t + length)
            t = t + length + NON_LOCAL_DEAD_TIME_S
            if t >= departure:
                break
    return events


def simulate_continuous_session(
    key: tuple[str, str, str],
    *,
    n_visits: int,
    seed: int,
    rate: float,
    a: float,
    tau: float = 0.3,
    b: float = 0.0,
    tau_cross: float = 0.3,
) -> SimulatedSession:
    """One session of ``n_visits`` visits with events drawn in continuous time.

    Parameters
    ----------
    key : (animal, session_date, epoch)
    n_visits, seed : int
    rate : float
        Each kind's rate per at-risk second with no past event.
    a, tau : float
        The weight (0 or more) and time constant (s) of the kernel of a past
        event of the same kind.
    b, tau_cross : float
        The weight (0 or more) and time constant (s) of the kernel of a past
        event of the other kind (from its end). 0 by default: no cross-kind
        effect, and then the draws are those without ``b``.

    Returns
    -------
    SimulatedSession
        As ``_event_history_simulation.session_tables`` gives it (no visit
        rewarded).

    Raises
    ------
    ValueError
        If ``rate``, ``tau`` or ``tau_cross`` is not above 0, or ``a`` or
        ``b`` is below 0 (the thinning bound needs kernels that fall with the
        lag).
    """
    if min(rate, tau, tau_cross) <= 0:
        raise ValueError("rate, tau and tau_cross must be above 0")
    if a < 0 or b < 0:
        raise ValueError(
            f"a = {a}, b = {b}: the thinning bound holds only for kernels of "
            "weight 0 or more (an inhibition rises with the lag)"
        )
    rng = np.random.default_rng(seed)
    length = np.maximum(3.0 * np.exp(0.5 * rng.standard_normal(n_visits)), 0.2)
    gap = rng.uniform(5, 15, n_visits)
    arrival = np.cumsum(np.r_[10.0, (length + gap)[:-1]])
    departure = arrival + length
    events = [
        (start, end, is_swr, visit)
        for visit in range(n_visits)
        for start, end, is_swr in _visit(
            rng,
            arrival[visit],
            departure[visit],
            rate,
            a,
            tau,
            b,
            tau_cross,
        )
    ]
    rewarded = np.zeros(n_visits, dtype=bool)
    return session_tables(key, arrival, departure, rewarded, events, seed=seed)
