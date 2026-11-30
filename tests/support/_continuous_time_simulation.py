"""A bounded continuous-time source of non-local events, for the checks of
the history models.

Events are drawn by thinning in continuous time (no grid), so a past event
acts from its end at every instant; they then go through the project's tables
(``_event_history_simulation.session_tables``) and the real cohort step. Two
kinds (SWR, No SWR) with a shared risk set (no start while an event is
ongoing), each with base rate ``rate`` (per s) and self-excitation
``a exp(-lag / tau)`` on the log rate from the ends of the past events of its
own kind in the same visit, within 5 s. Durations log-normal, median 60 ms,
log-SD 0.5, at least 12 ms; visits log-normal, median 3 s, log-SD 0.5, at least
0.2 s, 5 to 15 s apart. The generator does not share the model's bin grid,
so it checks the history rule from outside. With ``(a, rate)`` = (1.0, 0.5) or (1.5, 0.3)
and ``tau`` = 0.3 s it gives about 1 event per s and almost no start back to
back with the end of the event before it (a bounded setting); larger kernels
run away.
"""

from __future__ import annotations

import numpy as np

from ._event_history_simulation import SimulatedSession, session_tables

__all__ = ["simulate_continuous_session"]

MAX_LAG_S = 5.0


def _rate(t: float, ends: list[float], rate: float, a: float, tau: float) -> float:
    if not ends:
        return rate
    lag = t - np.asarray(ends)
    lag = lag[(lag >= 0) & (lag <= MAX_LAG_S)]
    return rate * np.exp(a * np.exp(-lag / tau).sum())


def _visit(rng, arrival, departure, rate, a, tau) -> list[tuple[float, float, bool]]:
    """One visit's events by thinning: between events every intensity only
    falls, so the value at the last event (or the visit's start) bounds it."""
    events: list[tuple[float, float, bool]] = []
    ends: tuple[list[float], list[float]] = ([], [])
    t = arrival
    while True:
        bound = _rate(t, ends[0], rate, a, tau) + _rate(t, ends[1], rate, a, tau)
        t_next = t + rng.exponential(1 / bound)
        if t_next >= departure:
            break
        now = [_rate(t_next, ends[k], rate, a, tau) for k in (0, 1)]
        u = rng.random() * bound
        t = t_next
        if u < now[0] + now[1]:
            k = 0 if u < now[0] else 1
            length = max(0.06 * np.exp(0.5 * rng.standard_normal()), 0.012)
            events.append((t, t + length, k == 0))
            ends[k].append(t + length)
            t = t + length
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
) -> SimulatedSession:
    """One session of ``n_visits`` visits with events drawn in continuous time.

    Returns
    -------
    SimulatedSession
        As ``_event_history_simulation.session_tables`` gives it (no visit
        rewarded).
    """
    rng = np.random.default_rng(seed)
    length = np.maximum(3.0 * np.exp(0.5 * rng.standard_normal(n_visits)), 0.2)
    gap = rng.uniform(5, 15, n_visits)
    arrival = np.cumsum(np.r_[10.0, (length + gap)[:-1]])
    departure = arrival + length
    events = [
        (start, end, is_swr, visit)
        for visit in range(n_visits)
        for start, end, is_swr in _visit(
            rng, arrival[visit], departure[visit], rate, a, tau
        )
    ]
    rewarded = np.zeros(n_visits, dtype=bool)
    return session_tables(key, arrival, departure, rewarded, events, seed=seed)
