"""Non-local events of the two kinds drawn forward in time, with history and a
shared risk set.

The draw goes step by step through given time steps (the bins of a visit, or
finer steps). In a step whose first at-risk instant is ``L`` (its left edge,
or the end of an event ongoing there) the rate of kind ``k`` per at-risk
second is

    exp(log_rate[k] + log_ratio[step, k]
        + sum_e self_k(L - end_e) + sum_e cross_k(L - end_e))

over the past events ``e`` drawn before ``L`` that ended at or before ``L``,
within ``event_history.MAX_LAG_S`` (the first sum over those of kind ``k``,
the second over those of the other kind): the form of the series' history
terms, constant over the step's at-risk time. While an event of either kind
is ongoing, and for ``min_gap_s`` after its end, no event starts (the shared
risk set; the real tables' shortest gap is :data:`REAL_MIN_GAP_S`). In the
rest of the step the starts are a Poisson process at the two rates; a
started event takes a duration from the duration law of its kind.

Only the events are drawn here; the tables, bins and designs are made by the
pipeline's own functions from the drawn events. The tests of the history
terms and the simulated response of the rate series runner
(``simulated_response``) use this one draw.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from .event_history import MAX_LAG_S

__all__ = [
    "Duration",
    "KINDS",
    "Kernel",
    "Planted",
    "REAL_MIN_GAP_S",
    "band_kernel",
    "draw_events",
    "lognormal_duration",
    "quantile_duration",
]

#: The two kinds, in the order of the rate columns.
KINDS: tuple[str, str] = ("SWR", "No SWR")
#: The shortest gap from an event's end to the next start in a visit on the
#: real tables (a design count: two 2 ms decode samples).
REAL_MIN_GAP_S = 0.004

#: Lag (s from a past event's end) -> the log rate ratio of one past event.
Kernel = Callable[[np.ndarray], np.ndarray]
#: (generator, kind) -> the duration (s) of an event of that kind.
Duration = Callable[[np.random.Generator, str], float]


def _zero(lag: np.ndarray) -> np.ndarray:
    return np.zeros_like(np.asarray(lag, dtype=float))


@dataclass(frozen=True)
class Planted:
    """The history that is planted, for each kind (``"SWR"``, ``"No SWR"``).

    Attributes
    ----------
    log_rate : dict of str to float
        The log rate per at-risk second with no past event and no
        ``log_ratio``.
    self_kernel, cross_kernel : dict of str to callable
        For the kind modeled: lag (s from a past event's end) -> the log rate
        ratio of one past event of the same kind, of the other kind; zero
        when not given.
    """

    log_rate: dict = field(
        default_factory=lambda: {"SWR": np.log(0.6), "No SWR": np.log(0.6)}
    )
    self_kernel: dict = field(default_factory=dict)
    cross_kernel: dict = field(default_factory=dict)

    def kernel(self, kind: str, past_kind: str) -> Kernel:
        kernels = self.self_kernel if kind == past_kind else self.cross_kernel
        return kernels.get(kind, _zero)


def band_kernel(edges_s: Sequence[float], values: Sequence[float]) -> Kernel:
    """A kernel that is constant on lag bands: ``values[b]`` for a lag in
    ``(edges_s[b], edges_s[b + 1]]`` (the first band also holds lag 0), and 0
    beyond the last edge.

    Parameters
    ----------
    edges_s : sequence of float, shape (n_bands + 1,)
        Ascending band edges (s), the first 0.
    values : sequence of float, shape (n_bands,)

    Returns
    -------
    callable
    """
    edges = np.asarray(edges_s, dtype=float)
    padded = np.append(np.asarray(values, dtype=float), 0.0)
    if edges.ndim != 1 or padded.size != edges.size or np.any(np.diff(edges) <= 0):
        raise ValueError("ascending edges, one value per band")

    def kernel(lag: np.ndarray) -> np.ndarray:
        band = np.searchsorted(edges, np.asarray(lag, dtype=float), side="left") - 1
        return padded[np.clip(band, 0, padded.size - 1)]

    return kernel


def lognormal_duration(
    median_s: float, sigma: float, floor_s: float = 0.012
) -> Duration:
    """Durations ``median_s * exp(sigma * z)``, ``z`` standard normal, at
    least ``floor_s`` (s), the same law for both kinds."""

    def duration(rng: np.random.Generator, kind: str) -> float:
        return max(median_s * np.exp(sigma * rng.standard_normal()), floor_s)

    return duration


def quantile_duration(
    probabilities: Sequence[float], quantiles_s: Mapping[str, Sequence[float]]
) -> Duration:
    """Durations drawn from each kind's quantiles: a uniform draw ``u`` gives
    the quantile function interpolated linearly at ``u`` (held at the first
    and the last quantile outside them).

    Parameters
    ----------
    probabilities : sequence of float, shape (n_quantiles,)
        Ascending, in (0, 1).
    quantiles_s : mapping of kind to sequence of float
        Each kind's quantiles (s) at ``probabilities``.
    """
    p = np.asarray(probabilities, dtype=float)
    table = {kind: np.asarray(q, dtype=float) for kind, q in quantiles_s.items()}
    for kind, q in table.items():
        if q.shape != p.shape or np.any(np.diff(q) < 0) or np.any(np.diff(p) <= 0):
            raise ValueError(f"{kind}: ascending quantiles, one per probability")

    def duration(rng: np.random.Generator, kind: str) -> float:
        return float(np.interp(rng.random(), p, table[kind]))

    return duration


def _rates(planted: Planted, ends: dict, t: float) -> np.ndarray:
    """Each kind's rate at ``t`` from the past events that ended by ``t``.

    ``ends`` holds each kind's past ends as an array; the ends more than
    ``MAX_LAG_S`` before ``t`` are dropped from it (``t`` does not decrease
    in a draw, so they cannot act again). A kernel that is not given is zero
    and is not evaluated."""
    lags = {}
    for past in KINDS:
        if not ends[past].size:
            continue
        lag = t - ends[past]
        ends[past] = ends[past][lag <= MAX_LAG_S]
        lag = lag[(lag >= 0.0) & (lag <= MAX_LAG_S)]
        if lag.size:
            lags[past] = lag
    rate = np.empty(2)
    for i, kind in enumerate(KINDS):
        eta = planted.log_rate[kind]
        for past, lag in lags.items():
            kernel = planted.kernel(kind, past)
            if kernel is not _zero:
                eta += float(np.sum(kernel(lag)))
        rate[i] = np.exp(eta)
    return rate


def draw_events(
    rng: np.random.Generator,
    left: np.ndarray,
    right: np.ndarray,
    planted: Planted,
    duration: Duration,
    *,
    min_gap_s: float = 0.0,
    log_ratio: np.ndarray | None = None,
    ongoing: float = -np.inf,
) -> tuple[list[tuple[float, float, bool]], float]:
    """The events of one visit, drawn forward through its steps (module
    docstring).

    Parameters
    ----------
    rng : np.random.Generator
    left, right : np.ndarray, shape (n_steps,)
        The steps' bounds (s), in time order, not overlapping; there may be
        time between two steps (no start is drawn there).
    planted : Planted
    duration : callable
        (generator, kind) -> an event's duration (s).
    min_gap_s : float
        No start in the ``min_gap_s`` after an event's end.
    log_ratio : np.ndarray, shape (n_steps, 2), optional
        A log rate ratio of each kind (the order of :data:`KINDS`) in each
        step, added to the rates there: the effects of the step's covariates.
    ongoing : float
        The end of an event drawn before the first step (of another visit):
        no start before it.

    Returns
    -------
    events : list of (start, end, is_swr)
    ongoing : float
        The end of the last event (``ongoing`` if none was drawn).
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    events: list[tuple[float, float, bool]] = []
    ends = {k: np.empty(0) for k in KINDS}  # each kind's past ends in the visit
    for j in range(left.size):
        if ongoing >= right[j]:
            continue
        t = max(left[j], ongoing)  # the step's first at-risk instant
        rate = _rates(planted, ends, t)
        if log_ratio is not None:
            rate = rate * np.exp(log_ratio[j])
        total = rate.sum()
        t = max(t, ongoing + min_gap_s)
        while t < right[j]:
            t += rng.exponential(1.0 / total)
            if t >= right[j]:
                break
            kind = KINDS[0] if rng.random() < rate[0] / total else KINDS[1]
            length = duration(rng, kind)
            events.append((t, t + length, kind == "SWR"))
            ends[kind] = np.append(ends[kind], t + length)
            ongoing = t + length
            t = ongoing + min_gap_s
    return events, ongoing
