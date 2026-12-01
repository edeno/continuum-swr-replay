"""Non-local events of the two kinds drawn forward in time, on the decode's
2 ms grid, with history and a shared risk set.

The events are made the way the real grid makes them. A start is a decode
sample (``parameters.DECODE_SAMPLE_S``, 2 ms; the grid runs from the first
step's left edge); a start recorded at a sample stands for a crossing of the
threshold in the sample interval before it. An event lasts a whole number of
samples, and its end is its last sample. The sample after the end is below
the threshold, so the first sample that can start the next event is two
samples after the end (``parameters.NON_LOCAL_MIN_GAP_S``): its interval, the
second 2 ms after the end, is at-risk time, and only the first 2 ms after the
end (``parameters.NON_LOCAL_DEAD_TIME_S``) cannot give a start. These are the
design's at-risk rules (``visit_design.visit_timebins``), so the truth and
the design's exposure agree sample by sample.

The draw goes step by step through given time steps (the bins of a visit, or
finer steps); a sample belongs to the step ``(left, right]`` that holds it.
At the start of a piece (the first step, or a step after time between
steps) the first sample that can start an event is the first with a whole
sample interval inside the piece before it, so no start lies within the
design's tolerance (:data:`PIECE_TOLERANCE_S`) after a piece's start.
In a step whose first at-risk instant is ``L`` (its left edge, or the end of
the dead time after an event ongoing there) the rate of kind ``k`` per
at-risk second is

    exp(log_rate[k] + log_ratio[step, k]
        + sum_e self_k(L - end_e) + sum_e cross_k(L - end_e))

over the past events ``e`` drawn before ``L`` that ended at or before ``L``,
within ``event_history.MAX_LAG_S`` (the first sum over those of kind ``k``,
the second over those of the other kind): the form of the series' history
terms, constant over the step's at-risk time. At each sample of the step
that can start an event, an event starts with the probability ``1 - exp(-(r_1
+ r_2) dt)``, the hazard accumulated over the sample interval, of kind ``k``
with the probability ``r_k / (r_1 + r_2)``; while an event of either kind is
ongoing no event starts (the shared risk set). A started event takes a
duration from the duration law of its kind, rounded to whole samples. With
this per-sample probability the expected starts per at-risk second are
``(1 - exp(-r dt)) / dt``, below ``r`` by about ``r dt / 2`` (1 % at 10
starts per s).

Only the events are drawn here; the tables, bins and designs are made by the
pipeline's own functions from the drawn events. The tests of the history
terms and the simulated response of the rate series runner
(``simulated_response``) use this one draw.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from continuum_swr_replay.parameters import DECODE_SAMPLE_S, NON_LOCAL_MIN_GAP_S

from .event_history import MAX_LAG_S

#: Times closer than this are one time, as in the design
#: (``visit_design.visit_timebins``' tolerance, 1e-5 s): a step that starts
#: more than this after the step before starts a piece.
PIECE_TOLERANCE_S = 1e-5

__all__ = [
    "Duration",
    "KINDS",
    "Kernel",
    "PIECE_TOLERANCE_S",
    "Planted",
    "band_kernel",
    "draw_events",
    "lognormal_duration",
    "quantile_duration",
]

#: The two kinds, in the order of the rate columns.
KINDS: tuple[str, str] = ("SWR", "No SWR")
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
    min_gap_s: float = NON_LOCAL_MIN_GAP_S,
    log_ratio: np.ndarray | None = None,
    ongoing: float = -np.inf,
) -> tuple[list[tuple[float, float, bool]], float]:
    """The events of one visit, drawn forward on the decode grid through its
    steps (module docstring).

    Parameters
    ----------
    rng : np.random.Generator
    left, right : np.ndarray, shape (n_steps,)
        The steps' bounds (s), in time order, not overlapping; there may be
        time between two steps (no start is drawn there).
    planted : Planted
    duration : callable
        (generator, kind) -> an event's duration (s, its first to its last
        sample), rounded to whole samples (at least one).
    min_gap_s : float
        The time from an event's end to the first sample that can start the
        next event: ``parameters.NON_LOCAL_MIN_GAP_S``, two samples (the
        event rule's), or a longer whole number of samples. The sample
        interval before that sample is at-risk time.
    log_ratio : np.ndarray, shape (n_steps, 2), optional
        A log rate ratio of each kind (the order of :data:`KINDS`) in each
        step, added to the rates there: the effects of the step's covariates.
    ongoing : float
        The end of an event drawn before the first step (of another visit):
        no start before ``ongoing + min_gap_s``.

    Returns
    -------
    events : list of (start, end, is_swr)
        Start and end on the grid ``left[0] + j * dt``.
    ongoing : float
        The end of the last event (``ongoing`` if none was drawn).

    Raises
    ------
    ValueError
        If ``min_gap_s`` is not a whole number of samples of at least two.
    """
    dt = DECODE_SAMPLE_S
    gap = int(round(min_gap_s / dt))
    if gap < 2 or abs(gap * dt - min_gap_s) > 1e-9:
        raise ValueError(
            f"min_gap_s must be a whole number of {dt} s samples, at least two: "
            f"{min_gap_s!r}"
        )
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    events: list[tuple[float, float, bool]] = []
    if not left.size:
        return events, ongoing
    origin = left[0]
    ends = {k: np.empty(0) for k in KINDS}  # each kind's past ends in the visit
    # the first sample that can start an event
    first = (
        int(np.ceil((ongoing + min_gap_s - origin) / dt - 1e-6))
        if np.isfinite(ongoing)
        else -(2**62)
    )
    for j in range(left.size):
        # the samples of the step, (left, right]; at a piece's start (the
        # first step, or one after time between steps) only the samples with
        # a whole sample interval inside the piece before them, so that no
        # start lies within the design's tolerance after the piece's start
        x = (left[j] - origin) / dt
        if j == 0 or left[j] > right[j - 1] + PIECE_TOLERANCE_S:
            lo = int(np.ceil(x - PIECE_TOLERANCE_S / dt)) + 1
        else:
            lo = int(np.floor(x + 1e-6)) + 1
        lo = max(lo, first)
        hi = int(np.floor((right[j] - origin) / dt + 1e-6))
        if lo > hi:
            continue
        # the step's first at-risk instant: the end of the dead time
        t = max(left[j], ongoing + min_gap_s - dt)
        rate = _rates(planted, ends, t)
        if log_ratio is not None:
            rate = rate * np.exp(log_ratio[j])
        total = rate.sum()
        p_start = -np.expm1(-total * dt)
        k = lo
        while k <= hi:
            # the samples up to the next start: geometric
            k += int(rng.geometric(p_start)) - 1
            if k > hi:
                break
            kind = KINDS[0] if rng.random() < rate[0] / total else KINDS[1]
            span = max(int(round(duration(rng, kind) / dt)), 1)
            start, end = origin + k * dt, origin + (k + span) * dt
            events.append((start, end, kind == "SWR"))
            ends[kind] = np.append(ends[kind], end)
            ongoing = end
            first = k + span + gap
            k = first
    return events, ongoing
