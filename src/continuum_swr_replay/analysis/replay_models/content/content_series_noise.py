"""The noise of the content series' simulated shares, calibrated to the real
events' concentration.

An event's nine shares are drawn about their expected shares ``p`` (the
softmax of the series' linear predictor) by a mixture, as the earlier content
simulation's calibrated noise (``role_content_simulation.
CALIBRATED_CLUSTERING``):

- with probability ``pi`` the event is ONE draw: one arm, chosen with
  probability ``p``, takes the whole event;
- otherwise its decode bins (``n_bins``: the duration on the 2 ms decode
  grid, as the event-arm table's ``n_nonlocal_bins``) are a
  Dirichlet-multinomial about ``p`` at concentration ``a``.

Both keep the mean share at ``p``. Here ``pi`` and ``a`` depend on the
event's log length, per kind (:class:`NoiseParameters`): ``logit(pi)`` and
``log(a)`` are piecewise linear in ``log(duration)`` through one knot per
length bin (flat beyond the first and the last). Every draw is the shared
engine's (``regression.likelihoods.draw``).

The concentration statistics (:func:`concentration_statistics`), in length
bins (:data:`LENGTH_EDGES_S`): the share of events with all content on one
arm, the share with three or more arms above :data:`SMALL_SHARE`, and the mean
sum of squared shares. :func:`calibrate_noise` chooses the parameters so that
shares drawn about given expected shares reproduce target statistics in every
bin. The parameters used (:data:`CALIBRATED_NOISE`) are those found on the
real events (the table and the command are in its docstring). They describe
the real response's concentration only: no coefficient of any model is
estimated by them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit

from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax, draw
from continuum_swr_replay.parameters import DECODE_SAMPLE_S

__all__ = [
    "CALIBRATED_NOISE",
    "CALIBRATION_TOLERANCE",
    "LENGTH_EDGES_S",
    "SMALL_SHARE",
    "STATISTICS",
    "NoiseParameters",
    "calibrate_noise",
    "concentration_sd",
    "concentration_statistics",
    "draw_shares",
    "length_bin_labels",
    "n_bins",
]

#: The edges (s) of the length bins of the statistics.
LENGTH_EDGES_S: tuple[float, ...] = (0.0, 0.02, 0.04, 0.06, 0.1, 0.2, np.inf)
#: An arm "holds content" in the three-or-more statistic above this share.
SMALL_SHARE = 0.05
#: The statistics, in the columns of :func:`concentration_statistics`.
STATISTICS: tuple[str, ...] = ("one_arm", "three_or_more", "sum_of_squares")
#: The largest difference in a statistic (a share of events, or a mean sum of
#: squares) between the target and a draw of the calibrated noise that is
#: allowed beyond three standard errors of that difference.
CALIBRATION_TOLERANCE = 0.02

#: The share above which an event has all its content on one arm.
_ONE = 1.0 - 1e-9


@dataclass(frozen=True)
class NoiseParameters:
    """The noise of one kind: ``logit(pi)`` and ``log(a)`` at knots in
    ``log(duration)`` (s), linear between them and flat beyond.

    Attributes
    ----------
    log_duration_knots : tuple of float
        Increasing.
    logit_pi : tuple of float
        ``logit`` of the probability that an event is one draw, at each knot.
    log_concentration : tuple of float
        ``log`` of the Dirichlet concentration of the other events, at each
        knot.
    """

    log_duration_knots: tuple[float, ...]
    logit_pi: tuple[float, ...]
    log_concentration: tuple[float, ...]

    def __post_init__(self) -> None:
        n = len(self.log_duration_knots)
        if not n or len(self.logit_pi) != n or len(self.log_concentration) != n:
            raise ValueError("one logit pi and one log concentration per knot")
        if np.any(np.diff(self.log_duration_knots) <= 0):
            raise ValueError("the knots must increase")

    def _at(self, duration_s: np.ndarray, values: tuple[float, ...]) -> np.ndarray:
        x = np.log(np.asarray(duration_s, dtype=float))
        return np.interp(x, self.log_duration_knots, values)

    def one_draw_probability(self, duration_s: np.ndarray) -> np.ndarray:
        """``pi`` of each event, shape ``(n_events,)``."""
        return expit(self._at(duration_s, self.logit_pi))

    def concentration(self, duration_s: np.ndarray) -> np.ndarray:
        """``a`` of each event, shape ``(n_events,)``."""
        return np.exp(self._at(duration_s, self.log_concentration))


#: The calibrated noise of each kind: one knot per length bin of
#: :data:`LENGTH_EDGES_S`, at the bin's median log duration.
#:
#: Found by :func:`calibrate_noise` on the canonical
#: ``replay_content/event_arm_table.parquet`` (2026-12-01): the events
#: ``select_visit_context`` keeps by default in the 238 sessions the epoch
#: register analyzes (36,738 No SWR, 29,787 SWR), about fit-free expected
#: shares (each arm's mean share over the session's events of the kind in the
#: role it has in the event, tilted by the role's length slope
#: ``content_series_simulation.LENGTH_SLOPES`` and by one draw of the visit's
#: deviation ``content_series_simulation.VISIT_SD``, renormalized); 15,000
#: events per kind on the grid (seed 20261201). Command:
#: ``.claude/research/2026-12-01-content-series-validation/calibrate_content_noise.py``
#: (its ``calibration_outputs/calibration_<kind>.csv`` holds the table, real
#: against one full draw). It reproduces every bin's three statistics within
#: 0.03 but those of SWR events of 0.1 s and longer: the sum of squares (0.61
#: drawn, 0.57 real at 0.1 to 0.2 s; 0.49 against 0.42 at 0.2 s and longer)
#: and the share with three or more arms at 0.1 to 0.2 s (0.50 against 0.45).
#: Expected shares made from each session's, arm's, role's and length bin's
#: own mean share leave the same gap (0.49 against 0.42), so no role level
#: or length term closes it: the real long SWR events split their content
#: more evenly over a few arms than a draw about any expected shares of this
#: noise's form gives.
CALIBRATED_NOISE: dict[str, NoiseParameters] = {
    "SWR": NoiseParameters(
        log_duration_knots=(
            -4.0174,
            -3.4420,
            -2.9957,
            -2.5510,
            -1.9805,
            -1.3943,
        ),
        logit_pi=(
            0.1951,
            0.4341,
            0.1466,
            -0.4484,
            -1.7199,
            -3.3843,
        ),
        log_concentration=(
            0.3367,
            0.3592,
            0.2955,
            0.0245,
            0.1167,
            0.5673,
        ),
    ),
    "No SWR": NoiseParameters(
        log_duration_knots=(
            -4.1352,
            -3.5066,
            -3.0366,
            -2.6037,
            -2.0557,
            -1.3168,
        ),
        logit_pi=(
            0.8717,
            0.8477,
            0.9025,
            0.7045,
            0.3712,
            1.0376,
        ),
        log_concentration=(
            -0.0886,
            -0.2208,
            -0.2339,
            -0.3409,
            -0.4784,
            -0.3165,
        ),
    ),
}


def n_bins(duration_s: np.ndarray) -> np.ndarray:
    """Each event's decode bins: its duration on the decode grid (the
    event-arm table's ``n_nonlocal_bins`` is exactly this), at least one,
    shape ``(n_events,)``."""
    n = np.round(np.asarray(duration_s, dtype=float) / DECODE_SAMPLE_S)
    return np.maximum(n, 1).astype(int)


def _check(expected: np.ndarray, duration_s: np.ndarray) -> None:
    if expected.ndim != 2:
        raise ValueError("the expected shares must be (n_events, n_arms)")
    if duration_s.shape != (expected.shape[0],):
        raise ValueError("one duration per event")
    if np.any(expected < 0) or not np.allclose(expected.sum(axis=1), 1.0):
        raise ValueError("each event's expected shares must sum to one")


#: The upper edges of the groups of events drawn together by their bins (the
#: engine's draw loops up to the largest count of its call).
_CHUNK_EDGES = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384)


def _dirichlet_multinomial(
    expected: np.ndarray,
    trials: np.ndarray,
    concentration: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Shares of ``trials`` choices per event (a Dirichlet-multinomial at
    ``concentration``, or a multinomial when None) about ``expected``, by
    the engine's draw, in groups of events of similar ``trials`` (in the
    order of :data:`_CHUNK_EDGES`), shape ``(n_events, n_arms)``."""
    n_events, n_arms = expected.shape
    out = np.empty(expected.shape)
    chunk = np.searchsorted(_CHUNK_EDGES, trials, side="left")
    with np.errstate(divide="ignore"):
        log_p = np.log(expected)
    for c in np.unique(chunk):
        on = np.flatnonzero(chunk == c)
        groups = np.repeat(np.arange(on.size), n_arms)
        out[on] = draw(
            GroupedSoftmax(),
            log_p[on].ravel(),
            groups,
            rng,
            n_trials=trials[on],
            concentration=None if concentration is None else concentration[on],
        ).reshape(on.size, n_arms)
    return out


def draw_shares(
    expected: np.ndarray,
    duration_s: np.ndarray,
    noise: NoiseParameters,
    rng: np.random.Generator,
) -> np.ndarray:
    """Each event's shares drawn about its expected shares (module docstring).

    Parameters
    ----------
    expected : np.ndarray, shape (n_events, n_arms)
        Each event's expected shares, summing to one.
    duration_s : np.ndarray, shape (n_events,)
    noise : NoiseParameters
    rng : np.random.Generator
        Read first for which events are one draw (one uniform per event, in
        order), then for the draws.

    Returns
    -------
    np.ndarray, shape (n_events, n_arms)
        Shares summing to one per event, each a whole number of the event's
        draws over their number.
    """
    expected = np.asarray(expected, dtype=float)
    duration_s = np.asarray(duration_s, dtype=float)
    _check(expected, duration_s)
    one = rng.random(duration_s.size) < noise.one_draw_probability(duration_s)
    trials = np.where(one, 1, n_bins(duration_s))
    return _dirichlet_multinomial(
        expected, trials, noise.concentration(duration_s), rng
    )


def length_bin_labels() -> tuple[str, ...]:
    """The length bins' labels, ``"[lo, hi) s"``."""
    edges = LENGTH_EDGES_S
    return tuple(
        f"[{lo:g}, {hi:g}) s" for lo, hi in zip(edges[:-1], edges[1:], strict=True)
    )


def _length_bin(duration_s: np.ndarray) -> np.ndarray:
    return np.searchsorted(LENGTH_EDGES_S, duration_s, side="right") - 1


def _event_statistics(shares: np.ndarray) -> np.ndarray:
    """Each event's three statistics, shape ``(n_events, 3)``."""
    return np.column_stack(
        [
            shares.max(axis=1) >= _ONE,
            (shares > SMALL_SHARE).sum(axis=1) >= 3,
            (shares**2).sum(axis=1),
        ]
    ).astype(float)


def _by_bin(
    values: np.ndarray, duration_s: np.ndarray, how: str = "mean"
) -> pd.DataFrame:
    """The mean (or the SD, ``ddof = 0``) of each column of ``values``
    (n_events, 3) in each length bin, with the bin's events."""
    place = _length_bin(duration_s)
    rows = []
    for b, label in enumerate(length_bin_labels()):
        on = place == b
        means = getattr(values[on], how)(axis=0) if on.any() else np.full(3, np.nan)
        rows.append(
            {"length_bin": label, "n_events": int(on.sum())}
            | dict(zip(STATISTICS, means, strict=True))
        )
    return pd.DataFrame(rows)


def concentration_statistics(
    shares: np.ndarray, duration_s: np.ndarray
) -> pd.DataFrame:
    """The concentration statistics of events in each length bin.

    Parameters
    ----------
    shares : np.ndarray, shape (n_events, n_arms)
    duration_s : np.ndarray, shape (n_events,)

    Returns
    -------
    pd.DataFrame
        One row per bin of :data:`LENGTH_EDGES_S` (every bin, NaN where it
        has no event): ``length_bin``, ``n_events``, ``one_arm`` (the share
        of events with all content on one arm), ``three_or_more`` (with three
        or more arms above :data:`SMALL_SHARE`), ``sum_of_squares`` (the
        mean sum of squared shares).
    """
    shares = np.asarray(shares, dtype=float)
    return _by_bin(_event_statistics(shares), np.asarray(duration_s, dtype=float))


def concentration_sd(shares: np.ndarray, duration_s: np.ndarray) -> pd.DataFrame:
    """The SD over the events of each length bin of each event's statistic
    (:func:`concentration_statistics`' columns), so that a bin's statistic
    has the standard error ``sd / sqrt(n_events)``."""
    shares = np.asarray(shares, dtype=float)
    return _by_bin(
        _event_statistics(shares), np.asarray(duration_s, dtype=float), "std"
    )


#: ``pi`` is kept inside this distance of 0 and 1, so that its logit is finite.
_PI_MARGIN = 1e-3


def calibrate_noise(
    expected: np.ndarray,
    duration_s: np.ndarray,
    target: pd.DataFrame,
    *,
    seed: int,
    n_grid: int = 25,
    log_concentration_range: tuple[float, float] = (np.log(0.05), np.log(50.0)),
    min_events: int = 50,
) -> tuple[NoiseParameters, pd.DataFrame]:
    """The noise whose draws about ``expected`` best reproduce ``target``.

    In each length bin with at least ``min_events`` events (of ``expected``
    and of ``target``): for each concentration on a grid even in ``log a``,
    every event's Dirichlet-multinomial over its bins is drawn once and the
    bin's mean statistics kept; between grid points they are interpolated
    linearly in ``log a``. A one-draw event has one arm, one arm above the
    small share and a sum of squares of 1, so the bin's statistics at
    ``(pi, a)`` are ``pi * (1, 0, 1) + (1 - pi) * s(a)``: for each ``a`` the
    best ``pi`` is the least-squares one in closed form (the three
    statistics weighted alike), and ``log a`` is chosen by a bounded scalar
    search. The bin's ``(logit pi, log a)`` is put at the bin's median log
    duration (a knot); a bin with fewer events has no knot.

    Parameters
    ----------
    expected : np.ndarray, shape (n_events, n_arms)
    duration_s : np.ndarray, shape (n_events,)
    target : pd.DataFrame
        :func:`concentration_statistics` of the shares to reproduce.
    seed : int
    n_grid : int
    log_concentration_range : (float, float)
        The grid's range; ``log a`` is kept inside it.
    min_events : int

    Returns
    -------
    NoiseParameters
    pd.DataFrame
        Per bin: ``length_bin``, ``n_events``, the target's statistics
        (``<stat>_target``), those of the bin's fitted ``(pi, a)`` in
        expectation (``<stat>_fitted``), ``pi``, ``concentration`` and
        ``knot_log_duration`` (NaN for a bin with no knot).

    Raises
    ------
    ValueError
        If no bin has ``min_events`` events.
    """
    expected = np.asarray(expected, dtype=float)
    duration_s = np.asarray(duration_s, dtype=float)
    _check(expected, duration_s)
    rng = np.random.default_rng(seed)
    grid = np.linspace(*log_concentration_range, n_grid)
    place = _length_bin(duration_s)
    target = target.set_index("length_bin").loc[list(length_bin_labels())]
    one = np.array([1.0, 0.0, 1.0])
    rows = []
    for b, label in enumerate(length_bin_labels()):
        on = np.flatnonzero(place == b)
        row = {"length_bin": label, "n_events": int(target.loc[label, "n_events"])}
        goal = target.loc[label, list(STATISTICS)].to_numpy(dtype=float)
        if on.size < min_events or row["n_events"] < min_events:
            rows.append(row)
            continue
        trials = n_bins(duration_s[on])
        dm = np.stack(
            [
                _event_statistics(
                    _dirichlet_multinomial(
                        expected[on], trials, np.full(on.size, np.exp(g)), rng
                    )
                ).mean(axis=0)
                for g in grid
            ]
        )  # (n_grid, 3)

        def fit_at(log_a: float, dm=dm, goal=goal) -> tuple[float, float, np.ndarray]:
            s = np.array([np.interp(log_a, grid, dm[:, j]) for j in range(3)])
            d, r = one - s, goal - s
            pi = float(np.clip(d @ r / (d @ d), _PI_MARGIN, 1 - _PI_MARGIN))
            fitted = pi * one + (1 - pi) * s
            return float(np.sum((fitted - goal) ** 2)), pi, fitted

        coarse = grid[int(np.argmin([fit_at(g)[0] for g in grid]))]
        step = grid[1] - grid[0]
        found = minimize_scalar(
            lambda g: fit_at(g)[0],
            bounds=(max(grid[0], coarse - step), min(grid[-1], coarse + step)),
            method="bounded",
        )
        _, pi, fitted = fit_at(float(found.x))
        row |= {
            "pi": pi,
            "concentration": float(np.exp(found.x)),
            "knot_log_duration": float(np.median(np.log(duration_s[on]))),
            **{f"{s}_fitted": v for s, v in zip(STATISTICS, fitted, strict=True)},
        }
        rows.append(row)
    table = pd.DataFrame(rows)
    for stat in STATISTICS:
        table[f"{stat}_target"] = target[stat].to_numpy()
    knots = table.dropna(subset=["knot_log_duration"])
    if knots.empty:
        raise ValueError(f"no length bin has {min_events} events")
    noise = NoiseParameters(
        tuple(knots["knot_log_duration"]),
        tuple(np.log(knots["pi"] / (1 - knots["pi"]))),
        tuple(np.log(knots["concentration"])),
    )
    return noise, table
