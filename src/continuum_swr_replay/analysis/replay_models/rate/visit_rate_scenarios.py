"""Planted scenarios of the visit rate series' step B2, as pure functions of the rows.

Each scenario maps one session's rows of the model (``visit_rate.model_rows``:
the clocks, ``exposure``, ``reward_this_visit``) to the expected count of each
bin, and gives the planted value of B2's reward coefficient under it. A
scenario draws nothing and fits nothing: a simulation draws the counts from
the expected ones and runs the real fit.

In every scenario but the rate table, the log rate of a bin is ``b0 + f_s(s)
+ f_u(u) + g(s) * rew``: the planted clock curves (:class:`PlantedClocks`),
and the effect ``g`` of ``rew`` (this visit's reward, from its pump onset),
which may change with time since arrival. ``b0`` is set so that the session's
expected total is ``total`` (when given; else ``b0 = 0``).

The truth
---------
The planted value is the truth of B2 (``visit_rate.MODELS["B2"]``:
``session + s(t_arr) + rew``), whose one simple coefficient is ``rew``
(:data:`ESTIMAND`). B2 fits ONE arrival curve for both values of ``rew`` and
no leaving curve, so where ``g`` changes with time the shared curve absorbs
the part of the effect that the coefficient cannot hold, and a planted leaving
curve is not in B2. The truth of the coefficient is the Poisson projection of
the planted expected counts onto B2's form (:func:`poisson_projection`):
``log mu = log mu_ref + a(arrival cell) + beta * rew``, fitted exactly to the
session's own expected counts, with ``mu_ref`` the exposure times the planted
rate without ``g`` and ``a`` steps on ``ARRIVAL_CELLS`` cells even on the
model's log axis ``log(t + c)`` (:func:`arrival_cell_edges`). It is a
projection onto those cell steps, not onto the model's penalized spline, so
it is not the model's own limit; that is the engine's unit target,
``planted_unit`` (``regression.simulation``). Where ``g`` is constant it is
``g``.

The rate table (:func:`rate_table_truth`) plants no curve: its truth is a
projection (see there). Given a table tabulated from real counts (as
``visit_rate_simulation`` does), its planted rate and its truth are the real
data's pooled model-free values, not a chosen truth.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .visit_rate import (
    ARRIVAL,
    AXIS_CONSTANT_S,
    CLOCK_BASES,
    EXPOSURE,
    LEAVING,
    RESPONSE,
    REWARD,
    cell_index,
)

__all__ = [
    "ARRIVAL_CELLS",
    "arrival_cell_edges",
    "ESTIMAND",
    "Planted",
    "PlantedClocks",
    "Projection",
    "RateTable",
    "constant_ratio",
    "differing_ratio",
    "fading_ratio",
    "interpolated_curve",
    "no_effect",
    "poisson_projection",
    "rate_table_from_bins",
    "rate_table_truth",
    "session_log_ratios",
]

LogCurve = Callable[[np.ndarray], np.ndarray]

#: The estimand of every scenario: B2's coefficient of ``rew``.
ESTIMAND = "rew"

#: The number of the projection's arrival cells, even on the log axis.
ARRIVAL_CELLS = 40

#: The projection's convergence: the largest log ratio of a margin's planted
#: to fitted expected events, and the sweeps allowed. One real session of
#: the 242 (chimi 20200225 08_r4, SWR rows: its omission visits all end
#: before 1.9 s after arrival) needs more than 20,000 sweeps; at 200,000 it
#: converges to the planted log ratio (measured with the earlier outcome
#: column, the last known outcome). A session that converges sooner stops
#: at the same sweep, so the limit changes no other value.
_PROJECTION_TOL = 1e-11
_PROJECTION_MAX_SWEEPS = 200_000


def interpolated_curve(x: np.ndarray, log_rate: np.ndarray) -> LogCurve:
    """A log-rate curve through points, linear between them and flat beyond.

    Parameters
    ----------
    x : np.ndarray, shape (n_points,)
        Ascending clock values (s).
    log_rate : np.ndarray, shape (n_points,)

    Returns
    -------
    callable
        Clock values -> log rate, the same shape. It can be pickled (a
        ``functools.partial`` of ``numpy.interp``), so a process pool can
        send it.
    """
    x = np.asarray(x, dtype=float)
    log_rate = np.asarray(log_rate, dtype=float)
    if x.ndim != 1 or x.shape != log_rate.shape or np.any(np.diff(x) <= 0):
        raise ValueError("x ascending, one log rate per point")
    return partial(np.interp, xp=x, fp=log_rate)


@dataclass(frozen=True)
class PlantedClocks:
    """The planted log-rate curves of the clocks.

    Attributes
    ----------
    arrival : callable
        ``f_s``, over time since arrival (s).
    leaving : callable
        ``f_u``, over time until leaving (s).
    """

    arrival: LogCurve
    leaving: LogCurve

    def log_rate(self, rows: pd.DataFrame) -> np.ndarray:
        """``f_s + f_u`` at each row, shape ``(n_rows,)``."""
        return self.arrival(rows[ARRIVAL].to_numpy(dtype=float)) + self.leaving(
            rows[LEAVING].to_numpy(dtype=float)
        )


class Planted(NamedTuple):
    """A scenario in one session.

    Attributes
    ----------
    expected : np.ndarray, shape (n_rows,)
        The expected count of each bin.
    pooled : dict of str to float
        :data:`ESTIMAND` -> its truth (module docstring).
    """

    expected: np.ndarray
    pooled: dict[str, float]


def _scaled(
    rows: pd.DataFrame, log_rate: np.ndarray, total: float | None
) -> np.ndarray:
    """``exposure * exp(log_rate)``, scaled to ``total`` when given."""
    expected = rows[EXPOSURE].to_numpy(dtype=float) * np.exp(log_rate)
    if total is not None:
        if not (total > 0 and expected.sum() > 0):
            raise ValueError("a positive total needs rows with exposure")
        expected = expected * (total / expected.sum())
    return expected


def _rewarded(rows: pd.DataFrame) -> np.ndarray:
    reward = rows[REWARD].to_numpy(dtype=float)
    if not np.isin(reward, (0.0, 1.0)).all():
        raise ValueError(f"{REWARD} must be 0 or 1 on every row")
    return reward


# --- The projection onto the shared form ---------------------------------------


def arrival_cell_edges(
    n_cells: int = ARRIVAL_CELLS, axis_constant_s: float = AXIS_CONSTANT_S
) -> np.ndarray:
    """The projection's arrival cells (s): ``n_cells`` even on the log axis
    ``log(t + c)`` over the clock's range, and one beyond it (where the
    model clamps the clock), so that a fast rise after arrival has cells."""
    lo, hi, _ = CLOCK_BASES[ARRIVAL]
    c = axis_constant_s
    edges = np.exp(np.linspace(np.log(lo + c), np.log(hi + c), n_cells + 1)) - c
    edges[0], edges[-1] = lo, hi
    return np.append(edges, np.inf)


def _cell(edges: np.ndarray, x: np.ndarray) -> np.ndarray:
    index = np.searchsorted(edges, np.asarray(x, dtype=float), side="right") - 1
    if np.any((index < 0) | (index >= edges.size - 1)):
        raise ValueError("a clock value below its range")
    return index


class Projection(NamedTuple):
    """The Poisson projection of planted expected counts onto B2's form
    (:func:`poisson_projection`).

    Attributes
    ----------
    arrival : np.ndarray, shape (n_arrival_cells,)
        The arrival adjustment of each cell; NaN in a cell without exposure.
    beta : float
        The coefficient of ``rew``.
    arrival_edges : np.ndarray
        The cells' edges (s), the last ``inf``.
    """

    arrival: np.ndarray
    beta: float
    arrival_edges: np.ndarray


def poisson_projection(
    rows: pd.DataFrame,
    expected: np.ndarray,
    reference: np.ndarray,
    *,
    arrival_cells: int = ARRIVAL_CELLS,
) -> Projection:
    """The Poisson projection of planted expected counts onto steps of the
    arrival clock and the coefficient of ``rew`` (B2's form).

    The model ``mu = reference * exp(a(arrival cell) + beta * rew)`` fitted
    to ``expected`` by maximum likelihood, by iterative proportional fitting:
    its score equations say that the fitted and planted expected events
    agree in every arrival cell and on the rows with ``rew`` 1.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's rows: the arrival clock and ``reward_this_visit``.
    expected : np.ndarray, shape (n_rows,)
        The planted expected counts.
    reference : np.ndarray, shape (n_rows,)
        The rate the steps multiply (positive where ``expected`` is).
    arrival_cells : int
        The number of cells (:func:`arrival_cell_edges`).

    Returns
    -------
    Projection

    Raises
    ------
    RuntimeError
        If the fit does not converge in the sweeps allowed.
    """
    expected = np.asarray(expected, dtype=float)
    reference = np.asarray(reference, dtype=float)
    rewarded = _rewarded(rows).astype(int)
    arrival_edges = arrival_cell_edges(arrival_cells)
    arrival_cell = _cell(arrival_edges, rows[ARRIVAL].to_numpy(dtype=float))
    groups = [(arrival_cell, arrival_edges.size - 1), (rewarded, 2)]
    planted, steps = _proportional_fit(expected, reference, groups)
    arrival = np.where(planted[0] > 0, steps[0], np.nan)
    return Projection(arrival, float(steps[1][1]), arrival_edges)


def _proportional_fit(
    expected: np.ndarray,
    reference: np.ndarray,
    groups: list[tuple[np.ndarray, int]],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Iterative proportional fitting of ``reference * exp(sum of steps)`` to
    ``expected``: one step per level of each group (codes, number of
    levels), the last group the 0/1 reward, whose level 0 is held at zero.
    Returns each group's planted expected events and its steps.

    Raises
    ------
    RuntimeError
        If the fit does not converge in the sweeps allowed.
    """
    planted = [np.bincount(g, expected, n) for g, n in groups]
    steps = [np.zeros(n) for _, n in groups]
    for _ in range(_PROJECTION_MAX_SWEEPS):
        largest = 0.0
        for k, (group, n) in enumerate(groups):
            log_fitted = np.log(reference) + sum(
                step[g] for step, (g, _) in zip(steps, groups, strict=True)
            )
            fitted = np.bincount(group, np.exp(log_fitted), n)
            update = np.zeros(n)
            has = planted[k] > 0
            update[has] = np.log(planted[k][has] / fitted[has])
            if k == len(groups) - 1:  # beta: only the rewarded level moves
                update[0] = 0.0
            steps[k] += update
            largest = max(largest, float(np.max(np.abs(update))))
        if largest < _PROJECTION_TOL:
            return planted, steps
    raise RuntimeError("the projection did not converge")


# --- The scenarios on planted curves --------------------------------------------


def _from_curves(
    rows: pd.DataFrame,
    clocks: PlantedClocks,
    effect: LogCurve,
    *,
    total: float | None,
) -> Planted:
    """The scenario ``log mu = b0 + f_s + f_u + g(s) * rew``, ``effect``
    ``g``, with its truth (module docstring)."""
    rewarded = _rewarded(rows)
    s = rows[ARRIVAL].to_numpy(dtype=float)
    g = effect(s) * rewarded
    expected = _scaled(rows, clocks.log_rate(rows) + g, total)
    reference = expected * np.exp(-g)
    coefficient = poisson_projection(rows, expected, reference).beta
    return Planted(expected, {ESTIMAND: coefficient})


def no_effect(
    rows: pd.DataFrame,
    clocks: PlantedClocks,
    *,
    total: float | None = None,
) -> Planted:
    """No reward effect: the clocks only (with a flat leaving curve the
    planted coefficient is 0)."""
    return constant_ratio(rows, clocks, log_ratio=0.0, total=total)


def constant_ratio(
    rows: pd.DataFrame,
    clocks: PlantedClocks,
    *,
    log_ratio: float,
    total: float | None = None,
) -> Planted:
    """A constant rate ratio on the rows with ``rew`` 1, ``g = log_ratio``:
    with a flat leaving curve the truth is ``log_ratio``."""

    def effect(x: np.ndarray) -> np.ndarray:
        return np.full(np.shape(x), float(log_ratio))

    return _from_curves(rows, clocks, effect, total=total)


def fading_ratio(
    rows: pd.DataFrame,
    clocks: PlantedClocks,
    *,
    log_ratio: float,
    fade_start_s: float,
    fade_end_s: float,
    total: float | None = None,
) -> Planted:
    """A ratio that fades with time since arrival: ``g(s) = log_ratio`` up to
    ``fade_start_s``, falling linearly to 0 at ``fade_end_s``, 0 after.

    The truth: the projection's coefficient (module docstring), from which
    the shared arrival curve keeps the fading part of the effect.
    """
    if not fade_end_s > fade_start_s:
        raise ValueError("the fade ends after it starts")

    def effect(s: np.ndarray) -> np.ndarray:
        return log_ratio * np.clip(
            (fade_end_s - np.asarray(s)) / (fade_end_s - fade_start_s), 0.0, 1.0
        )

    return _from_curves(rows, clocks, effect, total=total)


def session_log_ratios(
    sessions: pd.DataFrame,
    *,
    mean: float,
    animal_sd: float,
    session_sd: float,
    seed: int,
) -> dict[tuple[str, str, str], float]:
    """Per-session log ratios that differ between sessions and animals:
    ``mean + a_animal + e_session``, ``a ~ N(0, animal_sd^2)`` and ``e ~ N(0,
    session_sd^2)``, one draw (``numpy.random.default_rng(seed)``: the animals
    in sorted order, then the sessions in sorted order).

    Parameters
    ----------
    sessions : pd.DataFrame
        The session columns, one row per session.
    mean : float
        The log ratio's mean over animals and sessions.
    animal_sd : float
        The SD of each animal's term.
    session_sd : float
        The SD of each session's term (within its animal).
    seed : int
        The seed of the one draw.

    Returns
    -------
    dict of (animal, session_date, epoch) to float
    """
    keys = sorted(
        set(sessions[list(SESSION_COLUMNS)].astype(str).itertuples(index=False))
    )
    rng = np.random.default_rng(seed)
    animals = sorted({key[0] for key in keys})
    animal_term = dict(
        zip(animals, rng.normal(0.0, animal_sd, len(animals)), strict=True)
    )
    session_term = rng.normal(0.0, session_sd, len(keys))
    return {
        tuple(key): float(mean + animal_term[key[0]] + e)
        for key, e in zip(keys, session_term, strict=True)
    }


def differing_ratio(
    rows: pd.DataFrame,
    clocks: PlantedClocks,
    *,
    log_ratios: Mapping[tuple[str, str, str], float],
    total: float | None = None,
) -> Planted:
    """An effect that differs between sessions and animals: the session's own
    constant log ratio (:func:`session_log_ratios`), its planted
    coefficient."""
    keys = set(rows[list(SESSION_COLUMNS)].astype(str).itertuples(index=False))
    if len(keys) != 1:
        raise ValueError(f"the rows of one session, not {len(keys)}")
    return constant_ratio(
        rows,
        clocks,
        log_ratio=log_ratios[tuple(keys.pop())],
        total=total,
    )


# --- The rate table --------------------------------------------------------------


@dataclass(frozen=True)
class RateTable:
    """Events per at-risk second by outcome and the two clocks.

    Attributes
    ----------
    rates : np.ndarray, shape (2, n_arrival, n_leaving)
        Index 0 for the rows with ``rew`` 0, 1 for those with ``rew`` 1.
    arrival_edges, leaving_edges : np.ndarray
        Ascending cell edges (s), shape ``(n_arrival + 1,)`` and
        ``(n_leaving + 1,)``; the last edge may be ``inf``. A cell is
        ``[edges[i], edges[i + 1])``.
    """

    rates: np.ndarray
    arrival_edges: np.ndarray
    leaving_edges: np.ndarray

    def cells(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Each row's (outcome, arrival cell, leaving cell)."""
        out = []
        for column, edges in (
            (ARRIVAL, self.arrival_edges),
            (LEAVING, self.leaving_edges),
        ):
            value = rows[column].to_numpy(dtype=float)
            out.append(cell_index(value, edges, name=column, beyond="refuse"))
        return _rewarded(rows).astype(int), out[0], out[1]


def rate_table_from_bins(
    bins: pd.DataFrame,
    arrival_edges: np.ndarray,
    leaving_edges: np.ndarray,
    *,
    shrink_s: float,
    floor: float,
) -> RateTable:
    """A rate table from bins: each cell's events per at-risk second, shrunk
    toward its outcome and arrival cell's rate over the leaving cells with
    weight ``t / (t + shrink_s)`` on its own rate (``t`` its at-risk
    seconds), then floored at ``floor``.

    Parameters
    ----------
    bins : pd.DataFrame
        The clocks, ``exposure``, ``count`` and ``reward_this_visit``.
    arrival_edges, leaving_edges : np.ndarray
        As :class:`RateTable`.
    shrink_s, floor : float

    Returns
    -------
    RateTable
    """
    arrival_edges = np.asarray(arrival_edges, dtype=float)
    leaving_edges = np.asarray(leaving_edges, dtype=float)
    table = RateTable(np.empty(0), arrival_edges, leaving_edges)
    shape = (2, arrival_edges.size - 1, leaving_edges.size - 1)
    flat = np.ravel_multi_index(table.cells(bins), shape)
    n_cells = int(np.prod(shape))
    n = np.bincount(flat, bins[RESPONSE].to_numpy(dtype=float), n_cells).reshape(shape)
    t = np.bincount(flat, bins[EXPOSURE].to_numpy(dtype=float), n_cells).reshape(shape)
    margin_t = t.sum(axis=2, keepdims=True)
    margin = np.divide(
        n.sum(axis=2, keepdims=True),
        margin_t,
        out=np.zeros_like(margin_t),
        where=margin_t > 0,
    )
    own = np.divide(n, t, out=np.zeros_like(n), where=t > 0)
    weight = t / (t + shrink_s)
    rates = np.maximum(weight * own + (1.0 - weight) * margin, floor)
    return RateTable(rates, arrival_edges, leaving_edges)


def rate_table_truth(
    rows: pd.DataFrame,
    table: RateTable,
    *,
    total: float | None = None,
    arrival_cells: int = ARRIVAL_CELLS,
) -> Planted:
    """A truth taken from a table of rates by ``rew`` and both clocks.

    Each bin's planted rate is its cell's (scaled to ``total`` when given).
    The table plants no curve and no coefficient; the truth is the Poisson
    projection of the planted expected counts on the session's own rows onto
    B2's form (:func:`poisson_projection`, reference the exposure, cells of
    ``arrival_cells`` cells); the coefficient is ``beta``.

    The truth is only as chosen as the table. ``visit_rate_simulation``
    tabulates the REAL counts (``rate_table_from_bins`` on the real rows), so
    there the planted rate is the real data's, and the truth is an
    unpenalized Poisson projection of the model's form onto it: in substance
    the real data's pooled model-free value. It is not a result of the
    simulation and is not to be quoted as one.
    """
    outcome, arrival_cell, leaving_cell = table.cells(rows)
    expected = _scaled(
        rows, np.log(table.rates[outcome, arrival_cell, leaving_cell]), total
    )
    reference = rows[EXPOSURE].to_numpy(dtype=float)
    pooled = poisson_projection(rows, expected, reference, arrival_cells=arrival_cells)
    return Planted(expected, {ESTIMAND: pooled.beta})
