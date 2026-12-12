"""What is read from one fit of the mPFC series (a ``fit.DayFit``).

Per cell: each kernel's curve (:func:`kernel_curves`), the difference of two
kernels (:func:`kernel_difference_curves`), the own history's curve
(:func:`own_history_curves`) and the clocks' curves (:func:`clock_curves`),
each with its pointwise and simultaneous bands; and the simple coefficients
with their standard errors (:func:`simple_values`). Every table's rows carry
the fit's key columns (:func:`fit_key`). The readings over cells, days and
animals are in ``summaries``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

from continuum_swr_replay.analysis.regression import newton
from continuum_swr_replay.analysis.regression.bands import BAND_LEVEL
from continuum_swr_replay.analysis.regression.terms import term_name

from .. import series_form as sf
from ..series_readings import DRAWN_END, band_over, drawn_range, settings_id
from . import rows as mr
from .design import DayDesign, PreparedDay, place_arms
from .fit import DayFit
from .models import (
    ARRIVAL_KEY,
    KERNEL_GRID_S,
    KIND,
    LEAVING_KEY,
    OWN_AXIS_CONSTANT_S,
    OWN_GRID_S,
    OWN_KEY,
    REWARD_EFFECT_KEY,
    REWARD_KEY,
    SHARE_LABELS,
    SHARE_WEIGHTS,
    TERMS,
    WELL_COLUMNS,
    WELL_KEY,
    WELLS,
    KernelTerm,
    OwnHistoryTerm,
    PlaceTerm,
    kernel_basis,
    kernel_key,
    own_basis,
    place_contrast,
    place_key,
)

__all__ = [
    "clock_curves",
    "fit_key",
    "kernel_curves",
    "kernel_difference_curves",
    "own_history_curves",
    "simple_values",
]

# --- The readings of one fit -------------------------------------------------------------


def fit_key(fit: DayFit, b: int | None = None) -> dict:
    """The key columns of a fit's table rows: the day (``epoch`` empty,
    ``fit_by`` ``"day"``), the cell id of position ``b`` (none when None),
    ``kind``, ``model`` and ``settings`` (``series_readings.settings_id``)."""
    out: dict = {
        "animal": fit.day[0],
        "session_date": fit.day[1],
        "epoch": "",
        "fit_by": "day",
    }
    if b is not None:
        out[mr.CELL] = int(fit.cell_ids[b])
    return out | {
        "kind": KIND,
        "model": fit.model.name,
        "settings": settings_id(fit.settings),
    }


def _penalty_of(fit: DayFit, name: str, b: int) -> dict:
    """The penalty columns of cell position ``b``'s rows of a curve: how its
    block was set, the cell's log penalty, ``at_boundary`` and
    ``in_null_space`` (the curve shrunk to its limit: a flat kernel)."""
    if name not in fit.design.block_names:
        return {
            "penalty_set": "",
            "log_penalty": np.nan,
            "at_boundary": None,
            "in_null_space": None,
        }
    j = fit.design.block_names.index(name)
    return {
        "penalty_set": fit.penalty_set[j],
        "log_penalty": float(fit.rho[b, j]),
        "at_boundary": bool(fit.at_boundary[b, j]),
        "in_null_space": bool(fit.in_null_space[b, j]),
    }


#: The pointwise band's normal quantile, at the simultaneous band's level.
_POINTWISE_Z = float(norm.ppf(0.5 + BAND_LEVEL / 2))


def _curve_table(
    fit: DayFit,
    C: np.ndarray | None,
    grid: np.ndarray,
    point: str,
    term: str,
    key: str,
    seed: int,
    extra: Mapping[str, object] | None = None,
    block_name: str | None = None,
    left_out: str = "",
    keys: Sequence[str] = (),
    clock: str | None = None,
) -> pd.DataFrame:
    """One row per cell and grid point of ``C @ beta`` with its pointwise
    and simultaneous bands (``series_readings.band_over``), or NaN and the
    reason (``why_no_value``): the rate readings' columns. ``C`` None: the
    curve is left out of the day's design, for the reason ``left_out``.
    ``keys``: the terms the curve reads (``(key,)`` when empty); a cell
    whose fit lacks one of them (:meth:`DayFit.why_term_no_value`) has NaN
    and that reason.

    Given ``clock`` (a visit clock's column), ``grid`` is in seconds on that
    clock and the simultaneous band is simultaneous over the points of the
    clock's drawn range only (``series_readings.drawn_range``, the rule of
    ``series_readings.unit_curve_rows``). The table then has
    ``series_readings.DRAWN_END``, the range's end.

    Raises
    ------
    ValueError
        If no point of ``grid`` lies in the clock's drawn range.
    """
    drawn_end, inside = drawn_range(clock, grid)
    n, g = fit.cell_ids.size, grid.size
    estimate, se, low, high = (np.full((n, g), np.nan) for _ in range(4))
    critical = np.full(n, np.nan)
    cells, whys = [], []
    for b in range(n):
        if C is None:
            why = sf.no_value(sf.TERM_LEFT_OUT, f"{key}: {left_out}")
        elif fit.status[b] != newton.CONVERGED:
            why = fit.why_no_value(b)
        elif fit.why_term_no_value(b, keys or (key,)):
            why = fit.why_term_no_value(b, keys or (key,))
        else:
            estimate[b], se[b], low[b], high[b], critical[b] = band_over(
                C, fit.beta[b], fit.covariance[b], inside, seed
            )
            why = ""
        whys.append(why)
        cells.append(
            {
                **fit_key(fit, b),
                "term": term,
                **(extra or {}),
                **_penalty_of(fit, block_name or term, b),
            }
        )
    if not n or not g:
        return pd.DataFrame([])
    out = pd.DataFrame(cells).loc[np.repeat(np.arange(n), g)].reset_index(drop=True)
    out[point] = np.tile(np.asarray(grid, dtype=float), n)
    out["estimate"] = estimate.ravel()
    out["se"] = se.ravel()
    out["low"] = low.ravel()
    out["high"] = high.ravel()
    out["pointwise_low"] = (estimate - _POINTWISE_Z * se).ravel()
    out["pointwise_high"] = (estimate + _POINTWISE_Z * se).ravel()
    out["critical"] = np.repeat(critical, g)
    why = np.repeat(np.array(whys, dtype=object), g)
    why[(why == "") & ~np.isfinite(estimate.ravel())] = sf.no_value(sf.VALUE_NOT_FINITE)
    out["why_no_value"] = why
    if drawn_end is not None:
        out[DRAWN_END] = drawn_end
    return out


def _kernel_rows(design: DayDesign, key: str, grid: np.ndarray) -> np.ndarray | None:
    """The rows of the coefficient vector giving a kernel at the lags
    ``grid`` (s), shape ``(n_points, P)``; None when the kernel is left out.
    The coefficients are in the basis of the design's kernel constraint
    (``DayDesign.kernel_constraint``; the computed one for a design made
    before it was recorded)."""
    if key not in design.term_columns:
        return None
    basis, Z, _ = kernel_basis(design.kernel_constraint)
    out = np.zeros((grid.size, design.n_columns))
    out[:, design.term_columns[key]] = basis.design(grid) @ Z
    return out


def _kernels_of(fit: DayFit) -> list[tuple[str, KernelTerm]]:
    return [
        (key, piece)
        for key in fit.model.terms
        for piece in TERMS[key].build(fit.settings)
        if isinstance(piece, KernelTerm)
    ]


def _place_rows(
    design: DayDesign, term: PlaceTerm, weight: str, grid: np.ndarray
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """The rows of the coefficient vector giving, at the lags ``grid``, arm
    ``weight``'s difference curve ``d_a`` of a place-difference term and the
    response to an event wholly on that arm, ``g + d_a`` (``g`` the kind's
    kernel), each shape ``(n_points, P)``. ``d_a`` is None for an arm not in
    the term (its response is ``g``) and when the term is left out; the
    response is None when the kind's kernel or the term is left out."""
    arms = place_arms(design, term)
    g = _kernel_rows(design, kernel_key(term.event_set), grid)
    if not arms:
        return None, None
    d = None
    if weight in arms:
        basis, Z, _ = kernel_basis(design.kernel_constraint)
        BZ = basis.design(grid) @ Z
        K = BZ.shape[1]
        C = place_contrast(len(arms))
        i = arms.index(weight)
        cols = design.term_columns[place_key(term.event_set)]
        d = np.zeros((grid.size, design.n_columns))
        for j in range(len(arms) - 1):
            d[:, cols[j * K : (j + 1) * K]] = C[i, j] * BZ
    response = None if g is None else (g if d is None else g + d)
    return d, response


def _places_of(fit: DayFit) -> list[tuple[str, PlaceTerm]]:
    return [
        (key, piece)
        for key in fit.model.terms
        for piece in TERMS[key].build(fit.settings)
        if isinstance(piece, PlaceTerm)
    ]


def _place_reasons(design: DayDesign, term: PlaceTerm, weight: str) -> tuple[str, str]:
    """Why arm ``weight``'s difference ``d_a`` and its response ``g + d_a``
    of a place-difference term may have no value (``""`` when nothing is
    left out): an arm not in the term has no difference; the response is
    left out with the kind's kernel or the term."""
    arms = place_arms(design, term)
    if arms and weight not in arms:
        why_d = (
            f"{weight} is not in the term: it failed the support rule and "
            "takes the kind's kernel"
        )
    else:
        why_d = design.left_out.get(term.name, "")
    why_response = "; ".join(
        f"{n}: {design.left_out[n]}"
        for n in (KernelTerm(term.event_set).name, term.name)
        if n in design.left_out
    )
    return why_d, why_response


def kernel_curves(fit: DayFit, *, seed: int = 0) -> pd.DataFrame:
    """Each kernel of the fit, per cell, on :data:`KERNEL_GRID_S` (``lag_s``,
    from the event's start) with its pointwise and simultaneous bands.

    The value at a lag is the log rate ratio of a row with one event of the
    set at that lag against a row with none within the half-width; for a
    weighted kernel, the change of that ratio per unit of the weight. A
    kernel left out of the day's design has NaN and ``term left out``.

    For a place-difference term (``models.PlaceTerm``), two curves per arm
    (``weight`` the arm's share weight, ``place`` its plain name,
    ``models.SHARE_LABELS``: ``"arm 3 (leaf arm, well 3)"``; ``""`` for every
    other kernel): the arm's difference ``d_a`` (term ``d(<set>:arm_<a>)``),
    and the response to an event wholly on the arm, ``g + d_a`` (term
    ``k(<set>:arm_<a>)``), its band from the fit's covariance of the kind's
    kernel ``g`` and the term. An arm left out of the term by the support
    rule has no difference (NaN, with the reason) and its response is ``g``.
    """
    tables = []
    for key, piece in _kernels_of(fit):
        C = _kernel_rows(fit.design, key, KERNEL_GRID_S)
        tables.append(
            _curve_table(
                fit,
                C,
                KERNEL_GRID_S,
                "lag_s",
                piece.name,
                key,
                seed,
                {
                    "event_set": piece.event_set,
                    "weight": piece.weight or "",
                    "place": "",
                },
                left_out=fit.design.left_out.get(piece.name, ""),
            )
        )
    design = fit.design
    for key, piece in _places_of(fit):
        g_key = kernel_key(piece.event_set)
        arms = place_arms(design, piece)
        for w in SHARE_WEIGHTS:
            d, response = _place_rows(design, piece, w, KERNEL_GRID_S)
            extra = {
                "event_set": piece.event_set,
                "weight": w,
                "place": SHARE_LABELS[w],
            }
            why_d, why_response = _place_reasons(design, piece, w)
            tables.append(
                _curve_table(
                    fit,
                    d,
                    KERNEL_GRID_S,
                    "lag_s",
                    piece.arm_name(w),
                    key,
                    seed,
                    extra,
                    block_name=piece.name,
                    left_out=why_d,
                )
            )
            tables.append(
                _curve_table(
                    fit,
                    response,
                    KERNEL_GRID_S,
                    "lag_s",
                    piece.response_name(w),
                    f"{g_key} + {key}",
                    seed,
                    extra,
                    block_name="",
                    left_out=why_response,
                    keys=(g_key, key) if w in arms else (g_key,),
                )
            )
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def kernel_difference_curves(
    fit: DayFit,
    first: str = "E_swr",
    second: str = "E_noswr",
    *,
    seed: int = 0,
) -> pd.DataFrame:
    """The difference of two unweighted kernels of one fit (``first`` less
    ``second``; SWR less No SWR by default), per cell on
    :data:`KERNEL_GRID_S`, with its bands from the fit's joint covariance.

    Raises
    ------
    ValueError
        If the model does not have both kernels.
    """
    a, b = kernel_key(first), kernel_key(second)
    if a not in fit.model.terms or b not in fit.model.terms:
        raise ValueError(f"{fit.model.name} does not have both {a} and {b}")
    Ca = _kernel_rows(fit.design, a, KERNEL_GRID_S)
    Cb = _kernel_rows(fit.design, b, KERNEL_GRID_S)
    name = f"{KernelTerm(first).name} - {KernelTerm(second).name}"
    if Ca is None or Cb is None:
        left = "; ".join(
            f"{k}: {fit.design.left_out[k]}"
            for k in (KernelTerm(first).name, KernelTerm(second).name)
            if k in fit.design.left_out
        )
        return _curve_table(
            fit, None, KERNEL_GRID_S, "lag_s", name, f"{a} - {b}", seed, left_out=left
        )
    return _curve_table(
        fit,
        Ca - Cb,
        KERNEL_GRID_S,
        "lag_s",
        name,
        f"{a} - {b}",
        seed,
        block_name="",
        keys=(a, b),
    )


def own_history_curves(fit: DayFit, *, seed: int = 0) -> pd.DataFrame:
    """The own-history curve per cell on :data:`OWN_GRID_S` (``lag_s``, from
    an earlier spike's row to the row), with its bands: the log rate ratio of
    a row with one earlier spike of the cell at that lag against a row with
    none within :data:`OWN_MAX_LAG_S`.

    Raises
    ------
    ValueError
        If the model has no own history.
    """
    if OWN_KEY not in fit.model.terms:
        raise ValueError(f"{fit.model.name} has no own history")
    # the coefficients are in the basis of the design's own constraint
    basis, Z, _ = own_basis()
    if fit.design.own_constraint is not None:
        Z = fit.design.own_constraint
    C = np.zeros((OWN_GRID_S.size, fit.design.n_columns))
    C[:, fit.design.term_columns[OWN_KEY]] = (
        basis.design(np.log(OWN_GRID_S + OWN_AXIS_CONSTANT_S)) @ Z
    )
    return _curve_table(
        fit, C, OWN_GRID_S, "lag_s", OwnHistoryTerm().name, OWN_KEY, seed
    )


def _smooth_rows(design: DayDesign, name: str, x: np.ndarray) -> np.ndarray:
    """The rows of the coefficient vector giving the base smooth ``name`` at
    ``x`` (on its own axis), shape ``(n_points, P)``; in the eigenbasis of
    its penalty when the design's columns are (:attr:`DayDesign.rotations`)."""
    pooled = design.pooled
    designed = pooled.by_name[name]
    frame = pd.DataFrame(0.0, index=np.arange(x.size), columns=list(pooled.columns))
    frame[designed.covariate] = x
    if designed.level is not None:
        frame[designed.level[0]] = designed.level[1]
    values = pooled.build(frame).X[:, designed.columns]
    cols = np.array(
        [design.coef_names.index(pooled.coef_names[j]) for j in designed.columns]
    )
    if name in design.rotations:
        rotated, V = design.rotations[name]
        if not np.array_equal(rotated, cols):
            raise ValueError(f"the rotation of {name} is not on its columns")
        values = values @ V
    out = np.zeros((x.size, design.n_columns))
    out[:, cols] = values
    return out


#: The counts a clock curve's points carry: the day's rows in the point's
#: cell, in each reward state (:func:`clock_row_counts`). They are the
#: day's, the same for every unit, unlike the ``rows`` of a residual curve
#: (``checks``), which are each unit's own.
CLOCK_COUNT_COLUMNS: tuple[str, ...] = tuple(f"rows_{state}" for state in sf.STATES)


def clock_row_counts(prepared: PreparedDay, clock: str) -> pd.DataFrame:
    """The day's rows in each cell of a clock's grid, by the visit's state.

    Parameters
    ----------
    prepared : PreparedDay
        The day (its rows carry the clock's column and the state's columns).
    clock : str
        ``series_form.ARRIVAL`` or ``LEAVING``.

    Returns
    -------
    pd.DataFrame
        One row per point of ``series_form.clock_cells(clock, settings)``:
        ``point`` (s) and ``rows_<state>`` for each of ``series_form.STATES``,
        the rows whose clock lies in the point's cell (the last cell also
        holds the rows beyond the range, ``series_form.grid_cells``). The
        columns are count columns of the shared curve tables
        (``series_readings.COUNT_COLUMNS``): the readings over the days sum
        them and read from them which days have data at or past a point.
    """
    points, edges = sf.clock_cells(clock, prepared.settings)
    rows = prepared.rows
    codes, _ = sf.grid_cells(rows[clock].to_numpy(dtype=float), edges, points, {})
    states = sf.state_index(rows)
    out = {"point": np.asarray(points, dtype=float)}
    for s, column in enumerate(CLOCK_COUNT_COLUMNS):
        out[column] = np.bincount(
            codes[(states == s) & (codes >= 0)], minlength=points.size
        ).astype(float)
    return pd.DataFrame(out)


def clock_curves(
    fit: DayFit, *, seed: int = 0, prepared: PreparedDay | None = None
) -> pd.DataFrame:
    """The base's curves over time per cell, with their bands: the arrival
    curve and the leaving curve (``point`` s on each clock's grid,
    ``series_form.clock_grid``; ``axis`` the clock), and the reward effect
    (``rew`` plus its curve) over time since arrival. A curve the model lacks
    is not read; one left out of the day's design has NaN and its reason.
    Each curve is banded inside its clock's drawn range (:func:`_curve_table`
    with ``clock``) and carries ``drawn_end_s``. Given ``prepared`` (the
    fit's day), each point also carries the day's rows in its cell by state
    (:func:`clock_row_counts`), the same for every cell of the day."""
    settings = fit.settings
    out = []
    pieces = {
        key: TERMS[key].build(settings)[0]
        for key in (ARRIVAL_KEY, LEAVING_KEY, REWARD_EFFECT_KEY)
        if key in fit.model.terms
    }
    for key, piece in pieces.items():
        clock = sf.ARRIVAL if key != LEAVING_KEY else sf.LEAVING
        grid = sf.clock_grid(clock, settings)
        name = term_name(piece, 1) if key == REWARD_EFFECT_KEY else term_name(piece)
        C = None
        if name not in fit.design.left_out:
            C = _smooth_rows(fit.design, name, settings.axis(grid))
            if key == REWARD_EFFECT_KEY:
                if sf.REWARD in fit.design.coef_names:
                    C[:, fit.design.coef_names.index(sf.REWARD)] += 1.0
                else:
                    C = None
        label = "reward_effect" if key == REWARD_EFFECT_KEY else name
        left = fit.design.left_out.get(name) or fit.design.left_out.get(sf.REWARD, "")
        table = _curve_table(
            fit,
            C,
            grid,
            "point",
            label,
            key,
            seed,
            {"axis": clock},
            block_name=name,
            left_out=left,
            clock=clock,
        )
        if prepared is not None and len(table):
            table = table.merge(
                clock_row_counts(prepared, clock),
                on="point",
                how="left",
                validate="many_to_one",
            )
        out.append(table)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


#: The value estimands: ``rew`` and each well's level, read as the rate
#: series reads them (the level less the mean of the day's wells with a
#: level).
WELL_LEVEL_ESTIMANDS: dict[int, str] = {w: f"well_level_{w}" for w in WELLS}


def simple_values(fit: DayFit) -> pd.DataFrame:
    """The simple coefficients per cell, with standard errors: ``rew`` (per
    raw unit, a 0/1 column) and each well's level as the well's deviation
    from the mean of the day's wells with a level (``well_level_<w>``). A
    value that cannot exist has NaN and its reason."""
    d = fit.design
    rows = []
    contrasts: dict[str, np.ndarray | str] = {}
    if REWARD_KEY in fit.model.terms:
        if sf.REWARD in d.coef_names:
            c = np.zeros(d.n_columns)
            c[d.coef_names.index(sf.REWARD)] = 1.0
            contrasts[sf.REWARD] = c
        else:
            contrasts[sf.REWARD] = sf.no_value(
                sf.TERM_LEFT_OUT, f"{REWARD_KEY}: {d.left_out.get(sf.REWARD, '')}"
            )
    if WELL_KEY in fit.model.terms:
        present = [w for w in WELLS if WELL_COLUMNS[w] in d.coef_names]
        for w, estimand in WELL_LEVEL_ESTIMANDS.items():
            if w not in present or len(present) < 2:
                reason = d.left_out.get(
                    WELL_COLUMNS[w], "fewer than two wells with a level"
                )
                contrasts[estimand] = sf.no_value(
                    sf.COEFFICIENT_LEFT_OUT, f"{reason}: {WELL_COLUMNS[w]}"
                )
                continue
            c = np.zeros(d.n_columns)
            for v in present:
                c[d.coef_names.index(WELL_COLUMNS[v])] -= 1.0 / len(present)
            c[d.coef_names.index(WELL_COLUMNS[w])] += 1.0
            contrasts[estimand] = c
    key_of = {
        estimand: REWARD_KEY if estimand == sf.REWARD else WELL_KEY
        for estimand in contrasts
    }
    for b in range(fit.cell_ids.size):
        for estimand, c in contrasts.items():
            estimate = se = np.nan
            if isinstance(c, str):
                why = c
            elif fit.status[b] != newton.CONVERGED:
                why = fit.why_no_value(b)
            elif fit.why_term_no_value(b, (key_of[estimand],)):
                why = fit.why_term_no_value(b, (key_of[estimand],))
            else:
                # the contrast on the columns it uses: a coefficient out of
                # the cell's fit elsewhere (a silent epoch's baseline, NaN)
                # does not reach it
                used = np.flatnonzero(c)
                beta = fit.beta[b, used]
                cov = fit.covariance[b][np.ix_(used, used)]
                if np.isfinite(beta).all() and np.isfinite(cov).all():
                    estimate = float(c[used] @ beta)
                    se = float(np.sqrt(c[used] @ cov @ c[used]))
                    why = ""
                else:
                    why = sf.no_value(
                        sf.COEFFICIENT_LEFT_OUT,
                        ", ".join(
                            d.coef_names[j] for j in used[~np.isfinite(beta)].tolist()
                        )
                        or "a covariance entry not finite",
                    )
            rows.append(
                {
                    **fit_key(fit, b),
                    "estimand_id": estimand,
                    "scale": "raw",
                    "estimate": estimate,
                    "se": se,
                    "why_no_value": why,
                }
            )
    return pd.DataFrame(rows)
