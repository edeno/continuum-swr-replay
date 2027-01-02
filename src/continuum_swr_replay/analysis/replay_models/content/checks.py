"""The goodness-of-fit checks of a fitted model of the content series.

A content model (``models``) gives each row (an event and one of its
arms) a predicted share ``p``: the softmax of the unit's linear predictor over
the event's arms in the fit. Its likelihood assumes one draw per event and
independent events (``models``, "THE LIKELIHOOD'S ASSUMPTION"). These
checks compare the observed shares ``y`` with ``p`` without resting on that
assumption, in the rate checks' form (``rate.checks``): each gives a
table with its statistic, its counts and, where one exists, a reference band;
nothing is judged and nothing is dropped silently (a cell or a pair with no
value has ``why_no_value``).

THE ROWS (:func:`fitted_rows`): for each unit with a kept fit, the rows the
fit used, rebuilt from the cohort as the fit made them (``unit_rows``; a
missing value the design reads, a dropped level's rows (an arm copy, a role's
day copy) and an event with no share left on its kept rows are taken out, and
the count must be the record's), with ``p``, the residual ``r = y - p`` and
the raw covariates of the cohort (before the unit step). A session of the
unit with no row in the fit (every event of it lost its rows) is skipped and
counted (``n_sessions_without_fitted_rows``, ``n_events_without_fitted_rows``
in the units table); a unit with no row in the fit at all is not checked, and
says why.

THE VISIT-CLUSTERED STANDARD ERROR (:func:`clustered_ratio`), used by every
check that has one. For a statistic that is a ratio of sums over items
(rows, events or pairs), ``R = sum(a) / sum(b)``, with the items grouped in
visits ``v = 1..V`` (``A_v``, ``B_v`` the visit's sums)::

    se(R) = sqrt(V / (V - 1) * sum_v (A_v - R * B_v) ** 2) / sum(b)

the linearized (sandwich) variance with the visits as the independent units.
It does not rest on the one-draw assumption, nor on independence of the
events of one visit or the arms of one event; it rests on independent visits
and on enough of them (NaN below two).

The checks:

1. :func:`cell_differences` along the axes of :func:`residual_axes`: per
   cell, on the rows the axis applies to, the mean observed share, the mean
   predicted share, their difference ``D = sum(r) / N`` and ``D / se(D)``
   (``a = r``, ``b = 1`` per row), with the band +/- 1.96 and ``in_model``.
2. :func:`calibration`: the same over every row of the unit in cells of
   ``p`` (:data:`CALIBRATION_EDGES`), and the weighted mean absolute gap
   ``sum_c N_c |D_c| / sum_c N_c``.
3. :func:`dispersion`: the Pearson statistic per event against its one-draw
   expectation (function docstring).
4. :func:`event_dependence`: successive events of one visit, against pairs
   of events of different visits of the same session at the same well.
5. :func:`arm_dependence`: the residual correlation between arms against
   the one implied by one draw, by the arms' relation on the track.
6. The influence of each well visit on the fit (``visit_influence``): its
   one-step leave-one-visit-out change, leverage and distance, and each
   term's shift in standard errors.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.likelihoods import (
    GroupedSoftmax,
    softmax_by_group,
)
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.regression.support import Removed
from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    LEAF_ARMS,
    TRACK_SEGMENT_TO_PATCH,
    TRUNK_ARMS,
    WELL_ARMS,
)
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

from .. import content_cohort as cc
from .. import declared_tests as dt
from .. import observed_cells, visit_covariates
from .. import series_form as sf
from .. import visit_influence as vi
from . import design as content_design
from . import fit as content_fit
from . import models as content_models

__all__ = [
    "CALIBRATION_EDGES",
    "DEPENDENCE_LAGS",
    "EVENT",
    "LENGTH_EDGES",
    "PAIR_CLASSES",
    "PREDICTED",
    "RESIDUAL",
    "SUCCESSIVE_CELLS",
    "SUCCESSIVE_DRAWN_END_S",
    "VISIT_KEY",
    "CellAxis",
    "ContentChecks",
    "arm_dependence",
    "calibration",
    "cell_differences",
    "clustered_ratio",
    "content_checks",
    "dispersion",
    "event_dependence",
    "fitted_rows",
    "pair_class",
    "residual_axes",
    "successive_cells_beside_chance",
    "successive_overlap",
    "successive_overlap_chance",
    "summarize_successive_overlap",
]

#: The predicted share of a row and its residual ``y - p``.
PREDICTED = "predicted_share"
RESIDUAL = "residual"
#: A row's event and visit, unique in the unit (session and id together).
EVENT = "_event"
VISIT_KEY = "_visit"
#: The event's well (the arm of its current row, before any row is dropped).
WELL = "_well"

#: The cells of the predicted share (more near 0 and 1).
CALIBRATION_EDGES: tuple[float, ...] = (
    0.0,
    0.01,
    0.02,
    0.05,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    0.95,
    0.98,
    0.99,
    1.0,
)

#: The cells of ``len`` (log duration less the cohort's median log duration).
LENGTH_EDGES: tuple[float, ...] = (-np.inf, -1.0, -0.5, 0.0, 0.5, 1.0, np.inf)

#: The lags of :func:`event_dependence` (1: the next event of the visit).
DEPENDENCE_LAGS: tuple[int, ...] = (1, 2, 3)

#: The relations of two arms on the track (:func:`pair_class`).
PAIR_CLASSES: tuple[str, ...] = (
    "same_patch_leaves",
    "leaf_own_trunk",
    "trunk_trunk",
    "different_patches",
)

_NO_ROWS = "no row in the cell"
_ONE_VISIT = "fewer than two visits"


# --- The rows ------------------------------------------------------------------------


def _dropped_levels(design, record: FitRecord, cause: str | None = None) -> list:
    """The level terms of the fit's design (its copies included) that the fit
    removed: their rows are not in the fit (``regression.sessions``); with
    ``cause`` (a ``support.Removed`` code), those removed for it."""
    left = {c for c, why in record.left_out.items() if cause in (None, why)}
    return [
        t
        for t in design.terms
        if t.kind == "level" and any(design.coef_names[j] in left for j in t.columns)
    ]


#: The columns the fitted rows add to the cohort's.
_ADDED = (WELL, PREDICTED, RESIDUAL, EVENT, VISIT_KEY)
#: Why a kept unit with no row in the fit is not checked.
_NO_FITTED_ROWS = "no fitted rows: every session's events lost their rows"


def _unit_frame(
    fit: content_fit.ContentSeriesFit,
    cohort: Mapping[SessionKey, pd.DataFrame],
    record: FitRecord,
    *,
    zero_share_rows: bool = False,
) -> tuple[pd.DataFrame, dict[str, int], np.ndarray]:
    """One kept unit's rows as the fit used them, with ``p`` and ``r``, the
    sessions skipped for having no row in the fit, and the fit's design on
    the fit's rows. ``zero_share_rows``: :func:`fitted_rows`.

    Returns
    -------
    rows : pd.DataFrame, shape (n_rows, n_columns)
        Empty, with every column, when no session has a row in the fit.
    skipped : dict
        ``n_sessions_without_fitted_rows`` and ``n_events_without_fitted_rows``
        (the cohort's events of those sessions).
    X : np.ndarray, shape (n_rows, p)
        The design of the fit's sessions (``Design.for_sessions``) on
        ``rows``, in their order.
    """
    keys = record.session_keys
    raw = {key: cohort[key] for key in keys}
    for key, rows in raw.items():
        if not (rows[cc.KIND] == fit.kind).all():
            raise ValueError(
                f"session {'/'.join(key)}: the cohort has rows of another kind "
                f"than the fit's {fit.kind!r}"
            )
    prepared, _ = content_design.unit_rows(raw, fit.spec, fit.settings)
    design = fit.design_of(record)
    full = design.for_sessions(keys)
    if tuple(full.coef_names) != tuple(record.coef_names):
        raise ValueError("the design's coefficients are not the record's")
    dropped = _dropped_levels(full, record)
    without_maximum = _dropped_levels(full, record, Removed.NO_FINITE_MAXIMUM)
    parts, designs = [], []
    skipped = {"n_sessions_without_fitted_rows": 0, "n_events_without_fitted_rows": 0}
    for key, entry in zip(keys, record.sessions, strict=True):
        eta, _, _, built = design.linear_predictor(record, prepared[key], key)
        levels = built.level_rows
        kept = ~built.missing
        for term in dropped:
            kept &= ~levels[term.level]
        source = raw[key].reset_index(drop=True)
        event = pd.factorize(source[cc.UNIT].to_numpy())[0]
        y = source[cc.RESPONSE].to_numpy(dtype=float)
        left = np.bincount(event, weights=np.where(kept, np.nan_to_num(y), 0.0))
        kept &= left[event] > 0
        if int(kept.sum()) != entry["n_rows"]:
            raise ValueError(
                f"session {'/'.join(key)}: the fit used {entry['n_rows']} rows, "
                f"{int(kept.sum())} are rebuilt here; the cohort is not the one fitted"
            )
        if not kept.any():
            skipped["n_sessions_without_fitted_rows"] += 1
            skipped["n_events_without_fitted_rows"] += int(event.max() + 1)
            continue
        well = np.full(event.max() + 1, -1)
        current = source[cc.CUR].to_numpy() == 1
        well[event[current]] = source[cc.ARM].to_numpy()[current]
        p = np.zeros(len(source))
        p[kept], _ = softmax_by_group(eta[kept], pd.factorize(event[kept])[0])
        frame = source.assign(**{WELL: well[event], PREDICTED: p, RESIDUAL: y - p})
        shown = kept
        if zero_share_rows:
            at_zero = np.zeros(len(source), dtype=bool)
            for term in without_maximum:
                at_zero |= levels[term.level]
            shown = kept | (at_zero & ~built.missing & (y == 0) & (left[event] > 0))
        parts.append(frame[shown].reset_index(drop=True))
        designs.append(built.X[kept])
    if not parts:
        columns = [*raw[keys[0]].columns, *_ADDED]
        empty = pd.DataFrame(columns=list(dict.fromkeys(columns)))
        return empty, skipped, np.empty((0, len(record.coef)))
    out = pd.concat(parts, ignore_index=True)
    out[EVENT] = pd.MultiIndex.from_frame(out[[*SESSION_COLUMNS, cc.UNIT]]).factorize()[
        0
    ]
    out[VISIT_KEY] = pd.MultiIndex.from_frame(
        out[[*SESSION_COLUMNS, cc.VISIT]]
    ).factorize()[0]
    return out, skipped, np.concatenate(designs)


def _visit_influence(
    fit: content_fit.ContentSeriesFit,
    record: FitRecord,
    rows: pd.DataFrame,
    X: np.ndarray,
    key: dict,
) -> pd.DataFrame:
    """The visit-influence table of a kept unit (``visit_influence``) on its
    fitted rows and design (:func:`_unit_frame`), the rows sorted by event
    as the grouped softmax takes them."""
    event = rows[EVENT].to_numpy()
    order = np.argsort(event, kind="stable")
    rows = rows.iloc[order].reset_index(drop=True)
    event = event[order]
    first = np.r_[True, event[1:] != event[:-1]]
    return vi.visit_influence(
        GroupedSoftmax(),
        fit.design_of(record),
        record,
        X[order],
        rows[cc.RESPONSE].to_numpy(dtype=float),
        np.unique(event, return_inverse=True)[1],
        rows,
        first.astype(float),
        key,
    )


def fitted_rows(
    fit: content_fit.ContentSeriesFit,
    cohort: Mapping[SessionKey, pd.DataFrame],
    *,
    zero_share_rows: bool = False,
) -> dict[tuple, pd.DataFrame]:
    """Each kept unit's rows with their predicted shares (module docstring).

    Parameters
    ----------
    fit : ContentSeriesFit
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame
        The rows of the fit's kind it was made from (``kind_rows``, with the
        response drawn for a simulated run).
    zero_share_rows : bool
        True: also the rows of the fit's events that left with a level that
        has no finite maximum, such as an arm with no share in any event of
        its epoch, where they hold no share, with the predicted share 0 that
        the level's likelihood approaches. Every other row's predicted share
        is the same. The fitted shares read them, so that each event has the
        arms the observed shares have; the checks read the fit's rows alone.

    Returns
    -------
    dict
        Unit key -> pd.DataFrame, shape (n_rows, n_columns): the cohort's
        columns of the rows in the fit (raw, before the unit step), with
        :data:`PREDICTED` (summing to 1 over each event's rows), :data:`RESIDUAL`,
        :data:`EVENT`, :data:`VISIT_KEY` and the event's well (a session
        without a row in the fit has none; a unit without one is empty).
        Units without a kept fit are left out.

    Raises
    ------
    ValueError
        If a session's rows are not of the fit's kind, or the rows rebuilt are
        not as many as the fit used.
    """
    return {
        record.unit_key: _unit_frame(
            fit, cohort, record, zero_share_rows=zero_share_rows
        )[0]
        for record in fit.records
        if record.kept
    }


# --- The visit-clustered standard error ------------------------------------------------


def clustered_ratio(
    a: np.ndarray, b: np.ndarray, cluster: np.ndarray
) -> tuple[float, float, int]:
    """``R = sum(a) / sum(b)`` and its visit-clustered standard error.

    ``se(R) = sqrt(V / (V - 1) * sum_v (A_v - R * B_v) ** 2) / sum(b)``, with
    ``A_v``, ``B_v`` the sums over the items of cluster ``v`` and ``V`` the
    clusters (module docstring).

    Parameters
    ----------
    a, b : np.ndarray, shape (n_items,)
    cluster : np.ndarray of int, shape (n_items,)

    Returns
    -------
    estimate : float
        NaN when ``sum(b)`` is 0.
    se : float
        NaN below two clusters.
    n_clusters : int
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    codes = pd.factorize(np.asarray(cluster))[0]
    n = int(codes.max()) + 1 if codes.size else 0
    total = b.sum()
    if not codes.size or total == 0:
        return np.nan, np.nan, n
    estimate = a.sum() / total
    if n < 2:
        return float(estimate), np.nan, n
    deviation = np.bincount(codes, weights=a - estimate * b, minlength=n)
    se = np.sqrt(n / (n - 1) * np.sum(deviation**2)) / total
    return float(estimate), float(se), n


# --- Check 1: observed against predicted share by covariate cell ------------------------


class CellAxis(NamedTuple):
    """One axis of :func:`cell_differences`.

    Attributes
    ----------
    name : str
    rows : str
        The row set it applies to (a key of ``_row_sets``).
    in_model : bool
        Whether the model has a term on this covariate.
    applies : np.ndarray of bool, shape (n_rows,)
    codes : np.ndarray of int, shape (n_rows,)
        Each row's cell, -1 for none (or where it does not apply).
    labels : list of tuple
        Cell code -> ``(label, lo, hi, point)``.
    """

    name: str
    rows: str
    in_model: bool
    applies: np.ndarray
    codes: np.ndarray
    labels: list


#: The places whose arms end in a well, each with its own axis of the trials
#: since the arm's last visit.
RECENCY_PLACES: tuple[str, ...] = (cc.REFERENCE_PLACE, "near_well", "current")


def _row_sets(rows: pd.DataFrame) -> dict[str, np.ndarray]:
    """The row sets an axis applies to: every row, each place's rows, the
    leaf rows, the visited wells of each place that has them
    (``<place>_visited``), each place's rows with ``rew`` 1
    (``rewarded_<place>``) and the rows each patch-switch curve applies to
    (``patch_switch_<place>``)."""
    place = rows[cc.PLACE].to_numpy()
    return {
        "all": np.ones(len(rows), dtype=bool),
        **{p: place == p for p in cc.PLACES},
        **{
            f"{p}_visited": (place == p) & (rows[cc.WELL_VISITED].to_numpy() == 1)
            for p in RECENCY_PLACES
        },
        "leaf": rows[cc.LEAF].to_numpy() == 1,
        **{
            f"rewarded_{p}": rows[cc.REW_X_PLACE[p]].to_numpy() == 1
            for p in cc.EFFECT_PLACES
        },
        **{
            f"patch_switch_{p}": rows[cc.PATCH_SWITCH_APPLIES[p]].to_numpy() == 1
            for p in cc.SWITCH_PLACES
        },
    }


def _axis(on, name, where, in_model, codes_labels) -> CellAxis:
    """The axis ``name`` on the row set ``on[where]``."""
    applies = on[where]
    codes, labels = codes_labels
    return CellAxis(
        name, where, bool(in_model), applies, np.where(applies, codes, -1), labels
    )


def residual_axes(
    rows: pd.DataFrame, terms: set[str], settings: sf.VisitRateSettings
) -> list[CellAxis]:
    """The axes of :func:`cell_differences` (each on its row set; ``in_model``
    from ``terms``, keys of ``models.TERMS``):

    - ``place`` (every row; the five places); ``arm`` (every row; the nine
      arms); ``well`` (the current arm's row; the six wells: the current
      well's own level, ``current:well``);
    - on each place's rows of ``content_cohort.EFFECT_PLACES``: the two clocks
      (``series_form.clock_cells``), the reward on this visit (0, 1), the
      visit index (the drift's grid), the trials since the rule change
      (``series_form.COUNT_GRID`` after the session's first real change, a
      cell for the visits before it and one for a missing count); on the
      place's rows with ``rew`` 1, the time since arrival by reward
      (``design.REWARD_AXIS``: the arrival clock's cells; in the model from
      C4 on);
    - on the far-well rows: the outcome of the arm's last earlier visit
      (omission, none, reward; the reward history's lag 1) and the number of
      earlier visits to the arm that exist among the last ten (0 to 10; the
      familiarity curve's columns summed; 0 for an arm not visited yet, whose
      level is the familiarity curve's); on the leaf rows, the value and the
      uncertainty as each leaf row's deviation within its event (what the
      model reads, ``design.within_event_deviation``) in deciles over the
      unit's leaf rows with a value, and a cell for a missing value;
    - on the visited rows of each place of :data:`RECENCY_PLACES`
      (``content_cohort.WELL_VISITED``, the rows the recency curve acts on):
      the trials since the arm's last visit (``design.RECENCY_GRID``'s cells);
      on the current patch's wells the long counts are the first visits after
      a patch switch;
    - on the rows each patch-switch curve applies to (by place and on the
      leaf arms of the patch just left): the visits since the patch switch
      (``COUNT_GRID``);
    - ``len`` (:data:`LENGTH_EDGES`) on each place's rows (no model has a
      length term: a check of what the length does), and the recording day on
      each coded place's rows (``in_model`` with the place levels: an animal's
      fit has one per day).

    Parameters
    ----------
    rows : pd.DataFrame
        One unit's rows (:func:`fitted_rows`).
    terms : set of str
    settings : VisitRateSettings

    Returns
    -------
    list of CellAxis
    """
    on = _row_sets(rows)
    out = [
        _axis(
            on,
            "place",
            "all",
            content_models.PLACE_KEY in terms,
            sf.category_cells(rows[cc.PLACE].to_numpy(), cc.PLACES),
        ),
        _axis(
            on,
            "arm",
            "all",
            content_models.ARM_SESSION_KEY in terms,
            sf.category_cells(rows[cc.ARM].to_numpy(), ALL_ARMS),
        ),
        _axis(
            on,
            "well",
            "current",
            content_models.CURRENT_WELL_KEY in terms,
            sf.category_cells(rows[cc.ARM].to_numpy(), WELL_ARMS),
        ),
    ]
    for key, column, place in content_models.CLOCK_CURVES:
        points, edges = sf.clock_cells(column, settings)
        x = rows[column].to_numpy(dtype=float)
        out.append(
            _axis(on, column, place, key in terms, sf.grid_cells(x, edges, points, {}))
        )
    points, edges = sf.clock_cells(cc.ARRIVAL, settings)
    grid, drift_edges = sf.drift_cells()
    count = rows[visit_covariates.SINCE_RULE_CHANGE].to_numpy(dtype=float)
    known = np.isfinite(count)
    after = rows[cc.AFTER_RULE_CHANGE].to_numpy(dtype=float) == 1
    count_edges = np.asarray(sf.COUNT_GRID, dtype=float)
    for place in cc.EFFECT_PLACES:
        out += [
            _axis(
                on,
                cc.REWARD,
                place,
                content_models.REW_KEYS[place] in terms,
                sf.category_cells(rows[cc.REWARD].to_numpy(dtype=float), (0.0, 1.0)),
            ),
            _axis(
                on,
                content_design.REWARD_AXIS,
                f"rewarded_{place}",
                content_models.REWARD_EFFECT_KEYS[place] in terms,
                sf.grid_cells(
                    rows[cc.ARRIVAL].to_numpy(dtype=float), edges, points, {}
                ),
            ),
            _axis(
                on,
                cc.TRIAL,
                place,
                content_models.DRIFT_KEYS[place] in terms,
                sf.grid_cells(
                    rows[cc.TRIAL].to_numpy(dtype=float), drift_edges, grid, {}
                ),
            ),
            _axis(
                on,
                visit_covariates.SINCE_RULE_CHANGE,
                place,
                content_models.RULE_CHANGE_KEYS[place] in terms,
                sf.grid_cells(
                    np.where(known & after, count, np.nan),
                    count_edges,
                    count_edges[:-1],
                    {"before_first_change": known & ~after, "missing": ~known},
                ),
            ),
        ]
    last = rows[cc.ARM_REWARD_LAGS[0]].to_numpy(dtype=float)
    names = np.select([last > 0, last < 0], ["reward", "omission"], "none")
    out.append(
        _axis(
            on,
            "last_outcome",
            cc.REFERENCE_PLACE,
            content_models.HISTORY_KEY in terms,
            sf.category_cells(names, ("omission", "none", "reward")),
        )
    )
    for key, column in content_models.BELIEF_SLOPES:
        deviation = content_design.within_event_deviation(rows, column)
        missing = on["leaf"] & rows[column].isna().to_numpy()
        out.append(
            _axis(
                on,
                f"{column}_within_event",
                "leaf",
                key in terms,
                sf.quantile_cells(
                    np.where(on["leaf"], deviation, np.nan),
                    deviation[on["leaf"] & ~missing],
                    missing,
                ),
            )
        )
    recency_points, recency_edges = content_design.recency_grid_cells()
    trials = np.exp(rows[cc.SINCE_VISIT].to_numpy(dtype=float))
    for place in RECENCY_PLACES:
        visited = on[f"{place}_visited"]
        out.append(
            _axis(
                on,
                "trials_since_last_visit",
                f"{place}_visited",
                content_models.RECENCY_KEY in terms,
                sf.grid_cells(
                    np.where(visited, trials, np.nan),
                    recency_edges,
                    recency_points,
                    {},
                ),
            )
        )
    visits = rows[list(cc.ARM_VISIT_LAGS)].to_numpy(dtype=float).sum(axis=1)
    out.append(
        _axis(
            on,
            "earlier_visits",
            cc.REFERENCE_PLACE,
            content_models.FAMILIARITY_KEY in terms,
            sf.category_cells(visits, np.arange(len(cc.ARM_VISIT_LAGS) + 1.0)),
        )
    )
    since = rows[visit_covariates.SINCE_PATCH_SWITCH].to_numpy(dtype=float)
    for place in cc.SWITCH_PLACES:
        applies = on[f"patch_switch_{place}"]
        out.append(
            _axis(
                on,
                visit_covariates.SINCE_PATCH_SWITCH,
                f"patch_switch_{place}",
                content_models.PATCH_SWITCH_KEYS[place] in terms,
                sf.grid_cells(
                    np.where(applies, since, np.nan),
                    count_edges,
                    count_edges[:-1],
                    {"missing": applies & ~np.isfinite(since)},
                ),
            )
        )
    length = rows[cc.LEN].to_numpy(dtype=float)
    length_edges = np.asarray(LENGTH_EDGES)
    for place in cc.PLACES:
        out.append(
            _axis(
                on, cc.LEN, place, False, sf.grid_cells(length, length_edges, None, {})
            )
        )
    days = sorted(rows["session_date"].astype(str).unique())
    for place in _coded_places():
        out.append(
            _axis(
                on,
                "day",
                place,
                content_models.PLACE_KEY in terms,
                sf.category_cells(rows["session_date"].astype(str).to_numpy(), days),
            )
        )
    return out


def _coded_places() -> tuple[str, ...]:
    """The coded places (those with a level, against the far wells)."""
    return tuple(
        p for p in cc.PLACES if p != cc.REFERENCE_PLACE and p not in cc.UNCODED_PLACES
    )


def cell_differences(rows: pd.DataFrame, axes: Sequence[CellAxis]) -> pd.DataFrame:
    """Observed against predicted share in each cell of each axis.

    In a cell with the rows ``N`` and the visits ``V``: ``observed`` and
    ``predicted``, the means of ``y`` and ``p`` over its rows; ``difference``
    ``D = sum(r) / N``; ``se`` the visit-clustered standard error of ``D``,
    ``sqrt(V / (V - 1) * sum_v (S_v - n_v D) ** 2) / N`` (``S_v``, ``n_v``: the
    summed residual and the rows of visit ``v`` in the cell;
    :func:`clustered_ratio`); ``standardized`` ``D / se``. The band (+/- 1.96)
    is that of a correct model with independent visits; a term the model has
    is fitted to the cells it acts on, so those cells are near zero.

    Parameters
    ----------
    rows : pd.DataFrame
        One unit's rows (:func:`fitted_rows`).
    axes : sequence of CellAxis

    Returns
    -------
    pd.DataFrame
        One row per axis, row set and cell of the axis's labels (a cell with
        no row has one too): ``axis``, ``rows``, ``in_model``, ``cell``,
        ``lo``, ``hi``, ``point``, ``n_rows``, ``n_events``, ``n_visits``,
        ``observed``, ``predicted``, ``difference``, ``se``, ``standardized``,
        ``band``, ``rows_in_no_cell`` (rows of the row set in no cell; the
        same on each row of an axis) and ``why_no_value`` (empty, "no row in
        the cell" or "fewer than two visits").
    """
    y = rows[cc.RESPONSE].to_numpy(dtype=float)
    p = rows[PREDICTED].to_numpy(dtype=float)
    r = y - p
    event = rows[EVENT].to_numpy()
    visit = rows[VISIT_KEY].to_numpy()
    out = []
    for axis in axes:
        no_cell = int(np.sum(axis.applies & (axis.codes < 0)))
        for code, (label, lo, hi, point) in enumerate(axis.labels):
            mine = axis.codes == code
            n = int(mine.sum())
            row = {
                "axis": axis.name,
                "rows": axis.rows,
                "in_model": axis.in_model,
                "cell": str(label),
                "lo": float(lo),
                "hi": float(hi),
                "point": float(point),
                "n_rows": n,
                "n_events": int(np.unique(event[mine]).size),
                "n_visits": int(np.unique(visit[mine]).size),
                "observed": np.nan,
                "predicted": np.nan,
                "difference": np.nan,
                "se": np.nan,
                "standardized": np.nan,
                "band": sf.RESIDUAL_BAND,
                "rows_in_no_cell": no_cell,
                "why_no_value": "",
            }
            if not n:
                row["why_no_value"] = _NO_ROWS
                out.append(row)
                continue
            difference, se, n_visits = clustered_ratio(r[mine], np.ones(n), visit[mine])
            row |= {
                "observed": float(y[mine].mean()),
                "predicted": float(p[mine].mean()),
                "difference": difference,
                "se": se,
                "standardized": difference / se if se > 0 else np.nan,
            }
            if n_visits < 2:
                row["why_no_value"] = _ONE_VISIT
            out.append(row)
    return pd.DataFrame(out)


# --- Check 2: calibration -------------------------------------------------------------------


def calibration(rows: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Observed against predicted share in cells of the predicted share.

    Parameters
    ----------
    rows : pd.DataFrame
        One unit's rows (:func:`fitted_rows`).

    Returns
    -------
    table : pd.DataFrame
        :func:`cell_differences` of every row on the axis ``predicted_share``
        in the cells of :data:`CALIBRATION_EDGES` (``in_model`` True).
    summary : dict
        ``weighted_mean_absolute_gap`` (``sum_c N_c |D_c| / sum_c N_c`` over
        the cells with rows), ``max_abs_standardized``, ``n_cells_beyond_band``,
        ``n_cells`` (with rows and a standardized value: the cells within the
        band are ``n_cells - n_cells_beyond_band``), ``n_cells_without_value``
        (with rows and no standardized value, as with fewer than two visits;
        neither within nor beyond the band) and ``n_rows``.
    """
    edges = np.asarray(CALIBRATION_EDGES)
    p = rows[PREDICTED].to_numpy(dtype=float)
    axis = _axis(
        {"all": np.ones(len(rows), dtype=bool)},
        "predicted_share",
        "all",
        True,
        sf.grid_cells(p, edges, (edges[:-1] + edges[1:]) / 2, {}),
    )
    table = cell_differences(rows, [axis])
    has = table["n_rows"] > 0
    n = table.loc[has, "n_rows"].to_numpy(dtype=float)
    gap = np.abs(table.loc[has, "difference"].to_numpy(dtype=float))
    z = np.abs(table.loc[has, "standardized"].to_numpy(dtype=float))
    summary = {
        "weighted_mean_absolute_gap": float(np.sum(n * gap) / n.sum()),
        "max_abs_standardized": float(np.nanmax(z)) if np.isfinite(z).any() else np.nan,
        "n_cells_beyond_band": int(np.sum(z > sf.RESIDUAL_BAND)),
        "n_cells": int(np.isfinite(z).sum()),
        "n_cells_without_value": int((~np.isfinite(z)).sum()),
        "n_rows": len(rows),
    }
    return table, summary


# --- Check 3: dispersion ----------------------------------------------------------------------


def _events(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per event: its visit, session, well, length, start, the place of
    its arm with the largest predicted share, its Pearson statistic and its
    arms in the fit."""
    r = rows[RESIDUAL].to_numpy(dtype=float)
    p = rows[PREDICTED].to_numpy(dtype=float)
    event = rows[EVENT].to_numpy()
    n = int(event.max()) + 1
    first = np.unique(event, return_index=True)[1]
    top = np.full(n, -1)
    best = np.full(n, -np.inf)
    order = np.lexsort((-p, event))  # each event's largest p first
    head = order[np.r_[True, event[order][1:] != event[order][:-1]]]
    top[event[head]] = head
    best[event[head]] = p[head]
    return pd.DataFrame(
        {
            EVENT: np.arange(n),
            VISIT_KEY: rows[VISIT_KEY].to_numpy()[first],
            "session": pd.MultiIndex.from_frame(
                rows[list(SESSION_COLUMNS)]
            ).factorize()[0][first],
            WELL: rows[WELL].to_numpy()[first],
            cc.LEN: rows[cc.LEN].to_numpy(dtype=float)[first],
            cc.ARRIVAL: rows[cc.ARRIVAL].to_numpy(dtype=float)[first],
            cc.UNIT: rows[cc.UNIT].to_numpy()[first],
            "top_place": rows[cc.PLACE].to_numpy()[top],
            "pearson": np.bincount(event, weights=r**2 / p, minlength=n),
            "n_arms": np.bincount(event, minlength=n),
        }
    )


def dispersion(rows: pd.DataFrame) -> pd.DataFrame:
    """How variable the shares are against one draw per event.

    Each event's Pearson statistic ``X_e = sum_j (y_j - p_j) ** 2 / p_j`` over
    its ``K_e`` arms in the fit. Its expectation, for shares whose mean is
    ``p`` (``E[y_j] = p_j``), is ``sum_j Var(y_j) / p_j``. Under ONE
    multinomial draw ``y`` is one-hot with ``P(y_j = 1) = p_j``, so ``Var(y_j)
    = p_j (1 - p_j)`` and ``E[X_e] = sum_j (1 - p_j) = K_e - 1``, the
    expectation used. Under ``n`` draws (``y`` the counts over ``n``) it is
    ``(K_e - 1) / n``. ``ratio = sum_e X_e / sum_e (K_e - 1)``, with its
    visit-clustered standard error (:func:`clustered_ratio`).

    Reading. Below 1: the shares vary less than one draw, as when content is
    spread over arms (many draws per event, or a Dirichlet-multinomial of the
    event's decode bins). A share lies in [0, 1], so ``y_j ** 2 <= y_j`` and
    ``Var(y_j) <= p_j - p_j ** 2``: with the mean right, the ratio cannot be
    above 1 in expectation (one-hot events give exactly 1, whatever extra
    spread their probabilities have across events). Above 1 needs a misfit
    of the mean: ``E[(y_j - p_j) ** 2] = Var(y_j) + (E[y_j] - p_j) ** 2``. The
    fitted ``p`` makes ``X`` a little smaller than the true ``p`` would (the
    fit's parameters).

    Parameters
    ----------
    rows : pd.DataFrame
        One unit's rows (:func:`fitted_rows`).

    Returns
    -------
    pd.DataFrame
        One row per ``by`` and ``cell``: ``all``; ``len`` in the cells of
        :data:`LENGTH_EDGES`; ``top_place``, the place of the event's arm with
        the largest predicted share. Columns: ``by``, ``cell``, ``n_events``,
        ``n_visits``, ``mean_pearson``, ``expected`` (the mean of ``K_e - 1``),
        ``ratio``, ``se``, ``why_no_value``.
    """
    events = _events(rows)
    edges = np.asarray(LENGTH_EDGES)
    length = sf.cell_index(events[cc.LEN].to_numpy(), edges, name=cc.LEN)
    groups = [("all", "all", np.ones(len(events), dtype=bool))]
    for j in range(edges.size - 1):
        groups.append(("len", f"[{edges[j]:g}, {edges[j + 1]:g})", length == j))
    for place in cc.PLACES:
        groups.append(("top_place", place, events["top_place"].to_numpy() == place))
    out = []
    for by, cell, mine in groups:
        part = events[mine]
        row = {"by": by, "cell": cell, "n_events": len(part)}
        if part.empty:
            out.append(
                row
                | dict.fromkeys(
                    ("n_visits", "mean_pearson", "expected", "ratio", "se"), np.nan
                )
                | {"n_visits": 0, "why_no_value": "no event in the cell"}
            )
            continue
        expected = part["n_arms"].to_numpy(dtype=float) - 1
        ratio, se, n_visits = clustered_ratio(
            part["pearson"].to_numpy(), expected, part[VISIT_KEY].to_numpy()
        )
        out.append(
            row
            | {
                "n_visits": n_visits,
                "mean_pearson": float(part["pearson"].mean()),
                "expected": float(expected.mean()),
                "ratio": ratio,
                "se": se,
                "why_no_value": _ONE_VISIT if n_visits < 2 else "",
            }
        )
    return pd.DataFrame(out)


# --- Check 4: dependence between the events of one visit ------------------------------------------


def _arm_matrices(rows: pd.DataFrame, columns: Sequence[str]) -> tuple:
    """Each event's values of ``columns`` on the nine arms, shape
    ``(n_events, 9)`` each (0 on an arm without a row), the events by
    :data:`EVENT`."""
    event = rows[EVENT].to_numpy()
    arm = np.searchsorted(ALL_ARMS, rows[cc.ARM].to_numpy())
    n = int(event.max()) + 1
    out = []
    for column in columns:
        m = np.zeros((n, len(ALL_ARMS)))
        m[event, arm] = rows[column].to_numpy(dtype=float)
        out.append(m)
    return tuple(out)


def _residual_matrix(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each event's residuals, predicted and observed shares on the nine
    arms, shape ``(n_events, 9)`` each (0 on an arm not in the fit)."""
    return _arm_matrices(rows, (RESIDUAL, PREDICTED, cc.RESPONSE))


def _cross_visit(
    first: tuple[np.ndarray, np.ndarray, np.ndarray],
    second: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[float, int]:
    """The sum over ordered pairs (an event ``i`` of ``first``, an event ``j``
    of ``second``) of different visits of one group of ``a_i . b_j``, and the
    number of such pairs.

    Each of ``first`` and ``second`` is ``(values, group, visit)``: the
    events' values, shape ``(n_events, n)``, and their group and visit codes,
    shape ``(n_events,)``, coded alike in the two (``second`` may be
    ``first``). For a group: ``sum_g(a) . sum_g(b) - sum_v sum_v(a) .
    sum_v(b)`` and ``n_g(a) n_g(b) - sum_v n_v(a) n_v(b)``.
    """

    def sums(values: np.ndarray, *keys: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(values).assign(_n=1.0).groupby(list(keys)).sum()

    def paired(a: pd.DataFrame, b: pd.DataFrame) -> np.ndarray:
        common = a.index.intersection(b.index)
        return np.sum(a.loc[common].to_numpy() * b.loc[common].to_numpy(), axis=0)

    (a, a_group, a_visit), (b, b_group, b_visit) = first, second
    in_group = paired(sums(a, a_group), sums(b, b_group))
    in_visit = paired(sums(a, a_group, a_visit), sums(b, b_group, b_visit))
    total = float(in_group[:-1].sum() - in_visit[:-1].sum())
    return total, int(round(in_group[-1] - in_visit[-1]))


def event_dependence(rows: pd.DataFrame) -> pd.DataFrame:
    """Whether successive events of one visit err toward the same arms.

    The events of each visit (all of the fit's kind) in the order of their
    start (time since the first poke-in, then id); the pairs at lag ``L``
    are each event and the ``L``-th next one in its visit. For each lag:

    - ``inner_product``: the mean over the pairs of ``r_i . r_j`` (the
      residual vectors over the nine arms; 0 on an arm not in the fit), with
      its visit-clustered standard error (:func:`clustered_ratio`, a pair in
      its visit);
    - ``reference``: the mean of ``r_i . r_j`` over every ordered pair of
      events of DIFFERENT visits of the same session at the same well (the
      exact mean of the permutation that pairs each event with an event of
      another visit there; it is the same at every lag). It carries what the
      residuals share by session and well, so that ``excess = inner_product
      - reference`` is about the visit. Its own variance (it averages many
      more pairs) is not added to ``se``;
    - ``standardized``: ``excess / se``. Positive: successive events err
      toward the same arms (they repeat); negative: they avoid what the last
      one showed;
    - the model-free version: ``same_top`` the share of the pairs whose two
      events have their largest share on the same arm (the first on a tie);
      ``same_top_one_draw``, the mean over the pairs of ``sum_k p_ik p_jk``,
      what independent events of one draw each give; ``same_top_reference``
      the same share over the cross-visit pairs of the reference; and
      ``same_top_se``, the visit-clustered standard error of ``same_top``.

    Parameters
    ----------
    rows : pd.DataFrame
        One unit's rows (:func:`fitted_rows`).

    Returns
    -------
    pd.DataFrame
        One row per lag of :data:`DEPENDENCE_LAGS`: ``lag``, ``n_pairs``,
        ``n_visits`` (with a pair), ``inner_product``, ``reference``,
        ``n_reference_pairs``, ``excess``, ``se``, ``standardized``,
        ``same_top``, ``same_top_one_draw``, ``same_top_reference``,
        ``same_top_se``, ``why_no_value``.
    """
    events = _events(rows).sort_values([VISIT_KEY, cc.ARRIVAL, cc.UNIT], kind="stable")
    r, p, y = _residual_matrix(rows)
    order = events[EVENT].to_numpy()
    visit = events[VISIT_KEY].to_numpy()
    group = pd.MultiIndex.from_arrays(
        [events["session"].to_numpy(), events[WELL].to_numpy()]
    ).factorize()[0]
    top = np.argmax(y[order], axis=1)
    residuals = (r[order], group, visit)
    reference, n_reference = _cross_visit(residuals, residuals)
    tops = (np.eye(len(ALL_ARMS))[top], group, visit)
    same_reference, _ = _cross_visit(tops, tops)
    out = []
    for lag in DEPENDENCE_LAGS:
        pair = visit[lag:] == visit[:-lag]
        i, j = order[:-lag][pair], order[lag:][pair]
        row = {
            "lag": lag,
            "n_pairs": int(pair.sum()),
            "reference": reference / n_reference if n_reference else np.nan,
            "n_reference_pairs": n_reference,
            "same_top_reference": (
                same_reference / n_reference if n_reference else np.nan
            ),
        }
        if not pair.any():
            out.append(
                row
                | dict.fromkeys(
                    (
                        "inner_product",
                        "excess",
                        "se",
                        "standardized",
                        "same_top",
                        "same_top_one_draw",
                        "same_top_se",
                    ),
                    np.nan,
                )
                | {"n_visits": 0, "why_no_value": "no pair at this lag"}
            )
            continue
        cluster = visit[:-lag][pair]
        ones = np.ones(i.size)
        inner, se, n_visits = clustered_ratio(
            np.sum(r[i] * r[j], axis=1), ones, cluster
        )
        same = (top[:-lag][pair] == top[lag:][pair]).astype(float)
        same_top, same_se, _ = clustered_ratio(same, ones, cluster)
        excess = inner - row["reference"]
        out.append(
            row
            | {
                "n_visits": n_visits,
                "inner_product": inner,
                "excess": excess,
                "se": se,
                "standardized": excess / se if se > 0 else np.nan,
                "same_top": same_top,
                "same_top_one_draw": float(np.mean(np.sum(p[i] * p[j], axis=1))),
                "same_top_se": same_se,
                "why_no_value": _ONE_VISIT if n_visits < 2 else "",
            }
        )
    return pd.DataFrame(out)


#: The cells of :func:`successive_overlap`: the time from the previous event's
#: end to an event's start (s), its end and the cells' width; one open cell
#: beyond.
SUCCESSIVE_CELLS: tuple[float, float] = (3.0, 0.25)
#: The end (s) of the time between the events that Figure 6e draws, and that
#: :func:`successive_cells_beside_chance` reads: past it each animal has 15 to
#: 45 pairs in a cell.
SUCCESSIVE_DRAWN_END_S = 2.0


def _one_kind(cohort: Mapping[SessionKey, pd.DataFrame], name: str) -> str | None:
    """The one kind of the rows of ``cohort`` (None without rows)."""
    kinds = {k for rows in cohort.values() for k in rows[cc.KIND].unique()}
    if len(kinds) > 1:
        raise ValueError(f"{name} holds the rows of more than one kind: {kinds}")
    return kinds.pop() if kinds else None


def successive_overlap(
    cohort: Mapping[SessionKey, pd.DataFrame],
    other: Mapping[SessionKey, pd.DataFrame],
    *,
    cells: tuple[float, float] = SUCCESSIVE_CELLS,
) -> pd.DataFrame:
    """The overlap of an event's content with the previous event of each
    kind in its visit, by the time between them, against chance. Nothing is
    modeled: the observed shares.

    An event's pair of a past kind is the visit's most recent earlier event
    of that kind, the content model's previous event
    (``content.design.previous_event_shares``, stored on the cohort rows):
    of the same kind, ``prev_self_arm`` and ``prev_self_lag_s``; of the
    other kind, ``prev_other_arm`` and ``prev_other_lag_s``. The overlap is
    ``sum_k y_ik y_jk``, the two events' shares summed over the nine arms, in
    cells of the time from the earlier event's end (its last sample) to this
    event's start (``series_form.even_cells`` over ``cells``); an event
    with no earlier event of the past kind in its visit has no pair. The
    pair's previous event is the model's stored one, found among every event
    of the visit, so it can be an event the cohort leaves out as not at risk
    (not one with an active analysis exclusion, which is in no history),
    while the chance reference pairs cohort events only: the two
    populations of previous events differ by those few events. Chance
    (``reference``) is the same overlap's mean over every ordered pair (an
    event of the kind, an event of the past kind) of different visits of
    the same session at the same well (the current arm), per animal, kind
    and past kind (:func:`_cross_visit`; for the same kind,
    :func:`event_dependence`'s reference of the shares). ``difference =
    overlap - reference``: above 0 an event shares more content with the
    previous event than with events of other visits there (repetition),
    below it less (avoidance).

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame
        The content rows of one kind (the cohort stage's: nine per event,
        with ``well_visit_id``, ``role``, ``kind``, the shares and the
        previous event's columns).
    other : mapping of (animal, session_date, epoch) to pd.DataFrame
        The content rows of the other kind, the same sessions or some of
        them (empty: the other past kind has no reference, NaN).
    cells : (end, width)
        The cells of the time between the events (s).

    Returns
    -------
    pd.DataFrame
        One row per animal, past kind (``past_kind``, of
        ``declared_tests.KINDS``) and cell of ``cohort``'s kind (every cell
        kept, the open one last): ``animal``, ``kind``, ``past_kind``,
        ``cell``, ``point``, ``cell_start_s``, ``cell_end_s``, ``n_pairs``,
        ``n_visits`` (with a pair), ``overlap`` (NaN without a pair),
        ``reference``, ``n_reference_pairs`` and ``difference``.

    Raises
    ------
    ValueError
        If ``cohort`` or ``other`` holds the rows of more than one kind, or
        ``other``'s kind is ``cohort``'s.
    """
    kind = _one_kind(cohort, "cohort")
    if _one_kind(other, "other") == kind:
        raise ValueError(f"other holds the rows of the cohort's kind, {kind!r}")
    points, edges = sf.even_cells(*cells)
    keys = sorted(set(cohort) | set(other))
    out = []
    for animal in sorted({key[0] for key in cohort}):
        mine = [k for k in keys if k[0] == animal]
        rows = pd.concat(
            [
                part.assign(_session=s)
                for s, key in enumerate(mine)
                for part in (cohort.get(key), other.get(key))
                if part is not None
            ],
            ignore_index=True,
        )
        rows[EVENT] = pd.MultiIndex.from_frame(rows[["_session", cc.UNIT]]).factorize()[
            0
        ]
        y, prev_self, prev_other = _arm_matrices(
            rows, (cc.RESPONSE, content_models.PREV_SELF, content_models.PREV_OTHER)
        )
        first = rows.drop_duplicates(EVENT).set_index(EVENT).sort_index()
        current = rows[rows[cc.ROLE] == "current"].set_index(EVENT)[cc.ARM]
        visit = pd.MultiIndex.from_frame(first[["_session", cc.VISIT]]).factorize()[0]
        group = pd.MultiIndex.from_arrays(
            [first["_session"].to_numpy(), current.reindex(first.index).to_numpy()]
        ).factorize()[0]
        of_kind = {k: first[cc.KIND].to_numpy() == k for k in dt.KINDS}
        drawn = of_kind[kind]
        for past_kind in dt.KINDS:
            if past_kind == kind:
                previous, lag_column = prev_self, content_models.PREV_SELF_LAG
            else:
                previous, lag_column = prev_other, content_models.PREV_OTHER_LAG
            past = of_kind[past_kind]
            total, n_reference = _cross_visit(
                (y[drawn], group[drawn], visit[drawn]),
                (y[past], group[past], visit[past]),
            )
            reference = total / n_reference if n_reference else np.nan
            lag = first[lag_column].to_numpy(dtype=float)
            pair = drawn & np.isfinite(lag)
            overlap = np.sum(y[pair] * previous[pair], axis=1)
            cell = np.searchsorted(edges, lag[pair], "right") - 1
            for c, point in enumerate(points):
                inside = cell == c
                n_pairs = int(inside.sum())
                mean = float(overlap[inside].mean()) if n_pairs else np.nan
                out.append(
                    {
                        "animal": animal,
                        "kind": kind,
                        "past_kind": past_kind,
                        "cell": c,
                        "point": point,
                        "cell_start_s": edges[c],
                        "cell_end_s": edges[c + 1],
                        "n_pairs": n_pairs,
                        "n_visits": int(np.unique(visit[pair][inside]).size),
                        "overlap": mean,
                        "reference": reference,
                        "n_reference_pairs": n_reference,
                        "difference": mean - reference,
                    }
                )
    return pd.DataFrame(out)


def summarize_successive_overlap(overlaps: pd.DataFrame) -> pd.DataFrame:
    """The difference of :func:`successive_overlap` over the animals at each
    kind, past kind and cell: the mean over the animals that have a pair
    there, with its t interval (``shared_statistics.animal_mean_interval``),
    their number (``n_animals_with_value``) and the pairs summed over the
    animals."""
    out = []
    for entry, rows in observed_cells.cells_over_animals(
        overlaps, ["kind", "past_kind", "cell"], ["point", "cell_start_s", "cell_end_s"]
    ):
        summary = animal_mean_interval(rows["difference"])
        out.append(
            {
                **entry,
                **observed_cells.interval_columns(summary, "difference"),
                "n_animals_with_value": int(np.isfinite(rows["difference"]).sum()),
                "n_pairs": int(rows["n_pairs"].sum()),
            }
        )
    return pd.DataFrame(out)


def successive_overlap_chance(overlaps: pd.DataFrame) -> pd.DataFrame:
    """The overlap expected by chance of :func:`successive_overlap` (its
    ``reference``) over the animals, at each kind and past kind: the mean of
    the animals' references, with its t interval
    (``shared_statistics.animal_mean_interval``), the animals with a
    reference and the reference pairs summed over them.

    Parameters
    ----------
    overlaps : pd.DataFrame
        :func:`successive_overlap`'s rows of every animal: one per animal,
        kind, past kind and cell, with ``reference`` and
        ``n_reference_pairs``, which do not depend on the cell.

    Returns
    -------
    pd.DataFrame
        One row per kind and past kind: ``kind``, ``past_kind``,
        ``chance``, ``chance_low``, ``chance_high``,
        ``n_animals_with_value`` and ``n_reference_pairs``.

    Raises
    ------
    ValueError
        If an animal's reference, or its number of reference pairs, differs
        between the cells of a kind and past kind.
    """
    out = []
    for (kind, past), rows in overlaps.groupby(["kind", "past_kind"], sort=True):
        by_animal = rows.groupby("animal")[["reference", "n_reference_pairs"]]
        if (by_animal.nunique(dropna=False) > 1).any(axis=None):
            raise ValueError(
                f"An animal's chance overlap differs between cells ({kind} after "
                f"{past})."
            )
        animals = by_animal.first()
        reference = animals["reference"].astype(float)
        out.append(
            {
                "kind": kind,
                "past_kind": past,
                **observed_cells.interval_columns(
                    animal_mean_interval(reference), "chance"
                ),
                "n_animals_with_value": int(np.isfinite(reference).sum()),
                "n_reference_pairs": int(animals["n_reference_pairs"].sum()),
            }
        )
    return pd.DataFrame(out)


def successive_cells_beside_chance(
    summary: pd.DataFrame, upto: float = SUCCESSIVE_DRAWN_END_S
) -> pd.DataFrame:
    """How many cells of :func:`summarize_successive_overlap` up to ``upto``
    have an interval of the difference from chance wholly below or wholly
    above 0, at each kind and past kind.

    Parameters
    ----------
    summary : pd.DataFrame
        :func:`summarize_successive_overlap`'s rows: ``kind``,
        ``past_kind``, ``cell_end_s``, ``difference_low`` and
        ``difference_high``.
    upto : float
        The end of the range read (s): the cells that end at or before it.

    Returns
    -------
    pd.DataFrame
        One row per kind and past kind: ``kind``, ``past_kind``, ``n_cells``
        (the cells read), ``n_below`` (``difference_high < 0``) and
        ``n_above`` (``difference_low > 0``). A cell without a finite
        interval is in neither.

    Raises
    ------
    ValueError
        If a kind and past kind has no cell that ends by ``upto``.
    """
    out = []
    for (kind, past), rows in summary.groupby(["kind", "past_kind"], sort=True):
        rows = rows[rows["cell_end_s"].to_numpy(dtype=float) <= upto]
        if rows.empty:
            raise ValueError(f"No cell of {kind} after {past} ends by {upto:g} s.")
        low = rows["difference_low"].to_numpy(dtype=float)
        high = rows["difference_high"].to_numpy(dtype=float)
        out.append(
            {
                "kind": kind,
                "past_kind": past,
                "n_cells": len(rows),
                "n_below": int((high < 0).sum()),
                "n_above": int((low > 0).sum()),
            }
        )
    return pd.DataFrame(out)


# --- Check 5: dependence between the arms of one event ---------------------------------------------


def pair_class(a: int, b: int) -> str:
    """The relation of two arms on the track graph (:data:`PAIR_CLASSES`):
    the two leaf arms of one patch (they meet at its junction); a leaf arm
    and the trunk of its patch (they meet there too); two trunks (they meet
    at the center); else arms of different patches (no shared node)."""
    leaf = {a in LEAF_ARMS, b in LEAF_ARMS}
    same = TRACK_SEGMENT_TO_PATCH[a] == TRACK_SEGMENT_TO_PATCH[b]
    if leaf == {True} and same:
        return "same_patch_leaves"
    if leaf == {True, False} and same:
        return "leaf_own_trunk"
    if a in TRUNK_ARMS and b in TRUNK_ARMS:
        return "trunk_trunk"
    return "different_patches"


def _correlations(observed: np.ndarray, implied: np.ndarray, counts: np.ndarray):
    """The observed and implied correlations of summed second moments,
    shape ``(..., 9, 9)``."""
    with np.errstate(divide="ignore", invalid="ignore"):
        c_obs = observed / counts
        c_imp = implied / counts
        d_obs = np.sqrt(np.diagonal(c_obs, axis1=-2, axis2=-1))
        d_imp = np.sqrt(np.diagonal(c_imp, axis1=-2, axis2=-1))
        return (
            c_obs / (d_obs[..., :, None] * d_obs[..., None, :]),
            c_imp / (d_imp[..., :, None] * d_imp[..., None, :]),
        )


def arm_dependence(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The residual correlation between arms against the one of one draw.

    Over the events with both arms in the fit: the observed second moment
    ``mean_e r_ei r_ej`` and the one implied by one multinomial draw,
    ``mean_e (delta_ij p_ei - p_ei p_ej)`` (the covariance of one draw about
    ``p_e``); each made a correlation by its own diagonal, so a dispersion
    other than one draw (many draws, a Dirichlet-multinomial: covariances
    proportional to one draw's) changes neither. ``excess`` is observed less
    implied. A positive excess between two arms that meet on the track means
    that an event's content, when it is off the arms the model expects, is
    on both together more than one draw allows: content spreads along a
    path onto the adjacent arm. A negative excess: the two exclude each
    other more than one draw does. Spreading content onto adjacent arms also
    lowers each arm's variance without changing the covariance of two arms
    that never share an event, so it makes the excess of the other pairs
    negative (simulation: content moved from each leaf arm onto its own
    trunk gives about +0.7 for a leaf and its trunk and -0.1 to -0.3 for the
    other classes): the classes are read against each other.

    The classes (:func:`pair_class`) summarize the pairs: the mean excess of
    the class's pairs, with a grouped jackknife over visits for its standard
    error (each visit left out in turn, the correlations made again).

    Parameters
    ----------
    rows : pd.DataFrame
        One unit's rows (:func:`fitted_rows`).

    Returns
    -------
    pairs : pd.DataFrame
        One row per pair of arms ``a < b``: ``arm_a``, ``arm_b``,
        ``pair_class``, ``n_events``, ``observed``, ``implied``, ``excess``,
        ``why_no_value``.
    classes : pd.DataFrame
        One row per class of :data:`PAIR_CLASSES`: ``pair_class``,
        ``n_pairs`` (with a value), ``mean_excess``, ``se``,
        ``standardized``, ``n_visits``.
    """
    r, p, _ = _residual_matrix(rows)
    events = _events(rows)
    present = np.zeros(r.shape, dtype=bool)
    event = rows[EVENT].to_numpy()
    present[event, np.searchsorted(ALL_ARMS, rows[cc.ARM].to_numpy())] = True
    both = present[:, :, None] & present[:, None, :]
    observed = r[:, :, None] * r[:, None, :] * both
    implied = (
        np.einsum("ei,ij->eij", p, np.eye(len(ALL_ARMS)))
        - p[:, :, None] * p[:, None, :]
    ) * both
    visit = pd.factorize(events[VISIT_KEY].to_numpy())[0]
    n_visits = int(visit.max()) + 1
    by_visit = []
    for m in (observed, implied, both.astype(float)):
        summed = np.zeros((n_visits, *m.shape[1:]))
        np.add.at(summed, visit, m)
        by_visit.append(summed)
    totals = [b.sum(axis=0) for b in by_visit]
    corr_obs, corr_imp = _correlations(*totals)
    upper = [(i, j) for i in range(len(ALL_ARMS)) for j in range(i + 1, len(ALL_ARMS))]
    classes = np.array([pair_class(ALL_ARMS[i], ALL_ARMS[j]) for i, j in upper])
    pairs = []
    for (i, j), name in zip(upper, classes, strict=True):
        n = int(totals[2][i, j])
        value = corr_obs[i, j] - corr_imp[i, j]
        pairs.append(
            {
                "arm_a": ALL_ARMS[i],
                "arm_b": ALL_ARMS[j],
                "pair_class": name,
                "n_events": n,
                "observed": float(corr_obs[i, j]),
                "implied": float(corr_imp[i, j]),
                "excess": float(value),
                "why_no_value": "" if np.isfinite(value) else "no event with both arms",
            }
        )
    pairs = pd.DataFrame(pairs)
    leave = [t[None] - b for t, b in zip(totals, by_visit, strict=True)]
    loo_obs, loo_imp = _correlations(*leave)
    ii, jj = np.array(upper).T
    loo_excess = (loo_obs - loo_imp)[:, ii, jj]
    out = []
    for name in PAIR_CLASSES:
        mine = (classes == name) & np.isfinite(pairs["excess"].to_numpy())
        mean = float(pairs.loc[mine, "excess"].mean()) if mine.any() else np.nan
        se = np.nan
        if mine.any() and n_visits >= 2:
            theta = np.nanmean(loo_excess[:, mine], axis=1)
            se = float(
                np.sqrt((n_visits - 1) / n_visits * np.sum((theta - theta.mean()) ** 2))
            )
        out.append(
            {
                "pair_class": name,
                "n_pairs": int(mine.sum()),
                "mean_excess": mean,
                "se": se,
                "standardized": mean / se if se > 0 else np.nan,
                "n_visits": n_visits,
            }
        )
    return pairs, pd.DataFrame(out)


# --- Every check of a fit ------------------------------------------------------------------------


class ContentChecks(NamedTuple):
    """The checks of one fit, each table with the unit's key, ``fit_by``,
    ``model`` and ``kind`` first.

    Attributes
    ----------
    units : pd.DataFrame
        One row per unit: ``status``, ``no_fit``, ``n_rows``, ``n_events``,
        ``n_sessions_without_fitted_rows`` and ``n_events_without_fitted_rows``
        (NaN for a fit not kept), ``why_no_check`` (empty for a checked unit)
        and the calibration summary (:func:`calibration`; NaN for a unit not
        checked).
    cells, calibration, dispersion, event_dependence, arm_pairs, arm_classes
        :func:`cell_differences` on :func:`residual_axes`, :func:`calibration`,
        :func:`dispersion`, :func:`event_dependence` and :func:`arm_dependence`
        of every checked unit.
    visit_influence : pd.DataFrame
        One row per unit, well visit and term (``visit_influence``): the
        unit's key, ``fit_by``, ``model``, ``kind`` and
        ``visit_influence.COLUMNS`` (``events`` the visit's events,
        ``seconds`` NaN); one row with the reason for a unit not checked.
    """

    units: pd.DataFrame
    cells: pd.DataFrame
    calibration: pd.DataFrame
    dispersion: pd.DataFrame
    event_dependence: pd.DataFrame
    arm_pairs: pd.DataFrame
    arm_classes: pd.DataFrame
    visit_influence: pd.DataFrame


#: The tables of :class:`ContentChecks`, in order.
CHECK_TABLES: tuple[str, ...] = ContentChecks._fields

_SUMMARY_KEYS = (
    "weighted_mean_absolute_gap",
    "max_abs_standardized",
    "n_cells_beyond_band",
    "n_cells",
    "n_cells_without_value",
)


def content_checks(
    fit: content_fit.ContentSeriesFit, cohort: Mapping[SessionKey, pd.DataFrame]
) -> ContentChecks:
    """Every check of every unit of a fit (module docstring).

    Parameters
    ----------
    fit : ContentSeriesFit
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame
        The rows the fit was made from.

    Returns
    -------
    ContentChecks
    """
    terms = set(fit.spec.terms)
    units, influence = [], []
    tables: dict[str, list] = {name: [] for name in CHECK_TABLES[1:-1]}
    for record in fit.records:
        key = sf.unit_columns(record) | {"model": fit.model, "kind": fit.kind}
        row = key | {
            "status": record.status,
            "no_fit": record.no_fit,
            "n_rows": record.n_rows,
            "n_events": float(record.n_events),
            "n_sessions_without_fitted_rows": np.nan,
            "n_events_without_fitted_rows": np.nan,
            "why_no_check": "",
        }
        if not record.kept:
            row["why_no_check"] = (
                f"fit not kept: status {record.status!r}, no_fit {record.no_fit!r}"
            )
            units.append(row | dict.fromkeys(_SUMMARY_KEYS, np.nan))
            influence.append(vi.not_checked(key, row["why_no_check"]))
            continue
        rows, skipped, X = _unit_frame(fit, cohort, record)
        row |= skipped
        if rows.empty:
            row["why_no_check"] = _NO_FITTED_ROWS
            units.append(row | dict.fromkeys(_SUMMARY_KEYS, np.nan))
            influence.append(vi.not_checked(key, row["why_no_check"]))
            continue
        made = {
            "cells": cell_differences(rows, residual_axes(rows, terms, fit.settings))
        }
        made["calibration"], summary = calibration(rows)
        made["dispersion"] = dispersion(rows)
        made["event_dependence"] = event_dependence(rows)
        made["arm_pairs"], made["arm_classes"] = arm_dependence(rows)
        units.append(row | {k: summary[k] for k in _SUMMARY_KEYS})
        for name, table in made.items():
            for column, value in reversed(key.items()):
                table.insert(0, column, value)
            tables[name].append(table)
        influence.append(_visit_influence(fit, record, rows, X, key))
    columns = list(units[0]) if units else ["model", "kind"]
    empty = pd.DataFrame(
        columns=columns[: columns.index("status")] if units else columns
    )
    return ContentChecks(
        pd.DataFrame(units),
        *(
            pd.concat(parts, ignore_index=True) if parts else empty.copy()
            for parts in tables.values()
        ),
        pd.concat(influence, ignore_index=True)
        if influence
        else pd.DataFrame(columns=[*empty.columns, *vi.COLUMNS]),
    )
