"""The fit of the visit rate series: one model of one kind in every unit of the fit.

The models, their terms and the design of a unit's rows are ``models``. Here:
what a fit models (:class:`SeriesFamily`; the rate of a kind,
:data:`RATE_FAMILY`, by default), the counts along each curve's axis that
each record keeps (:func:`axis_counts`), a model's rows of one session
(:func:`model_rows`, the columns of :func:`model_reads`), the unit step
(:func:`unit_rows`) and the fit (:func:`fit_visit_rate`,
:class:`VisitRateFit`; :func:`prepare_cohort` shares a design cache between
fits). What is read from one fit is ``readings``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.design import (
    Design,
    DesignCache,
    build_design,
)
from continuum_swr_replay.analysis.regression.likelihoods import Likelihood, Poisson
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import (
    SessionKey,
    UnitDesign,
    UnitNotFitted,
    fit_units,
)
from continuum_swr_replay.analysis.regression.terms import (
    term_reads,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import (
    unit_key,
)

from .. import series_form as sf
from ..series_form import (
    ARRIVAL,
    AXIS_COUNTS,
    COUNT_GRID,
    LAGS,
    LEAVING,
    LOG_CLOCK,
    LOG_COUNT,
    PAST_OUTCOME_COLUMNS,
    PAST_STATES,
    REWARD,
    STATES,
    TRIAL,
    UNIT,
    VISIT_REWARDED,
    WELL,
    VisitRateSettings,
    cell_index,
    clock_cells,
    curve_terms,
    state_index,
)
from ..stored_designs import RebuiltUnit, rebuild_units
from ..visit_cohort import EXPOSURE, RESPONSE, CohortRows, bins_and_events
from ..visit_covariates import (
    RELATIVE_VALUE,
    SINCE_WELL_VISIT,
    UNCERTAINTY,
    VALUE,
    VISITED_BEFORE,
    evidence_count,
)
from ..visit_design import (
    EVENT_KINDS,
)
from . import event_history as eh
from .models import (
    ALL_MODELS,
    APPLIES,
    ARRIVAL_KEY,
    BASELINE,
    COUNT_FLAG,
    COUNT_TERMS,
    DRIFT_KEY,
    EVIDENCE,
    EVIDENCE_KEY,
    FIRST_VISIT,
    FIRST_VISIT_KEY,
    HISTORY_OTHER_KEY,
    HISTORY_OTHER_TERM,
    HISTORY_SELF_KEY,
    HISTORY_SELF_TERM,
    LAG_TERM,
    LEAVING_KEY,
    NEUTRAL_FILLED,
    RECENCY_KEY,
    REW_X_VALUE,
    REW_X_VALUE_KEY,
    REWARD_EFFECT_KEY,
    REWARD_HISTORY_KEY,
    TERMS,
    VALUE_SMOOTH_KEY,
    WELL_KEY,
    WELLS,
    SeriesModel,
    curve_applies,
    first_visit,
    model_spec,
    model_terms,
    recency_columns,
    require_weak_penalty,
    terms_of,
    well_columns,
)

__all__ = [
    "PreparedCohort",
    "prepare_cohort",
    "RATE_FAMILY",
    "SeriesFamily",
    "VisitRateFit",
    "axis_counts",
    "build_unit_design",
    "fit_visit_rate",
    "model_reads",
    "rebuild_designs",
    "model_rows",
    "unit_rows",
]

# --- The data counts along each curve's axis --------------------------------------


def _counts_on(
    sessions: Sequence[pd.DataFrame],
    cell: Callable[[pd.DataFrame], np.ndarray],
    state: Callable[[pd.DataFrame], np.ndarray],
    names: Sequence[str],
    n_cells: int,
) -> dict[str, dict[str, list]]:
    """The visits, bins and at-risk seconds of each cell and state, summed
    over the sessions (a visit counted in each session apart)."""
    measures = {
        "visits": {name: np.zeros(n_cells, dtype=int) for name in names},
        "bins": {name: np.zeros(n_cells, dtype=int) for name in names},
        "at_risk_s": {name: np.zeros(n_cells) for name in names},
    }
    for rows in sessions:
        if rows.empty:
            continue
        frame = pd.DataFrame(
            {
                "cell": cell(rows),
                "state": state(rows),
                "visit": rows[UNIT].to_numpy(),
                "exposure": rows[EXPOSURE].to_numpy(dtype=float),
            }
        )
        grouped = frame.groupby(["state", "cell"])
        bins = grouped.size()
        exposure = frame["exposure"].to_numpy()
        per = {
            "visits": grouped["visit"].nunique().reindex(bins.index).to_numpy(),
            "bins": bins.to_numpy(),
            # each cell's own sum over its rows in order, as Series.sum adds
            # them (a groupby sum adds in another order: the last bit moves)
            "at_risk_s": np.array(
                [np.nansum(exposure[i]) for i in map(grouped.indices.get, bins.index)]
            ),
        }
        codes = bins.index.get_level_values("state").to_numpy(dtype=int)
        at = bins.index.get_level_values("cell").to_numpy(dtype=int)
        for k in np.unique(codes):
            name, of = names[int(k)], codes == k
            for measure, values in per.items():
                measures[measure][name][at[of]] += values[of]
    return {
        m: {name: values.tolist() for name, values in by.items()}
        for m, by in measures.items()
    }


def _cell_of(column: str, edges: np.ndarray) -> Callable[[pd.DataFrame], np.ndarray]:
    """``rows -> `` :func:`cell_index` of ``rows[column]``."""

    def cell(rows: pd.DataFrame) -> np.ndarray:
        return cell_index(rows[column].to_numpy(dtype=float), edges, name=column)

    return cell


def _past_state(column: str) -> Callable[[pd.DataFrame], np.ndarray]:
    codes = np.array(list(PAST_STATES))

    def state(rows: pd.DataFrame) -> np.ndarray:
        values = rows[column].to_numpy(dtype=float)
        index = np.flatnonzero(np.isin(values, codes, invert=True))
        if index.size:
            raise ValueError(f"a past outcome must be one of {list(codes)}")
        return np.searchsorted(np.sort(codes), values)

    return state


def _one_cell(rows: pd.DataFrame) -> np.ndarray:
    return np.zeros(len(rows), dtype=int)


def axis_counts(
    sessions: Sequence[pd.DataFrame],
    model: str | SeriesModel,
    settings: VisitRateSettings,
) -> dict[str, dict]:
    """The data counts along each curve's axis in one unit of the fit: where
    the data are, and what identifies each curve. No response is read and
    nothing is judged.

    For each history curve (B5 and B6), on the lag axis's cells
    (``event_history.history_cells``): ``event_history.history_counts``.
    For each clock the model has a curve over (the reward-effect curve is on
    the arrival clock), on its cells (:func:`clock_cells`), and for the drift
    on the visit index (:func:`drift_grid`): at each point, the visits, bins
    and at-risk seconds of each of :data:`STATES` in the point's cell. The
    reward effect is identified where both rewarded rows after the pump and
    rows of the other two states have data; where no omission visit has data
    the curve there is set by the penalty. For a count curve, on the cells of
    :data:`COUNT_GRID`, the same over the rows where the curve applies, and
    ``bins_not_applied``; for the recency curve the same on the cells of
    ``series_form.recency_grid_cells``, over the rows of a well visited
    before. For the reward history, at each lag
    of :data:`LAGS`, the same measures for each state of the past outcome
    (:data:`PAST_STATES`: an omission, a reward, or unknown). For the well
    term, at each well of :data:`WELLS`, the same measures by state.
    For the value as a smooth, on the value's cells
    (``series_form.value_cells``), the same measures by state.

    Parameters
    ----------
    sessions : sequence of pd.DataFrame
        The rows of each session in the unit's fit.
    model : str or SeriesModel
        A model of :data:`MODELS` by name, or a model given whole.
    settings : VisitRateSettings
        Its axis constant sets the clocks' cells.

    Returns
    -------
    dict
        Axis (a clock column, :data:`TRIAL`, a count column,
        ``SINCE_WELL_VISIT``, :data:`LAG_TERM`, :data:`WELL`, ``VALUE``, or a
        history curve's term) -> ``{"grid": [...], "edges": [...] (not for
        the lags), "visits": {state: [...]}, "bins": {...}, "at_risk_s":
        {...}}``, one entry per grid point, JSON-ready.
    """
    terms = set(model_spec(model).terms)
    if REWARD_EFFECT_KEY in terms:
        terms.add(ARRIVAL_KEY)
    out = {}
    for key, column in ((ARRIVAL_KEY, ARRIVAL), (LEAVING_KEY, LEAVING)):
        if key in terms:
            out[column] = _clock_counts(sessions, column, settings)
    if DRIFT_KEY in terms:
        out[TRIAL] = _drift_counts(sessions)
    for key, count in COUNT_TERMS.items():
        if key in terms:
            edges = np.asarray(COUNT_GRID, dtype=float)
            out[count] = _count_curve_counts(
                sessions, count, APPLIES[count], edges[:-1], edges
            )
    if RECENCY_KEY in terms:
        points, edges = sf.recency_grid_cells()
        out[SINCE_WELL_VISIT] = _count_curve_counts(
            sessions, SINCE_WELL_VISIT, VISITED_BEFORE, points, edges
        )
    if REWARD_HISTORY_KEY in terms:
        out[LAG_TERM] = _lag_counts(sessions)
    if WELL_KEY in terms:
        out[WELL] = _well_counts(sessions)
    if VALUE_SMOOTH_KEY in terms:
        out[VALUE] = _value_counts(sessions)
    for key, column, term in (
        (HISTORY_SELF_KEY, eh.SAME_KIND_LAGS, HISTORY_SELF_TERM),
        (HISTORY_OTHER_KEY, eh.OTHER_KIND_LAGS, HISTORY_OTHER_TERM),
    ):
        if key in terms:
            out[term] = eh.history_counts(
                sessions, column, settings.history_axis_constant_s, unit=UNIT
            )
    return out


def _clock_counts(
    sessions: Sequence[pd.DataFrame], clock: str, settings: VisitRateSettings
) -> dict:
    """The counts along a clock (:func:`clock_cells`), by state."""
    points, edges = clock_cells(clock, settings)
    return {
        "grid": points.tolist(),
        "edges": edges.tolist(),
        **_counts_on(
            sessions, _cell_of(clock, edges), state_index, STATES, points.size
        ),
    }


def _drift_counts(sessions: Sequence[pd.DataFrame]) -> dict:
    """The counts along the visit index (:func:`drift_grid`), by state."""
    grid, edges = sf.drift_cells()
    return {
        "grid": grid.tolist(),
        "edges": edges[:-1].tolist(),
        **_counts_on(sessions, _cell_of(TRIAL, edges), state_index, STATES, grid.size),
    }


def _count_curve_counts(
    sessions: Sequence[pd.DataFrame],
    count: str,
    applies: str,
    points: np.ndarray,
    edges: np.ndarray,
) -> dict:
    """The counts along the curve of the column ``count`` in the cells of
    ``edges`` (grid ``points``) over the rows where it applies (the 0/1
    column ``applies``), by state, and ``bins_not_applied``."""
    applied = [rows[rows[applies] == 1] for rows in sessions]
    return {
        "grid": points.tolist(),
        "edges": edges.tolist(),
        "bins_not_applied": int(
            sum(int((rows[applies] != 1).sum()) for rows in sessions)
        ),
        **_counts_on(applied, _cell_of(count, edges), state_index, STATES, points.size),
    }


def _value_counts(sessions: Sequence[pd.DataFrame]) -> dict:
    """The counts along the value (``series_form.value_cells``), by state."""
    points, edges = sf.value_cells()
    return {
        "grid": points.tolist(),
        "edges": edges.tolist(),
        **_counts_on(
            sessions, _cell_of(VALUE, edges), state_index, STATES, points.size
        ),
    }


def _well_counts(sessions: Sequence[pd.DataFrame]) -> dict:
    """The counts at each well (:data:`WELLS`), by state."""

    def cell(rows: pd.DataFrame) -> np.ndarray:
        index = pd.Index(WELLS).get_indexer(rows[WELL].to_numpy(dtype=np.int64))
        if np.any(index < 0):
            raise ValueError(f"a value of {WELL} is not a well of {WELLS}")
        return index

    return {
        "grid": list(WELLS),
        **_counts_on(sessions, cell, state_index, STATES, len(WELLS)),
    }


def _lag_counts(sessions: Sequence[pd.DataFrame]) -> dict:
    """The counts at each lag of :data:`LAGS`, by the past outcome's state
    (:data:`PAST_STATES`)."""
    names = [PAST_STATES[c] for c in sorted(PAST_STATES)]
    lags: dict = {"grid": list(LAGS)}
    for measure in ("visits", "bins", "at_risk_s"):
        lags[measure] = {name: [] for name in names}
    for column in PAST_OUTCOME_COLUMNS:
        counted = _counts_on(sessions, _one_cell, _past_state(column), names, 1)
        for measure in ("visits", "bins", "at_risk_s"):
            for name, values in counted[measure].items():
                lags[measure][name].append(values[0])
    return lags


# --- The family of a fit ------------------------------------------------------


@dataclass(frozen=True)
class SeriesFamily:
    """What a fit of the series models, and how it reads and counts its rows.

    The rate of a kind (:data:`RATE_FAMILY`, the default of
    :func:`fit_visit_rate`) is a Poisson model of each bin's event starts
    with the offset ``log(exposure)``; the kind given an event
    (``event_kind_model.KIND_FAMILY``) is a Bernoulli model on the events,
    with no offset. Both read the same terms and follow the same unit,
    penalty and neutral-filling rules.

    Attributes
    ----------
    name : str
    likelihood : Likelihood
    response : str
        The response column the fitter reads.
    offset : bool
        Whether the design has the offset ``log(exposure)``.
    kinds : tuple of str
        The values of ``kind`` a fit of the family takes.
    axis_counts : callable
        ``(sessions, model, settings) -> dict``: the counts along each
        curve's axis of one unit's rows (as :func:`axis_counts`), kept in
        each record's ``cohort_counts[AXIS_COUNTS]``.
    axis_measures : tuple of str
        The measures of each grid point and state in those counts.
    history_measures : tuple of str
        The measures of each cell of a history curve's lag axis there.
    past_kind : mapping of str to str
        Each history curve (its design name) -> the kind of its past events
        as the readings name it.
    models : mapping of str to SeriesModel
        The family's table of models: a model named in a fit is read from
        it (the rate's :data:`ALL_MODELS`; the kind model's own table).
    event_count : str or None
        The column of each row's events, which the cohort counts
        (``events_<step>``) sum; None for rows that are each one event.
    check_unit : callable or None
        ``sessions -> None``, on a unit's rows of each session (a mapping)
        before its design is built: raises ``sessions.UnitNotFitted`` for a unit
        the family cannot fit. None: no check.
    """

    name: str
    likelihood: Likelihood
    response: str
    offset: bool
    kinds: tuple[str, ...]
    axis_counts: Callable[..., dict]
    axis_measures: tuple[str, ...]
    history_measures: tuple[str, ...]
    past_kind: Mapping[str, str]
    models: Mapping[str, SeriesModel]
    event_count: str | None = RESPONSE
    check_unit: Callable[[Mapping[SessionKey, pd.DataFrame]], None] | None = None


#: The rate of one kind: Poisson on the bins, the offset ``log(exposure)``.
RATE_FAMILY = SeriesFamily(
    name="rate",
    likelihood=Poisson(),
    response=RESPONSE,
    offset=True,
    kinds=tuple(EVENT_KINDS),
    axis_counts=axis_counts,
    axis_measures=("visits", "bins", "at_risk_s"),
    history_measures=("pairs", "bins", "at_risk_s", "visits", "past_events"),
    past_kind={HISTORY_SELF_TERM: "same", HISTORY_OTHER_TERM: "other"},
    models=ALL_MODELS,
)


def model_reads(
    model: str | SeriesModel, family: SeriesFamily | None = None
) -> tuple[str, ...]:
    """The cohort rows' columns a model reads: the exposure, the family's
    response (``SeriesFamily.response``; :data:`RATE_FAMILY` by default) and
    its terms' columns."""
    family = RATE_FAMILY if family is None else family
    reads = [c for key in model_spec(model).terms for c in TERMS[key].reads]
    return tuple(dict.fromkeys([EXPOSURE, family.response, *reads]))


def model_rows(
    rows: pd.DataFrame,
    model: str | SeriesModel,
    settings: VisitRateSettings,
    family: SeriesFamily | None = None,
) -> tuple[pd.DataFrame, dict]:
    """A model's rows of one session: the cohort rows with every column the
    model reads (:func:`model_reads`), with the clocks on the log axis.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's cohort rows (``CohortRows.rows``).
    model : str or SeriesModel
    settings : VisitRateSettings
        Its ``axis_constant_s`` sets the log axis.
    family : SeriesFamily, optional
        The family whose rows these are (its response is read, its
        ``event_count`` counted); :data:`RATE_FAMILY` by default.

    Returns
    -------
    rows : pd.DataFrame
        The rows kept, with :data:`LOG_ARRIVAL` and :data:`LOG_LEAVING` for
        the clocks the model reads (and, for a model with a history curve,
        its lags on the log axis, ``event_history.LOG_COLUMNS``; for a model
        with the well term, each well's 0/1 column, :data:`WELL_COLUMNS`;
        for a model with the evidence slope, :data:`EVIDENCE`, NaN where the
        value or the uncertainty is missing; for a model with the recency's
        terms, ``models.recency_columns``; for a model with the indicator of
        the first visit after a patch switch, :data:`FIRST_VISIT`).
    counts : dict
        ``bins_missing`` (each column's missing values), the bins and their
        event starts ``missing_any`` (dropped: a missing column other than
        :data:`NEUTRAL_FILLED`, which the unit sets to the neutral value,
        :func:`unit_rows`) and ``model`` (kept), and the visits of the rows
        kept with a reward (``visits_rewarded``) and with none
        (``visits_omission``): what identifies the reward effect.
    """
    family = RATE_FAMILY if family is None else family
    read = list(model_reads(model, family))
    require_columns(
        rows,
        [*read, UNIT, VISIT_REWARDED],
        "the cohort rows (the visit covariates come from "
        "cohort_rows(..., qvals=qvals_table))",
    )
    missing = rows[read].isna()
    dropped_for = [c for c in read if c not in NEUTRAL_FILLED]
    any_missing = missing[dropped_for].any(axis=1).to_numpy()
    counts: dict = {"bins_missing": {c: int(missing[c].sum()) for c in read}}
    counts |= bins_and_events(rows.loc[any_missing], "missing_any", family.event_count)
    kept = rows.loc[~any_missing].reset_index(drop=True)
    for clock, column in LOG_CLOCK.items():
        if clock in read:
            kept[column] = settings.axis(kept[clock].to_numpy(dtype=float))
    for lags, column in eh.LOG_COLUMNS.items():
        if lags in read:
            kept[column] = eh.on_axis(kept[lags], settings.history_axis_constant_s)
    if WELL in read:
        kept = well_columns(kept)
    if RECENCY_KEY in model_spec(model).terms:
        kept = recency_columns(kept)
    if EVIDENCE_KEY in model_spec(model).terms:
        kept[EVIDENCE] = np.log1p(
            evidence_count(
                kept[VALUE].to_numpy(dtype=float),
                kept[UNCERTAINTY].to_numpy(dtype=float),
            )
        )
    if FIRST_VISIT_KEY in model_spec(model).terms:
        kept[FIRST_VISIT] = first_visit(kept)
    counts |= bins_and_events(kept, "model", family.event_count)
    visits = kept.groupby(UNIT)[VISIT_REWARDED].first()
    counts["visits_rewarded"] = int((visits == 1).sum())
    counts["visits_omission"] = int((visits == 0).sum())
    return kept, counts


def _summed(counts: Sequence[Mapping]) -> dict:
    """The cohort counts of a unit: its sessions' counts, summed key by key
    (a count summed, a nested mapping summed by its keys, a flag that must
    agree kept once). The counts of one session are themselves."""
    out: dict = {}
    for name in dict.fromkeys(k for c in counts for k in c):
        values = [c[name] for c in counts if name in c]
        if all(isinstance(v, Mapping) for v in values):
            out[name] = _summed(values)
        elif all(isinstance(v, bool | np.bool_) for v in values):
            if len(set(values)) > 1:
                raise ValueError(f"cohort count {name!r} differs between sessions")
            out[name] = values[0]
        elif all(isinstance(v, int | np.integer) for v in values):
            out[name] = int(sum(values))
        else:
            raise ValueError(f"cohort count {name!r} cannot be summed: {values}")
    return out


def _lag_curve_identified(sessions: Sequence[pd.DataFrame]) -> bool:
    """Whether the unit's rows identify the reward-history curve's
    unpenalized part.

    The curve's penalty leaves a constant and a line in log lag unpenalized;
    on a row they give ``sum_l r_l`` and ``sum_l r_l log l``. With each
    session's intercept, these columns must have full rank on the unit's
    rows. They do not when, in every session of the unit, every outcome is
    the same (each lag column constant in each session).
    """
    parts = [rows for rows in sessions if len(rows)]
    if not parts:
        return False
    lags = np.vstack(
        [p[list(PAST_OUTCOME_COLUMNS)].to_numpy(dtype=float) for p in parts]
    )
    sizes = [len(p) for p in parts]
    indicators = np.repeat(np.eye(len(parts)), sizes, axis=0)
    columns = np.column_stack(
        [indicators, lags.sum(axis=1), lags @ np.log(np.asarray(LAGS))]
    )
    return np.linalg.matrix_rank(columns) == columns.shape[1]


def _filled_counts(pooled: pd.DataFrame, where: np.ndarray) -> dict:
    """The visits, bins and at-risk seconds of the rows ``where``, in all and
    by ``qvals_missing_reason`` (``by_reason``)."""

    def measured(rows: pd.DataFrame) -> dict:
        return {
            "visits": int(len(rows.drop_duplicates(["_session", UNIT]))),
            "bins": int(len(rows)),
            "at_risk_s": float(rows[EXPOSURE].sum()),
        }

    rows = pooled.loc[where]
    by_reason = {}
    if "qvals_missing_reason" in rows:
        reasons = rows["qvals_missing_reason"].fillna("none").astype(str)
        by_reason = {
            reason: measured(part) for reason, part in rows.groupby(reasons.to_numpy())
        }
    return {**measured(rows), "by_reason": by_reason}


def unit_rows(
    sessions: Mapping[SessionKey, pd.DataFrame],
    model: str | SeriesModel,
    settings: VisitRateSettings,
    *,
    covariate_scale: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[dict[SessionKey, pd.DataFrame], dict]:
    """The unit step: one unit's model rows with what the unit sets.

    For the terms of ``model``:

    - ``value``, ``uncert``, ``rel_value``, the log evidence count
      (:data:`EVIDENCE`): a visit with no value (or no uncertainty, relative
      value or evidence count) gets
      the neutral value, the unit's mean over its visits with one (each visit
      once), so the centered covariate is 0 there (the author's reading, by
      analogy, of the lead's rule that a count curve applies only after a
      real change, neutral before it; these visits are mostly the sessions'
      final omission visits, ``visit_covariates``).
    - ``rew:value``: :data:`REW_X_VALUE`, ``rew`` times the value less the
      unit's mean value over its visits (the centering constant, recorded).
    - a count curve: the count on ``log(1 + n)`` (:data:`LOG_COUNT`) and its
      level and ``by`` (:data:`APPLIES`): 1 where the count is known and the
      visit is after the session's first real change or switch (for the
      visits until a switch, in a stay that a switch ends); else 0, where
      neither the level nor the curve contributes (a missing rule-change count
      is neutral).

    Nothing is dropped; the rows set to a neutral value are counted.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The unit's model rows of each session (:func:`model_rows`).
    model : str or SeriesModel
    settings : VisitRateSettings
    covariate_scale : mapping, optional
        The ``covariate_scale`` of another unit step's record (the training
        rows of a held-out score, or the bins of the kind model's design):
        its means and centering constant are applied to these rows, and none
        is computed from them. None computes them from these rows.

    Returns
    -------
    sessions : dict
        The rows, with the columns above.
    record : dict
        ``covariate_scale`` (for value, uncertainty, relative value and the
        log evidence count: the mean and SD over
        the unit's visits, the visits with a value, and the centering constant
        of ``rew:value``; a slope per raw unit times the SD is the slope per
        SD of the unit's visits) and ``neutral_filled`` (per covariate, the
        visits, bins and at-risk seconds set to the neutral value, the visits
        by reason; per count curve, those where it does not apply).

    Raises
    ------
    UnitNotFitted
        If no visit of the unit has a value (or an uncertainty) the model
        reads, or it is the same on every visit of the unit (not checked
        with ``covariate_scale``).
    """
    terms = model_spec(model).terms
    record: dict = {"covariate_scale": {}, "neutral_filled": {}}
    reads = {c for key in terms for c in TERMS[key].reads}
    # The visit covariates set to the neutral value where missing.
    filled_columns = [c for c in (VALUE, UNCERTAINTY, RELATIVE_VALUE) if c in reads]
    if EVIDENCE_KEY in terms:
        filled_columns.append(EVIDENCE)
    # The columns the unit step reads over the unit's rows (none for a model
    # without a visit covariate or a count curve: its rows are given back).
    pooled_reads = list(filled_columns)
    for key, count in COUNT_TERMS.items():
        if key in terms:
            pooled_reads += [count, COUNT_FLAG[count]]
    if not pooled_reads:
        return dict(sessions), record
    out = {key: rows.copy() for key, rows in sessions.items()}
    pooled_reads += [UNIT, EXPOSURE, "qvals_missing_reason"]
    parts = [
        rows[[c for c in pooled_reads if c in rows]].assign(_session=i)
        for i, rows in enumerate(out.values())
        if len(rows)
    ]
    if not parts:
        return out, record
    pooled = pd.concat(parts, ignore_index=True)
    for column in filled_columns:
        scale, filled = _fill_neutral(
            out,
            pooled,
            column,
            None if covariate_scale is None else covariate_scale[column],
        )
        record["covariate_scale"][column] = scale
        record["neutral_filled"][column] = filled
    if REW_X_VALUE_KEY in terms:
        _add_rew_x_value(out, record["covariate_scale"][VALUE])
    for key, count in COUNT_TERMS.items():
        if key in terms:
            record["neutral_filled"][count] = _add_count_columns(out, pooled, count)
    return out, record


def _fill_neutral(
    out: Mapping[SessionKey, pd.DataFrame],
    pooled: pd.DataFrame,
    column: str,
    given: Mapping[str, float] | None,
) -> tuple[dict, dict]:
    """Value, uncertainty, relative value or the log evidence count: each
    missing value of ``column`` set to the unit's mean over its visits
    (``given``'s, when another unit step's scale is given), in place in
    ``out``.

    Returns
    -------
    scale : dict
        ``visit_mean``, ``visit_sd`` and ``n_visits_known`` (a copy of
        ``given`` when given).
    filled : dict
        :func:`_filled_counts` of the rows set to the mean.

    Raises
    ------
    UnitNotFitted
        If, with no ``given``, no visit of the unit has ``column`` or it is
        the same on every visit.
    """
    if given is not None:
        scale = dict(given)
    else:
        visits = pooled.drop_duplicates(["_session", UNIT])[column].dropna()
        if visits.empty:
            raise UnitNotFitted(f"no_known_value: no visit of the unit has {column}")
        if visits.nunique() < 2:
            raise UnitNotFitted(f"constant_covariate: {column} is constant in the unit")
        scale = {
            "visit_mean": float(visits.mean()),
            "visit_sd": float(visits.std(ddof=0)),
            "n_visits_known": int(len(visits)),
        }
    filled = _filled_counts(pooled, pooled[column].isna().to_numpy())
    for rows in out.values():
        rows[column] = rows[column].fillna(scale["visit_mean"])
    return scale, filled


def _add_rew_x_value(out: Mapping[SessionKey, pd.DataFrame], scale: dict) -> None:
    """:data:`REW_X_VALUE` in place in ``out``: ``rew`` times the value less
    the centering constant, ``scale``'s ``rew_x_value_center`` (set to its
    ``visit_mean`` when absent, and so recorded)."""
    center = scale.setdefault("rew_x_value_center", scale["visit_mean"])
    for rows in out.values():
        rows[REW_X_VALUE] = rows[REWARD] * (rows[VALUE] - center)


def _add_count_columns(
    out: Mapping[SessionKey, pd.DataFrame], pooled: pd.DataFrame, count: str
) -> dict:
    """A count curve's columns in place in ``out``: the count on
    ``log(1 + n)`` (:data:`LOG_COUNT`, 0 where missing) and its level and
    ``by`` (:data:`APPLIES`: 1 where :func:`models.curve_applies`). Returns the rows
    whose count is missing and those where the curve does not apply
    (:func:`_filled_counts` of each)."""
    for rows in out.values():
        rows[LOG_COUNT[count]] = np.log1p(rows[count].fillna(0.0).to_numpy(dtype=float))
        rows[APPLIES[count]] = curve_applies(rows, count).astype(float)
    known = pooled[count].notna().to_numpy()
    not_applied = ~curve_applies(pooled, count)
    return {
        "missing": _filled_counts(pooled, ~known),
        "not_applied": _filled_counts(pooled, not_applied),
    }


# --- The fit -------------------------------------------------------------------


class PreparedCohort(Mapping):
    """A cohort (session key -> :class:`CohortRows`) with the design cache
    its fits share (:func:`prepare_cohort`).

    It reads as the cohort itself. Given to :func:`fit_visit_rate` in place
    of the cohort, each fit reads from the cache the design columns that a
    fit before it computed at rows of the same values (another model with the
    term, the other kind's fit for a term that does not read the kind, a
    day's fit of another model), and keeps there those it computes: the
    numbers are those of the cohort alone, to the bit (``design.DesignCache``).

    Attributes
    ----------
    rows : mapping of (animal, session_date, epoch) to CohortRows
    cache : DesignCache
    """

    def __init__(
        self, rows: Mapping[SessionKey, CohortRows], cache: DesignCache
    ) -> None:
        self.rows, self.cache = rows, cache

    def __getitem__(self, key: SessionKey) -> CohortRows:
        return self.rows[key]

    def __iter__(self):
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)


def prepare_cohort(
    cohort: Mapping[SessionKey, CohortRows], cache: DesignCache | None = None
) -> PreparedCohort:
    """The cohort with a design cache for its fits (:class:`PreparedCohort`).

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
    cache : DesignCache, optional
        A cache to share with another cohort of the same bins (the other
        kind's); a new one when None.
    """
    return PreparedCohort(cohort, DesignCache() if cache is None else cache)


class VisitRateFit(NamedTuple):
    """One model's fit of one kind over a set of sessions.

    Attributes
    ----------
    spec : SeriesModel
        The model fitted (its terms, layer and parent; :attr:`model` is its
        name). A reader takes the model's terms from it, not from its name.
    kind : str
    settings : VisitRateSettings
    designs : dict of tuple to Design or None
        Each unit's design, by the unit's key (``FitRecord.unit_key``),
        built on the unit's own rows; None for a unit that cannot be fitted
        for a term (its record's ``no_fit`` says why).
    records : list of FitRecord
        One per unit of the fit, in the order of each unit's first session
        given; ``cohort_counts`` holds the cohort step's counts too, summed
        over the unit's sessions, the model's counts and the counts along
        each curve's axis (:data:`AXIS_COUNTS`); ``model_settings``
        (``series_form.model_settings``, the same keys for every unit) names the
        model, its layer, parent and terms, the axis and its constant, the
        penalty rule (and, at a day or a session, the animal fit the
        penalties are held from), the held and start penalties, the weak
        prior SD, the terms the unit's design leaves out and the unit step's
        constants.
    animal_fit : VisitRateFit or None
        At ``fit_by`` day or session, the animal fit whose penalties the
        units hold; None at the animal.
    family : SeriesFamily
        What the fit models (:data:`RATE_FAMILY`, the rate of ``kind``).
    """

    spec: SeriesModel
    kind: str
    settings: VisitRateSettings
    designs: dict[tuple, Design | None]
    records: list[FitRecord]
    animal_fit: VisitRateFit | None = None
    family: SeriesFamily = RATE_FAMILY

    @property
    def model(self) -> str:
        """The model's name (``spec.name``)."""
        return self.spec.name

    def design_of(self, record: FitRecord) -> Design | None:
        """The design of a record's unit (None for a unit not fitted)."""
        return self.designs[record.unit_key]


def _fitted_rows(
    record: FitRecord, sessions: Mapping[SessionKey, pd.DataFrame]
) -> list[pd.DataFrame]:
    """The rows one unit's fit used: each session with rows in the fit, whole.

    Raises
    ------
    ValueError
        If the fit kept only part of a session's rows: the counts along the
        axis could not say which rows the fit used.
    """
    out = []
    for entry, key in zip(record.sessions, record.session_keys, strict=True):
        if entry["n_rows"] == 0:
            continue
        rows = sessions[key]
        if entry["n_rows"] != len(rows):
            raise ValueError(
                f"session {'/'.join(key)}: "
                f"the fit used {entry['n_rows']} of its {len(rows)} rows; the counts "
                "along the axis count whole sessions"
            )
        out.append(rows)
    return out


#: The rules by which a unit's design leaves a term out
#: (``series_form.unit_keys``): the reward-effect curve leaves a unit with no
#: row of ``rew`` 1, a count curve a unit with no row where it applies, the
#: recency curve a unit with no row of a well visited before (none can be
#: centered on the unit's rows, and none has data there).
_UNIT_KEY_RULES: tuple[tuple[str, str, str], ...] = (
    (REWARD_EFFECT_KEY, REWARD, "the unit has no row with rew 1"),
    *(
        (key, APPLIES[count], "the unit has no row where the curve applies")
        for key, count in COUNT_TERMS.items()
    ),
    (
        RECENCY_KEY,
        VISITED_BEFORE,
        "the unit has no row of a well visited before",
    ),
)


def _session_rows(
    cohort: Mapping[SessionKey, CohortRows],
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    family: SeriesFamily,
) -> tuple[dict, dict, dict]:
    """Each session's model rows (:func:`model_rows`), its design rows (the
    rows of the kind given an event give them, rows of the rate family;
    ``CohortRows`` checks that) and its counts.

    Raises
    ------
    ValueError
        If a session's rows are of another kind.
    """
    sessions, design_sessions, counts = {}, {}, {}
    for key, rows in cohort.items():
        if rows.kind != kind:
            raise ValueError(
                f"session {'/'.join(key)}: rows of {rows.kind}, not {kind}"
            )
        sessions[key], own_counts = model_rows(rows.rows, spec, settings, family)
        if rows.design_rows is not None:
            design_sessions[key], own_counts["design_rows"] = model_rows(
                rows.design_rows, spec, settings, RATE_FAMILY
            )
        counts[key] = rows.counts | own_counts
    return sessions, design_sessions, counts


def _prepared_unit(
    own: Mapping[SessionKey, pd.DataFrame],
    design_own: Mapping[SessionKey, pd.DataFrame] | None,
    spec: SeriesModel,
    settings: VisitRateSettings,
    family: SeriesFamily,
    unit_counts: dict,
) -> tuple[dict, dict, dict]:
    """A unit's rows ready for its design and fit: the unit step
    (:func:`unit_rows`; with design rows, their constants applied to the
    rows fitted), the family's check, and, for a model with the
    reward-history curve, the check that the unit identifies it (counted in
    ``unit_counts`` as ``bins_lag_curve_not_identified``).

    Returns
    -------
    own : dict
        The rows fitted, by session.
    design_own : dict
        The rows the design is built on, by session (``own`` without
        design rows).
    prepared : dict
        The unit step's record (``covariate_scale``, ``neutral_filled`` of
        the rows fitted).

    Raises
    ------
    UnitNotFitted
        If the unit step or the family's check refuses the unit, or the
        unit's rows do not identify the reward-history curve
        (``lag_curve_not_identified``).
    """
    if design_own is not None:
        # the constants from the design rows, applied to the rows fitted
        design_own, prepared = unit_rows(design_own, spec, settings)
        own, filled = unit_rows(
            own, spec, settings, covariate_scale=prepared["covariate_scale"]
        )
        prepared = {**prepared, "neutral_filled": filled["neutral_filled"]}
    else:
        own, prepared = unit_rows(own, spec, settings)
        design_own = own
    if family.check_unit is not None:
        family.check_unit(own)
    if REWARD_HISTORY_KEY in spec.terms:
        identified = _lag_curve_identified(list(own.values()))
        rows = pd.concat(list(own.values()), ignore_index=True)
        unit_counts |= bins_and_events(
            rows.iloc[: 0 if identified else len(rows)],
            "lag_curve_not_identified",
            family.event_count,
        )
        if not identified:
            raise UnitNotFitted(
                "lag_curve_not_identified: every past outcome is the same in each "
                "session of the unit"
            )
    return dict(own), dict(design_own), prepared


def build_unit_design(
    own: Mapping[SessionKey, pd.DataFrame],
    *,
    spec: SeriesModel,
    settings: VisitRateSettings,
    family: SeriesFamily,
    counts: Mapping[SessionKey, dict],
    design_sessions: Mapping[SessionKey, pd.DataFrame],
    built: dict[tuple, tuple[dict, dict, dict]],
    cache: DesignCache | None = None,
    stored_basis: Mapping[str, Mapping] | None = None,
) -> UnitDesign:
    """One unit's rows prepared and its design built on them, the builder
    :func:`fit_visit_rate` gives ``sessions.fit_units``; the unit step's
    record kept in ``built``.

    Parameters
    ----------
    own : mapping of (animal, session_date, epoch) to pd.DataFrame
        The unit's model rows of each session (:func:`model_rows`).
    spec : SeriesModel
    settings : VisitRateSettings
    family : SeriesFamily
    counts : mapping of (animal, session_date, epoch) to dict
        Each session's counts (``_session_rows``).
    design_sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's design rows (``CohortRows.design_rows``); empty when
        the design is built on the rows fitted.
    built : dict
        Unit key -> ``(unit counts, the unit step's record, the terms left
        out)``, written here.
    cache : DesignCache, optional
    stored_basis : mapping, optional
        The unit's stored basis record (``FitRecord.basis``): its curves'
        constraints are read from it, not computed (``design.build_design``).

    Returns
    -------
    UnitDesign
        The design (at the design's penalties) and the rows fitted.

    Raises
    ------
    UnitNotFitted
        If the unit step, the family's check or the reward-history curve
        refuses the unit (:func:`_prepared_unit`).
    ValueError
        If the unit has no rows of the model.
    """
    plain = settings.plain()
    keys = list(own)
    unit = unit_key(keys[0], settings.fit_by)
    unit_counts = _summed([counts[key] for key in keys])
    built[unit] = (unit_counts, {}, {})
    if not any(len(part) for part in own.values()):
        raise ValueError(
            f"unit {'/'.join(unit)}: no rows of model {spec.name} (every bin of "
            "its sessions lacks a column the model reads, or none is given)"
        )
    own, design_own, prepared = _prepared_unit(
        own,
        {key: design_sessions[key] for key in keys} if design_sessions else None,
        spec,
        settings,
        family,
        unit_counts,
    )
    keys_of_unit, left = sf.unit_keys(spec, list(design_own.values()), _UNIT_KEY_RULES)
    built[unit] = (unit_counts, prepared, left)
    terms = terms_of(keys_of_unit, plain, offset=family.offset)
    # the columns the design reads, of every session of the unit
    reads = list(term_reads(terms))
    on = pd.concat([rows[reads] for rows in design_own.values()], ignore_index=True)
    design = build_design(
        terms,
        on,
        intercept=True,
        baseline=BASELINE,
        cache=cache,
        stored_basis=stored_basis,
    )
    require_weak_penalty(design)
    return UnitDesign(design, own)


def fit_visit_rate(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    model: str | SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    table_sha256: Mapping[str, str] | None = None,
    animal_fit: VisitRateFit | None = None,
    family: SeriesFamily = RATE_FAMILY,
    collinearity: bool = True,
    record_step_limit: bool = False,
) -> VisitRateFit:
    """Fit one model of one kind in every unit of the sessions given.

    Each session's rows are the model's (:func:`model_rows`). For each unit
    of ``settings.fit_by`` the design is built on the unit's own rows
    (:func:`build_visit_rate_design`; a unit with no row of ``rew`` 1 leaves
    out the reward-effect curve), or, where the cohort gives
    ``CohortRows.design_rows``, on the unit's design rows: their unit step's
    constants (``covariate_scale``) are applied to the rows fitted, and the
    design's centering, constraints and scales are theirs. The loop over the
    units, the fit of each and the penalty rule are the fitter's
    (``sessions.fit_units``, with this module's builder of a unit's rows and
    design), each session with its own intercept. The curves' penalties
    follow ``sessions.PENALTY_RULES``: at the animal, chosen by REML on the
    animal's rows; at a day or a session, held at the values the fit of the
    unit's animal chose (``animal_fit``, or fitted here first on the same
    sessions; ``sessions.held_from``). A curve of ``held_log_penalties`` is
    held at every unit. A unit that cannot identify the reward-history curve
    of a model with it (:func:`_lag_curve_identified`) is not fitted, with
    the reason ``lag_curve_not_identified``.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of the kind (:func:`cohort_rows`); a
        :class:`PreparedCohort` shares its design cache with the other fits
        given it (the same numbers, each design column computed once).
    model : str or SeriesModel
        A model of ``family.models`` by name, or a model given whole (a
        model given whole may not take the name of another model of that
        table).
    kind : {"SWR", "No SWR"}
    settings : VisitRateSettings
    table_sha256 : mapping of str to str, optional
        The tables the rows were read from -> their hashes; recorded.
    animal_fit : VisitRateFit, optional
        At ``fit_by`` day or session: the animal fit of the same model, kind
        and settings (but ``fit_by``) to hold the penalties from; None fits
        it first. Not read at the animal.
    family : SeriesFamily
        What is fitted: the rate of ``kind`` (:data:`RATE_FAMILY`), or the
        kind given an event (``event_kind_model.fit_event_kind``). A unit
        that ``family.check_unit`` refuses gets a record with the reason in
        ``no_fit``.
    collinearity : bool
        Measure the terms' collinearity in each unit's record
        (``sessions.fit_units``); False for a fit no reader of the
        collinearity reads (a held-out fold fit).
    record_step_limit : bool
        As ``sessions.fit_units``: a day whose fit ends at the step limit has
        a record without a value. The full-data fits of a run are made so; a
        held-out fold fit is not (the held-out loop records the refusal).

    Returns
    -------
    VisitRateFit

    Raises
    ------
    NotBuiltError
        If the model has a term not built yet.
    ValueError
        If a session's rows are of another kind; a unit has no rows of the
        model; ``animal_fit`` is of another model, kind or setting, or lacks
        an animal of the sessions.
    """
    spec = model_spec(model, family.models)
    model_terms(spec, settings)
    if kind not in family.kinds:
        raise ValueError(f"kind must be one of {list(family.kinds)}: {kind!r}")
    animal_fit = sf.resolve_animal_fit(
        animal_fit,
        spec,
        kind,
        settings,
        lambda animal_settings: fit_visit_rate(
            cohort,
            model=spec,
            kind=kind,
            settings=animal_settings,
            table_sha256=table_sha256,
            family=family,
        ),
        family=family,
    )
    # The prepared cohort's cache; else one for this call: the pooled design
    # check and each unit's fit read each design column once.
    cache = cohort.cache if isinstance(cohort, PreparedCohort) else DesignCache()
    sessions, design_sessions, counts = _session_rows(
        cohort, spec, kind, settings, family
    )
    plain = settings.plain()
    built: dict[tuple, tuple[dict, dict, dict]] = {}
    unit_design = partial(
        build_unit_design,
        spec=spec,
        settings=settings,
        family=family,
        counts=counts,
        design_sessions=design_sessions,
        built=built,
        cache=cache,
    )

    fits = fit_units(
        unit_design,
        sessions,
        family.likelihood,
        model=spec.name,
        kind=kind,
        response=family.response,
        unit=UNIT,
        table_sha256=dict(table_sha256 or {}),
        fit_by=settings.fit_by,
        reml_terms=curve_terms(terms_of(spec.terms, plain, offset=family.offset)),
        held_log_penalties=settings.held_log_penalties,
        start_log_penalties=settings.start_log_penalties,
        penalties_from=None if animal_fit is None else animal_fit.records,
        cache=cache,
        collinearity=collinearity,
        record_step_limit=record_step_limit,
    )
    designs, records = {}, []
    for fit in fits:
        record = fit.record
        unit_counts, prepared, left = built[record.unit_key]
        if fit.design is None:
            record = replace(
                record,
                cohort_counts={**record.cohort_counts, **unit_counts, AXIS_COUNTS: {}},
                model_settings=sf.model_settings(
                    spec,
                    settings,
                    left={},
                    from_animal=None,
                    start={},
                    covariate_scale={},
                ),
            )
        else:
            record = replace(
                record,
                cohort_counts={
                    **record.cohort_counts,
                    **unit_counts,
                    "neutral_filled": prepared["neutral_filled"],
                    AXIS_COUNTS: family.axis_counts(
                        _fitted_rows(record, fit.sessions), spec, settings
                    ),
                },
                model_settings=sf.model_settings(
                    spec,
                    settings,
                    left=left,
                    from_animal=fit.held_from,
                    start=fit.start,
                    covariate_scale=prepared["covariate_scale"],
                ),
            )
        designs[record.unit_key] = fit.design
        records.append(record)
    return VisitRateFit(spec, kind, settings, designs, records, animal_fit, family)


def rebuild_designs(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    records: Sequence[FitRecord],
    family: SeriesFamily = RATE_FAMILY,
    fit: str = "the stored fit",
    cache: DesignCache | None = None,
) -> dict[tuple, RebuiltUnit | None]:
    """Every unit's design of a stored fit, built again: from the model's
    entry, the settings, the cohort rows and each record's stored
    constraints (``stored_designs.rebuild_units``, with
    :func:`build_unit_design`), at the penalties each unit was fitted with.
    ``stored_designs.check_unit`` checks each against its record.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        The stored cohort rows of the kind, as the fit was given them.
    spec : SeriesModel
        The model fitted (``VisitRateFit.spec``).
    kind : str
    settings : VisitRateSettings
        The fit's settings (``VisitRateFit.settings``).
    records : sequence of FitRecord
        The stored fit's records.
    family : SeriesFamily
        What the fit models (``VisitRateFit.family``).
    fit : str
        The stored fit's name in a refusal.
    cache : DesignCache, optional
        Given to each unit's build (``build_unit_design``).

    Returns
    -------
    dict of tuple to RebuiltUnit or None
        Unit key -> its rebuilt design (None for a unit the unit step
        refuses, as it refused it at the fit).

    Raises
    ------
    RebuiltDesignMismatch
        If the units, or a unit's refusal, are not the stored fit's.
    """
    sessions, design_sessions, counts = _session_rows(
        cohort, spec, kind, settings, family
    )
    built: dict[tuple, tuple[dict, dict, dict]] = {}

    def build(
        own: Mapping[SessionKey, pd.DataFrame], stored_basis: Mapping[str, Mapping]
    ) -> tuple[UnitDesign, dict, dict]:
        given = build_unit_design(
            own,
            spec=spec,
            settings=settings,
            family=family,
            counts=counts,
            design_sessions=design_sessions,
            built=built,
            cache=cache,
            stored_basis=stored_basis,
        )
        _, prepared, left = built[unit_key(next(iter(own)), settings.fit_by)]
        return given, left, prepared["covariate_scale"]

    return rebuild_units(sessions, records, build, fit_by=settings.fit_by, fit=fit)
