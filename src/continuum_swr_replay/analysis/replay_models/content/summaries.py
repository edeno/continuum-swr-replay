"""The content series' values and curves, per unit of the fit and over units.

The readings of the content series (``models``) in the rate series'
table shapes (``rate.summaries``), so that the readings over units
(``series_readings``) read these tables as they are:

- each simple coefficient of a unit (:func:`unit_estimands`): a place level
  against a far well (``place_<place>``), ``rew:<place>``, the surprise
  ``surprise:<place>``, the relative value ``relative_value:<place>``, the
  value and uncertainty slopes (and
  ``joint:unc-visited``'s uncertainty slope on the visited far wells,
  ``uncert_visited_arm``; ``joint:evidence``'s slope on the log evidence count
  there, ``evidence_visited_arm``), the levels after a patch switch (by place
  and on the patch just left) and after a rule change (by place), the first
  visit after a switch (``joint:first-visit``), the level before a switch
  (``joint:before-switch``) and the current well's own level
  (``current_well:<well>``, the six summing to zero); with its variance, on
  one of :data:`SCALES`. And, read with the cohort rows: the reward effect on
  each place at the times the unit's events start
  (``rew_at_event_times:<place>``; the rate series' reading,
  ``series_readings.event_averaged_value``) and each place's fitted share
  averaged over the unit's events (``share_<place>``, :func:`_share_estimands`).
  A coefficient is a log odds ratio of an arm's share within the event (the
  grouped softmax). In an animal's fit a place level is the mean of its active
  day copies (``models.PER_DAY``), with the copies left out counted;
  :func:`day_levels` reads each day's copy.
- each curve of a unit with its pointwise and simultaneous band, by the rate
  series' one function (``series_readings.unit_curve_rows``), each labeled by
  its place (the column ``place``): :func:`clock_curves` (time since arrival
  and time until leaving, on each place's rows), :func:`place_clock_curves`
  (a coded place's level plus its clock curve), :func:`reward_effect_curves`
  (``rew:<place>`` plus the place's reward-effect curve over time since
  arrival), :func:`drift_curves`, :func:`lag_curves` (the arm's reward history
  over lags 1 to 10, far-well rows), :func:`familiarity_curves` (whether the
  arm's visit k back exists, far-well rows), :func:`recency_curves` (trials
  since the arm's last visit, visited far-well rows),
  :func:`count_effect_curves` (the level after the change plus the curve, by
  place) and :func:`value_curves` (the value as a smooth,
  ``joint:value-smooth``, against value 0.5).
- over the animals for each kind and for SWR less No SWR, and the spread over
  days: ``series_readings.summarize_estimands``,
  ``curve_over_animals`` and ``spread_over_days``.

In an animal's fit a place level is the mean of its active day copies; a copy
left out drops that place's rows on that day from the fit (``models``, the
place levels per day), and ``copies_left_out`` counts them.

Every value that cannot exist is NaN with its reason in ``why_no_value``
(``series_form.NO_VALUE_REASONS``). The counts along each curve's axis
(``design.axis_counts``, held in each record's ``cohort_counts``)
are joined to each curve point: ``events`` and ``rows`` in the point's cell
over the rows where the curve applies (for the reward effect, those of the
place's rows in each reward state, ``events_<state>`` and ``rows_<state>``;
NaN for a unit not fitted). Nothing is judged on them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.contrasts import (
    coefficient_contrast,
    evaluate_contrast,
)
from continuum_swr_replay.analysis.regression.design import (
    Design,
)
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.data_loaders.constants import WELL_ARMS

from .. import content_cohort
from .. import series_form as sf
from .. import series_readings as sr
from . import design as content_design
from . import fit as content_fit
from . import models as content_models

__all__ = [
    "ESTIMANDS",
    "LEAVING_CONTRAST",
    "LEAVING_CONTRAST_TIMES_S",
    "PLACE_CLOCK_CURVES",
    "PLACE_LEVELS",
    "PLACE_TYPICAL",
    "REWARD_AT_EVENT_TIMES",
    "SCALES",
    "SHARES",
    "clock_curves",
    "compare_models",
    "count_effect_curves",
    "day_levels",
    "drift_curves",
    "familiarity_curves",
    "lag_curves",
    "place_clock_curves",
    "place_clock_rows",
    "recency_curves",
    "reward_effect_curves",
    "reward_effect_rows",
    "unit_estimands",
    "value_curves",
]

REWARD_AT_EVENT_TIMES = sr.REWARD_AT_EVENT_TIMES

_PLACES = content_cohort.EFFECT_PLACES


def _slope_name(column: str) -> str:
    """The coefficient of a slope fitted on the leaf rows."""
    return f"{column}:{content_cohort.LEAF}=1"


def _place_level(place: str) -> str:
    """The coefficient of a coded place level (``terms.term_name``)."""
    return f"{content_cohort.PLACE}[{place}]"


#: The leaving contrast (no figure; its curve is Figure 5b's model cell; the
#: lead, 2026-12-03), by place: a
#: place's odds against a far well's in the last 0.25 s before leaving over
#: the same odds 2 s before leaving, the two times (s before the poke-out)
#: named here once.
LEAVING_CONTRAST = "leaving_quarter_s_vs_2_s"
LEAVING_CONTRAST_TIMES_S: tuple[float, float] = (0.25, 2.0)

#: The place levels' estimand ids (the coded places), by place.
PLACE_LEVELS: dict[str, str] = {
    p: f"place_{p}"
    for p in content_cohort.PLACES
    if p != content_cohort.REFERENCE_PLACE and p not in content_cohort.UNCODED_PLACES
}
#: The levels of the current patch's wells at a typical visit, by place: the
#: place's level with its well visited as long ago as it was at the unit's
#: events, against a far well visited as long ago and as often as the far wells
#: were (:func:`_typical_row`). The level itself (:data:`PLACE_LEVELS`) is with
#: these terms held equal. Only in a model with the recency curve; elsewhere the level is both.
PLACE_TYPICAL: dict[str, str] = {
    p: f"place_{p}_typical" for p in content_cohort.NEVER_VISITED
}
#: The fitted shares' estimand ids (each place's fitted share averaged over
#: the unit's events, :func:`_share_estimands`), by place.
SHARES: dict[str, str] = {p: f"share_{p}" for p in content_cohort.PLACES}


def _centered(column: str) -> str:
    """The design column of a 0/1 column's level: its centered column for a
    level by place (``models.CENTERED``), else itself (the leaf arms of the
    patch just left)."""
    return content_models.CENTERED.get(column, column)


#: Each simple coefficient that is read: its estimand id -> its coefficient's
#: name, the column it is per SD of, and the key of its term. A level by place
#: of a 0/1 variable (``models.CENTERED``, the column centered on the unit's
#: mean over its events) is read per raw unit on both scales: its value is
#: the difference of the variable 1 against 0, as before the centering.
ESTIMANDS: dict[str, tuple[str, str, str]] = {
    **{
        estimand: (_place_level(p), "", content_models.PLACE_KEY)
        for p, estimand in PLACE_LEVELS.items()
    },
    # the level at the recencies of the unit's events (:func:`_typical_places`)
    **dict.fromkeys(PLACE_TYPICAL.values(), ("", "", content_models.RECENCY_KEY)),
    # read with the cohort rows (:func:`_share_estimands`): the same on both
    # scales
    **dict.fromkeys(SHARES.values(), ("", "", content_models.PLACE_KEY)),
    **{
        f"rew:{p}": (
            _centered(content_cohort.REW_X_PLACE[p]),
            _centered(content_cohort.REW_X_PLACE[p]),
            content_models.REW_KEYS[p],
        )
        for p in _PLACES
    },
    # read as rew:<place> is (per raw unit on both scales), from the
    # coefficient and the reward-effect curve (:func:`_event_time_estimands`)
    **{
        f"{REWARD_AT_EVENT_TIMES}:{p}": (
            _centered(content_cohort.REW_X_PLACE[p]),
            _centered(content_cohort.REW_X_PLACE[p]),
            content_models.REWARD_EFFECT_KEYS[p],
        )
        for p in _PLACES
    },
    # the leaving clock's curve on the place's rows at two times
    # (:func:`_leaving_contrast`): a log odds ratio, the same on both scales
    **{
        f"{LEAVING_CONTRAST}:{p}": ("", "", content_models.LEAVING_KEYS[p])
        for p in _PLACES
    },
    "value_arm": (
        _slope_name(content_cohort.VALUE_ARM),
        content_cohort.VALUE_ARM,
        content_models.VALUE_KEY,
    ),
    # the reward effect on the place per unit of the current well's value
    # (per SD of the surprise column over the unit's rows, or per raw unit)
    **{
        f"surprise:{p}": (
            content_models.SURPRISE[p],
            content_models.SURPRISE[p],
            content_models.SURPRISE_KEYS[p],
        )
        for p in _PLACES
    },
    # Q-relative-value and joint:relative-value only: the change of the
    # place's log share ratio per unit of the relative value (per SD of its
    # column over the unit's rows, or per raw unit)
    **{
        f"relative_value:{p}": (
            content_models.RELATIVE_VALUE[p],
            content_models.RELATIVE_VALUE[p],
            content_models.RELATIVE_VALUE_KEYS[p],
        )
        for p in _PLACES
    },
    "uncert_arm": (
        _slope_name(content_cohort.UNCERT_ARM),
        content_cohort.UNCERT_ARM,
        content_models.UNCERTAINTY_KEY,
    ),
    # joint:unc-visited only: the uncertainty slope on the visited far wells,
    # per SD of its deviation within the event over the unit's visited
    # far-well rows (or per raw unit)
    "uncert_visited_arm": (
        f"{content_models.UNCERT_VISITED}:{content_cohort.FAR_VISITED}=1",
        content_models.UNCERT_VISITED,
        content_models.UNCERTAINTY_VISITED_KEY,
    ),
    # joint:evidence only: the slope on the log evidence count on the visited
    # far wells, per SD of its deviation within the event over the unit's
    # visited far-well rows (or per raw unit)
    "evidence_visited_arm": (
        f"{content_models.EVIDENCE_VISITED}:{content_cohort.FAR_VISITED}=1",
        content_models.EVIDENCE_VISITED,
        content_models.EVIDENCE_VISITED_KEY,
    ),
    **{
        f"after_patch_switch:{p}": (
            _centered(content_cohort.PATCH_SWITCH_APPLIES[p]),
            _centered(content_cohort.PATCH_SWITCH_APPLIES[p]),
            content_models.PATCH_SWITCH_KEYS[p],
        )
        for p in content_cohort.SWITCH_PLACES
    },
    **{
        f"after_rule_change:{p}": (
            _centered(content_cohort.RULE_CHANGE_APPLIES[p]),
            _centered(content_cohort.RULE_CHANGE_APPLIES[p]),
            content_models.RULE_CHANGE_KEYS[p],
        )
        for p in _PLACES
    },
    # Q-first-visit and joint:first-visit only
    **{
        f"first_visit:{p}": (
            _centered(content_cohort.FIRST_VISIT[p]),
            _centered(content_cohort.FIRST_VISIT[p]),
            content_models.FIRST_VISIT_KEYS[p],
        )
        for p in content_cohort.SWITCH_PLACES
    },
    # the level of the current well (the near well) when it was not visited
    # before the present visit, against the same place visited before at the
    # recency curve's mean
    **{
        f"never:{p}": (column, column, content_models.NEVER_KEYS[p])
        for p, column in content_cohort.NEVER_VISITED.items()
    },
    # joint:before-switch only: the level of the curve before a switch on the
    # leaf arms of the next patch
    "before_patch_switch": (
        content_cohort.BEFORE_SWITCH_APPLIES,
        content_cohort.BEFORE_SWITCH_APPLIES,
        content_models.BEFORE_SWITCH_KEY,
    ),
    # the current well's own level on the current arm's row, read per raw
    # unit of its effect-coded column on both scales (a level, as a place
    # level is; :data:`_CURRENT_WELL`): the last well's is minus the sum of the
    # others'
    **{
        f"current_well:{w}": ("", "", content_models.CURRENT_WELL_KEY)
        for w in WELL_ARMS
    },
    # joint:prev only: per raw unit, the log share ratio of an arm that held
    # all of the visit's previous event (of the kind; of the other kind)
    # against one that held none; positive, events repeat an arm
    **{
        column: (column, column, content_models.PREV_TERM_KEYS[column])
        for column in content_models.PREV_HAS
    },
}

#: The current well's levels: each estimand -> its columns' weights. A
#: coded well's level is its coefficient per raw unit of its column; the last
#: well's is minus the sum of the others' (the six sum to zero).
_CURRENT_WELL: dict[str, dict[str, float]] = {
    f"current_well:{w}": (
        {content_cohort.CURRENT_WELL_COLUMNS[w]: 1.0}
        if w in content_cohort.CURRENT_WELL_COLUMNS
        else dict.fromkeys(content_cohort.CURRENT_WELL_COLUMNS.values(), -1.0)
    )
    for w in WELL_ARMS
}

#: The centered columns of the levels by place, read per raw unit on both
#: scales.
_CENTERED_COLUMNS = frozenset(content_models.CENTERED.values())

#: The scales a coefficient is read on: per SD of its column over the unit's
#: rows where it is read (the fitted coefficient; a 0/1 column and a place
#: level are not scaled, so there it is the coefficient; a current well's
#: level and a centered level by place are read per raw unit on both), and
#: per raw unit of the column.
SCALES: tuple[str, ...] = ("per_row_sd", "per_raw_unit")


def _has(fit: content_fit.ContentSeriesFit, key: str) -> bool:
    return key in fit.spec.terms


def unit_estimands(
    fit: content_fit.ContentSeriesFit,
    estimand: str,
    *,
    scale: str = SCALES[0],
    cohort: Mapping[SessionKey, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """A simple coefficient in each unit of the fit, with its variance.

    Parameters
    ----------
    fit : ContentSeriesFit
        A fit of one kind of a model with the coefficient.
    estimand : str
        One of :data:`ESTIMANDS`. ``rew:<place>`` is the reward level: in C3
        the one reward effect on the place, from C4 on its mean over the
        unit's rows of the place with ``rew`` 1.
        ``rew_at_event_times:<place>`` is the reward effect averaged over the
        times since arrival at which the unit's events start, in a model with
        the reward-effect curve (:func:`_event_time_estimands`).
        ``share_<place>`` is the place's fitted share averaged over the unit's
        events (:func:`_share_estimands`).
    scale : str
        One of :data:`SCALES`.
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame, optional
        The rows of the kind the fit was made from (the cohort stage's; only
        their covariates are read). Read only for the reward effect at the
        events' times and the fitted shares, which need it.

    Returns
    -------
    pd.DataFrame
        One row per unit, in the columns of
        ``rate.summaries.unit_estimands``: the unit's key, ``fit_by``,
        ``kind``, ``model``, ``settings``, ``estimand_id``, ``scale``,
        ``estimate``, ``variance``, ``se``, ``why_no_value``, and
        ``copies_left_out``: the day copies of a per-day level that the fit
        left out of the mean (0 where the level is not copied).

    Raises
    ------
    ValueError
        For an estimand the model lacks, or a scale not in :data:`SCALES`;
        for a reading of the cohort rows without ``cohort``, or with rows
        that are not the fit's (:func:`_unit_rows`).
    """
    if estimand not in ESTIMANDS:
        raise ValueError(f"estimand must be one of {sorted(ESTIMANDS)}: {estimand!r}")
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {SCALES}: {scale!r}")
    name, column, key = ESTIMANDS[estimand]
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no coefficient of {key}")
    if estimand.startswith(f"{REWARD_AT_EVENT_TIMES}:"):
        return _event_time_estimands(fit, estimand, scale, cohort)
    if estimand.startswith(f"{LEAVING_CONTRAST}:"):
        return _leaving_contrast(fit, estimand, scale)
    if estimand in PLACE_TYPICAL.values():
        return _typical_places(fit, estimand, scale)
    if estimand in SHARES.values():
        return _share_estimands(fit, estimand, scale, cohort)
    weights = _CURRENT_WELL.get(estimand, {name: 1.0})
    raw_on_both = estimand in _CURRENT_WELL or name in _CENTERED_COLUMNS
    rows = []
    for record in fit.records:
        design = fit.design_of(record)
        estimate = variance = np.nan
        copies = (
            [c for n in weights for c in design.copies_of(n, record.coef_names)]
            if design
            else []
        )
        left = [n for n in copies if n in record.left_out]
        absent = [n for n in weights if design and n not in design.coef_names]
        if design is None or not record.kept:
            why = sf.fit_not_kept(record)
        elif absent:
            why = sf.term_left_out(record, key, absent[0])
        else:
            contrast = np.zeros(len(design.coef_names))
            for n, w in weights.items():
                # a current well's column and a centered level are read per raw
                # unit (module docstring)
                per = 1.0 / design.column_sd(n) if raw_on_both else 1.0
                contrast += w * per * coefficient_contrast(design.coef_names, (n,))
            value = evaluate_contrast(
                design.contrast_on(contrast, record.coef_names, record.left_out),
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            factor = (
                1.0
                if scale == "per_row_sd" or not column or raw_on_both
                else 1.0 / design.column_sd(column)
            )
            estimate = value.estimate * factor
            variance = value.variance * factor**2
            if not np.isfinite(value.estimate):
                why = sf.coefficient_left_out(record, copies or list(weights))
            elif not np.isfinite(estimate):
                why = sf.no_value(sf.VALUE_NOT_FINITE)
            else:
                why = ""
        rows.append(
            sr.estimand_row(
                fit,
                record,
                estimand,
                scale,
                estimate,
                variance,
                why,
                copies_left_out=len(left),
            )
        )
    return pd.DataFrame(rows)


def _typical_row(design: Design, record: FitRecord, place: str) -> np.ndarray:
    """The row of the coefficient vector that turns the level of a well of the
    current patch into its level at a typical visit of the unit, shape
    ``(n_coef,)``: the mean over the place's rows of the terms about when its
    well was visited (the recency curve, ``never:<place>``) less the mean over
    the far wells' rows of theirs (the recency curve and, in a model with it,
    the familiarity curve, which is not centered: a level alone is against a
    far well with no earlier visit in it). From ``design.recency_mix``. A
    never-visited term the fit left out adds nothing, as in the fit."""
    mix = record.model_settings["covariate_scale"][content_design.RECENCY_MIX]
    terms = content_models.TERMS
    at = sr.curve_rows(design, sr.curve_name(terms, content_models.RECENCY_KEY), _probe)

    def recency(p: str) -> np.ndarray:
        if not mix[p]["weights"]:
            return np.zeros(len(design.coef_names))
        mean = np.asarray(mix[p]["weights"]) @ at(np.asarray(mix[p]["log_trials"]))
        return (1.0 - mix[p]["never"]) * mean

    far = content_cohort.REFERENCE_PLACE
    row = recency(place) - recency(far)
    column = content_cohort.NEVER_VISITED[place]
    if column in design.coef_names and column not in record.left_out:
        contrast = coefficient_contrast(design.coef_names, (column,))
        row = row + mix[place]["never"] * contrast
    familiarity = sr.curve_name(terms, content_models.FAMILIARITY_KEY)
    if familiarity in design.by_name:
        lags = sr.lag_curve_rows(
            design, familiarity, content_cohort.ARM_VISIT_LAGS, _probe
        )
        row = row - np.asarray(mix[far]["visit_lags"]) @ lags
    return row


def _typical_places(
    fit: content_fit.ContentSeriesFit, estimand: str, scale: str
) -> pd.DataFrame:
    """:func:`unit_estimands` of :data:`PLACE_TYPICAL`: in each unit, the
    place's level plus :func:`_typical_row`, with the variance of the one
    contrast; a log odds ratio, the same on both scales."""
    (place,) = [p for p, e in PLACE_TYPICAL.items() if e == estimand]
    level = _place_level(place)
    term = sr.curve_name(content_models.TERMS, content_models.RECENCY_KEY)
    rows = []
    for record in fit.records:
        design = fit.design_of(record)
        estimate = variance = np.nan
        left = 0
        if design is None or not record.kept:
            why = sf.fit_not_kept(record)
        elif term not in design.by_name:
            why = sf.term_left_out(record, content_models.RECENCY_KEY, term)
        else:
            copies = design.copies_of(level, record.coef_names)
            left = sum(n in record.left_out for n in copies)
            contrast = coefficient_contrast(design.coef_names, (level,))
            value = evaluate_contrast(
                design.contrast_on(
                    contrast + _typical_row(design, record, place),
                    record.coef_names,
                    record.left_out,
                ),
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            estimate, variance = value.estimate, value.variance
            why = ""
            if not np.isfinite(estimate):
                why = sf.coefficient_left_out(record, copies or [level])
        rows.append(
            sr.estimand_row(
                fit,
                record,
                estimand,
                scale,
                estimate,
                variance,
                why,
                copies_left_out=left,
            )
        )
    return pd.DataFrame(rows)


def _leaving_contrast(
    fit: content_fit.ContentSeriesFit, estimand: str, scale: str
) -> pd.DataFrame:
    """:func:`unit_estimands` of ``leaving_quarter_s_vs_2_s:<place>`` in each
    unit: the place's leaving curve at the first time of
    :data:`LEAVING_CONTRAST_TIMES_S` less the curve at the second (the level
    and every other term cancel), the log odds ratio of the place against a
    far well 0.25 s before leaving over 2 s before, with its variance from the
    fit's covariance; the same on both scales."""
    rows = []
    times = fit.settings.axis(np.asarray(LEAVING_CONTRAST_TIMES_S, dtype=float))
    key = ESTIMANDS[estimand][2]
    term = sr.curve_name(content_models.TERMS, key)
    for record in fit.records:
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is None or not record.kept:
            why = sf.fit_not_kept(record)
        elif term not in design.by_name:
            why = sf.term_left_out(record, key, term)
        else:
            late, early = sr.curve_rows(design, term, _probe)(times)
            value = evaluate_contrast(
                design.contrast_on(late - early, record.coef_names, record.left_out),
                np.asarray(record.coef, dtype=float),
                np.asarray(record.vcov, dtype=float),
            )
            estimate, variance = value.estimate, value.variance
            why = "" if np.isfinite(estimate) else sf.no_value(sf.VALUE_NOT_FINITE)
        rows.append(
            sr.estimand_row(
                fit,
                record,
                estimand,
                scale,
                estimate,
                variance,
                why,
                copies_left_out=0,
            )
        )
    return pd.DataFrame(rows)


def day_levels(fit: content_fit.ContentSeriesFit, estimand: str) -> pd.DataFrame:
    """Each day's copy of a place level in each unit of an animal's fit.

    Parameters
    ----------
    fit : ContentSeriesFit
    estimand : str
        One of :data:`PLACE_LEVELS`' estimands.

    Returns
    -------
    pd.DataFrame
        One row per day copy, in the fit's order: the unit's key with
        ``session_date`` the copy's day, ``fit_by``, ``kind``, ``model``,
        ``settings``, ``estimand_id``, ``estimate``, ``variance``, ``se``,
        ``why_no_value`` (the fitter's reason for a copy left out). A unit
        whose fit has no copies has no row.

    Raises
    ------
    ValueError
        For an estimand that is not a place level.
    """
    if estimand not in PLACE_LEVELS.values():
        raise ValueError(f"estimand must be a place level: {estimand!r}")
    name = ESTIMANDS[estimand][0]
    rows = []
    for record in fit.records:
        design = fit.design_of(record)
        if design is None:
            continue
        coef = np.asarray(record.coef, dtype=float)
        vcov = np.asarray(record.vcov, dtype=float)
        for copy in design.copies_of(name, record.coef_names):
            j = record.coef_names.index(copy)
            estimate, variance = coef[j], vcov[j, j]
            why = ""
            if not np.isfinite(estimate):
                estimate = variance = np.nan
                why = sf.coefficient_left_out(record, [copy])
            rows.append(
                {
                    **sf.unit_columns(record),
                    "session_date": copy.rsplit("/", 1)[1],
                    "kind": fit.kind,
                    "model": fit.model,
                    "settings": sr.settings_id(fit.settings),
                    "estimand_id": estimand,
                    "estimate": estimate,
                    "variance": variance,
                    "se": float(np.sqrt(variance)),
                    "why_no_value": why,
                }
            )
    return pd.DataFrame(rows)


def _with_counts(
    table: pd.DataFrame, fit: content_fit.ContentSeriesFit, axis: str, point: str
) -> pd.DataFrame:
    """``table`` (a curve's rows, the point column ``point``) with the
    counts of each point's cell on ``axis`` in its unit
    (:data:`design.AXIS_COUNTS`: ``events`` and ``rows``, or on
    ``design.REWARD_AXIS`` at a place, ``design.axis_name``, those of each
    reward state); NaN for a unit with none.

    Raises
    ------
    ValueError
        If a unit's counts are on another grid than the curve's points.
    """
    parts = []
    measures = (
        [f"{m}_{state}" for m in ("events", "rows") for state in sf.STATES]
        if axis.split("@")[0] == content_design.REWARD_AXIS
        else ["events", "rows"]
    )
    for record in fit.records:
        counted = record.cohort_counts.get(content_design.AXIS_COUNTS, {}).get(axis)
        if counted is None:
            continue
        parts.append(
            pd.DataFrame(
                {
                    **sf.unit_columns(record),
                    point: np.asarray(counted["grid"], dtype=float),
                    **{m: counted[m] for m in measures},
                }
            )
        )
    keys = ["animal", "session_date", "epoch", "fit_by", point]
    if not parts:
        return table.assign(**dict.fromkeys(measures, np.nan))
    counts = pd.concat(parts, ignore_index=True)
    joined = table.merge(
        counts.astype({point: table[point].dtype}),
        on=keys,
        how="left",
        validate="many_to_one",
    )
    have = table[["animal", "session_date", "epoch", "fit_by"]].apply(tuple, axis=1)
    counted_units = set(counts[keys[:-1]].apply(tuple, axis=1))
    if joined.loc[have.isin(counted_units).to_numpy(), measures[0]].isna().any():
        raise ValueError(f"the counts on {axis} do not join the curve's points")
    return joined


def _probe(design: Design, n: int) -> pd.DataFrame:
    """The content family's probe rows (``series_readings.curve_rows``):
    every column the design reads 0, the arm 0 and the place the reference
    (a far well)."""
    frame = sr.probe_frame(design, n)
    if content_cohort.PLACE in frame:
        frame[content_cohort.PLACE] = content_cohort.REFERENCE_PLACE
    return frame


def _curve_table(
    fit: content_fit.ContentSeriesFit,
    key: str,
    rows: Callable[[Design], np.ndarray] | np.ndarray,
    grid: np.ndarray,
    point: str,
    counts: str,
    seed: int,
    axis: str | None = None,
    clock: str | None = None,
    place: str | None = None,
) -> pd.DataFrame:
    """The one curve of the term ``key`` in each unit, with the counts of
    each point's cell (:func:`_with_counts`).

    Parameters
    ----------
    fit : ContentSeriesFit
    key : str
        The term's key; a model without it is refused.
    rows : callable or np.ndarray
        The rows of the coefficient vector at the points, from a unit's
        design; or the points on the curve's own axis, shape (n_points,),
        read by ``series_readings.curve_rows``.
    grid : np.ndarray, shape (n_points,)
        The points, as the table names them (the column ``point``).
    point : str
        The point column.
    counts : str
        The axis of :func:`.design.axis_counts` that counts the cells.
    seed : int
    axis : str, optional
        Given, the table's column ``axis``.
    clock : str, optional
        Given, the visit clock the curve is on: its band is simultaneous over
        the clock's drawn range (``series_readings.unit_curve_rows``).
    place : str, optional
        Given, the table's column ``place``: the rows the curve acts on.
    """
    if not _has(fit, key):
        raise ValueError(f"model {fit.model} has no {key}")
    term = sr.curve_name(content_models.TERMS, key)
    read = rows
    if not callable(rows):
        at = np.asarray(rows, dtype=float)

        def read(design: Design) -> np.ndarray:
            return sr.curve_rows(design, term, _probe)(at)

    table = sr.unit_curve_rows(fit, read, grid, point, seed, (term,), key, clock=clock)
    table = _with_counts(table, fit, counts, point)
    if axis is not None:
        table = table.assign(axis=axis)
    return table if place is None else table.assign(place=place)


def clock_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The clock curves on each place's rows in each unit: the log odds ratio
    of the place's share at a time against its mean over the unit's rows of
    the place (each curve sums to zero there; the place level is the mean),
    on the rate series' clock grid (s).

    Returns
    -------
    pd.DataFrame
        As ``rate.summaries.clock_curves``, with the content
        series' counts of each point's cell in place of the rate series'
        (``events`` and ``rows`` on the place's rows, :func:`_with_counts`;
        NaN for a unit with none): ``axis`` the clock column, ``point`` in s,
        ``place`` the curve's place.
    """
    tables = []
    for key, clock, place in content_models.CLOCK_CURVES:
        if not _has(fit, key):
            continue
        grid = sf.clock_grid(clock, fit.settings)
        tables.append(
            _curve_table(
                fit,
                key,
                fit.settings.axis(grid),
                grid,
                "point",
                content_design.axis_name(clock, place),
                seed,
                clock,
                clock=clock,
                place=place,
            )
        )
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve")
    return pd.concat(tables, ignore_index=True)


#: The name of a coded place's level plus a clock curve
#: (:func:`place_clock_curves`), the table and the curve.
PLACE_CLOCK_CURVES = "place_clock_curves"


def place_clock_rows(
    design: Design,
    clock: str,
    place: str,
    grid_s: np.ndarray,
    settings: sf.VisitRateSettings,
) -> np.ndarray:
    """The rows of the coefficient vector that give a coded place's level plus
    its curve over ``clock`` at each time of ``grid_s`` (s): the place's level
    (``place[<place>]``, an animal's day copies read through
    ``Design.contrast_on``) plus the clock's curve on the place's rows there,
    shape ``(n_points, n_coef)``."""
    key = {(c, p): k for k, c, p in content_models.CLOCK_CURVES}[(clock, place)]
    return sr.level_plus_curve_rows(
        design,
        _place_level(place),
        sr.curve_name(content_models.TERMS, key),
        _probe,
        settings.axis(np.asarray(grid_s, dtype=float)),
    )


def place_clock_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """Each coded place against a far well over the visit, in each unit: the
    place's level plus its curve over each clock the model has (the time since
    arrival, the time until leaving), on the log odds scale of the share, on
    the rate series' clock grid (s). The coded places are those of
    :data:`PLACE_LEVELS` (the far trunks are uncoded: they have no level).

    In a model with the recency curve the levels of the current patch's wells
    are those at a typical visit (:data:`PLACE_TYPICAL`), so that the reading
    is of the visits as they were.

    The reading at a time ``t`` of a clock is the level plus ``f(t)``: the
    log odds ratio of the place's share against a far well's at ``t``, with
    every other term of the place's row at the value it has in the design's
    probe (``_probe``: every column 0, the place the reference): the centered
    levels of the 0/1 variables by place (``rew``, after a patch switch, after
    a rule change, the first visit after a switch; ``models.CENTERED``) at
    their unit's mean, the unit's typical event (the lead's decision 13 of
    2026-12-11); the reward-effect curve and the curves after a change 0 (the
    rows where they do not apply; each sums to zero over the rows where it
    does, so at the unit's mix they add nothing on average); the other
    clock's curve, the drift and every other curve centered on the unit's
    rows at 0, which is their mean over the unit's rows of the place (each
    curve sums to zero there; the recency curve sums to zero over the visited
    wells of every place, hence the level at a typical visit); the current well's own level 0 (the mean over
    the six wells); the previous event's shares of ``joint:prev`` 0. So
    the reading is the level plus the curve as each is read alone
    (:func:`unit_estimands`' place level, or its level at a typical visit, and
    :func:`clock_curves`), and its mean
    over the unit's rows of the place is the level.

    Its variance is that of the one contrast of the level and the curve's
    coefficients together (the fit's covariance, their covariance included),
    with the band rules of every curve (``series_readings.unit_curve_rows``:
    the pointwise and the simultaneous band, the seed given). In an animal's
    fit the level is the plain mean of its day copies the fitter kept.

    Returns
    -------
    pd.DataFrame
        As :func:`clock_curves` (``axis`` the clock column, ``point`` in s,
        ``place``, the counts of each point's cell on the place's rows), with
        ``term`` the clock curve's design name.

    Raises
    ------
    ValueError
        For a model with no place level or no clock curve of a coded place.
    """
    if not _has(fit, content_models.PLACE_KEY):
        raise ValueError(f"model {fit.model} has no {content_models.PLACE_KEY}")
    # each unit's design, by its identity: its record's recencies
    record_of = {id(fit.design_of(r)): r for r in fit.records}
    recency = sr.curve_name(content_models.TERMS, content_models.RECENCY_KEY)

    def rows_of(design: Design, clock: str, place: str, grid: np.ndarray) -> np.ndarray:
        rows = place_clock_rows(design, clock, place, grid, fit.settings)
        if place in PLACE_TYPICAL and recency in design.by_name:
            rows = rows + _typical_row(design, record_of[id(design)], place)
        return rows

    tables = []
    for key, clock, place in content_models.CLOCK_CURVES:
        if not _has(fit, key) or place not in PLACE_LEVELS:
            continue
        grid = sf.clock_grid(clock, fit.settings)
        term = sr.curve_name(content_models.TERMS, key)
        table = sr.unit_curve_rows(
            fit,
            lambda design, c=clock, p=place, g=grid: rows_of(design, c, p, g),
            grid,
            "point",
            seed,
            (_place_level(place), term),
            key,
            active_copies=True,
            clock=clock,
        )
        counts = content_design.axis_name(clock, place)
        tables.append(
            _with_counts(table, fit, counts, "point").assign(axis=clock, place=place)
        )
    if not tables:
        raise ValueError(f"model {fit.model} has no clock curve of a coded place")
    return pd.concat(tables, ignore_index=True)


def reward_effect_rows(
    design: Design, place: str, grid_s: np.ndarray, settings: sf.VisitRateSettings
) -> np.ndarray:
    """The rows of the coefficient vector that give the reward effect on a
    place at each time since arrival of ``grid_s`` (s): ``rew:<place>``'s
    coefficient plus the place's reward-effect curve there, the log odds ratio
    of the place's share against a far well's with ``rew`` 1 against ``rew`` 0
    at that time (the other terms equal), shape ``(n_points, n_coef)``."""
    level = _centered(content_cohort.REW_X_PLACE[place])
    return sr.level_plus_curve_rows(
        design,
        level,
        sr.curve_name(content_models.TERMS, content_models.REWARD_EFFECT_KEYS[place]),
        _probe,
        settings.axis(np.asarray(grid_s, dtype=float)),
        level_weight=1.0 / design.column_sd(level),
    )


def reward_effect_curves(
    fit: content_fit.ContentSeriesFit, *, seed: int
) -> pd.DataFrame:
    """The reward effect on each place in each unit, with its bands:
    ``rew:<place>`` plus the place's reward-effect curve at each time since
    arrival of the arrival clock's grid (s; :func:`reward_effect_rows`), as
    ``rate.summaries.reward_effect_curves``. Beside each point the place's
    rows of its cell in each reward state (``events_<state>``,
    ``rows_<state>`` of ``series_form.STATES``): the effect compares the
    rewarded rows after the pump with the other two states, and where a state
    has no row the curve is set by the penalty.

    Returns
    -------
    pd.DataFrame
        One row per unit, place and grid point, the point column
        ``time_since_arrival_s``, ``place`` the curve's place; NaN for a unit
        without a kept fit, with a coefficient the curve uses left out, or
        whose design leaves the curve out (a unit with no row of
        ``rew:<place>`` 1), and ``why_no_value`` says which.

    Raises
    ------
    ValueError
        For a model without a reward-effect curve (before C4).
    """
    grid = sf.clock_grid(content_cohort.ARRIVAL, fit.settings)
    tables = []
    for place, key in content_models.REWARD_EFFECT_KEYS.items():
        if not _has(fit, key):
            continue
        term = sr.curve_name(content_models.TERMS, key)
        table = sr.unit_curve_rows(
            fit,
            lambda design, p=place: reward_effect_rows(design, p, grid, fit.settings),
            grid,
            "time_since_arrival_s",
            seed,
            (_centered(content_cohort.REW_X_PLACE[place]), term),
            key,
            clock=content_cohort.ARRIVAL,
        )
        counts = content_design.axis_name(content_design.REWARD_AXIS, place)
        tables.append(
            _with_counts(table, fit, counts, "time_since_arrival_s").assign(place=place)
        )
    if not tables:
        raise ValueError(f"model {fit.model} has no reward-effect curve")
    return pd.concat(tables, ignore_index=True)


def _unit_rows(
    fit: content_fit.ContentSeriesFit,
    record: FitRecord,
    cohort: Mapping[SessionKey, pd.DataFrame],
) -> list[tuple[SessionKey, pd.DataFrame]]:
    """The cohort rows of each session of the unit, checked to be the fit's.

    Raises
    ------
    ValueError
        If a session of the unit is not in ``cohort``, holds rows of another
        kind, has fewer rows than the fit used (or, with no row removed by
        the fit, not as many), or has an event without one current-arm row.
    """
    out = []
    for entry, key in zip(record.sessions, record.session_keys, strict=True):
        if key not in cohort:
            raise ValueError(f"session {'/'.join(key)} is not in the cohort rows")
        rows = cohort[key]
        if not (rows[content_cohort.KIND] == fit.kind).all():
            raise ValueError(f"session {'/'.join(key)}: rows of another kind")
        removed = int(entry.get("rows_missing_values", 0)) + sum(
            entry.get("rows_dropped", {}).values()
        )
        n = int(entry["n_rows"])
        if (removed == 0 and len(rows) != n) or len(rows) < n:
            raise ValueError(
                f"session {'/'.join(key)}: {len(rows)} cohort rows, but the fit "
                f"used {n}: the rows are not the fit's"
            )
        current = rows[rows[content_cohort.CUR] == 1]
        if (
            current[content_cohort.UNIT].duplicated().any()
            or current[content_cohort.UNIT].nunique()
            != rows[content_cohort.UNIT].nunique()
        ):
            raise ValueError(
                f"session {'/'.join(key)}: an event without one current-arm row"
            )
        out.append((key, rows))
    return out


def _unit_event_times(
    fit: content_fit.ContentSeriesFit,
    record: FitRecord,
    cohort: Mapping[SessionKey, pd.DataFrame],
) -> np.ndarray:
    """The times since arrival (s) at which the unit's events start: the
    current arm's row of each event in the unit's sessions (every event has
    one; :func:`_unit_rows`), shape ``(n_events,)``.

    Every event of the kind in the unit's rows counts, rewarded or not; an
    event whose rows the fit dropped (a place's day copy left out) is still
    read at its time.
    """
    times = [
        rows.loc[rows[content_cohort.CUR] == 1, content_cohort.ARRIVAL].to_numpy(
            dtype=float
        )
        for _, rows in _unit_rows(fit, record, cohort)
    ]
    return np.concatenate([np.empty(0), *times])


def _event_time_estimands(
    fit: content_fit.ContentSeriesFit,
    estimand: str,
    scale: str,
    cohort: Mapping[SessionKey, pd.DataFrame] | None,
) -> pd.DataFrame:
    """:func:`unit_estimands` of the reward effect on a place at the times
    events start (``rew_at_event_times:<place>``): in each unit,
    ``rew:<place>`` plus the place's reward-effect curve averaged over the
    times since arrival of the unit's events (:func:`_unit_event_times`), each
    event once, with its variance from the fit's covariance, the times held
    fixed (``series_readings.event_averaged_value``). The level is read per
    raw unit of its centered column (``rew`` 1 against 0), on both scales. A
    unit with no event has no value (``VALUE_NOT_FINITE``, with that detail).

    Raises
    ------
    ValueError
        Without ``cohort``, or with rows that are not the fit's.
    """
    if cohort is None:
        raise ValueError(f"{estimand} needs the cohort rows the fit was made from")
    level, _, key = ESTIMANDS[estimand]
    return sr.event_time_estimands(
        fit,
        scale,
        level=level,
        key=key,
        term=sr.curve_name(content_models.TERMS, key),
        events=lambda record: _event_times_on_axis(fit, record, cohort),
        probe=_probe,
        factor=lambda design, record: 1.0,
        level_weight=lambda design: 1.0 / design.column_sd(level),
        extra={"copies_left_out": 0},
    ).assign(estimand_id=estimand)


def _event_times_on_axis(
    fit: content_fit.ContentSeriesFit,
    record: FitRecord,
    cohort: Mapping[SessionKey, pd.DataFrame],
) -> tuple[np.ndarray, np.ndarray]:
    """The unit's events' times since arrival on the clock's log axis
    (:func:`_unit_event_times`), each event once (weight 1)."""
    t = _unit_event_times(fit, record, cohort)
    return fit.settings.axis(t), np.ones(t.size)


def _unit_shares(
    fit: content_fit.ContentSeriesFit,
    record: FitRecord,
    design: Design,
    cohort: Mapping[SessionKey, pd.DataFrame],
) -> tuple[dict[str, float], dict[str, np.ndarray], int]:
    """Each place's fitted share summed over the unit's events, its gradient
    in the fit's coefficients, and the events read.

    The rows of each session as the fit reads them (``design.event_columns``
    with the unit step's centering of the surprise and of the levels by
    place, ``Design.linear_predictor``): a
    row whose level the fit left out (an arm level or a place's day copy
    without support) is dropped, as the fitter drops it, and an event with a
    missing value is not read. The fitted share of row ``k`` of event ``e``
    is ``p_k = exp(eta_k) / sum_j exp(eta_j)`` over the event's rows kept; a
    place's share of the event is the sum of ``p_k`` over its rows, and its
    gradient ``sum_k p_k (x_k - sum_j p_j x_j)`` over them.
    """
    scale = record.model_settings.get("covariate_scale", {})
    centers = content_design.unit_centers(scale)
    full = design.for_sessions(record.session_keys)
    totals = dict.fromkeys(content_cohort.PLACES, 0.0)
    gradients = {p: np.zeros(len(full.coef_names)) for p in content_cohort.PLACES}
    n_events = 0
    for key, rows in _unit_rows(fit, record, cohort):
        prepared = content_design.event_columns(
            rows, fit.spec, fit.settings, centers=centers
        )
        eta, _, _, built = design.linear_predictor(record, prepared, key)
        own = np.array(
            [not t.is_copy or t.group == key[: len(t.group)] for t in full.column_terms]
        )
        dropped = np.zeros(len(rows), dtype=bool)
        for j, (name, term) in enumerate(
            zip(full.coef_names, full.column_terms, strict=True)
        ):
            if term.kind == "level" and own[j] and name in record.left_out:
                dropped |= built.X[:, j] != 0
        events = rows[content_cohort.UNIT].to_numpy()
        missing = (
            pd.Series(built.missing).groupby(events).transform("any").to_numpy(bool)
        )
        keep = ~dropped & ~missing
        if not keep.any():
            continue
        event = pd.factorize(events[keep])[0]
        x = built.X[keep]
        e = eta[keep] - pd.Series(eta[keep]).groupby(event).transform("max").to_numpy()
        w = np.exp(e)
        p = w / np.bincount(event, weights=w)[event]
        mean_x = np.zeros((event.max() + 1, x.shape[1]))
        np.add.at(mean_x, event, p[:, None] * x)
        d = p[:, None] * (x - mean_x[event])
        place = rows[content_cohort.PLACE].to_numpy()[keep]
        for name in content_cohort.PLACES:
            on = place == name
            totals[name] += float(p[on].sum())
            gradients[name] += d[on].sum(axis=0)
        n_events += int(event.max() + 1)
    return totals, gradients, n_events


def _share_estimands(
    fit: content_fit.ContentSeriesFit,
    estimand: str,
    scale: str,
    cohort: Mapping[SessionKey, pd.DataFrame] | None,
) -> pd.DataFrame:
    """:func:`unit_estimands` of ``share_<place>``: in each unit, the place's
    fitted share averaged over the unit's events (each event once,
    :func:`_unit_shares`), with its variance by the delta method from the
    fit's covariance (the gradient averaged over the events; a coefficient
    left out adds nothing). A share, the same on both scales. A unit with no
    event read has no value (``VALUE_NOT_FINITE``).

    Raises
    ------
    ValueError
        Without ``cohort``, or with rows that are not the fit's.
    """
    if cohort is None:
        raise ValueError(f"{estimand} needs the cohort rows the fit was made from")
    place = {e: p for p, e in SHARES.items()}[estimand]
    rows = []
    for record in fit.records:
        design = fit.design_of(record)
        estimate = variance = np.nan
        if design is None or not record.kept:
            why = sf.fit_not_kept(record)
        else:
            totals, gradients, n = _unit_shares(fit, record, design, cohort)
            if n:
                vcov = np.nan_to_num(np.asarray(record.vcov, dtype=float))
                g = gradients[place] / n
                estimate = totals[place] / n
                variance = float(g @ vcov @ g)
            why = "" if np.isfinite(estimate) else sf.no_value(sf.VALUE_NOT_FINITE)
        rows.append(
            sr.estimand_row(
                fit,
                record,
                estimand,
                scale,
                estimate,
                variance,
                why,
                copies_left_out=0,
            )
        )
    return pd.DataFrame(rows)


def drift_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """Each place's drift over the session in each unit, on the rate series'
    drift grid (the visit index), summing to zero over the unit's rows of the
    place; ``place`` the curve's place."""
    grid = sf.drift_grid()
    tables = [
        _curve_table(
            fit,
            key,
            grid,
            grid,
            "point",
            content_design.axis_name(content_cohort.TRIAL, place),
            seed,
            content_cohort.TRIAL,
            place=place,
        )
        for key, place in content_models.DRIFT_CURVES
        if _has(fit, key)
    ]
    if not tables:
        raise ValueError(f"model {fit.model} has no drift curve")
    return pd.concat(tables, ignore_index=True)


def value_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The value as a smooth (``joint:value-smooth``) in each unit, at each
    value of ``series_form.VALUE_GRID`` against value 0.5
    (``series_readings.value_curve_rows``): the log odds ratio of a leaf
    arm's share at that value against one at 0.5 (the other terms equal),
    with the leaf rows and events of each value's cell
    (``design.VALUE_AXIS``); ``axis`` ``VALUE_ARM``. A straight line
    of slope ``b`` per unit of value reads ``b (v - 0.5)``."""
    term = sr.curve_name(content_models.TERMS, content_models.VALUE_SMOOTH_KEY)
    return _curve_table(
        fit,
        content_models.VALUE_SMOOTH_KEY,
        lambda design: sr.value_curve_rows(design, term, _probe),
        np.asarray(sf.VALUE_GRID, dtype=float),
        "point",
        content_design.VALUE_AXIS,
        seed,
        content_cohort.VALUE_ARM,
    )


def lag_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The arm's reward-history curve ``f(log k)`` over lags 1 to 10 in each
    unit, on the far-well rows, the point column ``lag``. The probe sets
    ``R_arm`` at ``k`` to 1 (``series_readings.lag_curve_rows``), so the row
    reads ``f(log k)`` itself: with the coding +1/2 a reward, -1/2 an
    omission, that is the full step from an omission to a reward ``k`` visits
    back (the log odds ratio of the arm's share), twice the step from a visit
    that does not exist (0) to a reward."""
    term = sr.curve_name(content_models.TERMS, content_models.HISTORY_KEY)
    return _curve_table(
        fit,
        content_models.HISTORY_KEY,
        lambda design: sr.lag_curve_rows(
            design, term, content_cohort.ARM_REWARD_LAGS, _probe
        ),
        np.asarray(sf.LAGS),
        "lag",
        "lag",
        seed,
        place=content_cohort.REFERENCE_PLACE,
    )


def familiarity_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The familiarity curve ``g(log k)`` over lags 1 to 10 in each unit, the
    point column ``lag``, with the far-well rows and events that have a
    visit ``k`` back: the probe sets ``V_arm`` at ``k`` to 1
    (``series_readings.lag_curve_rows``), so the row reads ``g(log k)``, the
    log odds ratio of a far well's share when its visit ``k`` back exists
    against when it does not (the other visits held)."""
    term = sr.curve_name(content_models.TERMS, content_models.FAMILIARITY_KEY)
    return _curve_table(
        fit,
        content_models.FAMILIARITY_KEY,
        lambda design: sr.lag_curve_rows(
            design, term, content_cohort.ARM_VISIT_LAGS, _probe
        ),
        np.asarray(sf.LAGS),
        "lag",
        "familiarity_lag",
        seed,
        place=content_cohort.REFERENCE_PLACE,
    )


def recency_curves(fit: content_fit.ContentSeriesFit, *, seed: int) -> pd.DataFrame:
    """The curve over the trials since the arm's last visit in each unit, on
    the leaf rows of the arms visited before, at ``design.RECENCY_GRID``
    (trials; the curve is over their log), summing to zero over those rows of
    the unit. One curve for every visited well (``models.RECENCY_KEY``): its
    ``place`` is the reference place, the wells of the other patches, where
    the figures draw it beside the observed shares."""
    grid = np.asarray(content_design.RECENCY_GRID, dtype=float)
    axis = "trials_since_last_visit"
    return _curve_table(
        fit,
        content_models.RECENCY_KEY,
        np.log(grid),
        grid,
        "point",
        axis,
        seed,
        axis,
        place=content_cohort.REFERENCE_PLACE,
    )


def count_effect_curves(
    fit: content_fit.ContentSeriesFit, count: str, *, seed: int
) -> pd.DataFrame:
    """A count's curves' total effects in each unit, one for each place the
    model has the count's curve on: the level where it applies plus the
    curve, at each count of ``series_form.COUNT_GRID`` but the last (the log
    odds ratio of a row where the curve applies against the same row where it
    does not; a level by place is its centered column's coefficient per raw
    unit), the point column named ``count``, ``place`` the curve's place, as
    ``rate.summaries.count_effect_curves``.

    Parameters
    ----------
    fit : ContentSeriesFit
    count : str
        ``SINCE_RULE_CHANGE`` (by place), ``SINCE_PATCH_SWITCH`` (by place and
        on the leaf arms of the patch just left, ``left_patch``) or
        ``UNTIL_PATCH_SWITCH`` (on the leaf arms of the next patch,
        ``next_patch``; ``joint:before-switch``).
    seed : int

    Raises
    ------
    ValueError
        For a count not of ``models.COUNT_CURVES``, or a model with none of
        its curves.
    """
    curves = [
        (key, applies, place)
        for key, c, applies, place in content_models.COUNT_CURVES
        if c == count
    ]
    if not curves:
        counts = sorted({c for _, c, _, _ in content_models.COUNT_CURVES})
        raise ValueError(f"count must be one of {counts}: {count!r}")
    grid = np.asarray(sf.COUNT_GRID[:-1], dtype=float)
    tables = []
    for key, applies, place in curves:
        if not _has(fit, key):
            continue
        term = sr.curve_name(content_models.TERMS, key)
        level = _centered(applies)

        def rows(design: Design, level=level, term=term) -> np.ndarray:
            # the level per raw unit: a centered level's column is standardized
            return sr.level_plus_curve_rows(
                design,
                level,
                term,
                _probe,
                np.log1p(grid),
                level_weight=1.0 / design.column_sd(level),
            )

        table = sr.unit_curve_rows(fit, rows, grid, count, seed, (level, term), key)
        counts = content_design.axis_name(count, place)
        tables.append(_with_counts(table, fit, counts, count).assign(place=place))
    if not tables:
        raise ValueError(f"model {fit.model} has no curve of {count}")
    return pd.concat(tables, ignore_index=True)


#: The columns that name one reading in a table of either form (per unit or
#: over the animals): those a table has are the join keys of
#: :func:`compare_models`.
_READING_KEYS: tuple[str, ...] = (
    *sr.UNIT_KEY_COLUMNS,
    "kind",
    "tested",
    "settings",
    "estimand_id",
    "scale",
    "term",
    "axis",
    *sr.POINT_COLUMNS,
)


def compare_models(
    table: pd.DataFrame, base: str = "joint", variant: str = "joint:prev"
) -> pd.DataFrame:
    """Every reading of ``base`` beside the same reading of ``variant``.

    Parameters
    ----------
    table : pd.DataFrame
        A values or curve table, per unit or over the animals, with
        ``model``, ``estimate`` and an uncertainty column (``se``; a table
        over the animals has ``sd``, the spread of the bootstrap draws).
    base, variant : str
        The two models.

    Returns
    -------
    pd.DataFrame
        One row per reading the two models share (an estimand of one only,
        such as the variant's own coefficients, has none): the reading's keys
        (those of ``UNIT_KEY_COLUMNS``, ``kind`` or ``tested``, ``settings``,
        ``estimand_id``, ``scale``, ``term``, ``axis`` and the point column
        the table has), ``estimate_<base>``, ``<u>_<base>``,
        ``estimate_<variant>``, ``<u>_<variant>`` (``<u>`` the uncertainty
        column) and ``difference`` (the variant's estimate less the base's).
        Model names are written with ``:`` as ``_``.

    Raises
    ------
    ValueError
        If the table has no uncertainty column, or a reading twice for one
        model.
    """
    spread = "se" if "se" in table else "sd" if "sd" in table else None
    if spread is None:
        raise ValueError("the table has no se or sd column")
    keys = [c for c in _READING_KEYS if c in table]
    parts = []
    for model in (base, variant):
        mine = table.loc[table["model"] == model, [*keys, "estimate", spread]]
        if mine.duplicated(keys).any():
            raise ValueError(f"a reading of {model} twice")
        tag = model.replace(":", "_")
        parts.append(
            mine.rename(
                columns={"estimate": f"estimate_{tag}", spread: f"{spread}_{tag}"}
            )
        )
    out = parts[0].merge(parts[1], on=keys, how="inner", validate="one_to_one")
    out["difference"] = (
        out[f"estimate_{variant.replace(':', '_')}"]
        - out[f"estimate_{base.replace(':', '_')}"]
    )
    return out.reset_index(drop=True)
