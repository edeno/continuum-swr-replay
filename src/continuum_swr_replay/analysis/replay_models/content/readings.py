"""The read stage's tables of a stored content series fit, and the comparison
of the two full models over the summaries: the content series' readings that
its runner (``series_runner``, ``scripts/replay_models/content/``) reaches.

- :func:`reading_tables`: every unit table of one fit (the ``units``,
  ``values`` and ``day_levels`` tables and each curve table of
  :data:`CURVE_TABLES` the model has), and for the model with every term fit
  per animal the fitted shares in the observed shares' cells
  (:func:`fitted_share_tables`);
- :func:`model_comparisons`: every reading of ``joint`` beside the same
  reading of ``joint:prev`` (:data:`COMPARED`).

``scripts/replay_models/content/read_content_series.py`` says what each table
holds; its ``rates`` stage and its summaries read the rate package and stay
there.
"""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from .. import content_cohort as cc
from .. import series_readings, visit_covariates
from . import checks
from . import fit as content_fit
from . import models as content_models
from . import plain_shares as ps
from . import summaries as css

#: The unit of the ``rates`` stage's tables: each animal's events pooled.
RATES_FIT_BY = "animal"


#: The curve tables: name -> (the term keys of which the model needs one, the
#: function of the fit that makes it). Each curve is labeled by its place.
CURVE_TABLES = {
    "clock_curves": (
        tuple(key for key, _, _ in content_models.CLOCK_CURVES),
        css.clock_curves,
    ),
    # a coded place's level plus each clock's curve on its rows (every model
    # with a clock curve has the place levels)
    css.PLACE_CLOCK_CURVES: (
        tuple(
            key
            for key, _, place in content_models.CLOCK_CURVES
            if place in css.PLACE_LEVELS
        ),
        css.place_clock_curves,
    ),
    "reward_effect_curves": (
        tuple(content_models.REWARD_EFFECT_KEYS.values()),
        css.reward_effect_curves,
    ),
    "drift_curves": (
        tuple(key for key, _ in content_models.DRIFT_CURVES),
        css.drift_curves,
    ),
    "lag_curves": ((content_models.HISTORY_KEY,), css.lag_curves),
    "familiarity_curves": ((content_models.FAMILIARITY_KEY,), css.familiarity_curves),
    "recency_curves": ((content_models.RECENCY_KEY,), css.recency_curves),
    "value_curves": ((content_models.VALUE_SMOOTH_KEY,), css.value_curves),
    **{
        series_readings.count_effect_table(count): (
            tuple(key for key, c, _, _ in content_models.COUNT_CURVES if c == count),
            lambda fit, seed, count=count: css.count_effect_curves(
                fit, count, seed=seed
            ),
        )
        for count in (
            visit_covariates.SINCE_RULE_CHANGE,
            visit_covariates.SINCE_PATCH_SWITCH,
            visit_covariates.UNTIL_PATCH_SWITCH,
        )
    },
}


def reading_tables(
    fit: content_fit.ContentSeriesFit, seed: int, cohort: dict[tuple, pd.DataFrame]
) -> dict[str, pd.DataFrame]:
    """Every unit table of one fit (module docstring), by name; ``cohort``:
    the rows of the fit's kind it was made from (session key -> rows)."""
    terms = set(fit.spec.terms)
    out = {"units": series_readings.units_table(fit)}
    values = [
        css.unit_estimands(fit, estimand, scale=scale, cohort=cohort)
        for estimand, (_, _, key) in css.ESTIMANDS.items()
        if key in terms
        for scale in css.SCALES
    ]
    if values:
        out["values"] = pd.concat(values, ignore_index=True)
    if content_models.PLACE_KEY in terms:
        days = [css.day_levels(fit, e) for e in css.PLACE_LEVELS.values()]
        if any(len(d) for d in days):
            out["day_levels"] = pd.concat(days, ignore_index=True)
    for name, (keys, make) in CURVE_TABLES.items():
        if terms & set(keys):
            out[name] = make(fit, seed=seed)
    if fit.model == FITTED_MODEL and (out["units"]["fit_by"] == FITTED_FIT_BY).all():
        rows = checks.fitted_rows(fit, cohort, zero_share_rows=True)
        out.update(fitted_share_tables(rows))
    return out


#: The fit whose predicted shares the ``read`` stage makes into the observed
#: shares' cells (:func:`fitted_share_tables`): the model with every term,
#: fit per animal (S5n and S5o draw it beside the data).
FITTED_MODEL, FITTED_FIT_BY = "joint", "animal"


def fitted_share_tables(
    fitted: Mapping[tuple, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """The model's fitted shares in the observed shares' cells: each unit's
    rows of the fit with their predicted share (``checks
    .fitted_rows``) read by ``plain_shares.observed_shares`` exactly as the
    ``rates`` stage reads the observed share (``family.rate_tables``), with the
    predicted share (``checks.PREDICTED``) in its place:
    ``fitted_shares`` (the two clocks and the length) and
    ``fitted_shares_by_second`` (the time since arrival in cells of
    ``plain_shares.WIDE_ARRIVAL_CELL_S``), every class of arm, and
    ``fitted_recency_shares`` (``plain_shares.observed_recency_shares``' cells
    of the trials since the last visit of a well arm of another patch),
    ``fit_by``
    ``"animal"``. The events are those of the fit's rows; none without them.
    An arm the fit left out of an epoch because no event there has share on it
    counts with the predicted share 0 (``checks.fitted_rows``,
    ``zero_share_rows``), as it counts in the observed shares.
    """
    sessions = {
        key: rows
        for frame in fitted.values()
        if len(frame)
        for key, rows in cc.session_rows(frame).items()
    }
    if not sessions:
        return {}
    shares = share_tables(sessions, checks.PREDICTED)
    return {f"fitted_{name}": table for name, table in shares.items()}


def share_tables(
    sessions: Mapping[tuple, pd.DataFrame], share: str
) -> dict[str, pd.DataFrame]:
    """The shares of ``share`` in the observed shares' cells, ``fit_by``
    ``"animal"``: ``shares`` (both clocks and the length,
    ``plain_shares.observed_shares``), ``shares_by_second`` (the time since
    arrival in cells of ``plain_shares.WIDE_ARRIVAL_CELL_S``) and
    ``recency_shares`` (``plain_shares.observed_recency_shares``)."""
    return {
        "shares": pd.concat(
            [
                ps.observed_shares(sessions, axis, share=share)
                for axis in (*ps.AXES, ps.LENGTH)
            ],
            ignore_index=True,
        ).assign(fit_by=RATES_FIT_BY),
        "shares_by_second": ps.observed_shares(
            sessions, "arrival", width=ps.WIDE_ARRIVAL_CELL_S, share=share
        ).assign(fit_by=RATES_FIT_BY),
        "recency_shares": ps.observed_recency_shares(sessions, share=share).assign(
            fit_by=RATES_FIT_BY
        ),
    }


#: The alternative full model compared with its parent at the summarize stage.
COMPARED = ("joint", "joint:prev")


def model_comparisons(made: dict, errors: dict) -> dict[str, pd.DataFrame]:
    """Every reading of ``joint`` beside the same reading of ``joint:prev``
    (:data:`COMPARED`; ``summaries.compare_models``): each
    summary table that holds both models (a values or curve table per unit,
    a curve table over the animals), and each pair of values tables over the
    animals (one per model, ``values__over_animals__<unit>__<model>``), as
    ``<name>__joint_vs_joint_prev``. A table with no estimate or no
    uncertainty (``se``, ``sd``) is not compared; a comparison that fails is
    listed in ``errors``."""
    base, variant = COMPARED
    tables = {}
    for name, table in made.items():
        if name.endswith(f"__{base}") and f"{name}{variant[len(base) :]}" in made:
            pair = [
                table.assign(model=base),
                made[f"{name}{variant[len(base) :]}"].assign(model=variant),
            ]
            tables[name.removesuffix(f"__{base}")] = pd.concat(pair, ignore_index=True)
        elif "model" in table and set(COMPARED) <= set(table["model"]):
            tables[name] = table
    out = {}
    for name, table in tables.items():
        if "estimate" not in table or not {"se", "sd"} & set(table.columns):
            continue
        compared = f"{name}__joint_vs_joint_prev"
        try:
            out[compared] = css.compare_models(table, *COMPARED)
        except Exception as error:  # listed; the other summaries are made
            errors[compared] = f"{type(error).__name__}: {error}"
    return out
