"""The held-out log likelihood of the models of the rate series, and the gains.

Each model of the series (``visit_rate.MODELS``) and each drop-one model of
the joint model (:data:`DROP_ONE`) is fitted again on the training folds of
each unit of the fit (``VisitRateSettings.fit_by``: an animal or a recording
day) and kind, and scored on the held-out fold. From the scores come the
gains a reader needs to judge each term (:data:`COMPARISONS`). A gain is the
larger model's held-out log likelihood less the smaller one's: positive when
the larger model predicts the held-out bins better. Each gain is the gain of
ONE question's own term:

- ``step``: each step of the base against the step before (B1 against B0, ...,
  B7 against B6);
- ``alone``: each question's model against its parent (the base B7; the
  uncertainty beside the drift, Q-uncertainty-drift, against the drift's
  model Q-drift);
- ``adjusted``: the joint model with the question's own terms against the
  joint model without them (:func:`_adjusted`). For a term that another
  question's term needs (``value``, which ``rew:value`` reads), the larger
  model is the joint model without that other term: value adjusted is the
  joint model without ``rew:value`` against the joint model without
  ``value`` and ``rew:value``.

Two more readings (the lead's decisions of 2026-12-01):

- ``rival``: Q-value against Q-history (D39: value and reward history are
  two descriptions of one thing). The two models are not nested; the value
  is Q-value's held-out log likelihood less Q-history's, positive when
  Q-value predicts the held-out bins better. Under ``"held"`` penalties the
  rival leans toward Q-history, whose curve's penalty is held from the
  animal fit that saw the held-out rows, so the rival is read under
  ``"reml"`` (or under both). For a rival the columns named gain and
  ``n_animals_positive`` mean Q-value better than Q-history, not an
  improvement.
- ``group``: the three slow curves (:data:`SLOW_CURVES`; D41) together,
  alone (the base B7 with the three against B7) and adjusted (the joint
  model against the joint model without them and every term that needs one
  of them). The two models these add (:data:`GROUP`) are not models of the
  table. The reward on this visit is a group too (:data:`REWARD_ON_VISIT`:
  ``rew`` and ``s(t_arr, by = rew)``, the steps B2 and B3 read as one
  effect): B3 against B1, two models of the table, beside the two steps.

The folds (:func:`visit_folds`, :func:`session_folds`): in each session the
visits, in their order in time, are cut into blocks of
``HeldoutSettings.block_visits`` consecutive visits (the last block may be
shorter), and the blocks go to the folds in rotation (block ``b`` to fold
``(b + offset) mod n_folds``, the offset the session's place among the
cohort's sessions in key order). So every fold has blocks spread over the
session, and a whole visit is in one fold. In a session with fewer visits
than ``block_visits * n_folds`` the block is shorter
(``max(1, n_visits // n_folds)`` visits), so that a session of ``n_folds``
visits or more has visits in every fold; a shorter session has one visit
per block, and some folds hold none of its visits. ``block_visits`` None
gives each fold one contiguous part of the session. A session with two
visits or more has training rows in every fold. Whether its baseline is fitted there is the fitter's support rule (a
session with no event in its training visits gets no baseline); its
held-out rows are then not scored, with the reason, and counted.

Two rules make the held-out rows independent of the training rows:

- The event history counts the past events of the same visit only
  (``event_history``), so no history crosses a fold boundary. A held-out
  bin's history is its true past events, as in the full fit.
- The outcomes of the earlier visits (the reward-history curve) are observed
  covariates and are used as they are, also when the earlier visit is in
  another fold.

Each training fit is the fit of the series (``visit_rate.fit_visit_rate``)
with the same design rules and weak penalty. All the models compared are
trained and scored on the same rows: the rows with every column any of the
compared models reads (``visit_rate.model_reads``, less the covariates the
unit step sets to a neutral value); the rows that one of the models could
not read are counted (``n_bins_not_common``, ``n_train_bins_not_common``).
The constants of the design (the centering of each curve, the SD by which a
slope is scaled, the basis constraints) and of the unit step (the neutral
value of a missing visit covariate, the centering constant of ``rew:value``)
come from the TRAINING rows and are applied unchanged to the held-out rows
(:func:`heldout_rows`, :func:`score_rows`).

The penalties of the curves in a training fit (:class:`HeldoutSettings`):
``"held"`` holds each at the value the full-data fit of the unit's animal
chose (the rule of a day's fit, ``sessions.PENALTY_RULES``), one penalized
fit per fold; the full-data fit has seen the held-out rows, so the stiffness
is not held out, and the leak favors the curve terms. ``"reml"`` chooses them
by REML on each fold's training rows, the search started at the full-data
fit's values (at a day: held from the animal's fit on the fold's training
rows).

The score (:func:`score_rows`): the log likelihood of each held-out bin
(``Likelihood.log_likelihood``), Poisson with the exposure offset (the full
probability, with ``-log y!``), summed. A coefficient the training fit left
out adds nothing; any other coefficient that is not finite is an error
(``terms.Design.linear_predictor``). A gain (:func:`heldout_gains`) is summed over the
session-folds with a gain and given in nats and in nats per held-out event,
with the counts (held-out events, at-risk seconds, bins, visits). A
session-fold has a gain when both models are scored there, the larger
model's training fit has each of the comparison's own terms, and each term
of the smaller model is in both fits or in neither (the scores carry the
terms each fit does not have, :func:`terms_left_out`: those the unit's
design leaves out and those whose coefficients the fitter leaves out). For
a rival (two models not nested), each model's own terms are those the other
does not have: a session-fold has a value when both models are scored
there, each model's fit has each of its own terms, and each term of both
models is in both fits or in neither. A fit without the own term is scored as the smaller model, so its difference
would be a gain of 0 for a term that was not fitted: such a session-fold
has no gain, with the reason. A unit's gain is over its session-folds with
a gain, the others counted beside it by reason; a unit with none has no
gain, with the reason. No unit is left out for its counts: every unit gets
its value where one can exist.

Over units (:func:`gain_summary`): the mean over the animals with the
project's interval (``regression.units.unit_summary`` at the unit) and the
number of animals with a positive gain, with the units without a value
counted by reason and the session-folds without a gain counted;
:func:`day_spread` gives the spread over the days inside each animal, with
the days without a value counted.

The harness (the loop, the folds, the gains, their summary) is
``replay_models.series_comparison``, which the content series shares; this
module is the rate's part (:data:`RATE`): its models and comparisons, its
rows, its fit and its score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.likelihoods import (
    Bernoulli,
    Likelihood,
    Poisson,
)
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.terms import Design, design_names
from continuum_swr_replay.tables.session_keys import SessionKey

from .. import series_comparison as sc
from ..series_comparison import (
    BLOCK_VISITS,
    GAIN_NOT_FINITE,
    N_FOLDS,
    NO_GAIN_KINDS,
    NO_GAIN_REASONS,
    NO_HELD_OUT_EVENT,
    NOT_SCORED,
    PENALTIES,
    SHARED_TERM_DIFFERS,
    TERM_NOT_FITTED,
    Comparison,
    HeldoutSettings,
    day_spread,
    visit_folds,
)
from . import visit_rate as vr
from .visit_rate import (
    MODELS,
    TERMS,
    CohortRows,
    SeriesModel,
    VisitRateFit,
    VisitRateSettings,
)

__all__ = [
    "COLUMNS",
    "COMPARISONS",
    "DROP_ONE",
    "GAIN_NOT_FINITE",
    "NO_HELD_OUT_EVENT",
    "NOT_SCORED",
    "SHARED_TERM_DIFFERS",
    "TERM_NOT_FITTED",
    "GROUP",
    "HELDOUT_TERMS",
    "LEFT_OUT",
    "BLOCK_VISITS",
    "N_FOLDS",
    "NO_GAIN_KINDS",
    "NO_GAIN_REASONS",
    "PENALTIES",
    "RATE",
    "REWARD_ON_VISIT",
    "SLOW_CURVES",
    "Comparison",
    "HeldoutSettings",
    "compared_models",
    "day_spread",
    "gain_summary",
    "heldout_gains",
    "heldout_rows",
    "heldout_scores",
    "score_rows",
    "session_folds",
    "terms_left_out",
    "fold_fit",
    "fold_rows",
    "visit_folds",
]

# --- The models compared -------------------------------------------------------------

#: Each question -> the terms the joint model leaves out for its adjusted
#: reading: its own terms (those of its model that no smaller model has) and
#: every term that reads all the columns of one of them. So Q-value leaves out
#: ``value`` and ``rew:value`` together, Q-surprise ``rew:value`` only. The
#: uncertainty beside the drift (``Q-uncertainty-drift``) has no own term:
#: its adjusted reading is Q-uncertainty's, in the joint model, where the
#: drift is.
LEFT_OUT: dict[str, tuple[str, ...]] = sc.left_out(MODELS, TERMS)

#: Each question -> the joint model without its terms (:data:`LEFT_OUT`).
#: These models are not in ``visit_rate.MODELS``: they exist for the adjusted
#: reading only.
DROP_ONE: dict[str, SeriesModel] = sc.drop_one(MODELS, LEFT_OUT)

#: The three slow curves, read together as a group (the lead's decision D41,
#: 2026-12-01): the drift over the session, the trials since a rule change,
#: the visits since a patch switch.
SLOW_CURVES: tuple[str, ...] = (vr.DRIFT_KEY, vr.RULE_CHANGE_KEY, vr.PATCH_SWITCH_KEY)

_SLOW_QUESTION = (
    "Does the rate change slowly, over the session, after the reward rule "
    "changes or after the animal moves to a new patch?"
)

#: The models of the group reading of :data:`SLOW_CURVES`, by form: "alone",
#: the base B7 with the three curves (its larger model, against B7);
#: "adjusted", the joint model without the three curves and without every
#: term that needs one of them (the rule of :data:`LEFT_OUT`; its smaller
#: model, against the joint model). The uncertainty stays in both models of
#: the adjusted form. These models are not in ``visit_rate.MODELS``: they
#: exist for the group reading only, as the drop-one models do.
GROUP: dict[str, SeriesModel] = sc.group_models(
    MODELS, TERMS, vr.BASE, SLOW_CURVES, _SLOW_QUESTION, "the slow curves"
)

#: The reward on this visit, read as one effect (Figure 4i): the terms of B3
#: that B1 does not have, ``rew`` (the step B2) and ``s(t_arr, by = rew)``
#: (the step B3). Its group comparison is B3 against B1; both models are
#: models of the table, so no model is added. The two steps stay.
REWARD_ON_VISIT: tuple[str, ...] = tuple(
    t for t in MODELS["B3"].terms if t not in MODELS["B1"].terms
)
_REWARD_MODELS = ("B3", "B1")
_REWARD_QUESTION = "Does a reward on this visit change the rate?"

#: The rival reading (the lead's decision D39, 2026-12-01): the first model
#: against the second, two models that are not nested.
_RIVAL = ("Q-value", "Q-history")
_RIVAL_QUESTION = (
    "Which predicts the rate better: the value of the visited well or the "
    "reward history?"
)


def _comparisons() -> tuple[Comparison, ...]:
    alone, adjusted = GROUP["alone"], GROUP["adjusted"]
    larger, smaller = _REWARD_MODELS
    groups = (
        sc.group_comparison(alone.name, vr.BASE, alone.name, alone.question),
        sc.group_comparison("joint", adjusted.name, alone.name, alone.question),
        sc.group_comparison(larger, smaller, larger, _REWARD_QUESTION),
    )
    return sc.series_comparisons(
        MODELS, LEFT_OUT, DROP_ONE, _RIVAL, _RIVAL_QUESTION, groups
    )


#: Every gain the series reports: the steps, alone and adjusted in the order
#: of the layers, then the rival, the slow curves' two forms and the reward
#: on this visit.
COMPARISONS: tuple[Comparison, ...] = _comparisons()


HELDOUT_TERMS: tuple[tuple[str, str], ...] = (
    ("Time course of a visit", "B1 against B0"),
    ("Reward on this visit", "B3 against B1"),
    ("Before leaving", "B4 against B3"),
    ("Clustering, same kind", "B5 against B4"),
    ("Other kind's events", "B6 against B5"),
    ("Wells", "B7 against B6"),
    ("Slow changes, group", "B7 with the slow curves against B7"),
    ("Reward history", "Q-history against B7"),
    ("Value", "Q-value against B7"),
    ("Uncertainty", "joint against joint without Q-uncertainty"),
)
"""The terms whose held-out gains Figure 4i draws and the behavior summary
reports (``scripts/figures/generate_figure04.py``,
``reported/behavior/rate.py``), left to right: each term's label and the name
of the comparison of :data:`COMPARISONS` whose gain is that term's. The
reward on this visit is B3 against B1 (the reward step and its change with
the time since arrival together); the slow changes are the group's ``alone``
form; the uncertainty its adjusted reading, in the joint model."""


def compared_models() -> tuple[SeriesModel, ...]:
    """Every model a gain of :data:`COMPARISONS` reads: the models of the
    table, the drop-one models and the group's models."""
    return (*MODELS.values(), *DROP_ONE.values(), *GROUP.values())


def _spec(model: str | SeriesModel) -> SeriesModel:
    if isinstance(model, SeriesModel):
        return model
    if model in MODELS:
        return MODELS[model]
    extra = {s.name: s for s in (*DROP_ONE.values(), *GROUP.values())}
    if model in extra:
        return extra[model]
    raise ValueError(
        f"not a model of the series, a drop-one model or a group's model: {model!r}"
    )


# --- The score -------------------------------------------------------------------


def score_rows(
    design: Design,
    record: FitRecord,
    rows: pd.DataFrame,
    session: SessionKey,
    lik: Likelihood,
    response: str,
) -> tuple[np.ndarray | None, str]:
    """Each held-out row's log likelihood under one unit's fit.

    The linear predictor is the fit's at the rows
    (``terms.Design.linear_predictor``): the design built on the unit's
    training rows (so its centering, scales and constraints are the training
    rows'), the row's session's baseline and the fit's other coefficients. A
    coefficient the fit left out (``record.left_out``) adds nothing: the fit
    has no such term. The score is the family's
    (``Likelihood.log_likelihood``).

    Parameters
    ----------
    design : Design
        The unit's design, as the fit built it (``VisitRateFit.design_of``).
    record : FitRecord
        The unit's fit.
    rows : pd.DataFrame
        Held-out rows of one session of the fit, with every column the design
        reads and ``response``.
    session : (animal, session_date, epoch)
    lik : Likelihood
        ``Poisson`` (the offset the log exposure) or ``Bernoulli``.
    response : str

    Returns
    -------
    scores : np.ndarray of shape (n_rows,), or None
        None when the rows cannot be scored.
    reason : str
        Empty, or why not: the fit's status or ``no_fit``, the session not in
        the fit, no baseline of the session in the fit, or a missing value.

    Raises
    ------
    ValueError
        For another family; if the design's coefficients are not the
        record's, or a coefficient the rows read is not finite and not left
        out by the fit.
    """
    if not isinstance(lik, Poisson | Bernoulli):
        raise ValueError(f"no held-out score for the family {lik.name!r}")
    if not record.kept:
        return None, f"fit {record.status}" + (
            f": {record.no_fit}" if record.no_fit else ""
        )
    session = tuple(session)
    if session not in record.session_keys:
        return None, "session not in the fit"
    full = design.for_sessions(record.session_keys)
    own = {
        name
        for name, term in zip(full.coef_names, full.column_terms, strict=True)
        if term.term in full.baseline and (not term.is_copy or term.group == session)
    }
    coef = dict(zip(record.coef_names, record.coef, strict=True))
    if not all(np.isfinite(coef.get(name, np.nan)) for name in own):
        return None, "no baseline of the session in the fit"
    predicted = design.linear_predictor(record, rows, session)
    if predicted.missing.any():
        return None, "missing value"
    y = rows[response].to_numpy(dtype=float)
    return lik.log_likelihood(y, predicted.eta, predicted.offset), ""


def heldout_rows(
    rows: pd.DataFrame,
    model: str | SeriesModel,
    settings: VisitRateSettings,
    record: FitRecord,
) -> pd.DataFrame:
    """Held-out cohort rows of one session as a model's fit reads them: the
    model's columns (``visit_rate.model_rows``) and the unit step's on the
    TRAINING fit's constants (``visit_rate.unit_rows`` with the record's
    ``covariate_scale``).

    Raises
    ------
    ValueError
        If a row lacks a column the model reads (the comparison scores only
        the rows every compared model reads).
    """
    spec = _spec(model)
    kept, _ = vr.model_rows(rows, spec, settings)
    if len(kept) != len(rows):
        raise ValueError(
            f"{len(rows) - len(kept)} held-out rows lack a column {spec.name} reads"
        )
    key = ("", "", "")
    out, _ = vr.unit_rows(
        {key: kept},
        spec,
        settings,
        covariate_scale=record.model_settings.get("covariate_scale", {}),
    )
    return out[key]


def _common(
    rows: pd.DataFrame,
    specs: Sequence[SeriesModel],
    settings: vr.VisitRateSettings,
) -> np.ndarray:
    """True for a row with every column any of the models reads (less those
    the unit step sets to a neutral value); the columns read do not depend on
    ``settings``."""
    reads = {c for spec in specs for c in vr.model_reads(spec)}
    required = [c for c in reads if c not in vr.NEUTRAL_FILLED]
    absent = [c for c in required if c not in rows.columns]
    if absent:
        raise ValueError(f"the cohort rows lack {sorted(absent)}")
    return rows[required].notna().all(axis=1).to_numpy()


def _counts(rows: pd.DataFrame) -> dict:
    return {
        "n_bins": len(rows),
        "n_events": float(rows[vr.RESPONSE].sum()),
        "at_risk_s": float(rows[vr.EXPOSURE].sum()),
        "n_visits": int(rows[vr.UNIT].nunique()),
    }


def _check_full_fit(
    full_fit: VisitRateFit, spec: SeriesModel, kind: str, settings: VisitRateSettings
) -> None:
    if (full_fit.spec, full_fit.kind, full_fit.settings, full_fit.family) != (
        spec,
        kind,
        replace(settings, fit_by="animal"),
        vr.RATE_FAMILY,
    ):
        raise ValueError(
            "full_fit must be the animal fit of the same model, kind and settings, "
            "of the rate family"
        )


def _rows_of(key: SessionKey, cohort: CohortRows) -> pd.DataFrame:
    """A session's rows; refused with ``design_rows`` (the rows of the kind
    given an event): the design's constants would come from all the
    session's bins, the held-out bins too."""
    if cohort.design_rows is not None:
        raise ValueError(
            f"session {'/'.join(key)}: rows with design_rows "
            f"({cohort.kind!r}) have no held-out score: the design's "
            "constants would come from the held-out bins too"
        )
    return cohort.rows


def _training(cohort: CohortRows, subset: pd.DataFrame) -> CohortRows:
    """The training part of a session, its ``counts`` those of the training
    rows (``bins_fold_training``, ``events_fold_training``), not the
    session's cohort step counts, which describe all its rows."""
    return replace(
        cohort,
        rows=subset,
        counts={
            "bins_fold_training": len(subset),
            "events_fold_training": int(subset[vr.RESPONSE].sum()),
        },
    )


def _fit(train, spec, kind, settings, animal_fit) -> VisitRateFit:
    return vr.fit_visit_rate(
        train,
        model=spec,
        kind=kind,
        settings=settings,
        animal_fit=animal_fit,
        collinearity=False,
    )


def _score(
    fit: VisitRateFit,
    record: FitRecord,
    spec: SeriesModel,
    rows: pd.DataFrame,
    key: SessionKey,
) -> sc.Scored:
    """The Poisson log likelihood of each held-out bin with the exposure
    offset, summed (:func:`score_rows` on :func:`heldout_rows`)."""
    scores, reason = score_rows(
        fit.design_of(record),
        record,
        heldout_rows(rows, spec, fit.settings, record),
        key,
        Poisson(),
        vr.RESPONSE,
    )
    return sc.Scored(
        None if scores is None else float(scores.sum()), reason, _counts(rows)
    )


def terms_left_out(fit: VisitRateFit, record: FitRecord) -> dict[str, str]:
    """The terms of the fit's model that one unit's fit does not have, with
    why, in the model's term order.

    A term is not in the unit's fit when the unit's design leaves it out
    (``model_settings["terms_left_out"]``, with its reason), or when the
    fitter left out a coefficient of it (``record.left_out``; the reason is
    ``coefficient <name> left out: <the fitter's reason>``, for the first
    such coefficient). A term with one coefficient left out is not in the
    fit: the fit has only a part of it.

    Parameters
    ----------
    fit : VisitRateFit
    record : FitRecord
        One unit's record of ``fit``.

    Returns
    -------
    dict of str to str
        Term key (``visit_rate.TERMS``) -> why.
    """
    left = dict(record.model_settings["terms_left_out"])
    if record.left_out:
        # one term at a time: the penalties given for the model's other
        # curves would be refused, and a penalty does not change a name
        named = replace(fit.settings, held_log_penalties=None, start_log_penalties=None)
        owner = {
            name: key
            for key in fit.spec.terms
            for t in vr.terms_of([key], named, offset=False)
            for name in design_names(t)
        }
        full = fit.design_of(record).for_sessions(record.session_keys)
        for coef in record.coef_names:
            key = owner.get(full.term_of(coef).name)
            if coef in record.left_out and key is not None and key not in left:
                why = record.left_out[coef]
                left[key] = f"coefficient {coef} left out: {getattr(why, 'value', why)}"
    return {key: left[key] for key in fit.spec.terms if key in left}


#: The rate's columns: the held-out bins, events (the counts), at-risk
#: seconds and visits.
COLUMNS = sc.GainColumns(
    same=("n_bins", "n_events", "at_risk_s", "n_visits"),
    gain=(
        ("n_events", float),
        ("at_risk_s", float),
        ("n_bins", int),
        ("n_visits", int),
    ),
    summary=(("n_events", float), ("at_risk_s", float), ("n_visits", int)),
    not_common=("n_bins_not_common", "n_train_bins_not_common"),
    no_gain_kinds=NO_GAIN_KINDS,
)

#: The rate's part of the held-out comparison (``series_comparison``).
RATE = sc.HeldoutFamily(
    name="rate",
    columns=COLUMNS,
    comparisons=COMPARISONS,
    compared_models=compared_models,
    resolve=_spec,
    rows_of=_rows_of,
    folds=lambda rows, n_folds, block_visits, offset: visit_folds(
        rows, n_folds=n_folds, block_visits=block_visits, offset=offset
    ),
    common=_common,
    training=_training,
    size=len,
    prepare=vr.prepare_cohort,
    fit=_fit,
    curves=lambda spec, settings: vr.curve_terms(vr.model_terms(spec, settings)),
    check_full_fit=_check_full_fit,
    fit_full=lambda cohort, spec, kind, settings, table_sha256=None: (
        vr.fit_visit_rate(
            cohort, model=spec, kind=kind, settings=settings, table_sha256=table_sha256
        )
    ),
    score=_score,
    counts=_counts,
    terms_left_out=lambda fit, record, key: terms_left_out(fit, record),
)


# --- The harness, on the rate's part -------------------------------------------------


def session_folds(
    cohort: Mapping[SessionKey, CohortRows], heldout: HeldoutSettings
) -> dict[SessionKey, np.ndarray]:
    """Each session's folds (``series_comparison.session_folds``)."""
    return sc.session_folds(cohort, heldout, RATE)


def fold_fit(
    train: Mapping[SessionKey, CohortRows],
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    penalties: Literal["held", "reml"],
    full_fit: VisitRateFit,
) -> VisitRateFit:
    """One model's fit of one fold's training rows
    (``series_comparison.fold_fit``): ``visit_rate.fit_visit_rate``, without
    the collinearity, ``full_fit`` the model's animal fit on all the rows."""
    return sc.fold_fit(train, spec, kind, settings, penalties, full_fit, RATE)


def fold_rows(
    cohort: Mapping[SessionKey, CohortRows],
    folds: Mapping[SessionKey, np.ndarray],
    common: Mapping[SessionKey, np.ndarray],
    fold: int,
    keys: Sequence[SessionKey],
) -> tuple[dict, dict, dict]:
    """One fold's training and held-out rows of the sessions ``keys``
    (``series_comparison.fold_rows``). The training rows' ``counts`` are
    theirs (``bins_fold_training``, ``events_fold_training``).

    Raises
    ------
    ValueError
        If a session has ``design_rows`` (the rows of the kind given an
        event): the design's constants would come from all the session's
        bins, the held-out bins too.
    """
    return sc.fold_rows(cohort, folds, common, fold, keys, RATE)


def heldout_scores(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    models: Sequence[str | SeriesModel],
    kind: str,
    settings: VisitRateSettings,
    heldout: HeldoutSettings | None = None,
    full_fits: Mapping[str, VisitRateFit] | None = None,
) -> pd.DataFrame:
    """The held-out log likelihood of each model in each unit, session and
    fold (``series_comparison.heldout_scores`` on :data:`RATE`; module
    docstring). Its counts are ``n_bins``, ``n_events``, ``at_risk_s`` and
    ``n_visits`` of the held-out rows, and ``n_bins_not_common`` and
    ``n_train_bins_not_common``."""
    return sc.heldout_scores(
        cohort,
        family=RATE,
        models=models,
        kind=kind,
        settings=settings,
        heldout=heldout,
        full_fits=full_fits,
    )


def heldout_gains(
    scores: pd.DataFrame, comparisons: Sequence[Comparison] = COMPARISONS
) -> pd.DataFrame:
    """Each comparison's held-out gain in each unit
    (``series_comparison.heldout_gains`` with the rate's columns: ``n_events``,
    ``at_risk_s``, ``n_bins``, ``n_visits``)."""
    return sc.heldout_gains(scores, comparisons, COLUMNS)


def gain_summary(
    gains: pd.DataFrame,
    *,
    value: str = "gain_per_event",
    n_draws: int,
    seed: int,
) -> pd.DataFrame:
    """Each comparison's gain over the units of each ``fit_by`` and kind
    (``series_comparison.gain_summary`` with the rate's columns)."""
    return sc.gain_summary(gains, COLUMNS, value=value, n_draws=n_draws, seed=seed)
