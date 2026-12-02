"""The held-out log likelihood of the models of the content series, and the gains.

The content series' part of the one held-out harness
(``replay_models.series_comparison``, which the rate series uses too): its
models and comparisons, its rows and folds, its fit and its score
(:data:`CONTENT`). The settings, the folds' rule, the loop, the rule of a
gain and its reasons, the summary over animals and the spread over days are
the harness's, as in the rate series (``docs/rate_series.md``, "The held-out
comparison").

The comparisons (:data:`COMPARISONS`), each a gain of one question's own
terms (the larger model's held-out log likelihood less the smaller's):

- ``step``: each step of the base against the step before (C1 against C0,
  ..., C6 against C5);
- ``alone``: each question's model against its parent (the base C6;
  Q-uncertainty against Q-drift, its parent);
- ``adjusted``: the joint model with the question's own terms against the
  joint model without them (:data:`DROP_ONE`, built by the rate series'
  rule);
- ``rival``: Q-value against Q-history (decision C2: the arm's value as the
  rival description of the reward history). Not nested: positive when the
  value predicts the held-out events better. Under ``"held"`` penalties it
  leans toward Q-history (:data:`_RIVAL`), so it is read under ``"reml"`` as
  well. And the uncertainty against the recency
  (:data:`UNCERTAINTY_AGAINST_RECENCY`): the joint model without the recency
  curve against the joint model without the uncertainty slope, two drop-one
  models of the adjusted readings (no model of its own): positive when the
  uncertainty slope predicts the held-out events better than the recency
  curve does, each with every other term in the model;
- ``group``: the slow curves (:data:`SLOW_CURVES`: the drift, the curve
  after a rule change, the curve after a patch switch) alone (C6 with the
  three against C6) and adjusted (the joint model against the joint model
  without them); the reward on this visit (C4 against C2: ``rew:cur`` and
  its curve over the time since arrival together); the previous event
  (``joint:prev`` against ``joint``); the length terms (``joint:len``
  against ``joint``);
- ``adjusted``, the previous event of each kind (:data:`PREVIOUS_EVENT_DROP`):
  ``joint:prev`` against ``joint:prev`` without ``prev_other_arm``, the gain
  of the other kind's term with the same kind's in the model, and against
  ``joint:prev`` without ``prev_self_arm``, the reverse;
- ``group``, the arms not visited recently (:data:`NOT_VISITED_RECENTLY`,
  decision C12): the joint model against the joint model without the recency
  curve, the uncertainty slope and the patch-switch curve together (the three
  adjusted readings of each stay);
- ``adjusted``, the uncertainty beyond recency
  (:data:`UNCERTAINTY_BEYOND_RECENCY`): ``joint:unc-visited`` (the uncertainty
  slope on the visited other leaf arms only) against it without that slope,
  which is the joint model without the uncertainty slope (its drop-one
  model).

The folds (:func:`event_folds`): the harness's blocks of visits
(``series_comparison.visit_folds``) on the visits of the kind's events, in
the order of their first event; every row of an event, and every event of
a visit, is in one fold. So a held-out event's earlier events of its visit
are held out with it, and ``joint:prev``'s columns (the shares of the
visit's previous events, already in the rows) never read a training event's
share as a covariate of a held-out one, nor the reverse.

The fit of each fold: the series' fit (``content_series.fit_content_series``)
on the training events, per unit as the full fit (an animal, its role levels
per day; a day), the curves' penalties held at the full-data animal fit's
(``"held"``) or chosen by REML (``"reml"``), as the harness says.

The score (:func:`score_events`): for each held-out event ``e``, the log
likelihood of its observed shares ``y_ek`` under the fitted shares ``p_ek``,
the series' likelihood of one draw (the grouped softmax)::

    l_e = sum over its nine arms k of y_ek log p_ek,
    p_ek = exp(eta_ek) / sum_j exp(eta_ej),

``eta`` the training fit's linear predictor at the event's rows, with its
session's arm levels and its day's role levels (``terms.Design``). The
design's constants (the curves' centering, the SD that scales a slope) are
the training rows'; the columns that depend on the event alone (the clocks'
axis, the value's deviation within the event, the length products) are
made on the held-out rows as on the training rows
(``content_series.event_columns``). An event is not scored, and is counted
with the reason, when one of its rows reads a level the training fit does
not have (an arm level of its session or a role level of its day that the
fitter left out, whose rows it dropped) or has a missing value. The events
scored are named by a digest (``events_scored``): a session-fold where the
two models of a gain scored different events has no gain. A gain per event
is per held-out event scored.

The terms a unit's fit does not have for a session (:func:`terms_left_out`)
are those its design leaves out, and those with a coefficient the fitter
left out that the session's rows read: a copy of another session or another
day does not count.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    design_names,
    term_reads,
)
from continuum_swr_replay.tables.session_keys import SessionKey

from .. import series_comparison as sc
from .. import series_form as sf
from . import content_series as cs
from .content_series import MODELS, TERMS, ContentModel, ContentSeriesFit

__all__ = [
    "COLUMNS",
    "COMPARISONS",
    "CONTENT",
    "DROP_ONE",
    "GROUP",
    "LEFT_OUT",
    "LENGTH_GROUP",
    "NOT_VISITED_RECENTLY",
    "NOT_VISITED_RECENTLY_MODEL",
    "NOT_VISITED_RECENTLY_TERMS",
    "PREVIOUS_EVENT",
    "PREVIOUS_EVENT_DROP",
    "REWARD_ON_VISIT",
    "SLOW_CURVES",
    "UNCERTAINTY_AGAINST_RECENCY",
    "UNCERTAINTY_BEYOND_RECENCY",
    "UNCERTAINTY_VISITED",
    "compared_models",
    "event_folds",
    "gain_summary",
    "heldout_gains",
    "heldout_scores",
    "score_events",
    "terms_left_out",
]


# --- The models compared -------------------------------------------------------------

#: Each question -> the terms the joint model leaves out for its adjusted
#: reading (``series_comparison.left_out``): its own terms and every term
#: that reads all the columns of one of them.
LEFT_OUT: dict[str, tuple[str, ...]] = sc.left_out(MODELS, TERMS)

#: Each question -> the joint model without its terms (the adjusted
#: reading's smaller model; not a model of ``content_series.MODELS``).
DROP_ONE: dict[str, ContentModel] = sc.drop_one(MODELS, LEFT_OUT)

#: The slow curves, read together as a group (as the rate series' D41).
SLOW_CURVES: tuple[str, ...] = (cs.DRIFT_KEY, cs.RULE_CHANGE_KEY, cs.PATCH_SWITCH_KEY)

_SLOW_QUESTION = (
    "Does content change slowly, over the session, after the reward rule "
    "changes or after the animal moves to a new patch?"
)

#: The slow curves' group models, by form: "alone" (C6 with the three
#: curves) and "adjusted" (the joint model without them).
GROUP: dict[str, ContentModel] = sc.group_models(
    MODELS, TERMS, cs.BASE, SLOW_CURVES, _SLOW_QUESTION, "the slow curves"
)

#: The reward on this visit, read as one effect: the terms of C4 that C2 does
#: not have (``rew:cur`` and its curve over the time since arrival).
REWARD_ON_VISIT: tuple[str, ...] = tuple(
    t for t in MODELS["C4"].terms if t not in MODELS["C2"].terms
)
_REWARD_MODELS = ("C4", "C2")
_REWARD_QUESTION = "Does a reward on this visit change the current arm's share?"

#: The previous event's model (``joint:prev``, decision C8) and the
#: length-adjusted joint model (``joint:len``), each read as a group against
#: ``joint``.
PREVIOUS_EVENT: ContentModel = cs.PREVIOUS_EVENT_ADJUSTED["joint"]

#: ``joint:prev`` without one previous event's term (by its column), the
#: other kept: each term's adjusted reading (the lead's decision, 2026-12-02).
#: These models exist for the held-out comparison only.
PREVIOUS_EVENT_DROP: dict[str, ContentModel] = {
    column: ContentModel(
        f"{PREVIOUS_EVENT.name} without {column}",
        PREVIOUS_EVENT.layer,
        f"{PREVIOUS_EVENT.name} without the term on {column}",
        tuple(t for t in PREVIOUS_EVENT.terms if t != cs.PREV_TERM_KEYS[column]),
        PREVIOUS_EVENT.name,
    )
    for column in (cs.PREV_OTHER, cs.PREV_SELF)
}
_PREVIOUS_EVENT_QUESTIONS = {
    cs.PREV_OTHER: "Does the previous event of the other kind add to the "
    "prediction, with the previous event of the same kind in the model?",
    cs.PREV_SELF: "Does the previous event of the same kind add to the "
    "prediction, with the previous event of the other kind in the model?",
}
LENGTH_GROUP: ContentModel = cs.LENGTH_ADJUSTED["joint"]

#: The rival reading (decision C2): the arm's value against the reward
#: history, two models that are not nested. Under ``"held"`` penalties the
#: rival leans toward Q-history, whose curve's penalty is held from the
#: animal fit that saw the held-out events, while Q-value is a plain slope
#: with the fixed weak penalty; so a claim that rests on the rival reads it
#: under ``"reml"`` as well.
_RIVAL = ("Q-value", "Q-history")
_RIVAL_QUESTION = (
    "Which predicts content better: the value of an arm's well or its reward history?"
)

#: The three overlapping terms read as one group (decision C12): the recency
#: curve, the uncertainty slope and the patch-switch curve.
NOT_VISITED_RECENTLY_TERMS: tuple[str, ...] = (
    cs.RECENCY_KEY,
    cs.UNCERTAINTY_KEY,
    cs.PATCH_SWITCH_KEY,
)
_NOT_VISITED_RECENTLY_QUESTION = (
    "Are the arms not visited recently represented more: the recency curve, the "
    "uncertainty slope and the patch-switch curve together?"
)
#: The joint model without the three (the group's smaller model; it exists for
#: the held-out comparison only).
NOT_VISITED_RECENTLY_MODEL: ContentModel = sc.group_models(
    MODELS,
    TERMS,
    cs.BASE,
    NOT_VISITED_RECENTLY_TERMS,
    _NOT_VISITED_RECENTLY_QUESTION,
    "arms not visited recently",
)["adjusted"]
#: The name of the group's comparison: the joint model against it without the
#: three terms.
NOT_VISITED_RECENTLY = f"joint against {NOT_VISITED_RECENTLY_MODEL.name}"

#: The name of the rival reading of the uncertainty against the recency: the
#: joint model without the recency curve against the joint model without the
#: uncertainty slope.
UNCERTAINTY_AGAINST_RECENCY = (
    f"{DROP_ONE['Q-recency'].name} against {DROP_ONE['Q-uncertainty'].name}"
)
_UNCERTAINTY_AGAINST_RECENCY_QUESTION = (
    "Which predicts content better, each with every other term in the model: an "
    "arm's uncertainty or the trials since its last visit?"
)

#: ``joint:unc-visited`` (``content_series.UNCERTAINTY_VISITED``).
UNCERTAINTY_VISITED: ContentModel = cs.UNCERTAINTY_VISITED["joint"]
#: The name of its own gain: ``joint:unc-visited`` against it without the
#: restricted uncertainty slope, which is the joint model without the
#: uncertainty slope.
UNCERTAINTY_BEYOND_RECENCY = (
    f"{UNCERTAINTY_VISITED.name} against {DROP_ONE['Q-uncertainty'].name}"
)


def _comparisons() -> tuple[sc.Comparison, ...]:
    alone, adjusted = GROUP["alone"], GROUP["adjusted"]
    larger, smaller = _REWARD_MODELS
    groups = (
        sc.group_comparison(alone.name, cs.BASE, alone.name, alone.question),
        sc.group_comparison("joint", adjusted.name, alone.name, alone.question),
        sc.group_comparison(larger, smaller, larger, _REWARD_QUESTION),
        sc.group_comparison(
            PREVIOUS_EVENT.name, "joint", PREVIOUS_EVENT.name, PREVIOUS_EVENT.question
        ),
        sc.group_comparison(
            LENGTH_GROUP.name,
            "joint",
            LENGTH_GROUP.name,
            "Does the event's length change the readings of the joint model?",
        ),
        *(
            sc.Comparison(
                f"{PREVIOUS_EVENT.name} against {smaller.name}",
                "adjusted",
                PREVIOUS_EVENT.name,
                _PREVIOUS_EVENT_QUESTIONS[column],
                PREVIOUS_EVENT.name,
                smaller.name,
            )
            for column, smaller in PREVIOUS_EVENT_DROP.items()
        ),
        sc.Comparison(
            UNCERTAINTY_BEYOND_RECENCY,
            "adjusted",
            UNCERTAINTY_VISITED.name,
            UNCERTAINTY_VISITED.question,
            UNCERTAINTY_VISITED.name,
            DROP_ONE["Q-uncertainty"].name,
        ),
        sc.Comparison(
            UNCERTAINTY_AGAINST_RECENCY,
            "rival",
            DROP_ONE["Q-recency"].name,
            _UNCERTAINTY_AGAINST_RECENCY_QUESTION,
            DROP_ONE["Q-recency"].name,
            DROP_ONE["Q-uncertainty"].name,
        ),
        sc.group_comparison(
            "joint",
            NOT_VISITED_RECENTLY_MODEL.name,
            "joint",
            _NOT_VISITED_RECENTLY_QUESTION,
        ),
    )
    return sc.series_comparisons(
        MODELS, LEFT_OUT, DROP_ONE, _RIVAL, _RIVAL_QUESTION, groups
    )


#: Every gain of the content series: the steps, alone and adjusted in the
#: order of the layers, the rival, the slow curves' two forms, the reward on
#: this visit, the previous event and the length terms, the previous event of
#: each kind adjusted, the uncertainty beyond recency, the uncertainty
#: against the recency (a rival) and the arms not visited recently.
COMPARISONS: tuple[sc.Comparison, ...] = _comparisons()


def compared_models() -> tuple[ContentModel, ...]:
    """Every model a gain of :data:`COMPARISONS` reads."""
    return (
        *MODELS.values(),
        *DROP_ONE.values(),
        *GROUP.values(),
        PREVIOUS_EVENT,
        *PREVIOUS_EVENT_DROP.values(),
        LENGTH_GROUP,
        NOT_VISITED_RECENTLY_MODEL,
        UNCERTAINTY_VISITED,
    )


# --- The rows and the folds ----------------------------------------------------------


def event_folds(
    rows: pd.DataFrame, n_folds: int, block_visits: int | None, offset: int
) -> np.ndarray:
    """Each row's fold: ``series_comparison.visit_folds`` on the session's
    events (each event's start and visit), every row of an event in its
    event's fold.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's rows of one kind, nine per event (``event_id``,
        ``well_visit_id``, ``event_start_s``).
    n_folds, block_visits, offset
        As ``visit_folds``.

    Returns
    -------
    np.ndarray of int, shape (n_rows,)

    Raises
    ------
    ValueError
        As ``visit_folds``; or if a visit's events are in two folds (then a
        held-out event's earlier events of its visit, which ``joint:prev``
        reads, could be training events).
    """
    events = rows.groupby(cs.UNIT, sort=False)[[cs.EVENT_START, cs.VISIT]].first()
    fold = sc.visit_folds(
        events,
        n_folds=n_folds,
        block_visits=block_visits,
        offset=offset,
        time=cs.EVENT_START,
        visit=cs.VISIT,
    )
    out = pd.Series(fold, index=events.index).loc[rows[cs.UNIT]].to_numpy()
    if (pd.Series(out).groupby(rows[cs.VISIT].to_numpy()).nunique() > 1).any():
        raise ValueError("a visit's events are in two folds")
    return out


def _common(
    rows: pd.DataFrame,
    specs: Sequence[ContentModel],
    settings: sf.VisitRateSettings,
) -> np.ndarray:
    """True on every row of an event whose rows have every column any of the
    models' designs reads (after ``content_series.event_columns`` under the
    run's ``settings``: a value missing on a leaf row is filled, the previous
    event's lag is read only through whether it exists) and a share."""
    plain = replace(settings, held_log_penalties=None, start_log_penalties=None)
    ok = rows[cs.RESPONSE].notna().to_numpy()
    for spec in specs:
        prepared = cs.event_columns(rows, spec, plain)
        reads = list(term_reads(cs.model_terms(spec, plain)))
        absent = [c for c in reads if c not in prepared.columns]
        if absent:
            raise ValueError(f"the cohort rows lack {sorted(absent)}")
        ok &= prepared[reads].notna().all(axis=1).to_numpy()
    per_event = pd.Series(ok).groupby(rows[cs.UNIT].to_numpy()).transform("all")
    return per_event.to_numpy(dtype=bool)


def _n_events(rows: pd.DataFrame) -> int:
    return int(rows[cs.UNIT].nunique())


def _digest(events: np.ndarray) -> str:
    text = " ".join(str(e) for e in np.sort(np.asarray(events)))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _counts(rows: pd.DataFrame, scored: np.ndarray, why: Mapping[str, int]) -> dict:
    """The score's counts: the events, rows and visits scored, the held-out
    events, those not scored and why, and the digest of the events scored."""
    kept = rows.loc[scored]
    return {
        "n_events": float(_n_events(kept)),
        "n_rows": len(kept),
        "n_visits": int(kept[cs.VISIT].nunique()),
        "n_events_held_out": _n_events(rows),
        "n_events_not_scored": _n_events(rows) - _n_events(kept),
        "why_not_scored": json.dumps(dict(why)),
        "events_scored": _digest(kept[cs.UNIT].unique()),
    }


def _not_scored(rows: pd.DataFrame) -> dict:
    """The counts when no fit is read: every held-out event not scored."""
    return _counts(rows, np.zeros(len(rows), dtype=bool), {})


# --- The score -----------------------------------------------------------------------


def score_events(
    fit: ContentSeriesFit,
    record: FitRecord,
    rows: pd.DataFrame,
    session: SessionKey,
) -> tuple[pd.Series | None, pd.Series, str]:
    """Each held-out event's log likelihood under one unit's fit (module
    docstring).

    Parameters
    ----------
    fit : ContentSeriesFit
        The training fit.
    record : FitRecord
        Its record of the unit that holds ``session``.
    rows : pd.DataFrame
        Held-out rows of one session of the fit, nine per event, as the
        cohort holds them (``event_columns`` is applied here).
    session : (animal, session_date, epoch)

    Returns
    -------
    scores : pd.Series or None
        By event id, the log likelihood (nats) of each event scored; None
        when no event can be scored.
    reasons : pd.Series
        By event id, why each event is not scored (empty for a scored one).
    reason : str
        Empty, or why no event is scored (the fit's status, the session not
        in the fit).

    Raises
    ------
    ValueError
        If the design's coefficients are not the record's, or a coefficient
        the rows read is not finite and not left out by the fit.
    """
    events = rows[cs.UNIT].to_numpy()
    none = pd.Series("", index=pd.unique(events), dtype=object)
    if not record.kept:
        reason = f"fit {record.status}" + (
            f": {record.no_fit}" if record.no_fit else ""
        )
        return None, none, reason
    session = tuple(session)
    if session not in record.session_keys:
        return None, none, "session not in the fit"
    design = fit.design_of(record)
    prepared = cs.event_columns(rows, fit.spec, fit.settings)
    full = design.for_sessions(record.session_keys)
    built = full.build(prepared, np.full(len(rows), record.session_keys.index(session)))
    why = np.full(len(rows), "", dtype=object)
    own = np.array(
        [not t.is_copy or t.group == session[: len(t.group)] for t in full.column_terms]
    )
    for j, (name, term) in enumerate(
        zip(full.coef_names, full.column_terms, strict=True)
    ):
        if term.kind == "level" and own[j] and name in record.left_out:
            reads = built.X[:, j] != 0
            why[reads & (why == "")] = f"level not in the fit: {term.term}"
    why[built.missing & (why == "")] = "missing value"
    reasons = pd.Series(why).groupby(events, sort=False).max()
    scored = (reasons == "").reindex(events).to_numpy()
    if not scored.any():
        return None, reasons, "no event scored"
    # the rows built above, read as ``Design.linear_predictor`` reads them
    if tuple(full.coef_names) != tuple(record.coef_names):
        raise ValueError("the design's coefficients are not the record's")
    beta = np.asarray(record.coef, dtype=float)
    not_left_out = [
        name
        for name, value, reads in zip(full.coef_names, beta, own, strict=True)
        if reads and not np.isfinite(value) and name not in record.left_out
    ]
    if not_left_out:
        raise ValueError(
            f"session {'/'.join(session)}: the coefficients {not_left_out} are "
            "not finite and not left out by the fit"
        )
    eta = built.X[scored] @ np.where(np.isfinite(beta), beta, 0.0)
    y = prepared.loc[scored, cs.RESPONSE].to_numpy(dtype=float)
    per_row = GroupedSoftmax().log_likelihood(y, eta, events[scored])
    scores = pd.Series(per_row).groupby(events[scored], sort=False).sum()
    return scores, reasons, ""


def _score(
    fit: ContentSeriesFit,
    record: FitRecord,
    spec: ContentModel,
    rows: pd.DataFrame,
    key: SessionKey,
) -> sc.Scored:
    scores, reasons, reason = score_events(fit, record, rows, key)
    why = reasons[reasons != ""].value_counts(sort=False)
    scored = rows[cs.UNIT].isin(reasons.index[reasons == ""]).to_numpy()
    if scores is None:
        scored[:] = False
    counts = _counts(rows, scored, {k: int(n) for k, n in why.items()})
    return sc.Scored(None if scores is None else float(scores.sum()), reason, counts)


def terms_left_out(
    fit: ContentSeriesFit, record: FitRecord, session: SessionKey
) -> dict[str, str]:
    """The terms of the fit's model that one unit's fit does not have for
    one session, with why, in the model's term order.

    A term is not in the fit for the session when the unit's design leaves
    it out (``model_settings["terms_left_out"]``), or when the fitter left
    out a coefficient of it that the session's rows read (``record.left_out``;
    a copy of another session or another day is not read): the reason is
    ``coefficient <name> left out: <the fitter's reason>``, for the first
    such coefficient.

    Parameters
    ----------
    fit : ContentSeriesFit
    record : FitRecord
        One unit's record of ``fit``.
    session : (animal, session_date, epoch)

    Returns
    -------
    dict of str to str
        Term key -> why.
    """
    left = dict(record.model_settings["terms_left_out"])
    if record.left_out and fit.design_of(record) is not None:
        plain = replace(fit.settings, held_log_penalties=None, start_log_penalties=None)
        owner, category = {}, {}
        built: list = []
        for i, key in enumerate(fit.spec.terms):
            prefix = replace(fit.spec, terms=fit.spec.terms[: i + 1])
            terms = cs.model_terms(prefix, plain)
            for t in terms[len(built) :]:
                for name in design_names(t):
                    owner[name] = key
                if isinstance(t, Category):
                    category[t.column] = key
            built = terms
        session = tuple(session)
        full = fit.design_of(record).for_sessions(record.session_keys)
        for coef, term in zip(full.coef_names, full.column_terms, strict=True):
            if coef not in record.left_out:
                continue
            if term.is_copy and term.group != session[: len(term.group)]:
                continue
            key = category.get(term.term) if term.kind == "level" else None
            key = key or owner.get(term.name)
            if key is not None and key not in left:
                why = record.left_out[coef]
                left[key] = f"coefficient {coef} left out: {getattr(why, 'value', why)}"
    return {key: left[key] for key in fit.spec.terms if key in left}


# --- The family ----------------------------------------------------------------------


#: The content series' columns: the events (the gain per event's divisor),
#: rows and visits scored; the held-out events and those not scored, over
#: every session-fold.
COLUMNS = sc.GainColumns(
    same=("n_events_held_out",),
    gain=(
        ("n_events", float),
        ("n_rows", int),
        ("n_visits", int),
    ),
    summary=(
        ("n_events", float),
        ("n_visits", int),
    ),
    not_common=("n_events_not_common", "n_train_events_not_common"),
    scored_set="events_scored",
    no_gain_kinds=(
        sc.TRAINING_FIT_FAILED,
        sc.PENALTY_ROWS_DIFFER,
        *sc.NO_GAIN_KINDS,
        sc.SCORED_ROWS_DIFFER,
    ),
    counted=(("n_events_held_out", int), ("n_events_not_scored", int)),
)

#: The content series' part of the held-out comparison.
CONTENT = sc.HeldoutFamily(
    name="content",
    columns=COLUMNS,
    comparisons=COMPARISONS,
    compared_models=compared_models,
    rows_of=lambda key, rows: rows,
    folds=event_folds,
    common=_common,
    training=lambda rows, subset: subset,
    size=_n_events,
    prepare=lambda train: train,
    fit_series=cs.fit_content_series,
    model_terms=cs.model_terms,
    is_own_fit=lambda fit: isinstance(fit, ContentSeriesFit),
    score=_score,
    counts=_not_scored,
    terms_left_out=terms_left_out,
)


# --- The harness, on the content's part ----------------------------------------------


def heldout_scores(
    cohort: Mapping[SessionKey, pd.DataFrame],
    *,
    models: Sequence[str | ContentModel],
    kind: str,
    settings: sf.VisitRateSettings,
    heldout: sc.HeldoutSettings | None = None,
    full_fits: Mapping[str, ContentSeriesFit] | None = None,
) -> pd.DataFrame:
    """The held-out log likelihood of each model in each unit, session and
    fold (``series_comparison.heldout_scores`` on :data:`CONTENT`).

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame
        One kind's rows of each session (``ContentCohort.kind_rows``; with
        the previous event's columns for ``joint:prev``).
    models : sequence of str or ContentModel
    kind : {"SWR", "No SWR"}
    settings : VisitRateSettings
    heldout : HeldoutSettings, optional
    full_fits : mapping of str to ContentSeriesFit, optional

    Returns
    -------
    pd.DataFrame
        The harness's columns, with the counts ``n_events`` (scored),
        ``n_rows``, ``n_visits``, ``n_events_held_out``,
        ``n_events_not_scored``, ``why_not_scored`` (a JSON object: reason ->
        events), ``events_scored`` (a digest of the events scored),
        ``n_events_not_common`` and ``n_train_events_not_common``.
    """
    return sc.heldout_scores(
        cohort,
        family=CONTENT,
        models=models,
        kind=kind,
        settings=settings,
        heldout=heldout,
        full_fits=full_fits,
    )


def heldout_gains(
    scores: pd.DataFrame, comparisons: Sequence[sc.Comparison] = COMPARISONS
) -> pd.DataFrame:
    """Each comparison's held-out gain in each unit, per held-out event
    scored (``series_comparison.heldout_gains`` with :data:`COLUMNS`)."""
    return sc.heldout_gains(scores, comparisons, COLUMNS)


def gain_summary(
    gains: pd.DataFrame,
    *,
    value: str = "gain_per_event",
    n_draws: int,
    seed: int,
) -> pd.DataFrame:
    """Each comparison's gain over the animals
    (``series_comparison.gain_summary`` with :data:`COLUMNS`)."""
    return sc.gain_summary(gains, COLUMNS, value=value, n_draws=n_draws, seed=seed)
