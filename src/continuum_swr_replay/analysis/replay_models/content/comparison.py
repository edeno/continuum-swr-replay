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
  ..., C6 against C5; a step by place adds its four terms together);
- ``alone``: each question's model against its parent (the base C6;
  Q-history against Q-familiarity, Q-surprise and Q-relative-value against
  Q-value, Q-uncertainty against Q-drift);
- ``adjusted``: the joint model with the question's own terms against the
  joint model without them (:data:`DROP_ONE`, built by the rate series'
  rule). Q-recency-and-switch's is the reading of the arms not visited
  recently (:data:`NOT_VISITED_RECENTLY`, decision C12): the recency
  curve (with its two ``never:<place>`` terms) and the patch-switch curves by
  place and on the patch just left, read as one group;
- ``rival``: Q-value against Q-history (decision C2: the arm's value as the
  rival description of the reward history). Not nested: positive when the
  value predicts the held-out events better. Under ``"held"`` penalties it
  leans toward Q-history (:data:`_RIVAL`), so it is read under ``"reml"`` as
  well;
- ``group``: the slow curves (:data:`SLOW_CURVES`: the drift and the curves
  after a rule change, by place) alone (C6 with them against C6) and adjusted
  (the joint model against the joint model without them); the reward on this
  visit (C4 against C2: ``rew:<place>`` and its curves over the time since
  arrival together); the previous event (``joint:prev`` against ``joint``);
  the two reduced forms (:data:`REDUCED_FORMS`, checks of the held-out stage
  only): the joint model against the joint model with the leaving curves on
  the current arm and the near trunk only, and against the joint model with
  one drift curve on the far wells in place of the four by place (a drift
  on the far wells is a common drift of the four places against them, so the
  reduced form is nested);
- ``adjusted``, the previous event of each kind (:data:`PREVIOUS_EVENT_DROP`):
  ``joint:prev`` against ``joint:prev`` without ``prev_other_arm``, the gain
  of the other kind's term with the same kind's in the model, and against
  ``joint:prev`` without ``prev_self_arm``, the reverse;
- ``adjusted``, each variant of the joint model against it
  (``models.VARIANTS``, ``series_comparison.variant_comparisons``):
  ``joint:unc`` (the uncertainty slope on every leaf row),
  ``joint:unc-visited`` (the uncertainty slope on the visited far wells: the
  direct test of the uncertainty beyond the recency and familiarity curves),
  ``joint:value-smooth`` (the value as a smooth in place of its straight
  line), ``joint:evidence`` (the log evidence count on the visited far
  wells), ``joint:relative-value`` (the relative value by place) and
  ``joint:before-switch`` (the curve before a switch on the next patch's
  wells; it reads the later visits), each against ``joint``.
  ``joint:value-smooth`` does not have ``joint``'s value slope, but
  ``joint`` is its limit: the smooth is centered with the second-order
  penalty, whose null space is the straight line, and a straight line on its
  column is the value slope plus a constant within the event, which the
  softmax cancels. Its gain is read as a nested gain, the gain of the curve's
  bend (``Comparison.replaced``). ``joint:first-visit`` (the first-visit
  indicators in place of the patch-switch curves) is not nested
  (``models.NOT_NESTED``): its comparison with ``joint`` is a ``rival``, and
  the step itself is read as ``joint:first-visit`` against the joint model
  without the patch-switch curves (:data:`FIRST_VISIT_STEP`, as the rate
  series').

The folds (:func:`event_folds`): the harness's blocks of visits
(``series_comparison.visit_folds``) on the visits of the kind's events, in
the order of their first event; every row of an event, and every event of
a visit, is in one fold. So a held-out event's earlier events of its visit
are held out with it, and ``joint:prev``'s columns (the shares of the
visit's previous events, already in the rows) never read a training event's
share as a covariate of a held-out one, nor the reverse.

The fit of each fold: the series' fit (``fit.fit_content_series``)
on the training events, per unit as the full fit (an animal, its place levels
per day; a day), the curves' penalties held at the full-data animal fit's
(``"held"``) or chosen by REML (``"reml"``), as the harness says.

The score (:func:`score_events`): for each held-out event ``e``, the log
likelihood of its observed shares ``y_ek`` under the fitted shares ``p_ek``,
the series' likelihood of one draw (the grouped softmax)::

    l_e = sum over its nine arms k of y_ek log p_ek,
    p_ek = exp(eta_ek) / sum_j exp(eta_ej),

``eta`` the training fit's linear predictor at the event's rows, with its
session's arm levels and its day's place levels (``design.Design``). The
design's constants (the curves' centering, the SD that scales a slope, the
surprise's centering on the current well's value) are the training rows';
the columns that depend on the event alone (the clocks' axis, the value's
deviation within the event) are made on the held-out rows as on the
training rows (``design.event_columns``). An event is not scored, and is counted
with the reason, when one of its rows reads a level the training fit does
not have (an arm level of its session or a place level of its day that the
fitter left out, whose rows it dropped) or has a missing value. The events
scored are named by a digest (``events_scored``): a session-fold where the
two models of a gain scored different events has no gain. A gain per event
is per held-out event scored.

The terms a unit's fit does not have for a session
(``series_comparison.terms_left_out``)
are those its design leaves out, and those with a coefficient the fitter
left out that the session's rows read: a copy of another session or another
day does not count.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from functools import partial

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.terms import (
    term_reads,
)
from continuum_swr_replay.tables.session_keys import SessionKey

from .. import content_cohort
from .. import series_comparison as sc
from .. import series_form as sf
from . import design as content_design
from . import fit as content_fit
from . import models as content_models
from .fit import ContentSeriesFit
from .models import MODELS, TERMS, ContentModel

__all__ = [
    "COLUMNS",
    "COMPARISONS",
    "CONTENT",
    "DROP_ONE",
    "GROUP",
    "FIRST_VISIT_STEP",
    "LEFT_OUT",
    "PATCH_SWITCH_DROP",
    "REDUCED_FORMS",
    "FIGURE5_HELDOUT_ENTRIES",
    "FIRST_VISIT_ENTRY",
    "HELDOUT_ENTRIES",
    "NOT_VISITED_RECENTLY",
    "NOT_VISITED_RECENTLY_ENTRY",
    "PREVIOUS_EVENT_ENTRY",
    "PREVIOUS_EVENT_TERM_ENTRIES",
    "NOT_VISITED_RECENTLY_MODEL",
    "NOT_VISITED_RECENTLY_TERMS",
    "PREVIOUS_EVENT",
    "PREVIOUS_EVENT_DROP",
    "REWARD_ON_VISIT",
    "SLOW_CURVES",
    "compared_models",
    "event_folds",
    "gain_summary",
    "heldout_gains",
    "heldout_scores",
    "score_events",
]


# --- The models compared -------------------------------------------------------------

#: Each question -> the terms the joint model leaves out for its adjusted
#: reading (``series_comparison.left_out``): its own terms and every term
#: that reads all the columns of one of them.
LEFT_OUT: dict[str, tuple[str, ...]] = sc.left_out(MODELS, TERMS)

#: Each question -> the joint model without its terms (the adjusted
#: reading's smaller model; not a model of ``models.MODELS``).
DROP_ONE: dict[str, ContentModel] = sc.drop_one(MODELS, LEFT_OUT)

#: The slow curves, read together as a group (as the rate series' D41): the
#: drift and the curves after a rule change, by place (the patch-switch curves
#: are read with the recency curve, :data:`NOT_VISITED_RECENTLY`).
SLOW_CURVES: tuple[str, ...] = (
    *content_models.DRIFT_KEYS.values(),
    *content_models.RULE_CHANGE_KEYS.values(),
)

_SLOW_QUESTION = (
    "Does content change slowly, over the session or after the reward rule changes?"
)

#: The slow curves' group models, by form: "alone" (C6 with the three
#: curves) and "adjusted" (the joint model without them).
GROUP: dict[str, ContentModel] = sc.group_models(
    MODELS, TERMS, content_models.BASE, SLOW_CURVES, _SLOW_QUESTION, "the slow curves"
)

#: The reward on this visit, read as one effect: the terms of C4 that C2 does
#: not have (``rew:<place>`` and its curves over the time since arrival).
REWARD_ON_VISIT: tuple[str, ...] = tuple(
    t for t in MODELS["C4"].terms if t not in MODELS["C2"].terms
)
_REWARD_MODELS = ("C4", "C2")
_REWARD_QUESTION = "Does a reward on this visit change the places' shares?"

#: The previous event's model (``joint:prev``, decision C8), read as a group
#: against ``joint``.
PREVIOUS_EVENT: ContentModel = content_models.PREVIOUS_EVENT_ADJUSTED["joint"]

#: ``joint:prev`` without one previous event's term (by its column), the
#: other kept: each term's adjusted reading (the lead's decision, 2026-12-02).
#: These models exist for the held-out comparison only.
PREVIOUS_EVENT_DROP: dict[str, ContentModel] = {
    column: ContentModel(
        f"{PREVIOUS_EVENT.name} without {column}",
        PREVIOUS_EVENT.layer,
        f"{PREVIOUS_EVENT.name} without the term on {column}",
        tuple(
            t
            for t in PREVIOUS_EVENT.terms
            if t != content_models.PREV_TERM_KEYS[column]
        ),
        PREVIOUS_EVENT.name,
    )
    for column in (content_models.PREV_OTHER, content_models.PREV_SELF)
}
_PREVIOUS_EVENT_QUESTIONS = {
    content_models.PREV_OTHER: "Does the previous event of the other kind add to the "
    "prediction, with the previous event of the same kind in the model?",
    content_models.PREV_SELF: "Does the previous event of the same kind add to the "
    "prediction, with the previous event of the other kind in the model?",
}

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

#: The reading of the arms not visited recently (decision C12): the recency
#: curve with its two ``never:<place>`` terms and the patch-switch curves (by
#: place and on the patch just left), the own terms of Q-recency-and-switch, read as one group: its adjusted reading,
#: the joint model against the joint model without them (the lead,
#: 2026-12-11).
NOT_VISITED_RECENTLY_TERMS: tuple[str, ...] = content_models.MODELS[
    "Q-recency-and-switch"
].terms[len(content_models.MODELS[content_models.BASE].terms) :]
#: The joint model without the group (the adjusted reading's smaller model).
NOT_VISITED_RECENTLY_MODEL: ContentModel = DROP_ONE["Q-recency-and-switch"]
#: The name of the group's comparison.
NOT_VISITED_RECENTLY = f"joint against {NOT_VISITED_RECENTLY_MODEL.name}"

#: The group's entry among :data:`HELDOUT_ENTRIES`: its label and comparison.
#: The label names both parts of the group, the recency curve and the
#: patch-switch curves (the lead, 2026-12-13; "Arms not visited recently"
#: before, which named the recency curve alone); the names of the
#: comparison and of the reported values keep "not visited recently".
NOT_VISITED_RECENTLY_ENTRY = ("Recent visits and patch switch", NOT_VISITED_RECENTLY)

#: The previous event's entry among :data:`HELDOUT_ENTRIES`: its label and
#: comparison. Its terms are per arm, the share of the previous event's
#: content on the arm, and that content is often spread over several arms:
#: "Arms the previous event represented" (the lead, 2026-12-17; "Previous
#: event" before), Figure 6f's title.
PREVIOUS_EVENT_ENTRY = (
    "Arms the previous event represented",
    "joint:prev against joint",
)

#: The joint model without the patch-switch curves (the recency curve kept):
#: the smaller model of :data:`FIRST_VISIT_STEP`; it exists for the held-out
#: comparison only.
PATCH_SWITCH_DROP: ContentModel = sc.group_models(
    MODELS,
    TERMS,
    content_models.BASE,
    tuple(content_models.PATCH_SWITCH_KEYS.values()),
    "Does each place's share change over the visits after a move to a new patch?",
    "the patch-switch curves",
)["adjusted"]

#: The step on the first visit after a patch switch in the joint model, against
#: the joint model with no term of the switch (the lead, 2026-12-11, as the
#: rate series'): whether the step itself helps, where ``joint:first-visit
#: against joint`` tells only whether it does as well as the curves.
FIRST_VISIT_STEP = sc.Comparison(
    f"{content_models.FIRST_VISIT_MODEL} against {PATCH_SWITCH_DROP.name}",
    "adjusted",
    "Q-first-visit",
    MODELS["Q-first-visit"].question,
    content_models.FIRST_VISIT_MODEL,
    PATCH_SWITCH_DROP.name,
)

#: The two reduced forms of the joint model (``models.REDUCED_FORMS``): checks
#: of the held-out stage only, each read as the joint model against it.
REDUCED_FORMS: tuple[ContentModel, ...] = tuple(content_models.REDUCED_FORMS.values())


def _comparisons() -> tuple[sc.Comparison, ...]:
    alone, adjusted = GROUP["alone"], GROUP["adjusted"]
    larger, smaller = _REWARD_MODELS
    groups = (
        sc.group_comparison(
            alone.name, content_models.BASE, alone.name, alone.question
        ),
        sc.group_comparison("joint", adjusted.name, alone.name, alone.question),
        sc.group_comparison(larger, smaller, larger, _REWARD_QUESTION),
        sc.group_comparison(
            PREVIOUS_EVENT.name, "joint", PREVIOUS_EVENT.name, PREVIOUS_EVENT.question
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
        *(
            sc.Comparison(
                f"joint against {reduced.name}",
                "group",
                "joint",
                reduced.question,
                "joint",
                reduced.name,
                # a reduced form's own term (the one drift curve on the far
                # wells) is the joint model's curves by place, all equal
                tuple(t for t in reduced.terms if t not in MODELS["joint"].terms),
            )
            for reduced in REDUCED_FORMS
        ),
        *sc.variant_comparisons(
            list(content_models.VARIANTS.values()), MODELS, content_models.NOT_NESTED
        ),
        FIRST_VISIT_STEP,
    )
    return sc.series_comparisons(
        MODELS, LEFT_OUT, DROP_ONE, _RIVAL, _RIVAL_QUESTION, groups
    )


#: Every gain of the content series: the steps, alone and adjusted in the
#: order of the layers (the arms not visited recently among them), the rival,
#: the slow curves' two forms, the reward on this visit, the previous event,
#: the previous event of each kind adjusted, the two reduced forms, each
#: variant of the joint model against it, and the first visit's step.
COMPARISONS: tuple[sc.Comparison, ...] = _comparisons()


def compared_models() -> tuple[ContentModel, ...]:
    """Every model a gain of :data:`COMPARISONS` reads."""
    return (
        *MODELS.values(),
        *DROP_ONE.values(),
        *GROUP.values(),
        PREVIOUS_EVENT,
        *PREVIOUS_EVENT_DROP.values(),
        PATCH_SWITCH_DROP,
        *REDUCED_FORMS,
        *content_models.VARIANTS.values(),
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
    events = rows.groupby(content_cohort.UNIT, sort=False)[
        [content_cohort.EVENT_START, content_cohort.VISIT]
    ].first()
    fold = sc.visit_folds(
        events,
        n_folds=n_folds,
        block_visits=block_visits,
        offset=offset,
        time=content_cohort.EVENT_START,
        visit=content_cohort.VISIT,
    )
    out = pd.Series(fold, index=events.index).loc[rows[content_cohort.UNIT]].to_numpy()
    if (
        pd.Series(out).groupby(rows[content_cohort.VISIT].to_numpy()).nunique() > 1
    ).any():
        raise ValueError("a visit's events are in two folds")
    return out


#: Every centering constant at 0 (:func:`_common`).
_ZERO = dict.fromkeys(content_design.CENTERS, 0.0)


def _common(
    rows: pd.DataFrame,
    specs: Sequence[ContentModel],
    settings: sf.VisitRateSettings,
) -> np.ndarray:
    """True on every row of an event whose rows have every column any of the
    models' designs reads (after ``design.event_columns`` under the
    run's ``settings``: a value missing on a leaf row is filled, the previous
    event's lag is read only through whether it exists) and a share. The
    centering of the surprise, of the relative value and of the levels by
    place is the training unit's; it changes no value's being missing, so the
    columns are made here at the center 0."""
    plain = settings.plain()
    ok = rows[content_cohort.RESPONSE].notna().to_numpy()
    for spec in specs:
        prepared = content_design.event_columns(rows, spec, plain, centers=_ZERO)
        reads = list(term_reads(content_models.model_terms(spec, plain)))
        absent = [c for c in reads if c not in prepared.columns]
        if absent:
            raise ValueError(f"the cohort rows lack {sorted(absent)}")
        ok &= prepared[reads].notna().all(axis=1).to_numpy()
    per_event = (
        pd.Series(ok).groupby(rows[content_cohort.UNIT].to_numpy()).transform("all")
    )
    return per_event.to_numpy(dtype=bool)


def _n_events(rows: pd.DataFrame) -> int:
    return int(rows[content_cohort.UNIT].nunique())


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
        "n_visits": int(kept[content_cohort.VISIT].nunique()),
        "n_events_held_out": _n_events(rows),
        "n_events_not_scored": _n_events(rows) - _n_events(kept),
        "why_not_scored": json.dumps(dict(why)),
        "events_scored": _digest(kept[content_cohort.UNIT].unique()),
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
        cohort holds them (``event_columns`` is applied here, the surprise
        and the levels by place centered on the training unit's centers,
        ``design.unit_centers``).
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
    events = rows[content_cohort.UNIT].to_numpy()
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
    scale = record.model_settings.get("covariate_scale", {})
    prepared = content_design.event_columns(
        rows,
        fit.spec,
        fit.settings,
        centers=content_design.unit_centers(scale),
    )
    eta, _, _, built = design.linear_predictor(record, prepared, session)
    full = design.for_sessions(record.session_keys)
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
    y = prepared.loc[scored, content_cohort.RESPONSE].to_numpy(dtype=float)
    per_row = GroupedSoftmax().log_likelihood(y, eta[scored], events[scored])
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
    scored = rows[content_cohort.UNIT].isin(reasons.index[reasons == ""]).to_numpy()
    if scores is None:
        scored[:] = False
    counts = _counts(rows, scored, {k: int(n) for k, n in why.items()})
    return sc.Scored(None if scores is None else float(scores.sum()), reason, counts)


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
    # the held-out fits never read the counts along the curves' axes
    fit_series=partial(content_fit.fit_content_series, count_axes=False),
    model_terms=content_models.model_terms,
    is_own_fit=lambda fit: isinstance(fit, ContentSeriesFit),
    score=_score,
    counts=_not_scored,
    terms_left_out=lambda fit, record, key: sc.terms_left_out(
        fit, record, key, content_models.model_term_pairs
    ),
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


#: The held-out entries of the content series, in order (S5p draws them in
#: groups, ``content_series_panels.HELDOUT_GROUP_ENDS``; the behavior
#: summary reports each, ``reported/behavior/content_series.py``): each label
#: and the stored comparison it reads, one marker per animal and kind. An
#: entry whose comparison a run's summary does not hold with the series'
#: question (:data:`COMPARISONS`) is not stored
#: (``content_series_panels.stored_terms``): the arms not visited recently
#: (decision C12) in a run made before its group lost the uncertainty slope.
HELDOUT_ENTRIES: tuple[tuple[str, str], ...] = (
    ("Place", "C1 against C0"),
    ("Since arrival", "C2 against C1"),
    ("Until leaving", "C5 against C4"),
    ("Reward on this visit", "C4 against C2"),
    NOT_VISITED_RECENTLY_ENTRY,
    # Q-value's adjusted reading: the surprise reads the value, so both models
    # of the gain are without it
    ("Value", "joint without Q-surprise against joint without Q-value"),
    ("Reward history", "joint against joint without Q-history"),
    ("Slow changes", "joint against joint without the slow curves"),
    PREVIOUS_EVENT_ENTRY,
)

#: The first-visit step's entry (:data:`FIRST_VISIT_STEP`): its label and
#: comparison. It is not among :data:`HELDOUT_ENTRIES` (S5p's): Figure 5a
#: draws it, and the behavior summary reports it.
FIRST_VISIT_ENTRY = ("First visit in a new patch", FIRST_VISIT_STEP.name)

FIGURE5_HELDOUT_ENTRIES: tuple[tuple[str, str], ...] = (
    FIRST_VISIT_ENTRY,
    *sc.select_terms(HELDOUT_ENTRIES, ("Until leaving", "Since arrival")),
    NOT_VISITED_RECENTLY_ENTRY,
)
"""The entries whose held-out gains Figure 5 draws, one in each of its
panels a to d (the lead, 2026-12-19: one panel for each effect): the
first-visit step, the time until leaving, the time since arrival, and the
recent visits with the patch switch. The supplement (S5p) draws the full list
of :data:`HELDOUT_ENTRIES`."""

PREVIOUS_EVENT_TERM_ENTRIES: tuple[tuple[str, str], ...] = tuple(
    (
        f"The arms the previous event of the {which} kind represented",
        f"{PREVIOUS_EVENT.name} against {PREVIOUS_EVENT_DROP[column].name}",
    )
    for which, column in (
        ("same", content_models.PREV_SELF),
        ("other", content_models.PREV_OTHER),
    )
)
"""The two terms of :data:`PREVIOUS_EVENT_ENTRY`, each its adjusted reading
(``joint:prev`` against ``joint:prev`` without the term, the other term in
both models): the arms the previous event of the same kind represented, then
of the other kind. Figure 6g draws their held-out gains, under the rate
models' clustering and other kind's events (6d; the lead, 2026-12-17; until
then the two together, :data:`PREVIOUS_EVENT_ENTRY`, which the supplement's
S5p still draws with the full list)."""
