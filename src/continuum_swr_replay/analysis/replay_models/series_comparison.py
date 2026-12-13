"""The held-out comparison of a series' models: one harness for every family.

The rate series (``rate.comparison``) and the content series
(``content.comparison``) compare their models the same way.
This module holds what does not depend on the family; a family supplies its
part through a :class:`HeldoutFamily`.

What is shared:

- the comparisons (:class:`Comparison`) and how they are built from a
  family's table of models (:func:`series_comparisons`): ``step`` (each step
  of the base against the step before), ``alone`` (each question's model
  against its parent), ``adjusted`` (the joint model with a question's own
  terms against the joint model without them, :func:`left_out`,
  :func:`drop_one`), ``rival`` (two models that are not nested; the value is
  the first model's held-out log likelihood less the second's) and
  ``group`` (several terms read together, :func:`group_models`); and each
  variant of the joint model against it (:func:`variant_comparisons`; a
  smooth in place of a straight line is read as nested,
  ``Comparison.replaced``);
- the settings (:class:`HeldoutSettings`: the folds, the block of visits,
  the penalties);
- the folds (:func:`visit_folds`, :func:`session_folds`): in each session
  the visits, in their order in time, are cut into blocks of
  ``block_visits`` consecutive visits, the blocks in rotation over the
  folds, so a whole visit is in one fold;
- the loop (:func:`heldout_scores`): for each animal and fold, each compared
  model is fitted on the training rows (:func:`fold_fit`: the curves'
  penalties held at the full-data animal fit's, or chosen again by REML
  on the training rows alone)
  and each unit's fit scores its sessions' held-out rows (a unit whose
  training fit is refused, :data:`FOLD_FIT_REFUSALS`, is not scored in that
  fold, with the fitter's message, :data:`TRAINING_FIT_FAILED`); all the
  models
  are trained and scored on the rows every compared model reads (the
  others are counted); a held-out row's time since arrival is clamped at
  the largest of its unit's training rows in the fold, for every model
  alike (:func:`clamp_arrival_to_training`; the score rows count the rows
  clamped and the largest clamp); one fold at a time,
  :func:`heldout_fold_scores`
  (the runner's fold pieces), with the check that some training fit of
  each model was made over every fold's scores
  (:func:`refuse_models_never_fitted`);
- the gains (:func:`heldout_gains`): a session-fold has a gain when both
  models are scored there, their penalties were chosen on the same rows,
  the larger model's fit has each own term, and
  each term of the smaller model is in both fits or in neither (else no
  gain, with the reason, :data:`NO_GAIN_KINDS`); a unit's gain is summed
  over its session-folds with a gain; the summary over animals
  (:func:`gain_summary`, each kind's and, unit by unit, SWR's less No
  SWR's) and the spread over the days of each animal
  (:func:`day_spread`).

What a family supplies (:class:`HeldoutFamily`): its models and
comparisons, a session's rows and folds, the rows every model reads, the
training part of a session, the fit of a model on training rows, its curves,
the score of held-out rows (the log likelihood and what one "event" is for a
gain per event), the terms a unit's fit does not have for a session, and the
columns of its tables (:class:`GainColumns`).
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.folds import N_FOLDS
from continuum_swr_replay.analysis.regression.record import FitRecord, PenaltySet
from continuum_swr_replay.analysis.regression.sessions import (
    NOT_FITTED,
    PENALTY_RULES,
    UnitFitRefused,
    held_from,
)
from continuum_swr_replay.analysis.regression.terms import (
    Category,
    Term,
    design_names,
)
from continuum_swr_replay.analysis.regression.units import (
    summarize_units,
    without_value_column,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import (
    SESSION_COLUMNS,
    SessionKey,
    unit_fields,
    unit_key,
)

from . import series_form as sf
from .declared_tests import DIFFERENCE, KINDS
from .series_readings import NO_ROW_OF_A_KIND

__all__ = [
    "select_terms",
    "BLOCK_VISITS",
    "FIT_PLAN",
    "FOLD_FIT_REFUSALS",
    "GAIN_NOT_FINITE",
    "N_FOLDS",
    "NOT_SCORED",
    "NO_GAIN_KINDS",
    "NO_HELD_OUT_EVENT",
    "PENALTIES",
    "PENALTY_ROWS_DIFFER",
    "SHARED_TERM_DIFFERS",
    "TERM_NOT_FITTED",
    "TRAINING_FIT_FAILED",
    "Comparison",
    "GainColumns",
    "HeldoutFamily",
    "HeldoutSettings",
    "Scored",
    "adjusted_pair",
    "check_penalties",
    "day_spread",
    "drop_one",
    "ARRIVAL_CLAMP_COLUMNS",
    "clamp_arrival_to_training",
    "fold_fit",
    "fold_rows",
    "gain_summary",
    "group_models",
    "heldout_fold_scores",
    "heldout_gains",
    "kind_difference_gains",
    "WHY_NO_DIFFERENCE",
    "nesting_error",
    "heldout_scores",
    "left_out",
    "own_terms",
    "refuse_models_never_fitted",
    "refused_fold_fits",
    "series_comparisons",
    "session_folds",
    "terms_left_out",
    "variant_comparisons",
    "visit_folds",
    "with_needing",
]

Model = sf.BaseSeriesModel


# --- The models compared -------------------------------------------------------------


def own_terms(models: Mapping[str, Model], question: str) -> tuple[str, ...]:
    """The terms of a question's model that no smaller model of the table
    has: its terms less those of every other non-joint model nested in it."""
    spec = models[question]
    nested = [
        m
        for m in models.values()
        if m.name != question and m.layer != "joint" and set(m.terms) < set(spec.terms)
    ]
    covered = {t for m in nested for t in m.terms}
    return tuple(t for t in spec.terms if t not in covered)


def with_needing(
    models: Mapping[str, Model],
    terms: Mapping[str, sf.TermDefinition],
    own: Sequence[str],
) -> tuple[str, ...]:
    """The terms ``own`` of the joint model, and every term of the joint
    model that reads all the columns of one of them (no product without its
    main effect), in the joint model's order."""
    joint = models["joint"].terms
    return tuple(
        t
        for t in joint
        if t in own
        or any(
            terms[o].reads and set(terms[t].reads) > set(terms[o].reads) for o in own
        )
    )


def left_out(
    models: Mapping[str, Model], terms: Mapping[str, sf.TermDefinition]
) -> dict[str, tuple[str, ...]]:
    """Each question -> the terms the joint model leaves out for its adjusted
    reading: its own terms (:func:`own_terms`) and every term that reads all
    the columns of one of them (:func:`with_needing`). A question with no own
    term, or whose own terms the joint model does not have (a supplemental
    question, ``series_form.series_models``), has none."""
    out = {}
    for name, spec in models.items():
        if spec.layer == "question":
            left = with_needing(models, terms, own_terms(models, name))
            if left:
                out[name] = left
    return out


def drop_one(
    models: Mapping[str, Model], left: Mapping[str, Sequence[str]]
) -> dict[str, Model]:
    """Each question -> the joint model without its terms (``left``), a model
    of the joint model's class, named ``"joint without <question>"``, its
    parent the joint model. These models exist for the adjusted reading
    only."""
    return {
        question: _joint_without(
            models["joint"], question, f"the terms of {question}", terms
        )
        for question, terms in left.items()
    }


def _joint_without(joint: Model, label: str, what: str, leave: Sequence[str]) -> Model:
    """The joint model without the terms ``leave``: named ``"joint without
    <label>"``, described as the joint model without ``what``, its parent
    the joint model."""
    return type(joint)(
        f"joint without {label}",
        "joint",
        f"The joint model without {what}",
        tuple(t for t in joint.terms if t not in leave),
        "joint",
    )


def adjusted_pair(
    models: Mapping[str, Model],
    left: Mapping[str, Sequence[str]],
    drop: Mapping[str, Model],
    question: str,
) -> tuple[str, str]:
    """The two models of a question's adjusted gain: the joint model with the
    question's own terms, and the joint model without them (its drop-one
    model). The larger model leaves out the terms that need the question's
    own terms (``left`` less its own terms): it is a drop-one model of
    another question, or the joint model when there are none."""
    own = set(own_terms(models, question))
    others = {t for t in left[question] if t not in own}
    smaller = drop[question].name
    if not others:
        return "joint", smaller
    terms = {t for t in models["joint"].terms if t not in others}
    (larger,) = [s.name for s in drop.values() if set(s.terms) == terms]
    return larger, smaller


def group_models(
    models: Mapping[str, Model],
    terms: Mapping[str, sf.TermDefinition],
    base: str,
    group: Sequence[str],
    question: str,
    label: str,
) -> dict[str, Model]:
    """The two models of a group's reading, by form: ``"alone"``, the base
    with the group's terms (its larger model, against the base);
    ``"adjusted"``, the joint model without the group's terms and every term
    that needs one of them (:func:`with_needing`; its smaller model, against
    the joint model). Named ``"<base> with <label>"`` and ``"joint without
    <label>"``."""
    joint = models["joint"]
    return {
        "alone": type(joint)(
            f"{base} with {label}",
            "question",
            question,
            (*models[base].terms, *group),
            base,
        ),
        "adjusted": _joint_without(
            joint, label, label, with_needing(models, terms, group)
        ),
    }


class Comparison(NamedTuple):
    """One gain: ``model`` against ``against``.

    Attributes
    ----------
    name : str
    reading : {"step", "alone", "adjusted", "rival", "group"}
    question_model : str
        The name of the model whose question the gain judges: the step's
        model for a step, the question's model for a question alone or
        adjusted, the first model for a rival, the group's model for a group.
    question : str
        That model's question, in words; for a rival, the question of the two
        models together; for a group, the question of its terms together.
    model, against : str
        The two models' names. Except for a rival, ``against`` is the
        smaller, and its terms are terms of ``model`` (:func:`heldout_gains`
        checks it) but those of ``replaced``; a rival's two models are not
        nested.
    replaced : tuple of str
        The terms of ``against`` that ``model`` has in another form whose
        limit they are (a smooth in place of its straight line: the smooth is
        centered with the second-order penalty, whose null space is the line,
        so ``against`` is ``model`` with the smooth's penalty at infinity), or
        that ``model`` holds as a special case of its terms by place (a curve
        on the reference place's rows, which in a fit within each event is
        the same curve with its sign changed on every other place's rows:
        ``model``'s curves by place, all equal). The gain is then read as
        nested: ``model`` holds ``against``, as a larger model holds a
        smaller one; each such term must be in ``against``'s fit, as an own
        term must be in ``model``'s. Empty for every other comparison.
    """

    name: str
    reading: Literal["step", "alone", "adjusted", "rival", "group"]
    question_model: str
    question: str
    model: str
    against: str
    replaced: tuple[str, ...] = ()


def series_comparisons(
    models: Mapping[str, Model],
    left: Mapping[str, Sequence[str]],
    drop: Mapping[str, Model],
    rival: tuple[str, str],
    rival_question: str,
    groups: Sequence[Comparison] = (),
) -> tuple[Comparison, ...]:
    """A series' comparisons: the steps of the base, each question alone,
    each question adjusted (in the order of ``drop``), the rival, then
    ``groups`` as given."""
    out = []
    for name, spec in models.items():
        if spec.layer == "base" and spec.parent is not None:
            out.append(
                Comparison(
                    f"{name} against {spec.parent}",
                    "step",
                    name,
                    spec.question,
                    name,
                    spec.parent,
                )
            )
    for name, spec in models.items():
        if spec.layer == "question":
            out.append(
                Comparison(
                    f"{name} against {spec.parent}",
                    "alone",
                    name,
                    spec.question,
                    name,
                    spec.parent,
                )
            )
    for question in drop:
        larger, smaller = adjusted_pair(models, left, drop, question)
        out.append(
            Comparison(
                f"{larger} against {smaller}",
                "adjusted",
                question,
                models[question].question,
                larger,
                smaller,
            )
        )
    first, second = rival
    out.append(
        Comparison(
            f"{first} against {second}", "rival", first, rival_question, first, second
        )
    )
    return (*out, *groups)


def variant_comparisons(
    variants: Sequence[Model],
    models: Mapping[str, Model],
    not_nested: Sequence[str] = (),
) -> tuple[Comparison, ...]:
    """Each variant of the joint model against its parent
    (``series_form.variant``): ``"<variant> against <parent>"``, read
    ``adjusted`` (the variant's own terms with every other term of the joint
    model in both models), its question the variant's. A term of the parent
    that the variant replaces (a straight line it has as a smooth) is the
    comparison's ``replaced``: the gain is read as nested, the parent being
    the variant's limit (:class:`Comparison`). A variant of ``not_nested``
    has a term in place of one of its parent's that is not its limit (a step
    in place of a curve): its comparison is a ``rival``.

    Parameters
    ----------
    variants : sequence of model
    models : mapping of str to model
        The table the variants' parents are in.
    not_nested : sequence of str
        The names of the variants not nested with their parent.
    """
    out = []
    for spec in variants:
        parent = models[spec.parent]
        rival = spec.name in not_nested
        out.append(
            Comparison(
                f"{spec.name} against {parent.name}",
                "rival" if rival else "adjusted",
                spec.name,
                spec.question,
                spec.name,
                parent.name,
                () if rival else tuple(t for t in parent.terms if t not in spec.terms),
            )
        )
    return tuple(out)


def group_comparison(
    larger: str, smaller: str, question_model: str, question: str
) -> Comparison:
    """One ``group`` comparison, named ``"<larger> against <smaller>"``."""
    return Comparison(
        f"{larger} against {smaller}",
        "group",
        question_model,
        question,
        larger,
        smaller,
    )


# --- The settings and the folds --------------------------------------------------

#: The default block length of the folds, in visits: the lead's decision
#: (2026-11-30, short blocks of 5 visits).
BLOCK_VISITS = 5

PENALTIES: tuple[str, ...] = ("held", "reml")


def check_penalties(penalties: str) -> None:
    """Refuse a penalties setting other than :data:`PENALTIES`."""
    if penalties not in PENALTIES:
        raise ValueError(f"penalties must be one of {list(PENALTIES)}: {penalties!r}")


@dataclass(frozen=True)
class HeldoutSettings:
    """The settings of the held-out comparison (the author's choices of the
    coordinator of the work, but the fold rule, short blocks of 5 visits,
    which is the lead's decision).

    Attributes
    ----------
    n_folds : int
        Folds per session (:data:`N_FOLDS`, 5).
    block_visits : int or None
        The visits of a block of the folds (:func:`visit_folds`):
        :data:`BLOCK_VISITS` by default; 1 gives single visits; None one
        contiguous part of each session per fold.
    penalties : {"reml", "held"}
        ``"reml"`` (default, the lead's decision C13): chosen by REML in each
        fold on its training rows, nothing taken from the full-data fit;
        ``"held"``: each curve's penalty held at the value the full-data fit
        of the unit's animal chose.
    """

    n_folds: int = N_FOLDS
    block_visits: int | None = BLOCK_VISITS
    penalties: Literal["held", "reml"] = "reml"

    def __post_init__(self) -> None:
        for name in ("n_folds", "block_visits"):
            value = getattr(self, name)
            if value is None and name == "block_visits":
                continue
            if isinstance(value, bool) or not isinstance(value, int | np.integer):
                raise ValueError(f"{name} must be an int: {value!r}")
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be at least 2: {self.n_folds}")
        if self.block_visits is not None and self.block_visits < 1:
            raise ValueError(f"block_visits must be at least 1: {self.block_visits}")
        check_penalties(self.penalties)

    def record(self) -> dict:
        """The columns every score and gain carries."""
        return {
            "n_folds": self.n_folds,
            "block_visits": -1 if self.block_visits is None else self.block_visits,
            "penalties": self.penalties,
        }


def visit_folds(
    rows: pd.DataFrame,
    *,
    n_folds: int = N_FOLDS,
    block_visits: int | None = BLOCK_VISITS,
    offset: int = 0,
    time: str = "bin_start_s",
    visit: str = sf.UNIT,
) -> np.ndarray:
    """Each row's fold: blocks of consecutive visits of one session, the
    blocks in rotation over the folds.

    The visits in the order of their first row are cut into blocks of
    ``m = max(1, min(block_visits, n_visits // n_folds))`` visits, the last
    block shorter when ``m`` does not divide the visits; block ``b`` goes to
    fold ``(b + offset) mod n_folds``. So a session of ``n_folds`` visits or
    more has ``n_folds`` blocks or more, and visits in every fold; a shorter
    session has blocks of one visit, each in its own fold, and the other
    folds hold none of its visits. With ``block_visits`` None the visits are
    cut into ``n_folds`` contiguous parts of ``n_visits // n_folds`` or one
    more visits (visit ``r`` in part ``floor(r * n_folds / n_visits)``), part
    ``p`` in fold ``(p + offset) mod n_folds``; a shorter session has one
    visit per part. In all cases a whole visit is in one fold.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's rows (a rate's bins, a content event's first row):
        ``time`` and ``visit``, each visit's rows consecutive in time (in
        any row order).
    n_folds : int
    block_visits : int or None
    offset : int
        The rotation's start (:func:`session_folds`: the session's place).
    time, visit : str
        The columns of each row's start time and its visit.

    Returns
    -------
    np.ndarray of int, shape (n_rows,)
        On the order of ``rows``.

    Raises
    ------
    ValueError
        If two rows start at the same time, or a visit's rows are not
        consecutive in time.
    """
    out = np.empty(len(rows), dtype=np.int64)
    if not len(rows):
        return out
    start = rows[time].to_numpy(dtype=float)
    order = np.argsort(start, kind="stable")
    visits = rows[visit].to_numpy()[order]
    if np.any(np.diff(start[order]) <= 0):
        raise ValueError("two bins of the session start at the same time")
    first = np.r_[True, visits[1:] != visits[:-1]]
    if len(pd.unique(visits[first])) != int(first.sum()):
        raise ValueError("a visit's bins are not consecutive in time")
    rank = np.cumsum(first) - 1  # each row's visit's place in time
    n_visits = int(first.sum())
    if block_visits is None:
        block = rank * n_folds // n_visits
    else:
        block = rank // max(1, min(block_visits, n_visits // n_folds))
    out[order] = (block + offset) % n_folds
    return out


def session_folds(
    cohort: Mapping[SessionKey, Any],
    heldout: HeldoutSettings,
    family: HeldoutFamily,
) -> dict[SessionKey, np.ndarray]:
    """Each session's folds (``family.folds``, on :func:`visit_folds`), the
    offset of a session its place among the cohort's sessions in key order
    (mod ``n_folds``)."""
    return {
        key: family.folds(
            family.rows_of(key, cohort[key]),
            heldout.n_folds,
            heldout.block_visits,
            place % heldout.n_folds,
        )
        for place, key in enumerate(sorted(cohort))
    }


# --- The family's part ---------------------------------------------------------------


class Scored(NamedTuple):
    """The score of one session's held-out rows under one unit's fit.

    Attributes
    ----------
    log_likelihood : float or None
        Summed over the rows scored (nats); None when nothing is scored.
    reason : str
        Empty, or why nothing is scored.
    counts : dict
        The family's count columns of the scores (:attr:`GainColumns.scores`).
    """

    log_likelihood: float | None
    reason: str
    counts: dict


@dataclass(frozen=True)
class GainColumns:
    """The columns of a family's tables.

    Attributes
    ----------
    same : tuple of str
        Score columns that must be equal in the two models of a gain in each
        session-fold (the held-out rows); a difference is an error.
    gain : tuple of (str, type)
        The score columns summed into a unit's gain over its session-folds
        with a gain, in order, with their type; ``n_events`` among them (the
        divisor of the gain per event).
    summary : tuple of (str, type)
        The gain columns summed over the units with a finite value in
        :func:`gain_summary`, in order.
    counted : tuple of (str, type)
        Score columns of the held-out rows, scored or not, summed over all
        the session-folds of a unit (with a gain or not) and, in
        :func:`gain_summary`, over all the units, in order, with their type.
    not_common : tuple of str
        The score columns of the rows no compared model can read (held out,
        training), summed over all session-folds.
    scored_set : str or None
        A score column naming the rows scored when it can differ between the
        two models (a digest); a session-fold where it differs has no gain
        (:data:`SCORED_ROWS_DIFFER`). None when every row is scored or none.
    no_gain_kinds : tuple of str
        The kinds of reasons of a session-fold without a gain, in order.
    """

    same: tuple[str, ...]
    gain: tuple[tuple[str, type], ...]
    summary: tuple[tuple[str, type], ...]
    not_common: tuple[str, ...]
    scored_set: str | None = None
    no_gain_kinds: tuple[str, ...] = ()
    counted: tuple[tuple[str, type], ...] = ()

    def __post_init__(self) -> None:
        """Refuse columns that cannot give the tables: ``no_gain_kinds``
        without a kind the gains can give (:data:`NO_GAIN_KINDS`;
        :data:`SCORED_ROWS_DIFFER` with ``scored_set``;
        :data:`TRAINING_FIT_FAILED` and :data:`PENALTY_ROWS_DIFFER`
        together) or with another; ``not_common`` not two names; no
        ``n_events`` in ``gain``; ``summary`` not within ``gain``."""
        kinds = set(self.no_gain_kinds)
        needed = set(NO_GAIN_KINDS) | (
            {SCORED_ROWS_DIFFER} if self.scored_set is not None else set()
        )
        known = needed | {TRAINING_FIT_FAILED, PENALTY_ROWS_DIFFER}
        if not needed <= kinds <= known or len(kinds) != len(self.no_gain_kinds):
            raise ValueError(
                f"no-gain kinds {list(self.no_gain_kinds)}: the gains can give "
                f"{sorted(needed)}, and may give {sorted(known - needed)}"
            )
        if (TRAINING_FIT_FAILED in kinds) != (PENALTY_ROWS_DIFFER in kinds):
            raise ValueError(
                f"no-gain kinds: {TRAINING_FIT_FAILED!r} and "
                f"{PENALTY_ROWS_DIFFER!r} are listed together or not at all"
            )
        if len(self.not_common) != 2:
            raise ValueError(
                f"not_common names two columns (held out, training): {self.not_common}"
            )
        if "n_events" not in dict(self.gain):
            raise ValueError("gain must hold n_events, the gain per event's divisor")
        if not set(self.summary) <= set(self.gain):
            raise ValueError(f"summary {self.summary} is not within gain {self.gain}")

    @property
    def no_gain_reasons(self) -> tuple[str, ...]:
        """Why a unit has no value in :func:`gain_summary`, in order."""
        return (*self.no_gain_kinds, NO_HELD_OUT_EVENT, GAIN_NOT_FINITE)


def terms_left_out(
    fit: Any,
    record: FitRecord,
    session: SessionKey,
    model_terms: Callable[[Model, sf.VisitRateSettings], Sequence[tuple[str, Term]]],
) -> dict[str, str]:
    """The terms of the fit's model that one unit's fit does not have for
    one session, with why, in the model's term order.

    A term is not in the fit for the session when the unit's design leaves
    it out (``model_settings["terms_left_out"]``), or when the fitter left
    out a coefficient of it that the session's rows read (``record.left_out``;
    a copy of another session or another day is not read): the reason is
    ``coefficient <name> left out: <the fitter's reason>``, for the first
    such coefficient. A coefficient is the term's whose regression term
    (by its design names; a category's levels by its column) the family's
    ``model_terms`` builds for that key.

    Parameters
    ----------
    fit : fit
        A family's fit (``spec``, ``settings``, ``design_of``).
    record : FitRecord
        One unit's record of ``fit``.
    session : (animal, session_date, epoch)
    model_terms : callable
        ``(model, settings) -> [(term key, regression term), ...]``: the
        family's terms of a model, each with the key of the model's term
        that builds it.

    Returns
    -------
    dict of str to str
        Term key -> why.
    """
    left = dict(record.model_settings["terms_left_out"])
    if record.left_out and fit.design_of(record) is not None:
        # the settings' penalties do not change a name
        plain = fit.settings.plain()
        owner, category = {}, {}
        for key, t in model_terms(fit.spec, plain):
            for name in design_names(t):
                owner[name] = key
            if isinstance(t, Category):
                category[t.column] = key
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


@dataclass(frozen=True)
class HeldoutFamily:
    """What a family supplies to the held-out comparison.

    Attributes
    ----------
    name : str
    columns : GainColumns
    comparisons : tuple of Comparison
        Every gain the family reports.
    compared_models : callable
        ``() -> every model a gain of ``comparisons`` reads``.
    rows_of : callable
        ``(key, cohort entry) -> rows``: a session's rows (refusing an entry
        that cannot be scored).
    folds : callable
        ``(rows, n_folds, block_visits, offset) -> fold of each row``
        (:func:`visit_folds` on the family's visits).
    common : callable
        ``(rows, models, settings) -> bool of each row``: the rows every
        model reads, under the run's settings.
    training : callable
        ``(entry, training rows) -> entry``: the training part of a session.
    size : callable
        ``rows -> int``: what the not-common counts count (bins, events).
    prepare : callable
        ``training cohort -> training cohort`` (a design cache shared by a
        fold's fits).
    fit_series : callable
        The series' fit: ``(cohort, *, model, kind, settings, animal_fit=None,
        table_sha256=None, collinearity=True) -> fit``, the fit having
        ``spec``, ``kind``, ``settings`` and ``records``.
    model_terms : callable
        ``(model, settings) -> its regression terms``.
    is_own_fit : callable
        ``fit -> bool``: whether a fit is of the family (its fit type, its
        likelihood).
    score : callable
        ``(fit, record, model, held-out rows, key) -> Scored``.
    counts : callable
        ``held-out rows -> dict``: the count columns when nothing is scored
        before a fit is read (no rows, no fit).
    terms_left_out : callable
        ``(fit, record, key) -> {term: why}``: the model's terms the unit's
        fit does not have for that session.
    """

    name: str
    columns: GainColumns
    comparisons: tuple[Comparison, ...]
    compared_models: Callable[[], tuple[Model, ...]]
    rows_of: Callable[[SessionKey, Any], pd.DataFrame]
    folds: Callable[[pd.DataFrame, int, int | None, int], np.ndarray]
    common: Callable[[pd.DataFrame, Sequence[Model], Any], np.ndarray]
    training: Callable[[Any, pd.DataFrame], Any]
    size: Callable[[pd.DataFrame], int]
    prepare: Callable[[dict], Mapping]
    fit_series: Callable[..., Any]
    model_terms: Callable[[Model, Any], Sequence]
    is_own_fit: Callable[[Any], bool]
    score: Callable[[Any, FitRecord, Model, pd.DataFrame, SessionKey], Scored]
    counts: Callable[[pd.DataFrame], dict]
    terms_left_out: Callable[[Any, FitRecord, SessionKey], dict[str, str]]

    def __post_init__(self) -> None:
        """Refuse a comparison of a model not in ``compared_models()``."""
        fitted = {m.name for m in self.compared_models()}
        missing = sorted(
            {m for c in self.comparisons for m in (c.model, c.against)} - fitted
        )
        if missing:
            raise ValueError(
                f"{self.name}: comparisons read models not in compared_models(): "
                f"{missing}"
            )

    def resolve(self, model: str | Model) -> Model:
        """A model, or the model of that name among ``compared_models()``."""
        if not isinstance(model, str):
            return model
        table = {m.name: m for m in self.compared_models()}
        if model not in table:
            raise ValueError(f"not a model a {self.name} gain reads: {model!r}")
        return table[model]

    def curves(self, spec: Model, settings: sf.VisitRateSettings) -> tuple[str, ...]:
        """The design names of the model's curves."""
        return sf.curve_terms(self.model_terms(spec, settings))

    def fit(
        self,
        train: Mapping[SessionKey, Any],
        spec: Model,
        kind: str,
        settings: sf.VisitRateSettings,
        animal_fit: Any,
    ) -> Any:
        """The series' fit of training rows, without the collinearity (the
        score never reads it)."""
        return self.fit_series(
            train,
            model=spec,
            kind=kind,
            settings=settings,
            animal_fit=animal_fit,
            collinearity=False,
        )

    def fit_full(
        self,
        cohort: Mapping[SessionKey, Any],
        spec: Model,
        kind: str,
        settings: sf.VisitRateSettings,
        table_sha256: Mapping[str, str] | None = None,
    ) -> Any:
        """The full-data animal fit (``settings`` the animal's)."""
        return self.fit_series(
            cohort, model=spec, kind=kind, settings=settings, table_sha256=table_sha256
        )

    def check_full_fit(
        self, full_fit: Any, spec: Model, kind: str, settings: sf.VisitRateSettings
    ) -> None:
        """Refuse a full-data fit of another family, model, kind or settings.

        Raises
        ------
        ValueError
            If ``full_fit`` is not the family's animal fit of ``spec``,
            ``kind`` and ``settings``.
        """
        if not self.is_own_fit(full_fit) or (
            full_fit.spec,
            full_fit.kind,
            full_fit.settings.resolved(),
        ) != (spec, kind, replace(settings, fit_by="animal").resolved()):
            raise ValueError(
                f"full_fit must be the {self.name} family's animal fit of the same "
                "model, kind and settings"
            )


# --- The loop ----------------------------------------------------------------------


def fold_fit(
    train: Mapping[SessionKey, Any],
    spec: Model,
    kind: str,
    settings: sf.VisitRateSettings,
    penalties: Literal["held", "reml"],
    full_fit: Any | None,
    family: HeldoutFamily,
) -> Any:
    """One model's fit of one fold's training rows (one animal's sessions).

    ``"held"``: at the animal, each curve held at the value ``full_fit``'s
    record of the animal chose (``sessions.held_from``); at a day, the days
    hold ``full_fit``'s values (the fit's ``animal_fit``). ``"reml"``: the
    fold takes nothing from the full-data fit (which has seen the held-out
    rows): the family's fit of the training rows with the run's own
    ``settings``, each curve's search from the term's own start; at a day,
    the animal is fitted so on the training rows and its days hold its
    values. ``full_fit`` is not read under ``"reml"`` (None is fine). The
    fit is the family's (``family.fit``), made without the collinearity: the
    score never reads it.

    Raises
    ------
    ValueError
        If ``penalties`` is not ``"held"`` or ``"reml"``, or under ``"held"``
        ``full_fit`` is of another model, kind or settings.
    """
    check_penalties(penalties)
    if penalties == "reml":
        return family.fit(train, spec, kind, settings, None)
    family.check_full_fit(full_fit, spec, kind, settings)
    (animal,) = {key[0] for key in train}
    (record,) = [r for r in full_fit.records if r.animal == animal]
    chosen, _ = held_from(record, family.curves(spec, settings))
    user = dict(settings.held_log_penalties or {})
    chosen = {c: v for c, v in chosen.items() if c not in user}
    if PENALTY_RULES[settings.fit_by] == PenaltySet.HELD_FROM_ANIMAL:
        return family.fit(train, spec, kind, settings, full_fit)
    fold_settings = replace(settings, held_log_penalties={**chosen, **user})
    return family.fit(train, spec, kind, fold_settings, None)


def fold_rows(
    cohort: Mapping[SessionKey, Any],
    folds: Mapping[SessionKey, np.ndarray],
    common: Mapping[SessionKey, np.ndarray],
    fold: int,
    keys: Sequence[SessionKey],
    family: HeldoutFamily,
) -> tuple[dict, dict, dict]:
    """One fold's training and held-out rows of the sessions ``keys``.

    Returns
    -------
    train : dict of key to cohort entry
        The rows not in ``fold`` and in ``common`` (``family.training``); a
        session without such a row is not in it.
    held : dict of key to pd.DataFrame
        The rows in ``fold`` and in ``common``, of every session of ``keys``.
    dropped : dict of key to dict
        The family's not-common counts (``columns.not_common``: held out,
        training), counted by ``family.size``.
    """
    held_name, train_name = family.columns.not_common
    train, held, dropped = {}, {}, {}
    for key in keys:
        rows = family.rows_of(key, cohort[key])
        in_fold = folds[key] == fold
        if (~in_fold & common[key]).any():
            subset = rows.loc[~in_fold & common[key]].reset_index(drop=True)
            train[key] = family.training(cohort[key], subset)
        held[key] = rows.loc[in_fold & common[key]].reset_index(drop=True)
        dropped[key] = {
            held_name: family.size(rows.loc[in_fold & ~common[key]]),
            train_name: family.size(rows.loc[~in_fold & ~common[key]]),
        }
    return train, held, dropped


#: The columns of the score rows that count, per session and fold, the
#: held-out rows whose time since arrival :func:`clamp_arrival_to_training`
#: clamped, and the largest clamp (s; 0 with none).
ARRIVAL_CLAMP_COLUMNS: tuple[str, str] = ("n_arrival_clamped", "max_arrival_clamp_s")


def clamp_arrival_to_training(
    cohort: Mapping[SessionKey, Any],
    folds: Mapping[SessionKey, np.ndarray],
    common: Mapping[SessionKey, np.ndarray],
    fold: int,
    held: Mapping[SessionKey, pd.DataFrame],
    family: HeldoutFamily,
    fit_by: str,
) -> tuple[dict[SessionKey, pd.DataFrame], dict[SessionKey, dict]]:
    """The held-out rows with their time since arrival (``series_form.ARRIVAL``)
    clamped at the largest time since arrival of the fold's training rows of
    the same unit of the fit (``fit_by``), before any model reads them.

    Past the last training row of its unit a curve over the time since
    arrival is held only by its penalty (a straight line on the log axis), so
    a held-out row there would score an extrapolation. The clamp reads it on
    the curve's last value the unit's training rows reach, as the basis
    clamps beyond its range. Every compared model reads the same clamped
    rows. A unit with no training row in the fold is not clamped (it is not
    scored).

    Parameters
    ----------
    cohort, folds, common, fold
        As :func:`fold_rows` takes them (the training rows: not in ``fold``,
        in ``common``).
    held : mapping of session key to pd.DataFrame
        :func:`fold_rows`' held-out rows of the fold.
    family : HeldoutFamily
    fit_by : {"day", "animal", "session"}
        The unit of the fit.

    Returns
    -------
    held : dict of session key to pd.DataFrame
        The held-out rows, the clamped ones with their time since arrival at
        the unit's training largest (copies; other columns unchanged).
    clamps : dict of session key to dict
        :data:`ARRIVAL_CLAMP_COLUMNS`: the rows clamped and the largest
        clamp (s, 0.0 with none).
    """
    largest: dict[tuple[str, ...], float] = {}
    for key in held:
        rows = family.rows_of(key, cohort[key])
        require_columns(rows, [sf.ARRIVAL], "the rows of the held-out comparison")
        training = (folds[key] != fold) & common[key]
        if training.any():
            unit = unit_key(key, fit_by)
            top = float(rows.loc[training, sf.ARRIVAL].to_numpy(dtype=float).max())
            largest[unit] = max(largest.get(unit, -np.inf), top)
    out, clamps = {}, {}
    for key, rows in held.items():
        t = rows[sf.ARRIVAL].to_numpy(dtype=float)
        top = largest.get(unit_key(key, fit_by), np.inf)
        over = t > top
        clamps[key] = {
            ARRIVAL_CLAMP_COLUMNS[0]: int(over.sum()),
            ARRIVAL_CLAMP_COLUMNS[1]: float((t[over] - top).max())
            if over.any()
            else 0.0,
        }
        out[key] = (
            rows.assign(**{sf.ARRIVAL: np.minimum(t, top)}) if over.any() else rows
        )
    return out, clamps


def _prepared(
    cohort: Mapping[SessionKey, Any],
    family: HeldoutFamily,
    models: Sequence[Any],
    kind: str,
    settings: sf.VisitRateSettings,
    heldout: HeldoutSettings,
    full_fits: Mapping[str, Any] | None,
) -> tuple[list[Model], dict, dict, Mapping[str, Any], dict[str, list[SessionKey]]]:
    """What every fold of :func:`heldout_scores` reads: the models, each
    session's folds and common rows, each model's full-data animal fit
    (under ``"held"``, fitted here when ``full_fits`` is None; under
    ``"reml"`` none is read, and each is None) and each animal's sessions."""
    specs = [family.resolve(m) for m in models]
    folds = session_folds(cohort, heldout, family)
    common = {
        key: family.common(family.rows_of(key, c), specs, settings)
        for key, c in cohort.items()
    }
    if heldout.penalties == "reml":
        full_fits = dict.fromkeys((spec.name for spec in specs), None)
    elif full_fits is None:
        animal_settings = replace(settings, fit_by="animal")
        full_fits = {
            spec.name: family.fit_full(cohort, spec, kind, animal_settings)
            for spec in specs
        }
    animals: dict[str, list[SessionKey]] = {}
    for key in cohort:
        animals.setdefault(key[0], []).append(key)
    return specs, folds, common, full_fits, animals


def _animal_fold_scores(
    cohort: Mapping[SessionKey, Any],
    keys: Sequence[SessionKey],
    fold: int,
    specs: Sequence[Model],
    kind: str,
    settings: sf.VisitRateSettings,
    heldout: HeldoutSettings,
    full_fits: Mapping[str, Any | None],
    family: HeldoutFamily,
    folds: Mapping[SessionKey, np.ndarray],
    common: Mapping[SessionKey, np.ndarray],
) -> list[dict]:
    """One animal's (``keys``) and one fold's score rows: each model fitted
    on the fold's training rows and scored on its held-out rows."""
    train, held, dropped = fold_rows(cohort, folds, common, fold, keys, family)
    held, clamps = clamp_arrival_to_training(
        cohort, folds, common, fold, held, family, settings.fit_by
    )
    # one design cache for the fold's models, dropped with the fold
    train = family.prepare(train)
    out = []
    for spec in specs:
        fit, failed = _fold_fit_or_failed(
            train,
            spec,
            kind,
            settings,
            heldout.penalties,
            full_fits[spec.name],
            family,
        )
        out += _scores_of_fit(
            fit,
            spec,
            kind,
            settings,
            held,
            {key: dropped[key] | clamps[key] for key in held},
            fold,
            heldout,
            family,
            failed,
        )
    return out


def heldout_scores(
    cohort: Mapping[SessionKey, Any],
    *,
    family: HeldoutFamily,
    models: Sequence[Any],
    kind: str,
    settings: sf.VisitRateSettings,
    heldout: HeldoutSettings | None = None,
    full_fits: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    """The held-out log likelihood of each model in each unit, session and
    fold (module docstring): :func:`heldout_fold_scores` of every fold, each
    animal's folds together.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to the family's entry
    family : HeldoutFamily
    models : sequence of models or names
    kind : str
    settings : VisitRateSettings
        The fit's settings; ``fit_by`` is the unit (an animal or a day).
    heldout : HeldoutSettings, optional
        None: ``HeldoutSettings()``.
    full_fits : mapping of str to fit, optional
        Under ``"held"``, each model's fit at the animal on all the rows, by
        model name; None fits them here (``family.fit_full``). Not read under
        ``"reml"`` (:func:`fold_fit`).

    Returns
    -------
    pd.DataFrame
        One row per (model, unit, session, fold): ``fit_by``, ``kind``,
        ``unit``, ``animal``, ``session_date``, ``epoch``, ``fold``,
        ``model``, ``model_terms`` (a JSON list), ``n_folds``,
        ``block_visits``, ``penalties``, ``fold_status``, ``terms_left_out``
        (a JSON object, ``family.terms_left_out``),
        ``n_curves_reml_in_unit_fit``, the not-common counts, the clamps of
        the time since arrival (:data:`ARRIVAL_CLAMP_COLUMNS`,
        :func:`clamp_arrival_to_training`), ``scored``,
        ``reason``, ``log_likelihood`` (NaN when not scored) and the
        family's counts. Every session of a unit whose training fit was
        refused in a fold has the refusal as its reason in that fold
        (:func:`refused_fold_fits` counts them).

    Raises
    ------
    ValueError
        If every training fit of a model was refused in an animal
        (:func:`refuse_models_never_fitted`).
    """
    heldout = heldout or HeldoutSettings()
    scores = _fold_scores(
        cohort,
        family,
        models,
        kind,
        settings,
        heldout,
        full_fits,
        range(heldout.n_folds),
    )
    refuse_models_never_fitted(scores)
    return scores


def heldout_fold_scores(
    cohort: Mapping[SessionKey, Any],
    *,
    family: HeldoutFamily,
    models: Sequence[Any],
    kind: str,
    settings: sf.VisitRateSettings,
    heldout: HeldoutSettings,
    full_fits: Mapping[str, Any] | None,
    fold: int,
) -> pd.DataFrame:
    """The rows of :func:`heldout_scores` of one fold (each animal's in
    turn), made on their own: the folds of a unit are the same rows as
    there, so the scores of every fold, in the order of the folds, are
    :func:`heldout_scores`' of a one-animal cohort. The check that some
    training fit of each model was made spans the folds: it is
    :func:`refuse_models_never_fitted` on the scores of every fold.

    Parameters
    ----------
    cohort, family, models, kind, settings, heldout
        As :func:`heldout_scores`.
    full_fits : mapping of str to fit, or None
        Under ``"held"``, each model's fit at the animal on all the rows, by
        model name; None fits them here. Not read under ``"reml"``.
    fold : int
        In ``range(heldout.n_folds)``.

    Raises
    ------
    ValueError
        If ``fold`` is not a fold of ``heldout``.
    """
    if not 0 <= fold < heldout.n_folds:
        raise ValueError(f"fold must be in range({heldout.n_folds}): {fold}")
    return _fold_scores(
        cohort, family, models, kind, settings, heldout, full_fits, (fold,)
    )


def _fold_scores(
    cohort: Mapping[SessionKey, Any],
    family: HeldoutFamily,
    models: Sequence[Any],
    kind: str,
    settings: sf.VisitRateSettings,
    heldout: HeldoutSettings,
    full_fits: Mapping[str, Any] | None,
    fold_numbers: Sequence[int],
) -> pd.DataFrame:
    """The score rows of the folds ``fold_numbers`` of each animal in turn
    (:func:`heldout_scores`, :func:`heldout_fold_scores`)."""
    specs, folds, common, full_fits, animals = _prepared(
        cohort, family, models, kind, settings, heldout, full_fits
    )
    out = []
    for keys in animals.values():
        for k in fold_numbers:
            out += _animal_fold_scores(
                cohort,
                keys,
                k,
                specs,
                kind,
                settings,
                heldout,
                full_fits,
                family,
                folds,
                common,
            )
    return pd.DataFrame(out)


def refuse_models_never_fitted(scores: pd.DataFrame) -> None:
    """Refuse scores in which every training fit of a model was refused in
    an animal, at a unit and settings: a unit of the animal was refused in
    some fold (:data:`TRAINING_FIT_FAILED`) and no unit of it was fitted in
    any fold (no score row of the model has a unit's fit, ``fold_status``
    other than ``""`` and :data:`NOT_FITTED`). It reads the scores of every
    fold (:func:`heldout_scores`, or the folds' :func:`heldout_fold_scores`
    together).

    Raises
    ------
    ValueError
        Naming each such model, with its unit, kind and animal and the number
        of (unit, fold) training fits refused.
    """
    if scores.empty:
        return
    group = ["fit_by", "kind", *_SETTINGS, "animal", "model"]
    refused = _refused(scores)
    fitted = ~scores["fold_status"].isin(["", NOT_FITTED])
    flags = scores[group].assign(
        unit_fold=scores["unit"] + "#" + scores["fold"].astype(str),
        refused=refused,
        fitted=fitted,
    )
    every = {}
    for fields, part in flags.groupby(group, sort=False):
        n_refused = part.loc[part["refused"], "unit_fold"].nunique()
        if n_refused and not part["fitted"].any():
            *where, model = fields
            label = f"{where[0]} {where[1]} {where[-1]}"
            every.setdefault(label, {})[str(model)] = int(n_refused)
    if every:
        raise ValueError(
            "every training fit of a model was refused in every fold (unit, kind, "
            f"animal -> model -> unit fits refused): {every}"
        )


def refused_fold_fits(scores: pd.DataFrame) -> dict[str, dict[int, int]]:
    """The units whose training fit was refused, by model and fold
    (:data:`TRAINING_FIT_FAILED`), from :func:`heldout_scores`: model ->
    fold -> number of units; a model without a refusal is not listed."""
    refused = scores[_refused(scores)]
    return {
        str(model): {
            int(fold): int(n)
            for fold, n in part.groupby("fold")["unit"].nunique().items()
        }
        for model, part in refused.groupby("model", sort=False)
    }


#: How the fitter refuses one unit's fit, naming the unit
#: (``sessions.UnitFitRefused`` and its subclasses): its design is not
#: identified, its pooled design has a column below ``SMALLEST_COLUMN_SIZE``,
#: its first fit fails numerically, a category has no rows of its reference
#: level, or its penalty search fails. In a fold (:func:`heldout_scores`)
#: that unit is not scored; a full-data fit raises.
FOLD_FIT_REFUSALS: type[UnitFitRefused] = UnitFitRefused


def _fold_fit_or_failed(
    train: Mapping[SessionKey, Any],
    spec: Model,
    kind: str,
    settings: sf.VisitRateSettings,
    penalties: Literal["held", "reml"],
    full_fit: Any | None,
    family: HeldoutFamily,
) -> tuple[Any, dict[tuple[str, ...], str]]:
    """:func:`fold_fit`, less the units whose fit the fitter refuses.

    When the fitter raises one of :data:`FOLD_FIT_REFUSALS` for a unit, that
    unit's sessions leave the training rows and the others are fitted again
    (``family.prepare`` on them). A unit's fit reads only its own rows when
    its penalties are held, so the other units' fits are those without the
    failure. Under ``"reml"`` penalties at a day the animal's training fit is
    made first, on every day's training rows: it is made again without the
    failed day's rows, so the other days' fits hold its new values. A
    refusal that names no unit, or a unit with no training session, raises.

    Returns
    -------
    fit : the family's fit, or None
        None when no session is left to fit.
    failed : dict of tuple to str
        The key of each unit whose fit failed (an animal or a day) -> the
        fitter's message.
    """
    failed: dict[tuple[str, ...], str] = {}
    while train:
        try:
            fit = fold_fit(train, spec, kind, settings, penalties, full_fit, family)
        except FOLD_FIT_REFUSALS as error:
            unit = error.unit
            out = [key for key in train if unit and key[: len(unit)] == unit]
            if not out:
                raise
            failed[unit] = str(error)
            train = family.prepare(
                {key: entry for key, entry in train.items() if key not in out}
            )
            continue
        return fit, failed
    return None, failed


def _scores_of_fit(
    fit: Any,
    spec: Model,
    kind: str,
    settings: sf.VisitRateSettings,
    held: Mapping[SessionKey, pd.DataFrame],
    dropped: Mapping[SessionKey, dict],
    fold: int,
    heldout: HeldoutSettings,
    family: HeldoutFamily,
    failed: Mapping[tuple[str, ...], str],
) -> list[dict]:
    out = []
    by_unit = {} if fit is None else {r.unit_key: r for r in fit.records}
    for key, rows in held.items():
        unit = unit_key(key, settings.fit_by)
        record = by_unit.get(unit)
        entry = {
            "fit_by": settings.fit_by,
            "kind": kind,
            "unit": "/".join(unit),
            "animal": key[0],
            "session_date": key[1],
            "epoch": key[2],
            "fold": fold,
            "model": spec.name,
            "model_terms": json.dumps(list(spec.terms)),
            **heldout.record(),
            "fold_status": "" if record is None else record.status,
            "terms_left_out": json.dumps(
                {} if record is None else family.terms_left_out(fit, record, key)
            ),
            "n_curves_reml_in_unit_fit": 0
            if record is None
            else sum(
                1
                for term in record.log_penalty
                if record.penalty(term).set == PenaltySet.REML
            ),
            **dropped[key],
        }
        why_failed = [m for u, m in failed.items() if key[: len(u)] == u]
        # a failed unit's every session carries the failure, so the gains
        # know every unit left out of the fold's training fits
        if why_failed:
            scored = Scored(
                None, f"{TRAINING_FIT_FAILED}: {why_failed[0]}", family.counts(rows)
            )
        elif not len(rows):
            scored = Scored(None, "no held-out rows", family.counts(rows))
        elif record is None:
            scored = Scored(
                None, "the unit has no training rows in the fold", family.counts(rows)
            )
        elif fit.design_of(record) is None:
            scored = Scored(None, f"fit not made: {record.no_fit}", family.counts(rows))
        else:
            scored = family.score(fit, record, spec, rows, key)
        entry |= {
            "scored": scored.log_likelihood is not None,
            "reason": scored.reason,
            "log_likelihood": np.nan
            if scored.log_likelihood is None
            else float(scored.log_likelihood),
            **scored.counts,
        }
        out.append(entry)
    return out


# --- The gains -------------------------------------------------------------------

_SETTINGS = ["n_folds", "block_visits", "penalties"]
_UNIT = ["fit_by", "kind", "unit", *_SETTINGS]
_SESSION_FOLD = [*_UNIT, "animal", "session_date", "epoch", "fold"]
_ANIMAL_FOLD = ["fit_by", "kind", *_SETTINGS, "animal", "fold"]


def _refused(scores: pd.DataFrame) -> pd.Series:
    """Each score row: whether its unit's training fit was refused in its
    fold (the reason starts with :data:`TRAINING_FIT_FAILED`)."""
    return scores["reason"].str.startswith(f"{TRAINING_FIT_FAILED}: ")


def _training_without(part: pd.DataFrame) -> pd.Series:
    """Each score row of one model: the units of its animal whose training
    fit of the model was refused in its fold, joined by ``"; "``, when the
    unit's penalties come from an animal training fit made again without
    them (``"reml"`` penalties at a unit that holds its animal's,
    :func:`fold_fit`); else ``""``. Every session of a refused unit carries
    the refusal (:func:`heldout_scores`); ``refused`` marks them
    (:func:`_refused`)."""
    units = (
        part.loc[part["refused"]]
        .groupby(_ANIMAL_FOLD, sort=False)["unit"]
        .agg(lambda u: "; ".join(sorted(set(u))))
        .rename("training_without")
    )
    without = (
        part[_ANIMAL_FOLD]
        .merge(units, left_on=_ANIMAL_FOLD, right_index=True, how="left")[
            "training_without"
        ]
        .fillna("")
        .to_numpy()
    )
    redone = (part["penalties"] == "reml") & part["fit_by"].map(
        lambda f: PENALTY_RULES[f] == PenaltySet.HELD_FROM_ANIMAL
    )
    return pd.Series(np.where(redone, without, ""), index=part.index)


#: Why a session-fold has no gain, by kind (the start of each reason in
#: ``why_no_gain``; the order in which a unit's reasons are listed).
NOT_SCORED = "not scored"
TERM_NOT_FITTED = "own term not in the fit"
SHARED_TERM_DIFFERS = "shared term in one fit only"
#: The fit of the training rows of the unit was refused
#: (:data:`FOLD_FIT_REFUSALS`): the score's reason starts with it, the
#: fitter's message after it. A family that lists it in
#: :attr:`GainColumns.no_gain_kinds` counts such a session-fold under it;
#: another counts it under :data:`NOT_SCORED`, the message kept.
TRAINING_FIT_FAILED = "training fit failed"
#: The rows scored differ between the two models (a family whose score
#: leaves out some rows, :attr:`GainColumns.scored_set`).
SCORED_ROWS_DIFFER = "rows scored differ"
#: Under ``"reml"`` penalties at a unit that holds its animal's penalties (a
#: day, a session), the two models' animal training fits, which chose those
#: penalties, read other rows: one model's fit of a unit of the animal was
#: refused in the fold and its animal fit was made again without that unit
#: (:func:`fold_fit`), the other's was not. A family that lists
#: :data:`TRAINING_FIT_FAILED` in :attr:`GainColumns.no_gain_kinds` lists it
#: too and counts such a session-fold under it; another counts it under
#: :data:`NOT_SCORED`, the message kept.
PENALTY_ROWS_DIFFER = "penalties chosen on other rows"
NO_GAIN_KINDS: tuple[str, ...] = (NOT_SCORED, TERM_NOT_FITTED, SHARED_TERM_DIFFERS)
#: Why a unit has a gain without a finite value per event although it has
#: one in nats: no held-out event; or why the value is not finite otherwise.
NO_HELD_OUT_EVENT = "no held-out event"
GAIN_NOT_FINITE = "value not finite"


def _model_terms(part: pd.DataFrame, model: str) -> tuple[str, ...]:
    """A model's term keys, from its scores' ``model_terms``."""
    values = part["model_terms"].unique()
    if len(values) != 1:
        raise ValueError(f"the scores of {model!r} have {len(values)} term lists")
    return tuple(json.loads(values[0]))


def _why_no_gain(
    row: pd.Series,
    model: str,
    against: str,
    own,
    shared,
    own_against=(),
    rival: bool = False,
    scored_set: str | None = None,
    failed_apart: bool = False,
    loads: Callable[[str], dict] = json.loads,
) -> tuple[str, str]:
    """Why one session-fold has no gain, as its kind and its reason (both
    empty when it has one; the reason starts with the kind): one of the
    models not scored there; the models' penalties chosen on other rows
    (:data:`PENALTY_ROWS_DIFFER`, from ``training_without``); an own term of
    the comparison not in the larger model's fit (for a rival, an own term
    of either model not in its fit, ``own_against`` the second model's, the
    reason naming the model); a term of both models in one model's fit
    only; the rows scored differ. With ``failed_apart``, a model not scored
    because its training fit failed gives :data:`TRAINING_FIT_FAILED`, and
    penalties on other rows :data:`PENALTY_ROWS_DIFFER`, not
    :data:`NOT_SCORED`. ``loads`` reads a ``terms_left_out`` entry (a cached
    ``json.loads``)."""
    failed = f"{TRAINING_FIT_FAILED}: "
    for side, suffix in ((model, ""), (against, "_against")):
        if not row[f"scored{suffix}"]:
            reason = row[f"reason{suffix}"]
            if failed_apart and row[f"refused{suffix}"]:
                return TRAINING_FIT_FAILED, (
                    f"{failed}{side}: {reason.removeprefix(failed)}"
                )
            return NOT_SCORED, f"{NOT_SCORED}: {side}: {reason}"
    mine, theirs = row["training_without"], row["training_without_against"]
    if mine != theirs:
        why = (
            f"{PENALTY_ROWS_DIFFER}: the animal training fit of {model} is without "
            f"{mine or 'no unit'}, that of {against} without {theirs or 'no unit'}"
        )
        side = model if mine else against
        if failed_apart:
            return PENALTY_ROWS_DIFFER, why
        return NOT_SCORED, f"{NOT_SCORED}: {side}: {why}"
    left = loads(row["terms_left_out"])
    left_against = loads(row["terms_left_out_against"])
    for side, keys, side_left in (
        (model, own, left),
        (against, own_against, left_against),
    ):
        for key in keys:
            if key in side_left:
                where = f" not in the fit of {side}" if rival else ""
                return TERM_NOT_FITTED, (
                    f"{TERM_NOT_FITTED}: {key}{where}: {side_left[key]}"
                )
    for key in shared:
        if (key in left) != (key in left_against):
            side, why = (
                (model, left[key])
                if key in left
                else (
                    against,
                    left_against[key],
                )
            )
            return SHARED_TERM_DIFFERS, (
                f"{SHARED_TERM_DIFFERS}: {key} not in the fit of {side}: {why}"
            )
    if scored_set is not None and row[scored_set] != row[f"{scored_set}_against"]:
        return SCORED_ROWS_DIFFER, f"{SCORED_ROWS_DIFFER}: {model} and {against}"
    return "", ""


def nesting_error(
    comparison: Comparison, model_terms: Sequence[str], against_terms: Sequence[str]
) -> str:
    """Why a comparison's two models are not nested as it reads them (empty
    when they are): except for a rival, each ``replaced`` term is a term of
    ``against`` only, and every other term of ``against`` is a term of
    ``model``. :func:`heldout_gains` refuses a comparison with an error, and
    the series' tests check their tables with it before any run."""
    if comparison.reading == "rival":
        return ""
    replaced = set(comparison.replaced)
    if not replaced <= set(against_terms) - set(model_terms):
        return (
            f"{comparison.name}: a replaced term is not a term of "
            f"{comparison.against} only: {sorted(replaced)}"
        )
    if not set(against_terms) - replaced <= set(model_terms):
        return (
            f"{comparison.name}: the terms of {comparison.against} are not "
            f"all terms of {comparison.model}"
        )
    return ""


def heldout_gains(
    scores: pd.DataFrame,
    comparisons: Sequence[Comparison],
    columns: GainColumns,
) -> pd.DataFrame:
    """Each comparison's held-out gain in each unit.

    A gain is the gain of the comparison's own terms (the terms of ``model``
    that ``against`` does not have). A session-fold has a gain when both
    models are scored there, their penalties were chosen on the same rows
    (:data:`PENALTY_ROWS_DIFFER`), the larger model's training fit has every
    own term, each term of the smaller model is in both fits or in neither, and
    (``columns.scored_set``) the two models scored the same rows. For a
    rival (two models not nested) each model's own terms are those the
    other does not have: a session-fold has a value when both models are
    scored there, each model's training fit has every one of its own terms,
    and each term of both models is in both fits or in neither. Otherwise it
    has no gain, not a gain of 0, and its reason is counted. A comparison
    with ``replaced`` terms (a smooth against the straight line it replaces,
    :class:`Comparison`) is read as nested, with the replaced terms the
    smaller model's own: each must be in its training fit. A unit's gain
    is summed over its session-folds with a gain; the counts of the others
    are beside it, by reason.

    Parameters
    ----------
    scores : pd.DataFrame
        :func:`heldout_scores`, with both models of each comparison.
    comparisons : sequence of Comparison
    columns : GainColumns
        The family's columns.

    Returns
    -------
    pd.DataFrame
        One row per (comparison, fit_by, kind, unit, fold settings): the
        comparison's fields, ``n_folds``, ``block_visits``, ``penalties``, the
        unit's key (``animal``, ``session_date``, ``epoch``; ``""`` for the
        parts the unit does not have), ``gain_nats`` (the model's held-out
        log likelihood less ``against``'s, summed over the session-folds
        with a gain; NaN without one), ``gain_per_event`` (``gain_nats /
        n_events``, NaN without an event), the family's gain counts
        (``columns.gain``, of those session-folds), its counts
        ``columns.counted`` (of all the unit's session-folds),
        ``log_likelihood`` and
        ``log_likelihood_against``, ``n_session_folds``,
        ``n_session_folds_scored`` (scored in both models),
        ``n_session_folds_with_gain``, ``n_session_folds_without_gain``,
        ``why_no_gain_by_session_fold`` (a JSON object: each reason of a
        session-fold without a gain -> the number of such session-folds),
        ``why_no_gain`` (empty when the unit has a gain; else the kinds of
        the reasons of its session-folds, ``columns.no_gain_kinds``, joined
        by ``"; "``), and the not-common counts (summed over all the unit's
        session-folds).

    Raises
    ------
    ValueError
        If a comparison's model is not in ``scores``, the terms of
        ``against`` are not terms of ``model`` (except for a rival, and but
        the ``replaced`` ones), or the two models' held-out rows differ in a
        session-fold.
    """
    out = []
    for comparison in comparisons:
        parts, terms = {}, {}
        for side in (comparison.model, comparison.against):
            part = scores[scores["model"] == side]
            if part.empty:
                raise ValueError(f"no scores of the model {side!r}")
            part = part.assign(refused=_refused(part))
            part = part.assign(training_without=_training_without(part))
            parts[side], terms[side] = part, _model_terms(part, side)
        error = nesting_error(
            comparison, terms[comparison.model], terms[comparison.against]
        )
        if error:
            raise ValueError(error)
        if comparison.reading == "rival":
            shared = [
                t for t in terms[comparison.against] if t in terms[comparison.model]
            ]
        else:
            replaced = set(comparison.replaced)
            shared = [t for t in terms[comparison.against] if t not in replaced]
        own = [t for t in terms[comparison.model] if t not in shared]
        own_against = [t for t in terms[comparison.against] if t not in shared]
        joined = parts[comparison.model].merge(
            parts[comparison.against],
            on=_SESSION_FOLD,
            suffixes=("", "_against"),
            validate="one_to_one",
        )
        for column in columns.same:
            if not np.allclose(joined[column], joined[f"{column}_against"]):
                raise ValueError(
                    f"{comparison.name}: the models' held-out rows differ ({column})"
                )
        # the rows as dicts and each distinct terms_left_out read once
        loads = functools.cache(json.loads)
        why = [
            _why_no_gain(
                row,
                comparison.model,
                comparison.against,
                own,
                shared,
                own_against,
                rival=comparison.reading == "rival",
                scored_set=columns.scored_set,
                failed_apart=TRAINING_FIT_FAILED in columns.no_gain_kinds,
                loads=loads,
            )
            for row in joined.to_dict("records")
        ]
        joined["no_gain_kind"] = [kind for kind, _ in why]
        joined["why_no_gain"] = [reason for _, reason in why]
        for unit_values, group in joined.groupby(_UNIT, sort=False):
            fields = dict(zip(_UNIT, unit_values, strict=True))
            both = group[group["why_no_gain"] == ""]
            without = group.loc[group["why_no_gain"] != "", "why_no_gain"]
            kinds_of = set(group["no_gain_kind"])
            ll = float(both["log_likelihood"].sum())
            ll_against = float(both["log_likelihood_against"].sum())
            n_events = float(both["n_events"].sum())
            gain = ll - ll_against if len(both) else np.nan
            kinds = [k for k in columns.no_gain_kinds if k in kinds_of]
            out.append(
                {
                    "comparison": comparison.name,
                    "reading": comparison.reading,
                    "question_model": comparison.question_model,
                    "question": comparison.question,
                    "model": comparison.model,
                    "against": comparison.against,
                    **{c: fields[c] for c in _UNIT if c != "unit"},
                    **dict(
                        zip(
                            SESSION_COLUMNS,
                            unit_fields(tuple(fields["unit"].split("/"))),
                            strict=True,
                        )
                    ),
                    "gain_nats": gain,
                    "gain_per_event": gain / n_events if n_events > 0 else np.nan,
                    **{c: kind(both[c].sum()) for c, kind in columns.gain},
                    **{c: kind(group[c].sum()) for c, kind in columns.counted},
                    "log_likelihood": ll,
                    "log_likelihood_against": ll_against,
                    "n_session_folds": len(group),
                    "n_session_folds_scored": int(
                        (group["scored"] & group["scored_against"]).sum()
                    ),
                    "n_session_folds_with_gain": len(both),
                    "n_session_folds_without_gain": len(without),
                    "why_no_gain_by_session_fold": json.dumps(
                        {k: int(n) for k, n in without.value_counts(sort=False).items()}
                    ),
                    "why_no_gain": "" if len(both) else "; ".join(kinds),
                    **{c: int(group[c].sum()) for c in columns.not_common},
                }
            )
    return pd.DataFrame(out)


_GROUP = [
    "fit_by",
    "kind",
    *_SETTINGS,
    "comparison",
    "reading",
    "question_model",
    "question",
    "model",
    "against",
]


def gain_summary(
    gains: pd.DataFrame,
    columns: GainColumns,
    *,
    value: str = "gain_per_event",
    n_draws: int,
    seed: int,
) -> pd.DataFrame:
    """Each comparison's gain over the units of each ``fit_by`` and kind.

    Parameters
    ----------
    gains : pd.DataFrame
        :func:`heldout_gains`.
    columns : GainColumns
    value : str
        The column summarized (nats per held-out event by default).
    n_draws, seed : int
        The bootstrap's at a day (``regression.units.unit_summary``).

    Returns
    -------
    pd.DataFrame
        One row per (fit_by, kind, comparison): the comparison's fields,
        ``units.summarize_units``' entries (the mean over the animals with
        the project's interval; ``n_units_without_value`` and the same units
        for each reason of ``columns.no_gain_reasons``, a column each,
        ``n_without_value_<reason>``), ``n_animals_positive`` (the animals
        whose value is above zero: at a day, the mean of its days' values),
        the counts ``columns.summary`` summed over the units with a finite
        value, ``n_units_part_of_session_folds`` (the units with a finite
        value from only a part of their session-folds), and summed over all
        the units: the counts ``columns.counted``, ``n_session_folds``,
        ``n_session_folds_with_gain``, ``n_session_folds_without_gain`` and
        the not-common counts. Every
        unit with a finite value enters; no threshold is applied. Where both
        kinds (``declared_tests.KINDS``) have gains of a comparison, a third
        row, ``kind`` ``declared_tests.DIFFERENCE``
        (:func:`_kind_difference_rows`): each unit's SWR gain less its No SWR
        gain, summarized by the same rule, with ``n_animals_positive``; its
        counts are NaN (none is summed), and the units that one kind lacks
        are counted in ``n_without_value_no_row_of_a_kind`` (0 in the kinds'
        rows). A table of other kinds (the mPFC series') has no such row and
        no such column.
    """
    out = []
    for group_key, group in gains.groupby(_GROUP, sort=False):
        fields = dict(zip(_GROUP, group_key, strict=True))
        fit_by = fields["fit_by"]
        is_finite = np.isfinite(group[value].to_numpy(dtype=float))
        finite = group[is_finite]
        reasons = _no_value_reasons(group[~is_finite])
        entry = {
            **fields,
            **{c: kind(finite[c].sum()) for c, kind in columns.summary},
            **{c: kind(group[c].sum()) for c, kind in columns.counted},
            "n_units_part_of_session_folds": int(
                (finite["n_session_folds_without_gain"] > 0).sum()
            ),
            **{
                c: int(group[c].sum())
                for c in (
                    "n_session_folds",
                    "n_session_folds_with_gain",
                    "n_session_folds_without_gain",
                    *columns.not_common,
                )
            },
        }
        entry |= summarize_units(
            group,
            fit_by,
            value,
            n_draws=n_draws,
            seed=seed,
            reasons=reasons,
            reason_set=columns.no_gain_reasons,
        )
        entry["n_animals_positive"] = _n_animals_positive(finite, value)
        out.append(entry)
    out += _kind_difference_rows(gains, columns, value, n_draws, seed)
    table = pd.DataFrame(out)
    no_row = without_value_column(NO_ROW_OF_A_KIND)
    if no_row in table:
        table[no_row] = table[no_row].fillna(0).astype(int)
    return table


def _n_animals_positive(finite: pd.DataFrame, value: str) -> int:
    """The animals whose value is above zero, of units with a finite
    ``value`` (at a day, the mean of the animal's days' values)."""
    per_animal = finite.groupby("animal")[value].mean()
    return int((per_animal > 0).sum())


def _no_value_reasons(rows: pd.DataFrame) -> list[str]:
    """The reason of each unit of ``rows`` (units without a finite value), in
    order: the first kind of its ``why_no_gain``, else
    :data:`NO_HELD_OUT_EVENT` without a held-out event, else
    :data:`GAIN_NOT_FINITE`."""
    return [
        row.why_no_gain.split("; ")[0]
        or (NO_HELD_OUT_EVENT if row.n_events == 0 else GAIN_NOT_FINITE)
        for row in rows.itertuples()
    ]


#: A unit's identity across the two kinds' fits (``""`` for the parts the
#: unit does not have, :func:`heldout_gains`).
_UNIT_KEY = list(SESSION_COLUMNS)


#: The column of :func:`kind_difference_gains` that holds why a unit has no
#: finite difference (``""`` where it has one).
WHY_NO_DIFFERENCE = "why_no_difference"


def kind_difference_gains(
    gains: pd.DataFrame, *, value: str = "gain_per_event"
) -> pd.DataFrame:
    """Each unit's SWR ``value`` less its No SWR ``value``, the units paired
    by their key (:data:`_UNIT_KEY`), for each (fit_by, comparison,
    settings) that both kinds (``declared_tests.KINDS``) have: the values
    the row ``kind`` :data:`DIFFERENCE` of :func:`gain_summary` summarizes.

    Parameters
    ----------
    gains : pd.DataFrame
        :func:`heldout_gains`; rows of other kinds are ignored.
    value : str
        The column differenced (nats per held-out event by default).

    Returns
    -------
    pd.DataFrame
        One row per unit that either kind has, of each (fit_by, comparison,
        settings) that both kinds have, in the order of the first row of
        each in ``gains``, each one's units sorted by their key: the
        comparison's fields (``gain_summary``'s, but ``kind``), ``kind``
        :data:`DIFFERENCE`, the unit's key, ``value`` (the SWR value less the
        No SWR value; NaN where either is not finite or missing) and
        :data:`WHY_NO_DIFFERENCE`: ``""`` for a finite difference, else
        ``series_readings.NO_ROW_OF_A_KIND`` for a unit that one kind lacks,
        else the reason of the first kind of ``KINDS`` without a value
        (:func:`_no_value_reasons`), else :data:`GAIN_NOT_FINITE`. A table
        of other kinds gives no row.

    Raises
    ------
    ValueError
        If a unit has more than one value of a kind in a comparison.
    """
    pair = [c for c in _GROUP if c != "kind"]
    of_kinds = gains[gains["kind"].isin(KINDS)]
    out = []
    for group_key, group in of_kinds.groupby(pair, sort=False):
        if set(group["kind"]) != set(KINDS):
            continue
        fields = dict(zip(pair, group_key, strict=True))
        if group.duplicated([*_UNIT_KEY, "kind"]).any():
            raise ValueError(
                f"{fields['comparison']} ({fields['fit_by']}): a unit has more "
                "than one gain of a kind"
            )
        is_finite = np.isfinite(group[value].to_numpy(dtype=float))
        reason = pd.Series("", index=group.index, dtype=object)
        reason[~is_finite] = _no_value_reasons(group[~is_finite])
        estimate = group.pivot(index=_UNIT_KEY, columns="kind", values=value)
        why = group.assign(_reason=reason).pivot(
            index=_UNIT_KEY, columns="kind", values="_reason"
        )
        difference = estimate[KINDS[0]].astype(float) - estimate[KINDS[1]].astype(float)
        units = estimate.index.to_frame(index=False).assign(
            **{value: difference.to_numpy(dtype=float)}
        )
        reasons = [""] * len(units)
        for at in np.flatnonzero(~np.isfinite(units[value].to_numpy(dtype=float))):
            of_unit = [why[k].iloc[at] for k in KINDS]
            if any(pd.isna(r) for r in of_unit):
                reasons[at] = NO_ROW_OF_A_KIND
                continue
            given = [r for r in of_unit if r]
            reasons[at] = given[0] if given else GAIN_NOT_FINITE
        out.append(
            pd.DataFrame(
                {
                    **fields,
                    "kind": DIFFERENCE,
                    **units,
                    WHY_NO_DIFFERENCE: reasons,
                },
                index=units.index,
            )
        )
    if not out:
        return pd.DataFrame(
            columns=[*pair, "kind", *_UNIT_KEY, value, WHY_NO_DIFFERENCE]
        )
    return pd.concat(out, ignore_index=True)


def _kind_difference_rows(
    gains: pd.DataFrame,
    columns: GainColumns,
    value: str,
    n_draws: int,
    seed: int,
) -> list[dict]:
    """The rows ``kind`` :data:`DIFFERENCE` of :func:`gain_summary`, as
    ``series_readings.summarize_estimands`` takes a scalar's difference: for
    each (fit_by, comparison, settings) that both kinds have, the units' SWR
    ``value`` less their No SWR ``value`` (:func:`kind_difference_gains`),
    summarized over the units by ``summarize_units`` with
    ``n_animals_positive`` (the animals whose difference is above zero). A
    unit without a finite difference is counted with its reason
    (:data:`WHY_NO_DIFFERENCE`). No count column is summed."""
    pair = [c for c in _GROUP if c != "kind"]
    out = []
    differences = kind_difference_gains(gains, value=value)
    for group_key, units in differences.groupby(pair, sort=False):
        fields = dict(zip(pair, group_key, strict=True))
        is_finite = np.isfinite(units[value].to_numpy(dtype=float))
        entry = {**fields, "kind": DIFFERENCE}
        entry |= summarize_units(
            units,
            fields["fit_by"],
            value,
            n_draws=n_draws,
            seed=seed,
            reasons=list(units.loc[~is_finite, WHY_NO_DIFFERENCE]),
            reason_set=(*columns.no_gain_reasons, NO_ROW_OF_A_KIND),
        )
        entry["n_animals_positive"] = _n_animals_positive(units[is_finite], value)
        out.append(entry)
    return out


def day_spread(gains: pd.DataFrame, *, value: str = "gain_per_event") -> pd.DataFrame:
    """The spread of each comparison's gain over the days inside each animal.

    Parameters
    ----------
    gains : pd.DataFrame
        :func:`heldout_gains`; its rows at ``fit_by`` day are read.
    value : str

    Returns
    -------
    pd.DataFrame
        One row per (kind, comparison, animal): the comparison's fields,
        ``n_days`` (with a finite value), ``n_days_without_value``,
        ``n_days_positive``, ``min``, ``median``, ``max``, ``sd``
        (``ddof=1``; NaN with one day) and ``n_events`` (summed over the
        days with a finite value).
    """
    days = gains[gains["fit_by"] == "day"]
    out = []
    for group_key, group in days.groupby([*_GROUP, "animal"], sort=False):
        fields = dict(zip([*_GROUP, "animal"], group_key, strict=True))
        x = group[value].to_numpy(dtype=float)
        is_finite = np.isfinite(x)
        x = x[is_finite]
        out.append(
            {
                **fields,
                "n_days": int(x.size),
                "n_days_without_value": int((~is_finite).sum()),
                "n_days_positive": int((x > 0).sum()),
                "min": float(x.min()) if x.size else np.nan,
                "median": float(np.median(x)) if x.size else np.nan,
                "max": float(x.max()) if x.size else np.nan,
                "sd": float(x.std(ddof=1)) if x.size > 1 else np.nan,
                "n_events": float(group.loc[is_finite, "n_events"].sum()),
            }
        )
    return pd.DataFrame(out)


#: The keys of a run's ``run.json`` that define its fits: the sessions, the
#: kinds, the models, the fit settings, the units of the fit and the
#: response; with each input table's ``sha256`` (``inputs``). The run id, the
#: commit and when the inputs were hashed do not. A held-out stage is read
#: with its run only when the two plans agree on these
#: (``series_run_reader.check_same_fits``, the figures and the rate and mPFC values).
FIT_PLAN = ("sessions", "kinds", "models", "settings", "fit_bys", "response")


def select_terms(
    terms: Sequence[tuple[str, object]], labels: Sequence[str]
) -> tuple[tuple[str, object], ...]:
    """The entries of ``terms`` (each a label and its comparison) whose
    labels are ``labels``, in the order of ``labels``: a figure's subset of a
    full list, declared by label.

    Raises
    ------
    ValueError
        If a label is not one of ``terms``' (a term renamed in the full list
        fails here, not silently).
    """
    by_label = dict(terms)
    missing = [label for label in labels if label not in by_label]
    if missing:
        raise ValueError(f"Not terms of the full list: {missing}")
    return tuple((label, by_label[label]) for label in labels)
