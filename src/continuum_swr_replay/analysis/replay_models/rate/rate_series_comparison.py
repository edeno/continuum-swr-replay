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
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.folds import N_FOLDS
from continuum_swr_replay.analysis.regression.likelihoods import (
    Bernoulli,
    Likelihood,
    Poisson,
)
from continuum_swr_replay.analysis.regression.record import FitRecord, PenaltySet
from continuum_swr_replay.analysis.regression.sessions import PENALTY_RULES, held_from
from continuum_swr_replay.analysis.regression.terms import Design, design_names
from continuum_swr_replay.analysis.regression.units import summarize_units
from continuum_swr_replay.tables.session_keys import (
    SessionKey,
    unit_key,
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
    "COMPARISONS",
    "DROP_ONE",
    "GROUP",
    "HELDOUT_TERMS",
    "LEFT_OUT",
    "BLOCK_VISITS",
    "N_FOLDS",
    "NO_GAIN_KINDS",
    "NO_GAIN_REASONS",
    "PENALTIES",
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


def _own_terms(question: str) -> tuple[str, ...]:
    """The terms of a question's model that no smaller model of the table
    has: its terms less those of every other non-joint model nested in it."""
    spec = MODELS[question]
    nested = [
        m
        for m in MODELS.values()
        if m.name != question and m.layer != "joint" and set(m.terms) < set(spec.terms)
    ]
    covered = {t for m in nested for t in m.terms}
    return tuple(t for t in spec.terms if t not in covered)


def _left_out(question: str) -> tuple[str, ...]:
    """A question's own terms, and every term of the joint model that reads
    all the columns of one of them (no product without its main effect)."""
    return _with_needing(_own_terms(question))


def _with_needing(own: Sequence[str]) -> tuple[str, ...]:
    """The terms ``own`` of the joint model, and every term of the joint
    model that reads all the columns of one of them, in the joint model's
    order."""
    joint = MODELS["joint"].terms
    return tuple(
        t
        for t in joint
        if t in own
        or any(
            TERMS[o].reads and set(TERMS[t].reads) > set(TERMS[o].reads) for o in own
        )
    )


#: Each question -> the terms the joint model leaves out for its adjusted
#: reading: its own terms (those of its model that no smaller model has) and
#: every term that reads all the columns of one of them. So Q-value leaves out
#: ``value`` and ``rew:value`` together, Q-surprise ``rew:value`` only. The
#: uncertainty beside the drift (``Q-uncertainty-drift``) has no own term:
#: its adjusted reading is Q-uncertainty's, in the joint model, where the
#: drift is.
LEFT_OUT: dict[str, tuple[str, ...]] = {
    name: _left_out(name)
    for name, spec in MODELS.items()
    if spec.layer == "question" and _own_terms(name)
}

#: Each question -> the joint model without its terms (:data:`LEFT_OUT`).
#: These models are not in ``visit_rate.MODELS``: they exist for the adjusted
#: reading only.
DROP_ONE: dict[str, SeriesModel] = {
    question: SeriesModel(
        f"joint without {question}",
        "joint",
        f"The joint model without the terms of {question}",
        tuple(t for t in MODELS["joint"].terms if t not in left),
        "joint",
    )
    for question, left in LEFT_OUT.items()
}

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
GROUP: dict[str, SeriesModel] = {
    "alone": SeriesModel(
        f"{vr.BASE} with the slow curves",
        "question",
        _SLOW_QUESTION,
        (*MODELS[vr.BASE].terms, *SLOW_CURVES),
        vr.BASE,
    ),
    "adjusted": SeriesModel(
        "joint without the slow curves",
        "joint",
        "The joint model without the slow curves",
        tuple(t for t in MODELS["joint"].terms if t not in _with_needing(SLOW_CURVES)),
        "joint",
    ),
}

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


class Comparison(NamedTuple):
    """One gain: ``model`` against ``against``.

    Attributes
    ----------
    name : str
    reading : {"step", "alone", "adjusted", "rival", "group"}
    question_model : str
        The name of the model whose question the gain judges: the step's
        model for a step, the question's model for a question alone or
        adjusted, the first model for a rival, the group's model
        (``GROUP["alone"]``) for both forms of the slow curves' group, B3
        for the reward on this visit.
    question : str
        That model's question, in words (``SeriesModel.question``); for a
        rival, the question of the two models together; for the reward on
        this visit, the question of its two terms together.
    model, against : str
        The two models' names. Except for a rival, ``against`` is the
        smaller, and its terms are terms of ``model`` (:func:`heldout_gains`
        checks it); a rival's two models are not nested.
    """

    name: str
    reading: Literal["step", "alone", "adjusted", "rival", "group"]
    question_model: str
    question: str
    model: str
    against: str


def _adjusted(question: str) -> tuple[str, str]:
    """The two models of a question's adjusted gain: the joint model with the
    question's own terms, and the joint model without them (its drop-one
    model). The larger model leaves out the terms that need the question's
    own terms (:data:`LEFT_OUT` less its own terms): it is a drop-one model
    of another question, or the joint model when there are none."""
    own = set(_own_terms(question))
    others = {t for t in LEFT_OUT[question] if t not in own}
    smaller = DROP_ONE[question].name
    if not others:
        return "joint", smaller
    terms = {t for t in MODELS["joint"].terms if t not in others}
    (larger,) = [s.name for s in DROP_ONE.values() if set(s.terms) == terms]
    return larger, smaller


def _comparisons() -> tuple[Comparison, ...]:
    out = []
    for name, spec in MODELS.items():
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
    for name, spec in MODELS.items():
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
    for question in DROP_ONE:
        larger, smaller = _adjusted(question)
        out.append(
            Comparison(
                f"{larger} against {smaller}",
                "adjusted",
                question,
                MODELS[question].question,
                larger,
                smaller,
            )
        )
    first, second = _RIVAL
    out.append(
        Comparison(
            f"{first} against {second}", "rival", first, _RIVAL_QUESTION, first, second
        )
    )
    alone, adjusted = GROUP["alone"], GROUP["adjusted"]
    for larger, smaller in ((alone.name, vr.BASE), ("joint", adjusted.name)):
        out.append(
            Comparison(
                f"{larger} against {smaller}",
                "group",
                alone.name,
                alone.question,
                larger,
                smaller,
            )
        )
    larger, smaller = _REWARD_MODELS
    out.append(
        Comparison(
            f"{larger} against {smaller}",
            "group",
            larger,
            _REWARD_QUESTION,
            larger,
            smaller,
        )
    )
    return tuple(out)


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


# --- The settings and the folds --------------------------------------------------


#: The default block length of the folds, in visits: the lead's decision
#: (2026-11-30, short blocks of 5 visits).
BLOCK_VISITS = 5


PENALTIES: tuple[str, ...] = ("held", "reml")


def _check_penalties(penalties: str) -> None:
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
    penalties : {"held", "reml"}
        ``"held"``: each curve's penalty held at the value the full-data fit
        of the unit's animal chose; ``"reml"``: chosen by REML in each fold,
        started at that value (module docstring).
    """

    n_folds: int = N_FOLDS
    block_visits: int | None = BLOCK_VISITS
    penalties: Literal["held", "reml"] = "held"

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
        _check_penalties(self.penalties)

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
) -> np.ndarray:
    """Each in-visit bin's fold: blocks of consecutive visits of one session,
    the blocks in rotation over the folds.

    The visits in the order of their first bin are cut into blocks of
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
        One session's bins: ``bin_start_s`` and ``well_visit_id``, each
        visit's bins consecutive in time (in any row order).
    n_folds : int
    block_visits : int or None
    offset : int
        The rotation's start (:func:`session_folds`: the session's place).

    Returns
    -------
    np.ndarray of int, shape (n_rows,)
        On the order of ``rows``.

    Raises
    ------
    ValueError
        If two bins start at the same time, or a visit's bins are not
        consecutive in time.
    """
    out = np.empty(len(rows), dtype=np.int64)
    if not len(rows):
        return out
    time = rows["bin_start_s"].to_numpy(dtype=float)
    order = np.argsort(time, kind="stable")
    visit = rows[vr.UNIT].to_numpy()[order]
    if np.any(np.diff(time[order]) <= 0):
        raise ValueError("two bins of the session start at the same time")
    first = np.r_[True, visit[1:] != visit[:-1]]
    if len(pd.unique(visit[first])) != int(first.sum()):
        raise ValueError("a visit's bins are not consecutive in time")
    rank = np.cumsum(first) - 1  # each bin's visit's place in time
    n_visits = int(first.sum())
    if block_visits is None:
        block = rank * n_folds // n_visits
    else:
        block = rank // max(1, min(block_visits, n_visits // n_folds))
    out[order] = (block + offset) % n_folds
    return out


def session_folds(
    cohort: Mapping[SessionKey, CohortRows], heldout: HeldoutSettings
) -> dict[SessionKey, np.ndarray]:
    """Each session's folds (:func:`visit_folds`), the offset of a session
    its place among the cohort's sessions in key order (mod ``n_folds``)."""
    return {
        key: visit_folds(
            cohort[key].rows,
            n_folds=heldout.n_folds,
            block_visits=heldout.block_visits,
            offset=place % heldout.n_folds,
        )
        for place, key in enumerate(sorted(cohort))
    }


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
        if term.term in full.baseline and (not term.is_copy or term.session == session)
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


def _common(rows: pd.DataFrame, specs: Sequence[SeriesModel]) -> np.ndarray:
    """True for a row with every column any of the models reads (less those
    the unit step sets to a neutral value)."""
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


def fold_fit(
    train: Mapping[SessionKey, CohortRows],
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    penalties: Literal["held", "reml"],
    full_fit: VisitRateFit,
) -> VisitRateFit:
    """One model's fit of one fold's training rows (one animal's sessions).

    ``"held"``: at the animal, each curve held at the value ``full_fit``'s
    record of the animal chose (``sessions.held_from``); at a day,
    the days hold ``full_fit``'s values (``fit_visit_rate``'s ``animal_fit``).
    ``"reml"``: at the animal, REML on the training rows, each search started
    at ``full_fit``'s values; at a day, the animal is fitted so on the
    training rows and its days hold its values.

    The score reads a fold fit's coefficients, status, penalties and terms
    left out, never its collinearity: the fit is made without it
    (``collinearity=False``; each term's entry says it was not computed).

    Parameters
    ----------
    train : mapping of (animal, session_date, epoch) to CohortRows
        The training rows of one animal's sessions (each with rows); a
        ``visit_rate.PreparedCohort`` shares its design cache with the fold's
        other fits.
    spec : SeriesModel
    kind : str
    settings : VisitRateSettings
        Its ``fit_by`` is the unit.
    penalties : {"held", "reml"}
    full_fit : VisitRateFit
        The model's fit at the animal on all the rows (``settings`` with
        ``fit_by="animal"``).

    Raises
    ------
    ValueError
        If ``penalties`` is not ``"held"`` or ``"reml"``, or ``full_fit`` is
        of another model, kind or settings.
    """
    _check_penalties(penalties)
    _check_full_fit(full_fit, spec, kind, settings)
    (animal,) = {key[0] for key in train}
    (record,) = [r for r in full_fit.records if r.animal == animal]
    curves = vr.curve_terms(vr.model_terms(spec, settings))
    chosen, _ = held_from(record, curves)
    user = dict(settings.held_log_penalties or {})
    chosen = {c: v for c, v in chosen.items() if c not in user}
    if (
        penalties == "held"
        and PENALTY_RULES[settings.fit_by] == PenaltySet.HELD_FROM_ANIMAL
    ):
        return vr.fit_visit_rate(
            train,
            model=spec,
            kind=kind,
            settings=settings,
            animal_fit=full_fit,
            collinearity=False,
        )
    if penalties == "held":
        fold_settings = replace(settings, held_log_penalties={**chosen, **user})
    else:
        fold_settings = replace(settings, start_log_penalties=chosen)
    return vr.fit_visit_rate(
        train, model=spec, kind=kind, settings=fold_settings, collinearity=False
    )


def fold_rows(
    cohort: Mapping[SessionKey, CohortRows],
    folds: Mapping[SessionKey, np.ndarray],
    common: Mapping[SessionKey, np.ndarray],
    fold: int,
    keys: Sequence[SessionKey],
) -> tuple[dict, dict, dict]:
    """One fold's training and held-out rows of the sessions ``keys``.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
    folds : mapping of the same keys to np.ndarray of int, shape (n_rows,)
        :func:`session_folds`.
    common : mapping of the same keys to np.ndarray of bool, shape (n_rows,)
        The rows every compared model reads (:func:`_common`).
    fold : int
    keys : sequence of (animal, session_date, epoch)

    Returns
    -------
    train : dict of key to CohortRows
        The rows not in ``fold`` and in ``common``; a session without such a
        row is not in it. Its ``counts`` are those of these rows
        (``bins_fold_training``, ``events_fold_training``), not the
        session's cohort step counts, which describe all its rows.
    held : dict of key to pd.DataFrame
        The rows in ``fold`` and in ``common``, of every session of ``keys``.
    dropped : dict of key to dict
        ``n_bins_not_common`` and ``n_train_bins_not_common``.

    Raises
    ------
    ValueError
        If a session has ``design_rows`` (the rows of the kind given an
        event): the design's constants would come from all the session's
        bins, the held-out bins too. The held-out score of that model is not
        built.
    """
    train, held, dropped = {}, {}, {}
    for key in keys:
        if cohort[key].design_rows is not None:
            raise ValueError(
                f"session {'/'.join(key)}: rows with design_rows "
                f"({cohort[key].kind!r}) have no held-out score: the design's "
                "constants would come from the held-out bins too"
            )
        in_fold = folds[key] == fold
        rows = cohort[key].rows
        if (~in_fold & common[key]).any():
            subset = rows.loc[~in_fold & common[key]].reset_index(drop=True)
            train[key] = replace(
                cohort[key],
                rows=subset,
                counts={
                    "bins_fold_training": len(subset),
                    "events_fold_training": int(subset[vr.RESPONSE].sum()),
                },
            )
        held[key] = rows.loc[in_fold & common[key]].reset_index(drop=True)
        dropped[key] = {
            "n_bins_not_common": int((in_fold & ~common[key]).sum()),
            "n_train_bins_not_common": int((~in_fold & ~common[key]).sum()),
        }
    return train, held, dropped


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
    fold.

    The folds are :func:`session_folds`. For each animal and fold ``k``: the
    training rows are each of the animal's sessions' rows not in fold ``k``,
    the held-out rows those in it, both restricted to the rows every model of
    ``models`` reads (:func:`_common`); each model is fitted on the training
    rows at ``settings.fit_by`` (:func:`fold_fit`, every model of a fold on one
    design cache, ``visit_rate.prepare_cohort``) and each unit's fit scores
    its sessions' held-out rows (:func:`heldout_rows`, :func:`score_rows`). A
    session with no training row in the fold is left out of the fold's fit;
    its held-out rows are not scored, with the reason.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of the kind (``visit_rate.cohort_rows``).
    models : sequence of str or SeriesModel
        Models of the series, drop-one models (:data:`DROP_ONE`) or test
        models (``visit_rate.on_b4``).
    kind : {"SWR", "No SWR"}
    settings : VisitRateSettings
        The fit's settings; ``fit_by`` is the unit (an animal or a day).
    heldout : HeldoutSettings, optional
        None: ``HeldoutSettings()``.
    full_fits : mapping of str to VisitRateFit, optional
        Each model's fit at the animal on all the rows (``settings`` with
        ``fit_by="animal"``), by model name: the penalties held, or the start
        of each fold's search. None fits them here.

    Returns
    -------
    pd.DataFrame
        One row per (model, unit, session, fold): ``fit_by``, ``kind``,
        ``unit`` (the unit's key joined by ``/``), ``animal``,
        ``session_date``, ``epoch`` (the session), ``fold``, ``model``,
        ``model_terms`` (the model's term keys, a JSON list), ``n_folds``,
        ``block_visits`` (-1 for one part per fold), ``penalties``,
        ``fold_status`` (the unit's training fit; empty without one),
        ``terms_left_out`` (the model's terms that the unit's training fit
        does not have, with why: a JSON object, :func:`terms_left_out`;
        ``{}`` without a fit), ``n_curves_reml_in_unit_fit`` (the curves whose penalty
        REML chose in the unit's own fold fit; at a day 0 under both settings,
        as a day holds its animal's), ``scored``, ``reason``,
        ``log_likelihood`` (nats, summed over the held-out rows; NaN when not
        scored), ``n_bins``, ``n_events``, ``at_risk_s``, ``n_visits`` (of
        the held-out rows), ``n_bins_not_common`` and
        ``n_train_bins_not_common`` (the session's held-out and training rows
        of the fold that a model of ``models`` cannot read: neither scored nor
        trained on by any).
    """
    heldout = heldout or HeldoutSettings()
    specs = [_spec(m) for m in models]
    folds = session_folds(cohort, heldout)
    common = {key: _common(c.rows, specs) for key, c in cohort.items()}
    if full_fits is None:
        animal_settings = replace(settings, fit_by="animal")
        full_fits = {
            spec.name: vr.fit_visit_rate(
                cohort, model=spec, kind=kind, settings=animal_settings
            )
            for spec in specs
        }
    animals: dict[str, list[SessionKey]] = {}
    for key in cohort:
        animals.setdefault(key[0], []).append(key)
    out = []
    for keys in animals.values():
        for k in range(heldout.n_folds):
            train, held, dropped = fold_rows(cohort, folds, common, k, keys)
            # one design cache for the fold's models, dropped with the fold
            train = vr.prepare_cohort(train)
            for spec in specs:
                fit = (
                    fold_fit(
                        train,
                        spec,
                        kind,
                        settings,
                        heldout.penalties,
                        full_fits[spec.name],
                    )
                    if train
                    else None
                )
                out += _scores_of_fit(
                    fit, spec, kind, settings, held, dropped, k, heldout
                )
    return pd.DataFrame(out)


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


def _scores_of_fit(
    fit: VisitRateFit | None,
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    held: Mapping[SessionKey, pd.DataFrame],
    dropped: Mapping[SessionKey, dict],
    fold: int,
    heldout: HeldoutSettings,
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
                {} if record is None else terms_left_out(fit, record)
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
        if not len(rows):
            scores, reason = None, "no held-out rows"
        elif record is None:
            scores, reason = None, "the unit has no training rows in the fold"
        elif fit.design_of(record) is None:
            scores, reason = None, f"fit not made: {record.no_fit}"
        else:
            scores, reason = score_rows(
                fit.design_of(record),
                record,
                heldout_rows(rows, spec, fit.settings, record),
                key,
                Poisson(),
                vr.RESPONSE,
            )
        entry |= {
            "scored": scores is not None,
            "reason": reason,
            "log_likelihood": np.nan if scores is None else float(scores.sum()),
            **_counts(rows),
        }
        out.append(entry)
    return out


# --- The gains -------------------------------------------------------------------

_SETTINGS = ["n_folds", "block_visits", "penalties"]
_UNIT = ["fit_by", "kind", "unit", *_SETTINGS]
_SESSION_FOLD = [*_UNIT, "animal", "session_date", "epoch", "fold"]
_COUNTED = ["n_bins", "n_events", "at_risk_s", "n_visits"]


def _unit_parts(unit: str) -> dict[str, str]:
    """The unit's key in the session columns, ``""`` for the parts the unit
    does not have."""
    parts = unit.split("/")
    columns = ("animal", "session_date", "epoch")
    return {c: parts[i] if i < len(parts) else "" for i, c in enumerate(columns)}


#: Why a session-fold has no gain, by kind (the start of each reason in
#: ``why_no_gain``; the order in which a unit's reasons are listed).
NOT_SCORED = "not scored"
TERM_NOT_FITTED = "own term not in the fit"
SHARED_TERM_DIFFERS = "shared term in one fit only"
NO_GAIN_KINDS: tuple[str, ...] = (NOT_SCORED, TERM_NOT_FITTED, SHARED_TERM_DIFFERS)
#: Why a unit has a gain without a finite value per event although it has
#: one in nats: no held-out event; or why the value is not finite otherwise.
NO_HELD_OUT_EVENT = "no held-out event"
GAIN_NOT_FINITE = "value not finite"
#: Why a unit has no gain in :func:`gain_summary`, in order: the first kind
#: of its ``why_no_gain`` (:data:`NO_GAIN_KINDS`), else no held-out event,
#: else a value not finite. Each has a count column
#: (``units.without_value_column``).
NO_GAIN_REASONS: tuple[str, ...] = (*NO_GAIN_KINDS, NO_HELD_OUT_EVENT, GAIN_NOT_FINITE)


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
) -> str:
    """Why one session-fold has no gain (empty when it has one): one of the
    models not scored there; an own term of the comparison not in the larger
    model's fit (for a rival, an own term of either model not in its fit,
    ``own_against`` the second model's, the reason naming the model); a term
    of both models in one model's fit only."""
    for side, suffix in ((model, ""), (against, "_against")):
        if not row[f"scored{suffix}"]:
            return f"{NOT_SCORED}: {side}: {row[f'reason{suffix}']}"
    left = json.loads(row["terms_left_out"])
    left_against = json.loads(row["terms_left_out_against"])
    for side, keys, side_left in (
        (model, own, left),
        (against, own_against, left_against),
    ):
        for key in keys:
            if key in side_left:
                where = f" not in the fit of {side}" if rival else ""
                return f"{TERM_NOT_FITTED}: {key}{where}: {side_left[key]}"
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
            return f"{SHARED_TERM_DIFFERS}: {key} not in the fit of {side}: {why}"
    return ""


def heldout_gains(
    scores: pd.DataFrame, comparisons: Sequence[Comparison] = COMPARISONS
) -> pd.DataFrame:
    """Each comparison's held-out gain in each unit.

    A gain is the gain of the comparison's own terms (the terms of ``model``
    that ``against`` does not have). A session-fold has a gain when both
    models are scored there, the larger model's training fit has every own
    term (:func:`terms_left_out`), and each term of the smaller model is in
    both fits or in neither. For a rival (two models not nested) each
    model's own terms are those the other does not have: a session-fold has
    a value when both models are scored there, each model's training fit
    has every one of its own terms, and each term of both models is in both
    fits or in neither. Otherwise it has no gain, not a gain of 0, and
    its reason is counted. A unit's gain is summed over its session-folds
    with a gain; the counts of the others are beside it, by reason.

    Parameters
    ----------
    scores : pd.DataFrame
        :func:`heldout_scores`, with both models of each comparison.
    comparisons : sequence of Comparison

    Returns
    -------
    pd.DataFrame
        One row per (comparison, fit_by, kind, unit, fold settings): the
        comparison's fields, ``n_folds``, ``block_visits``, ``penalties``, the
        unit's key (``animal``, ``session_date``, ``epoch``; ``""`` for the
        parts the unit does not have), ``gain_nats`` (the model's held-out
        log likelihood less ``against``'s, summed over the session-folds
        with a gain; NaN without one), ``n_events``, ``at_risk_s``,
        ``n_bins``, ``n_visits`` (of those session-folds),
        ``gain_per_event`` (``gain_nats / n_events``, NaN without an event),
        ``log_likelihood`` and ``log_likelihood_against``,
        ``n_session_folds``, ``n_session_folds_scored`` (scored in both
        models), ``n_session_folds_with_gain``,
        ``n_session_folds_without_gain``, ``why_no_gain_by_session_fold``
        (a JSON object: each reason of a session-fold without a gain -> the
        number of such session-folds), ``why_no_gain`` (empty when the unit
        has a gain; else the kinds of the reasons of its session-folds,
        :data:`NO_GAIN_KINDS`, joined by ``"; "``), ``n_bins_not_common``
        and ``n_train_bins_not_common`` (summed over all the unit's
        session-folds, :func:`heldout_scores`).

    Raises
    ------
    ValueError
        If a comparison's model is not in ``scores``, the terms of
        ``against`` are not terms of ``model`` (except for a rival), or the
        two models' held-out rows differ in a session-fold.
    """
    out = []
    for comparison in comparisons:
        parts, terms = {}, {}
        for side in (comparison.model, comparison.against):
            part = scores[scores["model"] == side]
            if part.empty:
                raise ValueError(f"no scores of the model {side!r}")
            parts[side], terms[side] = part, _model_terms(part, side)
        if comparison.reading == "rival":
            shared = [
                t for t in terms[comparison.against] if t in terms[comparison.model]
            ]
        else:
            shared = terms[comparison.against]
            if not set(shared) <= set(terms[comparison.model]):
                raise ValueError(
                    f"{comparison.name}: the terms of {comparison.against} are not "
                    f"all terms of {comparison.model}"
                )
        own = [t for t in terms[comparison.model] if t not in shared]
        own_against = [t for t in terms[comparison.against] if t not in shared]
        joined = parts[comparison.model].merge(
            parts[comparison.against],
            on=_SESSION_FOLD,
            suffixes=("", "_against"),
            validate="one_to_one",
        )
        for column in _COUNTED:
            if not np.allclose(joined[column], joined[f"{column}_against"]):
                raise ValueError(
                    f"{comparison.name}: the models' held-out rows differ ({column})"
                )
        joined["why_no_gain"] = [
            _why_no_gain(
                row,
                comparison.model,
                comparison.against,
                own,
                shared,
                own_against,
                rival=comparison.reading == "rival",
            )
            for _, row in joined.iterrows()
        ]
        for unit_fields, group in joined.groupby(_UNIT, sort=False):
            fields = dict(zip(_UNIT, unit_fields, strict=True))
            both = group[group["why_no_gain"] == ""]
            without = group.loc[group["why_no_gain"] != "", "why_no_gain"]
            ll = float(both["log_likelihood"].sum())
            ll_against = float(both["log_likelihood_against"].sum())
            n_events = float(both["n_events"].sum())
            gain = ll - ll_against if len(both) else np.nan
            kinds = [k for k in NO_GAIN_KINDS if without.str.startswith(k).any()]
            out.append(
                {
                    "comparison": comparison.name,
                    "reading": comparison.reading,
                    "question_model": comparison.question_model,
                    "question": comparison.question,
                    "model": comparison.model,
                    "against": comparison.against,
                    **{c: fields[c] for c in _UNIT if c != "unit"},
                    **_unit_parts(fields["unit"]),
                    "gain_nats": gain,
                    "gain_per_event": gain / n_events if n_events > 0 else np.nan,
                    "n_events": n_events,
                    "at_risk_s": float(both["at_risk_s"].sum()),
                    "n_bins": int(both["n_bins"].sum()),
                    "n_visits": int(both["n_visits"].sum()),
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
                    "n_bins_not_common": int(group["n_bins_not_common"].sum()),
                    "n_train_bins_not_common": int(
                        group["n_train_bins_not_common"].sum()
                    ),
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
    value : str
        The column summarized (nats per held-out event by default).
    n_draws, seed : int
        The bootstrap's at a day (``regression.units.unit_summary``).

    Returns
    -------
    pd.DataFrame
        One row per (fit_by, kind, comparison): the comparison's fields,
        ``units.summarize_units``' entries (``unit_summary``'s: the mean
        over the animals with the project's interval, every entry NaN and
        the counts 0 when no unit has a value; ``n_units_without_value``,
        the units without a finite value, not in the counts; and the same
        units for each reason of :data:`NO_GAIN_REASONS`, a column each,
        ``n_without_value_<reason>``), ``n_animals_positive`` (the animals
        whose value is above zero: at a day, the mean of its days' values),
        the counts summed over the units with a finite value (``n_events``,
        ``at_risk_s``, ``n_visits``), ``n_units_part_of_session_folds`` (the units with a finite value
        from only a part of their session-folds), and summed over all the
        units: ``n_session_folds``, ``n_session_folds_with_gain``,
        ``n_session_folds_without_gain``, ``n_bins_not_common``,
        ``n_train_bins_not_common``. Every unit with a finite value enters;
        no threshold is applied.
    """
    out = []
    for group_key, group in gains.groupby(_GROUP, sort=False):
        fields = dict(zip(_GROUP, group_key, strict=True))
        fit_by = fields["fit_by"]
        is_finite = np.isfinite(group[value].to_numpy(dtype=float))
        finite = group[is_finite]
        reasons = [
            row.why_no_gain.split("; ")[0]
            or (NO_HELD_OUT_EVENT if row.n_events == 0 else GAIN_NOT_FINITE)
            for row in group[~is_finite].itertuples()
        ]
        entry = {
            **fields,
            "n_events": float(finite["n_events"].sum()),
            "at_risk_s": float(finite["at_risk_s"].sum()),
            "n_visits": int(finite["n_visits"].sum()),
            "n_units_part_of_session_folds": int(
                (finite["n_session_folds_without_gain"] > 0).sum()
            ),
            **{
                c: int(group[c].sum())
                for c in (
                    "n_session_folds",
                    "n_session_folds_with_gain",
                    "n_session_folds_without_gain",
                    "n_bins_not_common",
                    "n_train_bins_not_common",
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
            reason_set=NO_GAIN_REASONS,
        )
        per_animal = finite.groupby("animal")[value].mean()
        entry["n_animals_positive"] = int((per_animal > 0).sum())
        out.append(entry)
    return pd.DataFrame(out)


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
