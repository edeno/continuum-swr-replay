"""The held-out log likelihood of the models of the rate series, and the gains.

Each model of the series (``visit_rate.MODELS``) and each drop-one model of
the joint model (:data:`DROP_ONE`) is fitted again on the training folds of
each unit of the fit (``VisitRateSettings.fit_by``: an animal or a recording
day) and kind, and scored on the held-out fold. From the scores come the
gains a reader needs to judge each term (:data:`COMPARISONS`):

- ``step``: each step of the base against the step before (B1 against B0, ...,
  B6 against B5);
- ``alone``: each question's model against its parent (the base B6; the
  uncertainty beside the drift against the drift's model);
- ``adjusted``: the joint model against the joint model without that
  question's terms (:data:`LEFT_OUT`).

The folds (:func:`visit_folds`): blocks of whole well visits inside each
session, by the project's fold rule (``regression.folds.trial_folds``, each
visit one group, no visit cut into pieces; balanced by the visit's well when
the port experiences are given). A whole visit is in one fold, and every
session has rows in every training set (when it has two visits or more), so
each session's baseline is fitted on its training visits and scores its
held-out visits.

Two rules make the held-out rows independent of the training rows' order in
time:

- The event history counts the past events of the same visit only
  (``event_history``), so no history crosses a fold boundary. A held-out
  bin's history is its true past events, as in the full fit.
- The outcomes of the earlier visits (the reward-history curve) are observed
  covariates and are used as they are, also when the earlier visit is in
  another fold.

Each training fit is the fit of the series (``visit_rate.fit_visit_rate``):
the model's own rows, its design built on the training rows of the unit,
the same weak penalty and the same rules. The constants of the design (the
centering of each curve, the SD by which a slope is scaled, the basis
constraints) and of the unit step (the neutral value of a missing visit
covariate, the centering constant of ``rew:value``) come from the TRAINING
rows and are applied unchanged to the held-out rows (:func:`heldout_rows`,
:func:`score_rows`).

The penalties of the curves in a training fit (the author's choice of the
coordinator of the work, a setting, :class:`HeldoutSettings`): ``"held"``
holds each at the value the full-data fit of the unit's animal chose (the
rule of a day's fit, ``visit_rate.PENALTY_RULES``), so a fold fit is one
penalized fit, not a REML search; the full-data fit has seen the held-out
rows, so the stiffness is not held out. ``"reml"`` chooses them in each fold
(at the animal by REML on the training rows; at a day held from the animal's
fit on the training rows).

The score (:func:`pointwise_log_likelihood`): the log likelihood of each
held-out bin, Poisson with the exposure offset (the full probability, with
``-log y!``), summed. All the models are scored on the same held-out rows:
the rows with every column any of the compared models reads
(``visit_rate.model_reads``, less the covariates the unit step sets to a
neutral value); the held-out rows that one of the models could not read are
counted (``n_bins_not_common``). A gain (:func:`heldout_gains`) is summed over
the session-folds scored in both models and given in nats and in nats per
held-out event, with the counts (held-out events, at-risk seconds, bins,
visits). No unit is left out for its counts: every unit gets its value.

Over units (:func:`gain_summary`): the mean over the animals with the
project's interval (``regression.units.unit_summary`` at the unit) and the
number of animals with a positive gain; :func:`day_spread` gives the spread
over the days inside each animal.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from scipy.special import gammaln

from continuum_swr_replay.analysis.regression.folds import (
    N_FOLDS,
    trial_folds,
    trial_segments,
)
from continuum_swr_replay.analysis.regression.likelihoods import Likelihood, Poisson
from continuum_swr_replay.analysis.regression.newton import CONVERGED
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.terms import Design
from continuum_swr_replay.analysis.regression.units import unit_summary
from continuum_swr_replay.tables.session_keys import (
    SessionKey,
    fit_by_columns,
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
    "LEFT_OUT",
    "N_FOLDS",
    "Comparison",
    "HeldoutSettings",
    "compared_models",
    "day_spread",
    "gain_summary",
    "heldout_gains",
    "heldout_rows",
    "heldout_scores",
    "pointwise_log_likelihood",
    "score_rows",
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
    own = _own_terms(question)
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


class Comparison(NamedTuple):
    """One gain: ``model`` against ``against``.

    Attributes
    ----------
    name : str
    reading : {"step", "alone", "adjusted"}
    question : str
        The question the gain judges (a model's question for a step or a
        question alone; the question's model name for an adjusted gain).
    model, against : str
        The two models' names; ``against`` is the smaller.
    """

    name: str
    reading: Literal["step", "alone", "adjusted"]
    question: str
    model: str
    against: str


def _comparisons() -> tuple[Comparison, ...]:
    out = []
    for name, spec in MODELS.items():
        if spec.layer == "base" and spec.parent is not None:
            out.append(
                Comparison(
                    f"{name} against {spec.parent}",
                    "step",
                    spec.question,
                    name,
                    spec.parent,
                )
            )
    for name, spec in MODELS.items():
        if spec.layer == "question":
            out.append(
                Comparison(
                    f"{name} against {spec.parent}", "alone", name, name, spec.parent
                )
            )
    for question, spec in DROP_ONE.items():
        out.append(
            Comparison(
                f"joint against {spec.name}", "adjusted", question, "joint", spec.name
            )
        )
    return tuple(out)


#: Every gain the series reports, in the order of the layers.
COMPARISONS: tuple[Comparison, ...] = _comparisons()


def compared_models() -> tuple[SeriesModel, ...]:
    """Every model a gain of :data:`COMPARISONS` reads: the models of the
    table and the drop-one models."""
    return (*MODELS.values(), *DROP_ONE.values())


def _spec(model: str | SeriesModel) -> SeriesModel:
    if isinstance(model, SeriesModel):
        return model
    if model in MODELS:
        return MODELS[model]
    drop = {s.name: s for s in DROP_ONE.values()}
    if model in drop:
        return drop[model]
    raise ValueError(f"not a model of the series or a drop-one model: {model!r}")


# --- The settings and the folds --------------------------------------------------


@dataclass(frozen=True)
class HeldoutSettings:
    """The settings of the held-out comparison (the author's choices of the
    coordinator of the work).

    Attributes
    ----------
    n_folds : int
        Folds per session (:data:`N_FOLDS`, 5).
    penalties : {"held", "reml"}
        ``"held"``: each curve's penalty held at the value the full-data fit
        of the unit's animal chose; ``"reml"``: chosen in each fold (module
        docstring).
    """

    n_folds: int = N_FOLDS
    penalties: Literal["held", "reml"] = "held"

    def __post_init__(self) -> None:
        if self.n_folds < 2:
            raise ValueError(f"n_folds must be at least 2: {self.n_folds}")
        if self.penalties not in ("held", "reml"):
            raise ValueError(f"penalties must be 'held' or 'reml': {self.penalties!r}")


def visit_folds(
    rows: pd.DataFrame,
    *,
    n_folds: int = N_FOLDS,
    port_experiences: pd.DataFrame | None = None,
) -> np.ndarray:
    """Each in-visit bin's fold: blocks of whole visits inside one session.

    The project's fold rule (``regression.folds.trial_folds``) with each visit
    one segment and one group (no visit cut into pieces), its class the
    visit's well (``port`` of ``port_experiences``) or one class for all. A
    session with fewer visits than ``n_folds`` has each visit in a fold of its
    own (folds ``0 .. n_visits - 1``).

    Parameters
    ----------
    rows : pd.DataFrame
        One session's bins: ``bin_start_s`` (strictly increasing once sorted)
        and ``well_visit_id``, each visit's bins consecutive in time.
    n_folds : int
    port_experiences : pd.DataFrame, optional
        The session's port experiences (``experience_id``, ``port``).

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
    time = time[order]
    visit = rows[vr.UNIT].to_numpy()[order]
    if np.any(np.diff(time) <= 0):
        raise ValueError("two bins of the session start at the same time")
    first = np.r_[True, visit[1:] != visit[:-1]]
    visits = visit[first]
    if len(pd.unique(visits)) != visits.size:
        raise ValueError("a visit's bins are not consecutive in time")
    starts = time[first]
    if port_experiences is None:
        classes = np.zeros(visits.size, dtype=np.int64)
    else:
        port = port_experiences.set_index("experience_id")["port"]
        classes = port.reindex(visits).to_numpy(dtype=np.int64)
    if visits.size >= n_folds:
        folds = trial_folds(time, starts, classes, n_folds, max_segment_s=None)
    else:
        folds = trial_segments(time, starts)
    out[order] = folds
    return out


# --- The score -------------------------------------------------------------------


def pointwise_log_likelihood(
    lik: Likelihood,
    y: np.ndarray,
    eta: np.ndarray,
    offset: np.ndarray | None = None,
) -> np.ndarray:
    """Each row's log likelihood under a diagonal family, the full
    probability (with its constant).

    Parameters
    ----------
    lik : Likelihood
        ``Poisson`` (log link, ``offset`` the log exposure) or ``Bernoulli``
        (logit link).
    y, eta : np.ndarray, shape (n_rows,)
        The response and the linear predictor.
    offset : np.ndarray, shape (n_rows,), optional
        Added to ``eta`` (the Poisson's log exposure).

    Returns
    -------
    np.ndarray, shape (n_rows,)
        Poisson: ``y log mu - mu - log y!``, ``mu = exp(eta + offset)``.
        Bernoulli: ``y eta - log(1 + exp(eta))``.

    Raises
    ------
    ValueError
        For another family.
    """
    y = np.asarray(y, dtype=float)
    eta = np.asarray(eta, dtype=float)
    if lik.name == "poisson":
        log_mu = eta + (0.0 if offset is None else np.asarray(offset, dtype=float))
        return y * log_mu - np.exp(log_mu) - gammaln(y + 1.0)
    if lik.name == "bernoulli":
        return y * eta - np.logaddexp(0.0, eta)
    raise ValueError(f"no pointwise log likelihood for the family {lik.name!r}")


def _record_keys(record: FitRecord) -> list[SessionKey]:
    return [(e["animal"], e["session_date"], e["epoch"]) for e in record.sessions]


def score_rows(
    design: Design,
    record: FitRecord,
    rows: pd.DataFrame,
    session: SessionKey,
    lik: Likelihood,
    response: str,
) -> tuple[np.ndarray | None, str]:
    """Each held-out row's log likelihood under one unit's fit.

    The design is the one built on the unit's training rows (so its
    centering, scales and constraints are the training rows'), with each
    baseline copied for the fit's sessions; the row's session's baseline and
    the fit's other coefficients give the linear predictor. A coefficient the
    fit left out (NaN) adds nothing: the fit has no such term.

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
        A diagonal family (:func:`pointwise_log_likelihood`).
    response : str

    Returns
    -------
    scores : np.ndarray of shape (n_rows,), or None
        None when the rows cannot be scored.
    reason : str
        Empty, or why not: the fit's status or ``no_fit``, the session not in
        the fit, no baseline of the session in the fit, or a missing value.
    """
    if record.no_fit or record.status != CONVERGED:
        return None, f"fit {record.status}" + (
            f": {record.no_fit}" if record.no_fit else ""
        )
    keys = _record_keys(record)
    if tuple(session) not in keys:
        return None, "session not in the fit"
    full = design.for_sessions(keys)
    if tuple(full.coef_names) != tuple(record.coef_names):
        raise ValueError("the design's coefficients are not the record's")
    place = keys.index(tuple(session))
    built = full.build(rows, np.full(len(rows), place))
    if built.missing.any():
        return None, "missing value"
    beta = np.asarray(record.coef, dtype=float)
    baseline = [
        j
        for j, term in enumerate(full.column_terms)
        if term.term in full.baseline
        and (not term.is_copy or term.session == tuple(session))
    ]
    if not np.isfinite(beta[baseline]).all():
        return None, "no baseline of the session in the fit"
    eta = built.X @ np.where(np.isfinite(beta), beta, 0.0)
    y = rows[response].to_numpy(dtype=float)
    return pointwise_log_likelihood(lik, y, eta, built.offset), ""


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


def _fold_fit(
    train: Mapping[SessionKey, CohortRows],
    spec: SeriesModel,
    kind: str,
    settings: VisitRateSettings,
    penalties: str,
    full_fit: VisitRateFit | None,
) -> VisitRateFit:
    """One model's fit of one fold's training rows (one animal's sessions)."""
    if penalties == "reml":
        return vr.fit_visit_rate(train, model=spec, kind=kind, settings=settings)
    if settings.fit_by != "animal":
        return vr.fit_visit_rate(
            train, model=spec, kind=kind, settings=settings, animal_fit=full_fit
        )
    (animal,) = {key[0] for key in train}
    (record,) = [r for r in full_fit.records if r.animal == animal]
    curves = vr.curve_terms(vr.model_terms(spec, settings))
    held, _ = vr._held_from(record, curves)
    held = {**held, **dict(settings.held_log_penalties or {})}
    return vr.fit_visit_rate(
        train,
        model=spec,
        kind=kind,
        settings=replace(settings, held_log_penalties=held),
    )


def heldout_scores(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    models: Sequence[str | SeriesModel],
    kind: str,
    settings: VisitRateSettings,
    folds: Mapping[SessionKey, np.ndarray],
    heldout: HeldoutSettings | None = None,
    full_fits: Mapping[str, VisitRateFit] | None = None,
) -> pd.DataFrame:
    """The held-out log likelihood of each model in each unit, session and
    fold.

    For each animal and fold ``k``: the training rows are each of the
    animal's sessions' rows not in fold ``k``, the held-out rows those in it
    that every model of ``models`` reads (:func:`_common`); each model is
    fitted on the training rows at ``settings.fit_by``
    (``visit_rate.fit_visit_rate``, penalties by ``heldout.penalties``) and
    each unit's fit scores its sessions' held-out rows (:func:`heldout_rows`,
    :func:`score_rows`).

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
    folds : mapping of (animal, session_date, epoch) to np.ndarray of int
        Each session's folds, on the order of its cohort rows
        (:func:`visit_folds`), ``0 .. heldout.n_folds - 1``.
    heldout : HeldoutSettings, optional
        None: ``HeldoutSettings()``.
    full_fits : mapping of str to VisitRateFit, optional
        With ``penalties="held"``: each model's fit at the animal on all the
        rows (``settings`` with ``fit_by="animal"``), by model name; None
        fits them here. Not read with ``"reml"``.

    Returns
    -------
    pd.DataFrame
        One row per (model, unit, session, fold): ``fit_by``, ``kind``,
        ``unit`` (the unit's key joined by ``/``), ``animal``,
        ``session_date``, ``epoch`` (the session), ``fold``, ``model``,
        ``penalties``, ``fold_status`` (the unit's training fit),
        ``n_curves_chosen_in_fold`` (curves whose penalty REML chose in the
        fold), ``scored``, ``reason``, ``log_likelihood`` (nats, summed over
        the held-out rows; NaN when not scored), ``n_bins``, ``n_events``,
        ``at_risk_s``, ``n_visits`` (of the held-out rows scored) and
        ``n_bins_not_common`` (held-out rows of the session and fold that a
        model of ``models`` cannot read, not scored by any).

    Raises
    ------
    ValueError
        If a session's folds do not match its rows, or a fold is outside
        ``0 .. n_folds - 1``.
    """
    heldout = heldout or HeldoutSettings()
    specs = [_spec(m) for m in models]
    for key, c in cohort.items():
        fold = np.asarray(folds[key])
        if fold.shape != (len(c.rows),):
            raise ValueError(f"session {'/'.join(key)}: folds do not match its rows")
        if len(fold) and (fold.min() < 0 or fold.max() >= heldout.n_folds):
            raise ValueError(f"session {'/'.join(key)}: a fold out of range")
    common = {key: _common(c.rows, specs) for key, c in cohort.items()}
    if heldout.penalties == "held" and full_fits is None:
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
            train = {
                key: replace(
                    cohort[key],
                    rows=cohort[key].rows.loc[folds[key] != k].reset_index(drop=True),
                )
                for key in keys
            }
            held = {
                key: cohort[key]
                .rows.loc[(folds[key] == k) & common[key]]
                .reset_index(drop=True)
                for key in keys
            }
            not_common = {
                key: int(((folds[key] == k) & ~common[key]).sum()) for key in keys
            }
            for spec in specs:
                fit = _fold_fit(
                    train,
                    spec,
                    kind,
                    settings,
                    heldout.penalties,
                    None if full_fits is None else full_fits[spec.name],
                )
                out += _scores_of_fit(fit, spec, held, not_common, k, heldout)
    return pd.DataFrame(out)


def _scores_of_fit(
    fit: VisitRateFit,
    spec: SeriesModel,
    held: Mapping[SessionKey, pd.DataFrame],
    not_common: Mapping[SessionKey, int],
    fold: int,
    heldout: HeldoutSettings,
) -> list[dict]:
    out = []
    by_unit = {r.unit_key: r for r in fit.records}
    for key, rows in held.items():
        record = by_unit[unit_key(key, fit.settings.fit_by)]
        design = fit.design_of(record)
        entry = {
            "fit_by": fit.settings.fit_by,
            "kind": fit.kind,
            "unit": "/".join(record.unit_key),
            "animal": key[0],
            "session_date": key[1],
            "epoch": key[2],
            "fold": fold,
            "model": spec.name,
            "penalties": heldout.penalties,
            "fold_status": record.status,
            "n_curves_chosen_in_fold": sum(
                1 for v in record.log_penalty.values() if v.get("set") == "reml"
            ),
            "n_bins_not_common": not_common[key],
        }
        if not len(rows):
            scores, reason = None, "no held-out rows"
        elif design is None:
            scores, reason = None, f"fit not made: {record.no_fit}"
        else:
            scores, reason = score_rows(
                design,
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

_SESSION_FOLD = ["fit_by", "kind", "unit", "animal", "session_date", "epoch", "fold"]
_COUNTED = ["n_bins", "n_events", "at_risk_s", "n_visits"]


def _unit_parts(unit: str, fit_by: str) -> dict[str, str]:
    """The unit's key in the session columns, ``""`` for the parts the unit
    does not have."""
    parts = unit.split("/")
    columns = ("animal", "session_date", "epoch")
    return {c: parts[i] if i < len(parts) else "" for i, c in enumerate(columns)}


def heldout_gains(
    scores: pd.DataFrame, comparisons: Sequence[Comparison] = COMPARISONS
) -> pd.DataFrame:
    """Each comparison's held-out gain in each unit.

    Parameters
    ----------
    scores : pd.DataFrame
        :func:`heldout_scores`, with both models of each comparison.
    comparisons : sequence of Comparison

    Returns
    -------
    pd.DataFrame
        One row per (comparison, fit_by, kind, unit): the comparison's
        fields, the unit's key (``animal``, ``session_date``, ``epoch``;
        ``""`` for the parts the unit does not have), ``gain_nats`` (the
        model's held-out log likelihood less ``against``'s, summed over the
        session-folds scored in both), ``n_events``, ``at_risk_s``,
        ``n_bins``, ``n_visits`` (of those session-folds), ``gain_per_event``
        (``gain_nats / n_events``, NaN without an event),
        ``log_likelihood`` and ``log_likelihood_against``,
        ``n_session_folds`` and ``n_session_folds_scored``.

    Raises
    ------
    ValueError
        If a comparison's model is not in ``scores``, or the two models'
        held-out rows differ in a session-fold.
    """
    out = []
    for comparison in comparisons:
        parts = {}
        for side in (comparison.model, comparison.against):
            part = scores[scores["model"] == side]
            if part.empty:
                raise ValueError(f"no scores of the model {side!r}")
            parts[side] = part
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
        joined["both"] = joined["scored"] & joined["scored_against"]
        for (fit_by, kind, unit), group in joined.groupby(
            ["fit_by", "kind", "unit"], sort=False
        ):
            both = group[group["both"]]
            ll = float(both["log_likelihood"].sum())
            ll_against = float(both["log_likelihood_against"].sum())
            n_events = float(both["n_events"].sum())
            gain = ll - ll_against
            out.append(
                {
                    "comparison": comparison.name,
                    "reading": comparison.reading,
                    "question": comparison.question,
                    "model": comparison.model,
                    "against": comparison.against,
                    "fit_by": fit_by,
                    "kind": kind,
                    **_unit_parts(unit, fit_by),
                    "gain_nats": gain if len(both) else np.nan,
                    "gain_per_event": gain / n_events if n_events > 0 else np.nan,
                    "n_events": n_events,
                    "at_risk_s": float(both["at_risk_s"].sum()),
                    "n_bins": int(both["n_bins"].sum()),
                    "n_visits": int(both["n_visits"].sum()),
                    "log_likelihood": ll,
                    "log_likelihood_against": ll_against,
                    "n_session_folds": len(group),
                    "n_session_folds_scored": len(both),
                }
            )
    return pd.DataFrame(out)


_GROUP = ["fit_by", "kind", "comparison", "reading", "question", "model", "against"]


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
        ``unit_summary``'s entries (the mean over the animals with the
        project's interval), ``n_animals_positive`` (the animals whose value
        is above zero: at a day, the mean of its days' values) and the
        summed counts (``n_events``, ``at_risk_s``, ``n_visits``). Every unit
        with a finite value enters; no threshold is applied.
    """
    out = []
    for group_key, group in gains.groupby(_GROUP, sort=False):
        fields = dict(zip(_GROUP, group_key, strict=True))
        fit_by = fields["fit_by"]
        columns = list(fit_by_columns(fit_by))
        finite = group[np.isfinite(group[value].to_numpy(dtype=float))]
        entry = {
            **fields,
            "n_events": float(group["n_events"].sum()),
            "at_risk_s": float(group["at_risk_s"].sum()),
            "n_visits": int(group["n_visits"].sum()),
        }
        if finite.empty:
            out.append(entry | {"n_animals": 0, "n_animals_positive": 0})
            continue
        index = (
            pd.Index(finite["animal"], name="animal")
            if len(columns) == 1
            else pd.MultiIndex.from_frame(finite[columns])
        )
        values = pd.Series(finite[value].to_numpy(dtype=float), index=index)
        per_animal = finite.groupby("animal")[value].mean()
        entry |= unit_summary(values, fit_by, n_draws=n_draws, seed=seed)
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
        ``n_days`` (with a finite value), ``n_days_positive``, ``min``,
        ``median``, ``max``, ``sd`` (``ddof=1``; NaN with one day) and the
        summed ``n_events``.
    """
    days = gains[gains["fit_by"] == "day"]
    out = []
    for group_key, group in days.groupby([*_GROUP, "animal"], sort=False):
        fields = dict(zip([*_GROUP, "animal"], group_key, strict=True))
        x = group[value].to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        out.append(
            {
                **fields,
                "n_days": int(x.size),
                "n_days_positive": int((x > 0).sum()),
                "min": float(x.min()) if x.size else np.nan,
                "median": float(np.median(x)) if x.size else np.nan,
                "max": float(x.max()) if x.size else np.nan,
                "sd": float(x.std(ddof=1)) if x.size > 1 else np.nan,
                "n_events": float(group["n_events"].sum()),
            }
        )
    return pd.DataFrame(out)
