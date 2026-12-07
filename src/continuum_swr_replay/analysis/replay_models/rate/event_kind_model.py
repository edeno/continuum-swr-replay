"""The kind given an event: a Bernoulli model of SWR against No SWR.

Given that an analyzed non-local event starts in a bin of the visit rate
series, is it an SWR event or a No SWR event? The model is on the events, one
row per event start that the two rate models count
(:func:`kind_cohort_rows`), with the response ``is_swr`` (1 an SWR event, 0
a No SWR event) and a logit link. Its models (:data:`KIND_MODELS`) have the
series' terms (``models.TERMS``) and its rules: one fit per unit
(``fit_by``: an animal or a day, each session with its own baseline), the
curves' penalties chosen by REML at the animal and held at a day, the weak
penalty (Normal prior, SD 2) on every simple coefficient that is read, the
neutral filling of a missing visit covariate (:func:`fit_event_kind`, which
runs ``fit.fit_visit_rate`` with :data:`KIND_FAMILY`). In mgcv
notation::

    gam(is_swr ~ <terms>, family = binomial)

**The design's constants are the rate models'.** A unit's design is built on
the unit's BIN rows, the rows of the two rate fits of that unit
(``CohortRows.design_rows``), without the offset, and is applied to the event
rows for the fit. So the centering of every curve (each sums to zero over the
unit's bins; the reward-effect curve over its bins with ``rew`` 1, a count
curve over the bins where it applies), the neutral value of a missing value
or uncertainty and the center of ``rew:value`` (the unit's means over its
visits with bins), the SD by which a slope enters and in which the weak prior
acts (over the unit's bins), and the visit SD are those of the rate fits.
Each coefficient and curve of the kind model has the definition it has in a
rate model: for example, from B3 on ``rew`` is the mean reward effect over
the unit's rewarded BINS, not over its rewarded events. What is decided on
the event rows: the fitter's support rule and its other rules before the fit
(``regression.support``: they ask whether the EVENT data can identify a
term), the reward history's identification (``_lag_curve_identified``) and
the check of a unit with events of one kind only.

**Why each term is the difference of the two rate models' terms.** The two
kinds share one risk set: a bin's exposure ``E`` is the same for both kinds.
Suppose that, given the bin's covariates and the past events of its visit,
the starts of each kind in the bin are independent Poisson counts with means
``E lambda_SWR`` and ``E lambda_NoSWR``, and that ``log lambda`` of each kind
is a sum of the same terms built with the same constants. Then given the
starts in a bin, each is an SWR event with probability
``lambda_SWR / (lambda_SWR + lambda_NoSWR)``, so

    logit P(SWR | a start in the bin) = log lambda_SWR - log lambda_NoSWR:

the exposure cancels, and each true coefficient or curve of the kind model is
the SWR rate's less the No SWR rate's: the session baselines, the clock
curves (with the same centering, as they are, not only their shapes), ``rew``
and the reward-effect curve, the slopes (per raw unit and per SD alike), the
count curves' levels and curves, the reward-history curve and the history
curves. The conditions: (1) the shared risk set
(``visit_design.visit_timebins``); (2) both rate models have every term of
the kind model (from the history step on; see below); (3) the covariates of
an event are those of its start bin, by the rate model's rules, and the
design's constants are the bins'; (4) the two kinds' starts are
conditionally independent Poisson counts given those covariates. The
relation is for the true values. Fitted, each of the three fits chooses its
own penalties and the kind fit reads only the bins with a start, so the
estimates agree within their bands, not exactly. Where the support rule
leaves a term out or drops rows in one fit and not in the others
(:func:`support_actions`), the identity does not hold for that unit.

**The kind of an event is known only when the event ends.** An event is an
SWR event when an SWR overlaps it at any time up to its end. The model
assigns the kind to the start bin and reads the covariates as the rate
models read them for that bin: it describes how the share of SWR events among the starts
depends on the covariates; it does not predict, at a start, the kind of the
event.

**The rows.** The events are those that the two rate models count as starts
(the same cohort step, ``visit_cohort.cohort_rows``, the same bins kept): each
in-visit at-risk bin gives one row for each of its SWR starts and one for each
of its No SWR starts, with the bin's columns. So an event that starts in the
bin where ``rew`` becomes 1, before the bin's left edge reaches the pump
onset, has ``rew`` 0, as its start bin has (the left-edge rule); the lags of
its past events are from the bin's first at-risk instant
(``visit_design.visit_timebins``' ``risk_start_s``), so the event whose dead
time ended inside the start bin is a past event at the lag of the dead time
(``visit_cohort.MIN_LAG_S``). :func:`kind_cohort_rows` checks
that a session's rows are exactly the two kinds' counted starts and records
the numbers (``rows``, ``starts_swr``, ``starts_no_swr``), which each record
holds summed over its unit. In a record of the kind model the series'
cohort counts read: ``bins_<step>`` the event rows of that step (one per
start), ``events_<step>`` the same number, ``visits_rewarded`` and
``visits_omission`` the visits with an event start, ``design_rows`` the same
counts of the bin rows the design is built on; ``n_rows`` the event rows
fitted and ``n_events`` the response's sum, the SWR events.

**The event history and the chain.** In a rate model the two history curves
are by the past event's kind relative to the kind modeled ("same kind",
"other kind"). Here they are by the past event's kind: :data:`PAST_SWR_TERM`,
the curve of a past SWR event, and :data:`PAST_NO_SWR_TERM`, the curve of a
past No SWR event (the rows carry the history as the SWR rate's rows do).
Each is the difference of two rate curves:

- past SWR = the SWR rate's same-kind curve less the No SWR rate's
  other-kind curve;
- past No SWR = the SWR rate's other-kind curve less the No SWR rate's
  same-kind curve.

Each of them needs both rate models' B6, so the kind model's chain is B0 to
B4, then one history step with both curves together, named B6 (its terms are
those of the rate series' B6), then the well, B7; the kind model has no B5,
whose one curve would be an arbitrary one of the two. Every question's model
and the joint model have the base B7 and keep the rate series' names; each
model of the kind has its own question (:data:`KIND_MODELS`).

**The weak prior.** The kind model's simple coefficients have the series'
weak prior, SD 2 on the log-odds scale (the author's choice). It is not the
prior that two independent SD 2 priors on the two log rates imply for their
difference (SD 2.83).

**Readings.** The series' curve tables (``summaries``:
``reward_effect_curves``, ``history_curves``, ``clock_curves``,
``count_effect_curves``, ``lag_curves``, ``unit_estimands``,
``readings.slope_readings``) read a fit of the kind model as they read a
rate fit, on the log-odds scale: a value is the log odds ratio of SWR against
No SWR (a log rate ratio of SWR less that of No SWR). The kind model's reward
effect is read from the curve (``rew`` plus the reward-effect curve) with its
counts, not from ``rew`` alone: ``rew`` alone is the mean over the unit's
rewarded bins, which the kind fit determines poorly where events are few
(its standard error is large against the effects it must resolve; the
reward effect is read from the curve with its counts). Their counts along each
axis are of events by kind (``swr_events``, ``no_swr_events``) and visits
(:func:`kind_axis_counts`).

**A unit where no session has events of both kinds** cannot be fitted: its
record has the reason in ``no_fit`` (``one_kind_only``). In a unit with such a
session beside others, that session has no finite baseline: the fitter leaves
the baseline out (``no_finite_maximum``) and drops the session's rows,
counted in ``rows_dropped`` (the fitter's rule; the cohort counts still hold
the session's starts).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.constants import VISIT_TIME_CAP_S
from continuum_swr_replay.analysis.regression.likelihoods import Bernoulli
from continuum_swr_replay.analysis.regression.sessions import (
    SessionKey,
    UnitNotFitted,
)
from continuum_swr_replay.analysis.replay_models.series_form import RATE_BIN_S

from .. import visit_cohort as vc
from ..declared_tests import KINDS
from ..visit_design import KIND_GIVEN_AN_EVENT
from . import fit as rate_fit
from . import models as rate_models

__all__ = [
    "KIND",
    "KIND_FAMILY",
    "KIND_MODELS",
    "KIND_RESPONSE",
    "PAST_NO_SWR_TERM",
    "PAST_SWR_TERM",
    "fit_event_kind",
    "kind_axis_counts",
    "kind_cohort_from",
    "kind_cohort_rows",
    "support_actions",
]

#: The ``kind`` of a fit of the kind model and of its rows and records.
KIND = KIND_GIVEN_AN_EVENT
#: The response: 1 for an SWR event, 0 for a No SWR event.
KIND_RESPONSE = "is_swr"
#: The history curve of a past SWR event (the series' "same kind" term on
#: rows that carry the history as the SWR rate's rows do).
PAST_SWR_TERM = rate_models.HISTORY_SELF_TERM
#: The history curve of a past No SWR event.
PAST_NO_SWR_TERM = rate_models.HISTORY_OTHER_TERM

#: The rows' history is that of the SWR rate's rows.
_ORIENTED_AS = "SWR"
#: The columns that tell two cohort-row tables are of the same bins.
_SAME_BINS = ("bin_start_s", rate_models.UNIT, rate_models.EXPOSURE)


def kind_cohort_rows(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    port_experiences: pd.DataFrame,
    *,
    excluded_intervals: pd.DataFrame | None = None,
    bin_s: float = RATE_BIN_S,
    qvals: pd.DataFrame | None = None,
    visit_time_cap_s: float | None = VISIT_TIME_CAP_S,
) -> rate_models.CohortRows:
    """One session's rows of the kind model: one row per counted start.

    The two kinds' cohort rows (``visit_cohort.cohort_rows``) are the same
    bins (the shared risk set; checked). Each bin gives one row for each of
    its SWR starts (``is_swr`` 1) and one for each of its No SWR starts
    (``is_swr`` 0), in the bins' order, with every column of the bin as the
    SWR rate's rows have it (so the series' "same kind" history is the past
    SWR events) but the bin's count of starts (``visit_cohort.RESPONSE``): each
    row is one event start.

    Parameters
    ----------
    stop_table, events, port_experiences : pd.DataFrame
        As ``visit_cohort.cohort_rows`` takes them.
    excluded_intervals : pd.DataFrame, optional
    bin_s : float
    qvals : pd.DataFrame, optional
    visit_time_cap_s : float or None
        As ``visit_cohort.cohort_rows`` takes them.

    Returns
    -------
    CohortRows
        ``kind`` :data:`KIND`; ``rows`` of shape ``(n_starts, n_columns)``;
        ``design_rows``, the SWR rate's cohort rows (the bins, shape
        ``(n_bins, n_columns)``), on which each unit's design is built;
        ``counts``: ``SWR`` and ``No SWR`` (each kind's cohort counts),
        ``rows``, ``starts_swr`` and ``starts_no_swr`` (the counted starts of
        the selected bins: ``rows`` is their sum), and, with ``qvals``,
        ``visit_covariates``.

    Raises
    ------
    ValueError
        If the two kinds' bins differ, or the rows are not the counted
        starts.
    """
    swr, no_swr = (
        vc.cohort_rows(
            stop_table,
            events,
            port_experiences,
            kind=kind,
            excluded_intervals=excluded_intervals,
            bin_s=bin_s,
            qvals=qvals if kind == _ORIENTED_AS else None,
            visit_time_cap_s=visit_time_cap_s,
        )
        for kind in KINDS
    )
    return kind_cohort_from(swr, no_swr)


def kind_cohort_from(
    swr: rate_models.CohortRows, no_swr: rate_models.CohortRows
) -> rate_models.CohortRows:
    """One session's rows of the kind model, from its two kinds' cohort rows.

    The rule of :func:`kind_cohort_rows`, on the two kinds' cohort rows
    already made (``visit_cohort.cohort_rows``), so that a runner makes each
    kind's cohort rows once and reads the kind model's rows from them: the
    two kinds' rows are the same bins (checked); each bin gives one row for
    each of its SWR starts (``is_swr`` 1) and one for each of its No SWR
    starts (``is_swr`` 0), in the bins' order, with every column of the SWR
    rows but the count; the design rows are the SWR rows.

    Parameters
    ----------
    swr, no_swr : CohortRows
        One session's cohort rows of SWR and of No SWR
        (``visit_cohort.cohort_rows``, the same bins). The visit covariates are
        read from the SWR rows.

    Returns
    -------
    CohortRows
        As :func:`kind_cohort_rows` returns it: ``rows`` of shape
        ``(n_starts, n_columns)``, ``design_rows`` the SWR rows, ``counts``
        with ``SWR``, ``No SWR``, ``rows``, ``starts_swr``, ``starts_no_swr``
        and, where the SWR rows have them, ``visit_covariates``.

    Raises
    ------
    ValueError
        If the rows are not of SWR and No SWR, the two kinds' bins differ, a
        count is not a whole number, or the starts are not the kinds'
        ``events_selected``.
    """
    if (swr.kind, no_swr.kind) != KINDS:
        raise ValueError(f"rows of SWR and No SWR, not {swr.kind!r}, {no_swr.kind!r}")
    a, b = swr.rows, no_swr.rows
    if len(a) != len(b) or not all(
        np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in _SAME_BINS
    ):
        raise ValueError("the SWR and No SWR cohort rows are not the same bins")
    n_swr = a[rate_models.RESPONSE].to_numpy(dtype=float)
    n_no_swr = b[rate_models.RESPONSE].to_numpy(dtype=float)
    if not all(
        np.array_equal(n, np.round(n)) and (n >= 0).all() for n in (n_swr, n_no_swr)
    ):
        raise ValueError("a bin's count of starts is not a whole number")
    n_swr, n_no_swr = n_swr.astype(np.int64), n_no_swr.astype(np.int64)
    position = np.arange(len(a))
    bin_of = np.concatenate([np.repeat(position, n_swr), np.repeat(position, n_no_swr)])
    is_swr = np.concatenate([np.ones(n_swr.sum()), np.zeros(n_no_swr.sum())])
    order = np.lexsort((-is_swr, bin_of))
    rows = a.iloc[bin_of[order]].reset_index(drop=True)
    # each row is one event: the bin's count of SWR starts is not its column
    rows = rows.drop(columns=[rate_models.RESPONSE])
    rows[KIND_RESPONSE] = is_swr[order]
    counts = {
        "SWR": swr.counts,
        "No SWR": no_swr.counts,
        "rows": len(rows),
        "starts_swr": int(n_swr.sum()),
        "starts_no_swr": int(n_no_swr.sum()),
    }
    if counts["starts_swr"] != swr.counts["events_selected"] or (
        counts["starts_no_swr"] != no_swr.counts["events_selected"]
    ):
        raise ValueError("the rows are not the two kinds' counted starts")
    if "visit_covariates" in swr.counts:
        counts["visit_covariates"] = swr.counts["visit_covariates"]
    return rate_models.CohortRows(KIND, rows, counts, design_rows=a)


def _both_kinds(sessions: Mapping[SessionKey, pd.DataFrame]) -> None:
    """Refuse a unit where no session has events of both kinds (each
    session's baseline would have no finite maximum)."""
    kinds = {
        key: frozenset(rows[KIND_RESPONSE].unique().tolist())
        for key, rows in sessions.items()
        if len(rows)
    }
    if not any(k == {0.0, 1.0} for k in kinds.values()):
        named = {
            "/".join(key): "SWR" if k == {1.0} else "No SWR" for key, k in kinds.items()
        }
        raise UnitNotFitted(
            "one_kind_only: no session of the unit has events of both kinds "
            f"(the kind of each session's events: {named})"
        )


def _of_kind(sessions: Sequence[pd.DataFrame], value: float) -> list[pd.DataFrame]:
    return [rows[rows[KIND_RESPONSE] == value] for rows in sessions]


def kind_axis_counts(
    sessions: Sequence[pd.DataFrame],
    model: str | rate_models.SeriesModel,
    settings: rate_models.VisitRateSettings,
) -> dict[str, dict]:
    """The data counts along each curve's axis in one unit of the kind
    model: the events of each kind and the visits. No response is fitted.

    The axes and cells are those of ``fit.axis_counts``. At each grid
    point and state: ``visits`` (the visits with an event in the cell),
    ``swr_events`` and ``no_swr_events`` (the events of each kind whose start
    bin is in the cell). For a count curve, ``events_not_applied`` (by kind).
    For a history curve, at each cell of its lag axis (all ``{"all":
    [...]}``): ``pairs`` (the (event, past event) pairs), ``visits``,
    ``past_events``, ``swr_events`` and ``no_swr_events`` (the events of each
    kind with a past event of the curve's kind in the cell), and
    ``events_by_past_events`` (by kind, the events by their number of past
    events of the curve's kind within 5 s).

    Parameters
    ----------
    sessions : sequence of pd.DataFrame
        The rows of each session in the unit's fit (one row per event).
    model : str or SeriesModel
    settings : VisitRateSettings

    Returns
    -------
    dict
        Axis -> its counts, JSON-ready.
    """
    every = rate_fit.axis_counts(sessions, model, settings)
    swr = rate_fit.axis_counts(_of_kind(sessions, 1.0), model, settings)
    no_swr = rate_fit.axis_counts(_of_kind(sessions, 0.0), model, settings)
    history = {rate_models.HISTORY_SELF_TERM, rate_models.HISTORY_OTHER_TERM}
    out = {}
    for axis, counted in every.items():
        entry = {k: counted[k] for k in ("grid", "edges") if k in counted}
        entry["visits"] = counted["visits"]
        if axis in history:
            entry |= {"pairs": counted["pairs"], "past_events": counted["past_events"]}
            entry["events_by_past_events"] = {
                "SWR": swr[axis]["bins_by_past_events"],
                "No SWR": no_swr[axis]["bins_by_past_events"],
            }
        entry["swr_events"] = swr[axis]["bins"]
        entry["no_swr_events"] = no_swr[axis]["bins"]
        if "bins_not_applied" in counted:
            entry["events_not_applied"] = {
                "SWR": swr[axis]["bins_not_applied"],
                "No SWR": no_swr[axis]["bins_not_applied"],
            }
        out[axis] = entry
    return out


#: The kind model's own question for each model (the rate series' models
#: but B5; the history step B6 adds both history curves to B4).
_KIND_QUESTIONS = {
    "B0": "What share of the events are SWR events in each session?",
    "B1": "Does the share of SWR events change over the visit?",
    "B2": "Is the share of SWR events different after a reward?",
    "B3": "Does the reward's effect on the share change with time since arrival?",
    "B4": "Does the share change before leaving, beyond what the event rule gives?",
    "B6": "Does a past event of either kind change which kind the next event is?",
    "B7": "Does the share of SWR events differ between the wells?",
    "Q-history": "Does reward history beyond this visit's outcome change the "
    "share of SWR events?",
    "Q-value": "Is the share of SWR events different at a well the animal "
    "expects to pay?",
    "Q-surprise": "Does a reward change the share more when it was not expected?",
    "Q-drift": "Does the share of SWR events change slowly over the session?",
    "Q-uncertainty": "Is the share of SWR events different when the animal is "
    "unsure about this well?",
    "Q-uncertainty-drift": "Is the share of SWR events different when the "
    "animal is unsure about this well, with the drift over the session in the "
    "model?",
    "Q-rule-change": "Does the share of SWR events change after the reward rule "
    "changes?",
    "Q-patch-switch": "Is the share of SWR events different just after the "
    "animal moves to a new patch?",
    "joint": "What is each question's effect on the share with every other "
    "question's term in the model?",
}


def _kind_models() -> dict[str, rate_models.SeriesModel]:
    out = {}
    for name, spec in rate_models.MODELS.items():
        if name == "B5":
            continue
        parent = "B4" if name == "B6" else spec.parent
        out[name] = rate_models.SeriesModel(
            name, spec.layer, _KIND_QUESTIONS[name], spec.terms, parent
        )
    return out


#: The kind model's models, by name: the rate series' models but B5, each
#: with the terms of the rate model of the same name and its own question;
#: B6, the history step, has parent B4 and adds both history curves; B7 adds
#: the well.
KIND_MODELS: dict[str, rate_models.SeriesModel] = _kind_models()


#: The kind given an event: Bernoulli on the events, no offset.
KIND_FAMILY = rate_fit.SeriesFamily(
    name="event kind",
    likelihood=Bernoulli(),
    response=KIND_RESPONSE,
    offset=False,
    kinds=(KIND,),
    axis_counts=kind_axis_counts,
    axis_measures=("visits", "swr_events", "no_swr_events"),
    history_measures=("pairs", "swr_events", "no_swr_events", "visits", "past_events"),
    past_kind={PAST_SWR_TERM: "SWR", PAST_NO_SWR_TERM: "No SWR"},
    models=KIND_MODELS,
    event_count=None,
    check_unit=_both_kinds,
)


def support_actions(fits: Mapping[str, rate_fit.VisitRateFit]) -> pd.DataFrame:
    """What the fitter's rules before the fit did in each unit of several
    fits, side by side (for example a kind fit and the two rate fits of the
    same units): where the support rule left a term out or dropped rows in
    one fit and not in the others, the kind model's identity with the
    difference of the rate fits does not hold for that unit. No value is
    read.

    Parameters
    ----------
    fits : mapping of str to VisitRateFit
        A label of each fit (such as ``"kind"``, ``"SWR"``, ``"No SWR"``) ->
        the fit.

    Returns
    -------
    pd.DataFrame
        One row per fit, unit and term acted on: ``fit``, ``kind``,
        ``model``, the unit's ``animal``, ``session_date``, ``epoch`` and
        ``fit_by``, ``term``, ``left_out`` (the fitter's reason, or empty),
        ``rows_dropped`` (the rows dropped with the term, 0 for none) and
        ``n_rows`` (the unit's rows fitted). A unit where nothing was acted on
        has one row with ``term`` empty and ``left_out`` ``"none"``; a unit
        not fitted has ``left_out`` ``"no_fit: <reason>"``.
    """
    rows = []
    for label, fit in fits.items():
        for record in fit.records:
            key = {
                "fit": label,
                "kind": fit.kind,
                "model": fit.model,
                "animal": record.animal,
                "session_date": record.session_date,
                "epoch": record.epoch,
                "fit_by": record.fit_by,
                "n_rows": record.n_rows,
            }
            if record.no_fit:
                rows.append(
                    key
                    | {
                        "term": "",
                        "left_out": f"no_fit: {record.no_fit}",
                        "rows_dropped": 0,
                    }
                )
                continue
            dropped = dict(record.cohort_counts.get("rows_dropped", {}))
            terms = list(dict.fromkeys([*record.left_out, *dropped]))
            if not terms:
                rows.append(key | {"term": "", "left_out": "none", "rows_dropped": 0})
            for term in terms:
                reason = record.left_out.get(term, "")
                rows.append(
                    key
                    | {
                        "term": term,
                        "left_out": str(getattr(reason, "value", reason)),
                        "rows_dropped": int(dropped.get(term, 0)),
                    }
                )
    return pd.DataFrame(rows)


def fit_event_kind(
    cohort: Mapping[SessionKey, rate_models.CohortRows],
    *,
    model: str | rate_models.SeriesModel,
    settings: rate_models.VisitRateSettings,
    table_sha256: Mapping[str, str] | None = None,
    animal_fit: rate_fit.VisitRateFit | None = None,
    collinearity: bool = True,
) -> rate_fit.VisitRateFit:
    """Fit one model of the series to the kind given an event, in every unit.

    ``fit.fit_visit_rate`` with :data:`KIND_FAMILY`: the same units,
    penalty rules (REML at the animal; a day holds its animal's penalties,
    ``animal_fit`` or fitted first), neutral filling and records. Each
    record's ``cohort_counts`` holds the unit's ``rows``, ``starts_swr`` and
    ``starts_no_swr`` (summed over its sessions, ``rows`` their sum), each
    kind's cohort counts, and the counts along each axis
    (:func:`kind_axis_counts`).

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows (:func:`kind_cohort_rows`).
    model : str or SeriesModel
        A model of :data:`KIND_MODELS` (by name; the kind model has no B5),
        or a model given whole.
    settings : VisitRateSettings
    table_sha256 : mapping of str to str, optional
    animal_fit : VisitRateFit, optional
        At ``fit_by`` day or session: the kind model's animal fit to hold
        the penalties from.
    collinearity : bool
        Measure the terms' collinearity in each record
        (``fit.fit_visit_rate``).

    Returns
    -------
    VisitRateFit
        ``kind`` :data:`KIND`, ``family`` :data:`KIND_FAMILY`.
    """
    return rate_fit.fit_visit_rate(
        cohort,
        model=model,
        kind=KIND,
        settings=settings,
        table_sha256=table_sha256,
        animal_fit=animal_fit,
        family=KIND_FAMILY,
        collinearity=collinearity,
    )
