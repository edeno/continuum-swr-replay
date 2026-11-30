"""The kind given an event: a Bernoulli model of SWR against No SWR.

Given that an analyzed non-local event starts in a bin of the visit rate
series, is it an SWR event or a No SWR event? The model is on the events, one
row per event start that the two rate models count
(:func:`kind_cohort_rows`), with the response ``is_swr`` (1 an SWR event, 0
a No SWR event) and a logit link. It has the series' models and terms
(``visit_rate.MODELS``, ``visit_rate.TERMS``) and its rules: one fit per unit
(``fit_by``: an animal or a day, each session with its own baseline), the
curves' penalties chosen by REML at the animal and held at a day, the weak
penalty (Normal prior, SD 2) on every simple coefficient that is read, each
unit's design on its own rows, the neutral filling of a missing visit
covariate (:func:`fit_event_kind`, which runs ``visit_rate.fit_visit_rate``
with :data:`KIND_FAMILY`). In mgcv notation::

    gam(is_swr ~ <terms>, family = binomial)

**Why each term is a difference of the two rate models' terms.** The two
kinds share one risk set: a bin's exposure ``E`` (its at-risk seconds) is the
same for both kinds. Suppose that, given the bin's covariates and the past
events of its visit, the starts of each kind in the bin are Poisson with means
``E lambda_SWR`` and ``E lambda_NoSWR``, independent of each other, and that
``log lambda`` of each kind is a sum of the same terms. Then given that a
start is in the bin, it is an SWR event with probability
``lambda_SWR / (lambda_SWR + lambda_NoSWR)`` (for any number of starts in the
bin: given their total, the SWR starts are binomial), so

    logit P(SWR | a start in the bin) = log lambda_SWR - log lambda_NoSWR:

the exposure cancels, and each coefficient or curve of the kind model is the
SWR rate's term less the No SWR rate's term. The conditions: (1) the shared
risk set (``visit_design.visit_timebins``); (2) both rate models have every
term (from B6 on; see the event history below); (3) the covariates of an
event are those of its start bin, by the rate model's rules; (4) the two
kinds' starts are conditionally independent Poisson counts given those
covariates. The relation holds for the true terms. Fitted, the kind model and
the difference of the two rate fits agree within their bands, not exactly:
each fit has its own penalties, and the kind model reads only the bins with an
event start. What is identified also differs for a centered curve: the
arrival and leaving curves sum to zero over each fit's own rows (bins in a
rate fit, events here), so only their shapes compare; the reward effect
(``rew`` plus the reward-effect curve), the count curves' total effects and
the history curves are compared as they are.

**The kind of an event is known only when the event ends.** An event is an
SWR event when an SWR overlaps it at any time up to its end. The model
assigns the kind to the start bin and reads the covariates known at that
bin's left edge: it describes how the share of SWR events among the starts
depends on the covariates; it does not predict, at a start, the kind of the
event.

**The rows.** The events are those that the two rate models count as starts
(the same cohort step, ``visit_rate.cohort_rows``, the same bins kept): each
in-visit at-risk bin gives one row for each of its SWR starts and one for each
of its No SWR starts, with the bin's columns. So an event that starts in the
bin where ``rew`` becomes 1, before the bin's left edge reaches the pump
onset, has ``rew`` 0, as its start bin has (the left-edge rule); the lags of
its past events are from the bin's left edge. :func:`kind_cohort_rows` checks
that a session's rows are exactly the two kinds' counted starts and records
the numbers; :func:`fit_event_kind` records them for each unit.

**The event history.** In a rate model the two history curves are by the
past event's kind relative to the kind modeled ("same kind", "other kind").
Here they are by the past event's kind: :data:`PAST_SWR_TERM`, the curve of a
past SWR event, and :data:`PAST_NO_SWR_TERM`, the curve of a past No SWR
event (the rows carry the history as the SWR rate's rows do, so the series'
"same kind" term is the past SWR events and "other kind" the past No SWR
events). Each is a difference of two rate curves:

- past SWR = the SWR rate's same-kind curve less the No SWR rate's
  other-kind curve;
- past No SWR = the SWR rate's other-kind curve less the No SWR rate's
  same-kind curve.

So the kind model's B5 (the past SWR curve only) is not the difference of the
two rate models' B5 fits (that difference has both curves); the difference of
the two B6 fits is the kind model's B6. Every question's model and the joint
model have the base B6.

**Readings.** The series' curve tables (``visit_rate_statistics``:
``reward_effect_curves``, ``history_curves``, ``clock_curves``,
``count_effect_curves``, ``lag_curves``, ``unit_estimands``) read a fit of the
kind model as they read a rate fit, on the log-odds scale: a value is the log
odds ratio of SWR against No SWR (a log rate ratio of SWR less that of No
SWR). Their counts along each axis are of events by kind (``swr_events``,
``no_swr_events``) and visits (:func:`kind_axis_counts`).

**A unit with events of one kind only** cannot be fitted: its record has the
reason in ``no_fit`` (``one_kind_only``). In a unit of several sessions, a
session whose events are all of one kind has no finite baseline: the fitter
leaves the baseline out (``no_finite_maximum``) and drops the session's rows,
counted in ``rows_dropped`` (the fitter's rule; the cohort counts still hold
the session's starts). A record's ``n_events`` is the response's sum, the
SWR events.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.design_constants import RATE_BIN_S
from continuum_swr_replay.analysis.regression.likelihoods import Bernoulli
from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.regression.support import require_tested_penalized
from continuum_swr_replay.analysis.regression.terms import Design, build_design

from . import visit_rate as vr

__all__ = [
    "KIND",
    "KIND_FAMILY",
    "KIND_RESPONSE",
    "PAST_NO_SWR_TERM",
    "PAST_SWR_TERM",
    "build_event_kind_design",
    "fit_event_kind",
    "kind_axis_counts",
    "kind_cohort_rows",
]

#: The ``kind`` of a fit of the kind model and of its rows and records.
KIND = "SWR given an event"
#: The response: 1 for an SWR event, 0 for a No SWR event.
KIND_RESPONSE = "is_swr"
#: The history curve of a past SWR event (the series' "same kind" term on
#: rows that carry the history as the SWR rate's rows do).
PAST_SWR_TERM = vr.HISTORY_SELF_TERM
#: The history curve of a past No SWR event.
PAST_NO_SWR_TERM = vr.HISTORY_OTHER_TERM

#: The rows' history is that of the SWR rate's rows.
_ORIENTED_AS = "SWR"
#: The columns that tell two cohort-row tables are of the same bins.
_SAME_BINS = ("bin_start_s", vr.UNIT, vr.EXPOSURE)


def kind_cohort_rows(
    stop_table: pd.DataFrame,
    events: pd.DataFrame,
    port_experiences: pd.DataFrame,
    *,
    excluded_intervals: pd.DataFrame | None = None,
    bin_s: float = RATE_BIN_S,
    qvals: pd.DataFrame | None = None,
) -> vr.CohortRows:
    """One session's rows of the kind model: one row per counted start.

    The two kinds' cohort rows (``visit_rate.cohort_rows``) are the same
    bins (the shared risk set; checked). Each bin gives one row for each of
    its SWR starts (``is_swr`` 1) and one for each of its No SWR starts
    (``is_swr`` 0), in the bins' order, with every column of the bin as the
    SWR rate's rows have it (so the series' "same kind" history is the past
    SWR events). Each row's ``count`` (``visit_rate.RESPONSE``) is 1: one
    event start.

    Parameters
    ----------
    stop_table, events, port_experiences : pd.DataFrame
        As ``visit_rate.cohort_rows`` takes them.
    excluded_intervals : pd.DataFrame, optional
    bin_s : float
    qvals : pd.DataFrame, optional
        As ``visit_rate.cohort_rows`` takes them.

    Returns
    -------
    CohortRows
        ``kind`` :data:`KIND`; ``rows`` of shape ``(n_starts, n_columns)``;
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
    by_kind = {
        kind: vr.cohort_rows(
            stop_table,
            events,
            port_experiences,
            kind=kind,
            excluded_intervals=excluded_intervals,
            bin_s=bin_s,
            qvals=qvals if kind == _ORIENTED_AS else None,
        )
        for kind in ("SWR", "No SWR")
    }
    swr, no_swr = by_kind["SWR"].rows, by_kind["No SWR"].rows
    if len(swr) != len(no_swr) or not all(
        np.array_equal(swr[c].to_numpy(), no_swr[c].to_numpy()) for c in _SAME_BINS
    ):
        raise ValueError("the SWR and No SWR cohort rows are not the same bins")
    n_swr = swr[vr.RESPONSE].to_numpy(dtype=float)
    n_no_swr = no_swr[vr.RESPONSE].to_numpy(dtype=float)
    if not all(
        np.array_equal(n, np.round(n)) and (n >= 0).all() for n in (n_swr, n_no_swr)
    ):
        raise ValueError("a bin's count of starts is not a whole number")
    n_swr, n_no_swr = n_swr.astype(np.int64), n_no_swr.astype(np.int64)
    position = np.arange(len(swr))
    bin_of = np.concatenate([np.repeat(position, n_swr), np.repeat(position, n_no_swr)])
    is_swr = np.concatenate([np.ones(n_swr.sum()), np.zeros(n_no_swr.sum())])
    order = np.lexsort((-is_swr, bin_of))
    rows = swr.iloc[bin_of[order]].reset_index(drop=True)
    rows[KIND_RESPONSE] = is_swr[order]
    rows[vr.RESPONSE] = 1.0
    counts = {
        "SWR": by_kind["SWR"].counts,
        "No SWR": by_kind["No SWR"].counts,
        "rows": len(rows),
        "starts_swr": int(n_swr.sum()),
        "starts_no_swr": int(n_no_swr.sum()),
    }
    if counts["rows"] != counts["starts_swr"] + counts["starts_no_swr"] or any(
        counts[f"starts_{k}"] != by_kind[kind].counts["events_selected"]
        for k, kind in (("swr", "SWR"), ("no_swr", "No SWR"))
    ):
        raise ValueError("the rows are not the two kinds' counted starts")
    if "visit_covariates" in by_kind[_ORIENTED_AS].counts:
        counts["visit_covariates"] = by_kind[_ORIENTED_AS].counts["visit_covariates"]
    return vr.CohortRows(KIND, rows, counts)


def _both_kinds(rows: pd.DataFrame) -> None:
    """Refuse a unit whose events are all of one kind."""
    kinds = set(rows[KIND_RESPONSE].unique().tolist())
    if kinds != {0.0, 1.0}:
        only = "SWR" if kinds == {1.0} else "No SWR"
        raise vr.UnitNotFitted(
            f"one_kind_only: every event of the unit is a {only} event"
        )


def _of_kind(sessions: Sequence[pd.DataFrame], value: float) -> list[pd.DataFrame]:
    return [rows[rows[KIND_RESPONSE] == value] for rows in sessions]


def kind_axis_counts(
    sessions: Sequence[pd.DataFrame],
    model: str | vr.SeriesModel,
    settings: vr.VisitRateSettings,
) -> dict[str, dict]:
    """The data counts along each curve's axis in one unit of the kind
    model: the events of each kind and the visits. No response is fitted.

    The axes and cells are those of ``visit_rate.axis_counts``. At each grid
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
    every = vr.axis_counts(sessions, model, settings)
    swr = vr.axis_counts(_of_kind(sessions, 1.0), model, settings)
    no_swr = vr.axis_counts(_of_kind(sessions, 0.0), model, settings)
    history = {vr.HISTORY_SELF_TERM, vr.HISTORY_OTHER_TERM}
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


#: The kind given an event: Bernoulli on the events, no offset.
KIND_FAMILY = vr.SeriesFamily(
    name="event kind",
    likelihood=Bernoulli(),
    response=KIND_RESPONSE,
    offset=False,
    kinds=(KIND,),
    axis_counts=kind_axis_counts,
    axis_measures=("visits", "swr_events", "no_swr_events"),
    history_measures=("pairs", "swr_events", "no_swr_events", "visits", "past_events"),
    past_kind={PAST_SWR_TERM: "SWR", PAST_NO_SWR_TERM: "No SWR"},
    check_unit=_both_kinds,
)


def build_event_kind_design(
    model: str | vr.SeriesModel, rows: pd.DataFrame, settings: vr.VisitRateSettings
) -> Design:
    """A model's design for the kind model on the rows given (one unit's
    model rows): the series' terms with no offset, each curve summing to zero
    over these rows, the weak penalty on every simple coefficient that is
    read (as ``visit_rate.build_visit_rate_design``)."""
    spec = model if isinstance(model, vr.SeriesModel) else vr.MODELS[model]
    design = build_design(
        vr.terms_of(spec.terms, settings, offset=False),
        rows,
        intercept=True,
        baseline=vr.BASELINE,
    )
    read = tuple(c for c in vr.READ_SLOPES if c in design.coef_names)
    if read:
        require_tested_penalized(design, read)
    return design


def fit_event_kind(
    cohort: Mapping[SessionKey, vr.CohortRows],
    *,
    model: str | vr.SeriesModel,
    settings: vr.VisitRateSettings,
    table_sha256: Mapping[str, str] | None = None,
    animal_fit: vr.VisitRateFit | None = None,
) -> vr.VisitRateFit:
    """Fit one model of the series to the kind given an event, in every unit.

    ``visit_rate.fit_visit_rate`` with :data:`KIND_FAMILY`: the same units,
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
        A model of ``visit_rate.MODELS``.
    settings : VisitRateSettings
    table_sha256 : mapping of str to str, optional
    animal_fit : VisitRateFit, optional
        At ``fit_by`` day or session: the kind model's animal fit to hold
        the penalties from.

    Returns
    -------
    VisitRateFit
        ``kind`` :data:`KIND`, ``family`` :data:`KIND_FAMILY`.
    """
    return vr.fit_visit_rate(
        cohort,
        model=model,
        kind=KIND,
        settings=settings,
        table_sha256=table_sha256,
        animal_fit=animal_fit,
        family=KIND_FAMILY,
    )
