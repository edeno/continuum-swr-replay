"""Plain rates of each kind: events per at-risk second inside the well visits.

The rows are those of the rate series (``visit_rate.cohort_rows``): the
in-visit bins of the cohort step, with the at-risk seconds of the shared risk
set (a bin's length less the time inside an event of either kind and the dead
time after its end, in which no start can be recorded) and the event starts
of the kind counted at risk. So a rate is the starts per second of time in
which a start can be recorded. These are the rows of B0, so a
session's plain rate is ``exp`` of its baseline in B0, which has no penalty.

A unit's rate (a session, a recording day or an animal) is its events
divided by its at-risk seconds: a day and an animal pool the bins of their
sessions, so each session weighs by its at-risk seconds. This pooling is the
author's choice; the other form considered, the mean of the session (or day)
rates, weighs every session alike, and the summary over the animals at the
day (``summarize_plain_rates(..., fit_by="day")``) gives the animal-balanced
mean of the day rates. Every unit stays, with its counts; a unit with no at-risk second
has no rate (NaN) and is counted. Over the animals the summary is the mean of
the units' rates by the rule of the unit (``regression.units.unit_summary``;
at the animal the mean of the animals' rates with the t interval over the
animals), the rule of every scalar of the series.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.regression.units import summarize_units
from continuum_swr_replay.tables.session_keys import (
    FIT_BY_COLUMNS,
    SESSION_COLUMNS,
    FitBy,
    fit_by_columns,
)

from ..visit_design import EVENT_KINDS
from .visit_rate import EXPOSURE, RESPONSE, UNIT, CohortRows

__all__ = ["COUNT_COLUMNS", "NO_AT_RISK_TIME", "plain_rates", "summarize_plain_rates"]

#: The counts of each unit's rate.
COUNT_COLUMNS: tuple[str, ...] = ("events", "at_risk_s", "visits", "bins")
#: Why a unit has no rate: it has no at-risk second (the one reason).
NO_AT_RISK_TIME = "no at-risk time"


def _session_counts(rows: pd.DataFrame) -> dict[str, float]:
    return {
        "events": int(rows[RESPONSE].sum()),
        "at_risk_s": float(rows[EXPOSURE].sum()),
        "visits": int(rows[UNIT].nunique()),
        "bins": len(rows),
    }


def plain_rates(cohort: Mapping[SessionKey, CohortRows]) -> pd.DataFrame:
    """Each unit's events per at-risk second, for one kind.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of one kind (``visit_rate.cohort_rows``), as
        ``visit_rate.fit_visit_rate`` takes them.

    Returns
    -------
    pd.DataFrame
        One row per unit at each of the units ``session``, ``day`` and
        ``animal``: ``animal``, ``session_date``, ``epoch`` (``""`` for a
        part the unit lacks), ``fit_by`` (the unit), ``kind``, ``events``
        (the event starts of the kind at risk), ``at_risk_s``, ``visits``
        (each session's visits, summed over the sessions), ``bins`` and
        ``rate`` (events per at-risk second; NaN with no at-risk second).

    Raises
    ------
    ValueError
        If the sessions are of more than one kind, or of a kind that is not
        an event kind (the kind given an event has event rows, not bins: its
        at-risk seconds would be counted once per event).
    """
    kinds = sorted({rows.kind for rows in cohort.values()})
    if len(kinds) != 1:
        raise ValueError(f"the sessions of one kind, not {kinds}")
    if kinds[0] not in EVENT_KINDS:
        raise ValueError(
            f"the rows of an event kind ({sorted(EVENT_KINDS)}), whose rows are "
            f"the at-risk bins; not {kinds[0]!r}"
        )
    sessions = pd.DataFrame(
        [
            {**dict(zip(SESSION_COLUMNS, key, strict=True)), **_session_counts(r.rows)}
            for key, r in cohort.items()
        ]
    )
    tables = []
    for fit_by, columns in FIT_BY_COLUMNS.items():
        units = sessions.groupby(list(columns), sort=True, as_index=False)[
            list(COUNT_COLUMNS)
        ].sum()
        for column in SESSION_COLUMNS:
            if column not in columns:
                units[column] = ""
        tables.append(units.assign(fit_by=fit_by))
    out = pd.concat(tables, ignore_index=True)
    at_risk = out["at_risk_s"].to_numpy(dtype=float)
    out["rate"] = np.divide(
        out["events"].to_numpy(dtype=float),
        at_risk,
        out=np.full(len(out), np.nan),
        where=at_risk > 0,
    )
    out["kind"] = kinds[0]
    return out[[*SESSION_COLUMNS, "fit_by", "kind", *COUNT_COLUMNS, "rate"]]


def summarize_plain_rates(
    rates: pd.DataFrame, *, fit_by: FitBy = "animal", n_draws: int, seed: int
) -> pd.DataFrame:
    """The plain rate over the animals, for each kind.

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`plain_rates` of one or both kinds, concatenated.
    fit_by : {"animal", "day", "session"}
        The unit whose rates are summarized: at ``"animal"`` (the default)
        the mean of the animals' rates with the t interval over the animals;
        at ``"day"`` or ``"session"`` the animal-balanced mean with the
        nested bootstrap interval (``units.unit_summary``).
    n_draws, seed : int
        The bootstrap's (not read at ``"animal"``).

    Returns
    -------
    pd.DataFrame
        One row per kind of ``visit_design.EVENT_KINDS`` (SWR, No SWR):
        ``kind``, the entries of ``units.summarize_units`` (``unit_summary``'s,
        in events per at-risk second; ``n_units_without_value``, the units
        with no at-risk second, and the same units by their one reason,
        :data:`NO_AT_RISK_TIME`, ``n_without_value_no_at_risk_time``), and
        the totals of :data:`COUNT_COLUMNS` over every unit. A kind with no
        unit with a rate (none in ``rates``, or none with at-risk time) has
        every entry, NaN, and ``n_units`` 0.

    Raises
    ------
    ValueError
        If ``fit_by`` is not a unit.
    """
    fit_by_columns(fit_by)
    at_level = rates[rates["fit_by"] == fit_by]
    out = []
    for kind in EVENT_KINDS:
        of_kind = at_level[at_level["kind"] == kind]
        n_without = int((~np.isfinite(of_kind["rate"].to_numpy(dtype=float))).sum())
        summary = summarize_units(
            of_kind,
            fit_by,
            "rate",
            n_draws=n_draws,
            seed=seed,
            reasons=[NO_AT_RISK_TIME] * n_without,
            reason_set=(NO_AT_RISK_TIME,),
        )
        totals = {c: of_kind[c].sum() for c in COUNT_COLUMNS}
        out.append({"kind": kind, **summary, **totals})
    return pd.DataFrame(out)
