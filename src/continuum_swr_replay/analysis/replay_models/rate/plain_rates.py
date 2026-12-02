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

The observed rates by reward state (:func:`observed_rates`,
:func:`summarize_observed_rates`) are read from the counts a run stores beside
its reward effect curves, not from the rows: in each cell of the arrival clock,
each animal's events of a kind over the at-risk seconds of a reward state.
Nothing is modeled or adjusted.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.regression.units import summarize_units
from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.tables.session_keys import (
    FIT_BY_COLUMNS,
    SESSION_COLUMNS,
    FitBy,
    fit_by_columns,
)

from ..visit_design import EVENT_KINDS
from .visit_rate import (
    ARRIVAL,
    EXPOSURE,
    KIND_GIVEN_AN_EVENT,
    RESPONSE,
    UNIT,
    CohortRows,
    VisitRateSettings,
    clock_cells,
)

__all__ = [
    "COUNT_COLUMNS",
    "MIN_AT_RISK_S",
    "NO_AT_RISK_TIME_IN_CELL",
    "NO_AT_RISK_TIME",
    "OBSERVED_STATES",
    "OPEN_ENDED_CELL",
    "arrival_cells",
    "observed_rates",
    "plain_rates",
    "summarize_observed_rates",
    "summarize_plain_rates",
]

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


#: The fewest at-risk seconds of a reward state in a cell for an animal's
#: observed rate there (the one setting of :func:`observed_rates`). By default
#: none: any positive at-risk time gives a rate (0 with no event), so the
#: lines run to the arrival and the leaving point (the lead, 2026-12-02); a
#: caller that wants a threshold passes one.
MIN_AT_RISK_S = 0.0

#: The reward states of the observed rates and their columns' state
#: (``visit_rate.STATES``): rewarded is a rewarded visit from its pump onset
#: on, unrewarded a visit with no reward (an omission); the time of a rewarded
#: visit before its pump onset is its own state, reported and not drawn.
OBSERVED_STATES: dict[str, str] = {
    "rewarded": "rewarded_after_pump",
    "unrewarded": "omission",
    "rewarded before the pump": "rewarded_before_pump",
}

#: The event counts' column prefix of each kind on the rows of the kind given
#: an event (a row there is an event, so only those rows count events).
_EVENT_PREFIX = {"No SWR": "no_swr_events", "SWR": "swr_events"}

#: Why an animal has no observed rate in the last cell.
OPEN_ENDED_CELL = "open-ended cell"

#: The time since arrival, the point of a reward effect curve.
_POINT = "time_since_arrival_s"


#: Why an animal has no observed rate in a cell with no at-risk time.
NO_AT_RISK_TIME_IN_CELL = "no at-risk time"


def _too_little_time(min_at_risk_s: float) -> str:
    return f"fewer than {min_at_risk_s:g} at-risk seconds"


def no_rate_reasons(at_risk: np.ndarray, open_ended: np.ndarray, min_at_risk_s: float):
    """Each cell's reason for no rate (``""`` with a rate): open-ended, no
    at-risk time, or fewer than ``min_at_risk_s`` at-risk seconds."""
    return np.where(
        open_ended,
        OPEN_ENDED_CELL,
        np.where(
            ~(at_risk > 0),
            NO_AT_RISK_TIME_IN_CELL,
            np.where(~(at_risk >= min_at_risk_s), _too_little_time(min_at_risk_s), ""),
        ),
    )


def arrival_cells(
    settings: VisitRateSettings | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The arrival clock's points and cells (s), as the counts of a run's
    reward effect curves are made (``visit_rate.clock_cells``), with the last
    cell's end set to ``inf``: that cell also holds every row beyond the
    clock's range (20 s), where the clock is clamped, so it has no defined end.

    Parameters
    ----------
    settings : VisitRateSettings, optional
        The run's settings (its ``axis_constant_s``); by default the series'.

    Returns
    -------
    points : np.ndarray, shape (n_cells,)
    edges : np.ndarray, shape (n_cells + 1,)
        Cell ``j`` is ``[edges[j], edges[j + 1])``; ``edges[-1]`` is ``inf``.
    """
    points, edges = clock_cells(ARRIVAL, settings or VisitRateSettings())
    edges = edges.copy()
    edges[-1] = np.inf
    return points, edges


def observed_rates(
    curves: pd.DataFrame,
    *,
    min_at_risk_s: float = MIN_AT_RISK_S,
    cells: tuple[np.ndarray, np.ndarray] | None = None,
    model: str = "joint",
) -> pd.DataFrame:
    """Each animal's observed event rate by kind, reward state and cell of the
    time since arrival: its events over its at-risk seconds, from the counts a
    run stores with its reward effect curves. Nothing is modeled.

    In the stored table the at-risk seconds (``at_risk_s_<state>``) are on the
    rows of kind SWR and No SWR, the same on both (the shared risk set), and
    the events (``swr_events_<state>``, ``no_swr_events_<state>``) on the rows
    of the kind given an event; a point's counts are those of its cell.

    An animal's rate is given wherever it has at-risk time in the cell (0
    when it has no event there): no threshold by default, so the lines run to
    the arrival point (the lead, 2026-12-02); with ``min_at_risk_s`` only
    with at least that many at-risk seconds. No other row is left out. The last cell is
    open-ended: it holds every at-risk second from its start on, past the
    arrival clock's range (20 s), so its width and place on the axis are not defined
    and it has no rate (:data:`OPEN_ENDED_CELL`). Its counts are kept.

    Parameters
    ----------
    curves : pd.DataFrame
        A run's ``reward_effect_curves`` (``animal``, ``fit_by``, ``model``,
        ``kind``, ``time_since_arrival_s``, ``animals_planned`` and the
        counts).
    min_at_risk_s : float
        :data:`MIN_AT_RISK_S` by default.
    cells : (points, edges), optional
        The cells, as :func:`arrival_cells` gives them (its default): the
        table's points must be ``points``; a cell whose end is ``inf`` is
        open-ended.
    model : str
        The model whose rows are read; the counts are data, the same for every
        model.

    Returns
    -------
    pd.DataFrame
        One row per animal, kind (No SWR, SWR), state (:data:`OBSERVED_STATES`)
        and cell: ``animal``, ``kind``, ``state``, ``cell``,
        ``time_since_arrival_s`` (the point), ``cell_start_s``,
        ``cell_end_s``, ``events``, ``at_risk_s``, ``rate`` (events per
        at-risk second, NaN without one) and ``why_no_rate`` (``""`` with a
        rate).

    Raises
    ------
    ValueError
        If a column is missing; the animal fits of the model do not hold
        every planned animal in each of the three kinds, or hold an animal or
        a point twice; the points are not the cells'; or the at-risk seconds
        on the SWR and the No SWR rows differ.
    """
    points, edges = arrival_cells() if cells is None else cells
    states = list(OBSERVED_STATES.values())
    seconds = [f"at_risk_s_{s}" for s in states]
    events = [f"{p}_{s}" for p in _EVENT_PREFIX.values() for s in states]
    require_columns(
        curves,
        ["animal", "fit_by", "model", "kind", _POINT, "animals_planned"]
        + seconds
        + events,
        "The reward effect curves",
    )
    rows = curves[(curves["fit_by"] == "animal") & (curves["model"] == model)]
    planned = sorted(set(",".join(rows["animals_planned"].unique()).split(",")))
    by_kind = {}
    for kind in (*_EVENT_PREFIX, KIND_GIVEN_AN_EVENT):
        of_kind = rows[rows["kind"] == kind]
        missing = sorted(set(planned) - set(of_kind["animal"]))
        if missing or sorted(set(of_kind["animal"])) != planned:
            raise ValueError(
                f"The {kind!r} rows of model {model!r} lack the planned animals "
                f"{missing} (planned {planned}, found "
                f"{sorted(set(of_kind['animal']))})."
            )
        if of_kind.duplicated(["animal", _POINT]).any():
            raise ValueError(f"The {kind!r} rows hold an animal's point twice.")
        for animal, grid in of_kind.groupby("animal")[_POINT]:
            if not np.allclose(np.sort(grid.to_numpy(dtype=float)), points):
                raise ValueError(
                    f"The {kind!r} points of {animal!r} are not the grid of the "
                    f"cells ({len(points)} points)."
                )
        by_kind[kind] = of_kind.sort_values(["animal", _POINT]).reset_index(drop=True)
    swr, no_swr = (by_kind[k][seconds].to_numpy(dtype=float) for k in _EVENT_PREFIX)
    if not np.array_equal(swr, no_swr, equal_nan=True):
        raise ValueError(
            "The at-risk seconds on the SWR and the No SWR rows differ; they are "
            "one risk set and must be the same."
        )
    at_risk_rows, event_rows = by_kind["SWR"], by_kind[KIND_GIVEN_AN_EVENT]
    at = at_risk_rows[_POINT].to_numpy(dtype=float)
    cell = np.abs(at[:, None] - points[None, :]).argmin(axis=1)
    out = []
    for kind, prefix in _EVENT_PREFIX.items():
        for state, column in OBSERVED_STATES.items():
            out.append(
                pd.DataFrame(
                    {
                        "animal": at_risk_rows["animal"].to_numpy(),
                        "kind": kind,
                        "state": state,
                        "cell": cell,
                        _POINT: points[cell],
                        "cell_start_s": edges[cell],
                        "cell_end_s": edges[cell + 1],
                        "events": event_rows[f"{prefix}_{column}"].to_numpy(float),
                        "at_risk_s": at_risk_rows[f"at_risk_s_{column}"].to_numpy(
                            float
                        ),
                    }
                )
            )
    out = pd.concat(out, ignore_index=True)
    at_risk = out["at_risk_s"].to_numpy(dtype=float)
    open_ended = ~np.isfinite(out["cell_end_s"].to_numpy(dtype=float))
    out["why_no_rate"] = no_rate_reasons(at_risk, open_ended, min_at_risk_s)
    out["rate"] = np.divide(
        out["events"].to_numpy(dtype=float),
        at_risk,
        out=np.full(len(out), np.nan),
        where=out["why_no_rate"].to_numpy() == "",
    )
    return out


def summarize_observed_rates(rates: pd.DataFrame) -> pd.DataFrame:
    """The observed rate over the animals at each kind, state and cell: the
    mean of the rates of the animals that have one, with the t interval over
    them (``shared_statistics.animal_mean_interval``; NaN with fewer than
    two), and their number (``n_animals_with_value``): no animal's missing
    cell hides the mean (the lead, 2026-12-02).

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`observed_rates`.

    Returns
    -------
    pd.DataFrame
        One row per kind, state and cell: ``kind``, ``state``, ``cell``,
        ``time_since_arrival_s``, ``cell_start_s``, ``cell_end_s``,
        ``estimate``, ``low``, ``high`` (NaN where no animal has a rate),
        ``n_animals`` and ``n_animals_with_value`` (the animals with a rate),
        ``n_animals_without_rate``,
        ``animals_without_rate`` (their names, comma-separated), and
        ``events`` and ``at_risk_s`` summed over the animals.
    """
    keys = ["kind", "state", "cell", _POINT, "cell_start_s", "cell_end_s"]
    out = []
    for key, rows in rates.groupby(keys, sort=False):
        rate = rows.set_index("animal")["rate"]
        without = sorted(rate.index[~np.isfinite(rate.to_numpy(dtype=float))])
        summary = animal_mean_interval(rate)
        out.append(
            {
                **dict(zip(keys, key, strict=True)),
                "estimate": summary["estimate"],
                "low": summary["low"],
                "high": summary["high"],
                "n_animals": len(rate) - len(without),
                "n_animals_with_value": len(rate) - len(without),
                "n_animals_without_rate": len(without),
                "animals_without_rate": ",".join(without),
                "events": rows["events"].sum(),
                "at_risk_s": rows["at_risk_s"].sum(),
            }
        )
    return pd.DataFrame(out)
