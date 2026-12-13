"""Plain rates of each kind: events per at-risk second inside the well visits.

The rows are those of the rate series (``visit_cohort.cohort_rows``): the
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
:func:`summarize_observed_rates`) are read from the same rows: in each cell of
a visit clock (``series_form.observed_cells``: equal cells on a linear axis),
each animal's events of a kind over the at-risk seconds of a reward state.
The observed rates by the visits since and until a patch switch
(:func:`observed_count_rates`, :func:`summarize_observed_count_rates`) are
each animal's events of a kind over its at-risk seconds in the visits at each
count, over the whole visit. Nothing is modeled or adjusted.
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

from ..observed_cells import (
    AXES,
    MIN_AT_RISK_S,
    animals_without,
    axis_cells,
    bin_cells,
    cell_totals,
    cells_over_animals,
    interval_columns,
    no_rate_reasons,
    with_rates,
)
from ..visit_covariates import SINCE_PATCH_SWITCH, UNTIL_PATCH_SWITCH
from ..visit_design import EVENT_KINDS
from .models import (
    COUNT_FLAG,
    EXPOSURE,
    RESPONSE,
    UNIT,
    CohortRows,
    curve_applies,
)

__all__ = [
    "ALL_VISITS",
    "COUNT_COLUMNS",
    "PATCH_COUNTS",
    "NO_AT_RISK_TIME",
    "cell_rate_ratios",
    "observed_count_rates",
    "observed_rates",
    "plain_rates",
    "summarize_observed_count_rates",
    "summarize_observed_rates",
    "summarize_plain_rates",
    "summarize_rate_ratio",
    "visits_at_risk_shares",
    "window_rates",
]

#: The counts of each unit's rate.
COUNT_COLUMNS: tuple[str, ...] = ("events", "at_risk_s", "visits", "bins")
#: Why a unit has no rate: it has no at-risk second (the one reason).
NO_AT_RISK_TIME = "no at-risk time"


def session_counts(rows: pd.DataFrame) -> dict[str, float]:
    """One session's (or any rows') counts: the event starts, the at-risk
    seconds, the visits and the bins (:data:`COUNT_COLUMNS`)."""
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
        Each session's rows of one kind (``visit_cohort.cohort_rows``), as
        ``fit.fit_visit_rate`` takes them.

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
            {**dict(zip(SESSION_COLUMNS, key, strict=True)), **session_counts(r.rows)}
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


def summarize_rate_ratio(rates: pd.DataFrame) -> dict[str, float]:
    """The log ratio of the No SWR to the SWR plain rate within each animal,
    over the animals.

    The two kinds share their bins and at-risk seconds, so an animal's ratio
    is its No SWR events over its SWR events. It is summarized on the log
    scale, as the series' other ratios are, so the ratio taken the other way
    is one over this one.

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`plain_rates` of both kinds, concatenated; its animal rows are
        read.

    Returns
    -------
    dict
        ``shared_statistics.animal_mean_interval`` of the animals' log ratios
        (``series_readings.as_ratio`` gives the ratio) and
        ``n_units_without_value``, the animals with no log ratio (no at-risk
        second, or no event of a kind).

    Raises
    ------
    ValueError
        If the two kinds do not have the same animals with the same at-risk
        seconds.
    """
    animals = rates[rates["fit_by"] == "animal"]
    swr, no_swr = (
        animals[animals["kind"] == kind].set_index("animal").sort_index()
        for kind in ("SWR", "No SWR")
    )
    if not swr["at_risk_s"].equals(no_swr["at_risk_s"]):
        raise ValueError(
            "The plain rates of the two kinds are not over the same animals and "
            "at-risk seconds."
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log(no_swr["rate"]) - np.log(swr["rate"])
    return {
        **animal_mean_interval(log_ratio),
        "n_units_without_value": int((~np.isfinite(log_ratio)).sum()),
    }


#: The state of every visit together (each animal's events over its
#: at-risk seconds of every state, each visit counted once): Figure 4a.
ALL_VISITS = "all"


def observed_rates(
    cohort: Mapping[SessionKey, CohortRows],
    *,
    axis: str = "arrival",
    min_at_risk_s: float = MIN_AT_RISK_S,
) -> pd.DataFrame:
    """Each animal's observed event rate of one kind by reward state and cell
    of a visit clock: its events over its at-risk seconds. Nothing is
    modeled.

    The cells are ``series_form.observed_cells``: equal cells on a linear
    axis from the arrival (or the final poke-out), each point its cell's
    middle (the lead, 2026-12-02). An animal's rate is given wherever it has
    at-risk time in the cell (0 when it has no event there): no threshold by
    default, so the lines run to the arrival and the leaving point (the lead,
    2026-12-02); with ``min_at_risk_s`` only with at least that many at-risk
    seconds. No row is left out. The last cell is open-ended: it holds every
    at-risk second past the clock's range, so its width and place on the
    axis are not defined and it has no rate (:data:`OPEN_ENDED_CELL`). Its
    counts are kept.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of one event kind (``visit_cohort.cohort_rows``).
    axis : {"arrival", "leaving"}
        The visit clock (:data:`AXES`).
    min_at_risk_s : float
        :data:`MIN_AT_RISK_S` by default.

    Returns
    -------
    pd.DataFrame
        One row per animal, state (:data:`OBSERVED_STATES`, and
        :data:`ALL_VISITS`: the bins of every state together) and cell:
        ``animal``, ``kind``, ``axis``, ``state``, ``cell``, ``point`` (the
        cell's middle, s; NaN for the open-ended cell), ``cell_start_s``,
        ``cell_end_s``, ``at_risk_s``, ``visits``, ``events``, ``rate``
        (events per at-risk second, NaN without one) and ``why_no_rate``
        (``""`` with a rate).

    Raises
    ------
    ValueError
        If the sessions are not of one event kind, ``axis`` is not a visit
        clock, or a column is missing.
    """
    kinds = sorted({rows.kind for rows in cohort.values()})
    if len(kinds) != 1 or kinds[0] not in EVENT_KINDS:
        raise ValueError(f"the sessions of one event kind, not {kinds}")
    points, edges = axis_cells(axis)
    out = []
    for animal in sorted({key[0] for key in cohort}):
        sessions = [
            bin_cells(rows.rows, edges, AXES[axis])
            for key, rows in cohort.items()
            if key[0] == animal
        ]
        out.append(cell_totals(sessions, points, edges).assign(animal=animal))
        # every visit together: the bins of every state as one
        pooled = cell_totals([b.assign(state=0) for b in sessions], points, edges).iloc[
            : points.size
        ]
        out.append(pooled.assign(state=ALL_VISITS, animal=animal))
    out = with_rates(
        pd.concat(out, ignore_index=True), {"rate": "events"}, min_at_risk_s
    )
    out["kind"] = kinds[0]
    out["axis"] = axis
    return out[
        [
            "animal",
            "kind",
            "axis",
            "state",
            "cell",
            "point",
            "cell_start_s",
            "cell_end_s",
            "at_risk_s",
            "visits",
            "events",
            "rate",
            "why_no_rate",
        ]
    ]


#: The counts of the visits beside a patch switch whose observed rates are
#: stored (Figure 4c; the lead, 2026-12-13): the visits since the switch into
#: the present patch (0 the first visit after it) and until the switch out of
#: it (0 the last visit before it), each over the visits its model curve is
#: about (``models.curve_applies``: after the session's first switch; in a
#: stay that a switch ends).
PATCH_COUNTS: tuple[str, ...] = (SINCE_PATCH_SWITCH, UNTIL_PATCH_SWITCH)


def observed_count_rates(
    cohort: Mapping[SessionKey, CohortRows],
    count: str,
    *,
    min_at_risk_s: float = MIN_AT_RISK_S,
) -> pd.DataFrame:
    """Each animal's observed event rate of one kind at each value of a
    visit count (:data:`PATCH_COUNTS`): its events over its at-risk seconds
    in the visits with that count, every bin of the visit and every reward
    state together, over the visits the count's model curve is about
    (``models.curve_applies``). Nothing is modeled; every count is kept, with
    its counts (no count is cut).

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to CohortRows
        Each session's rows of one event kind (``visit_cohort.cohort_rows``).
    count : str
        The count's column of the cohort rows.
    min_at_risk_s : float
        :data:`MIN_AT_RISK_S` by default.

    Returns
    -------
    pd.DataFrame
        One row per animal and value of the count with at-risk time:
        ``animal``, ``kind``, ``count`` (the column's name), ``n`` (its
        value), ``at_risk_s``, ``visits`` (each session's visits apart),
        ``events``, ``rate`` (events per at-risk second) and ``why_no_rate``
        (``""`` with a rate).

    Raises
    ------
    ValueError
        If the sessions are not of one event kind, or a column is missing.
    """
    kinds = sorted({rows.kind for rows in cohort.values()})
    if len(kinds) != 1 or kinds[0] not in EVENT_KINDS:
        raise ValueError(f"the sessions of one event kind, not {kinds}")
    parts = []
    for (animal, *_), rows in cohort.items():
        bins = rows.rows
        require_columns(
            bins,
            [EXPOSURE, RESPONSE, UNIT, count, COUNT_FLAG[count]],
            "the cohort rows",
        )
        kept = bins.loc[curve_applies(bins, count)]
        parts.append(
            pd.DataFrame(
                {
                    "animal": animal,
                    "session": len(parts),
                    "n": kept[count].to_numpy(dtype=float),
                    "visit": kept[UNIT].to_numpy(),
                    "at_risk_s": kept[EXPOSURE].to_numpy(dtype=float),
                    "events": kept[RESPONSE].to_numpy(dtype=float),
                }
            )
        )
    bins = pd.concat(parts, ignore_index=True)
    by = bins.groupby(["animal", "n"])
    out = by[["at_risk_s", "events"]].sum()
    out["visits"] = (
        bins.groupby(["animal", "n", "session"])["visit"]
        .nunique()
        .groupby(level=[0, 1])
        .sum()
    )
    out = out.reset_index()
    at_risk = out["at_risk_s"].to_numpy(dtype=float)
    out["why_no_rate"] = no_rate_reasons(
        at_risk, np.zeros(len(out), bool), min_at_risk_s
    )
    out["rate"] = np.divide(
        out["events"].to_numpy(dtype=float),
        at_risk,
        out=np.full(len(out), np.nan),
        where=out["why_no_rate"].to_numpy() == "",
    )
    out["kind"] = kinds[0]
    out["count"] = count
    return out[
        [
            "animal",
            "kind",
            "count",
            "n",
            "at_risk_s",
            "visits",
            "events",
            "rate",
            "why_no_rate",
        ]
    ]


def summarize_observed_count_rates(rates: pd.DataFrame) -> pd.DataFrame:
    """The observed rate over the animals at each kind, count and value
    (:func:`observed_count_rates`), as :func:`summarize_observed_rates` sums
    its cells: the mean of the rates of the animals that have one, with the t
    interval over them, the animals without a rate counted and named, and
    ``events``, ``at_risk_s`` and ``visits`` summed over the animals."""
    out = []
    for entry, rows in cells_over_animals(rates, ["kind", "count", "n"]):
        rate = rows["rate"]
        has = rate.index[np.isfinite(rate.to_numpy(dtype=float))]
        out.append(
            {
                **entry,
                **interval_columns(animal_mean_interval(rate)),
                **animals_without(rate.index, has, "rate"),
                "events": rows["events"].sum(),
                "at_risk_s": rows["at_risk_s"].sum(),
                "visits": rows["visits"].sum(),
            }
        )
    return pd.DataFrame(out)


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
        One row per kind, axis, state and cell: ``kind``, ``axis``,
        ``state``, ``cell``, ``point``, ``cell_start_s``, ``cell_end_s``,
        ``estimate``, ``low``, ``high`` (NaN where no animal has a rate),
        ``n_animals`` and ``n_animals_with_value`` (the animals with a rate),
        ``n_animals_without_rate``,
        ``animals_without_rate`` (their names, comma-separated), and
        ``events`` and ``at_risk_s`` summed over the animals.
    """
    keys = ["kind", "axis", "state", "cell", "point", "cell_start_s", "cell_end_s"]
    out = []
    for entry, rows in cells_over_animals(rates, keys, dropna=False):
        rate = rows["rate"]
        has = rate.index[np.isfinite(rate.to_numpy(dtype=float))]
        out.append(
            {
                **entry,
                **interval_columns(animal_mean_interval(rate)),
                **animals_without(rate.index, has, "rate"),
                "events": rows["events"].sum(),
                "at_risk_s": rows["at_risk_s"].sum(),
            }
        )
    return pd.DataFrame(out)


def _line(rates: pd.DataFrame, kind: str, axis: str, state: str) -> pd.DataFrame:
    """The rows of one kind, axis and state of :func:`observed_rates`."""
    rows = rates[
        (rates["kind"] == kind) & (rates["axis"] == axis) & (rates["state"] == state)
    ]
    if rows.empty:
        raise ValueError(f"No observed rate of {kind}, {axis}, {state}.")
    return rows


def _cells_of(rows: pd.DataFrame, start_s: float, end_s: float) -> pd.DataFrame:
    """The rows of the cells that tile ``[start_s, end_s)`` exactly; refuse a
    window whose edges are not cell edges."""
    inside = rows[
        (rows["cell_start_s"] >= start_s - 1e-9) & (rows["cell_end_s"] <= end_s + 1e-9)
    ]
    edges = sorted(set(inside["cell_start_s"]) | set(inside["cell_end_s"]))
    if (
        inside.empty
        or not np.isclose(edges[0], start_s)
        or not np.isclose(edges[-1], end_s)
    ):
        raise ValueError(
            f"[{start_s:g}, {end_s:g}) s is not a run of whole cells of the clock."
        )
    return inside


def window_rates(
    rates: pd.DataFrame, axis: str, state: str, start_s: float, end_s: float
) -> pd.DataFrame:
    """Each kind's observed rate in a window of whole cells of a visit clock:
    each animal's events in the window's cells over its at-risk seconds there,
    then the mean over the animals with the t interval over them
    (``shared_statistics.animal_mean_interval``).

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`observed_rates` (each animal's cells).
    axis, state : str
        The clock (:data:`AXES`) and the reward state (:data:`OBSERVED_STATES`
        or :data:`ALL_VISITS`).
    start_s, end_s : float
        The window, ``[start_s, end_s)`` s on the clock: whole cells.

    Returns
    -------
    pd.DataFrame
        One row per kind: ``kind``, ``estimate``, ``low``, ``high``,
        ``n_animals`` (with at-risk time in the window),
        ``n_animals_same_sign``, ``events`` and ``at_risk_s`` (summed over the
        animals).

    Raises
    ------
    ValueError
        If the window is not a run of whole cells, or a line is missing.
    """
    out = []
    for kind in sorted(rates["kind"].unique()):
        cells = _cells_of(_line(rates, kind, axis, state), start_s, end_s)
        per_animal = cells.groupby("animal")[["events", "at_risk_s"]].sum()
        with_time = per_animal[per_animal["at_risk_s"] > 0]
        summary = animal_mean_interval(with_time["events"] / with_time["at_risk_s"])
        out.append(
            {
                "kind": kind,
                "estimate": summary["estimate"],
                "low": summary["low"],
                "high": summary["high"],
                "n_animals": summary["n_animals"],
                "n_animals_same_sign": summary["n_animals_same_sign"],
                "events": float(per_animal["events"].sum()),
                "at_risk_s": float(per_animal["at_risk_s"].sum()),
            }
        )
    return pd.DataFrame(out)


def cell_rate_ratios(
    rates: pd.DataFrame,
    axis: str,
    state: str,
    cell: tuple[float, float],
    reference: tuple[float, float],
) -> pd.DataFrame:
    """Each animal's observed rate in one cell over its rate in a reference
    cell of the same clock, and the lowest and highest animal, by kind.

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`observed_rates` (each animal's cells).
    axis, state : str
        The clock and the reward state, as :func:`window_rates`.
    cell, reference : (float, float)
        Each cell's ``(cell_start_s, cell_end_s)`` on the clock.

    Returns
    -------
    pd.DataFrame
        One row per kind: ``kind``, ``lowest``, ``highest`` (the animals'
        ratios), ``lowest_animal``, ``highest_animal``, ``n_animals`` (with a
        rate in both cells and a positive rate in the reference) and
        ``n_animals_below_one``.

    Raises
    ------
    ValueError
        If a cell is not one cell of the clock, or no animal has a ratio.
    """
    out = []
    for kind in sorted(rates["kind"].unique()):
        rows = _line(rates, kind, axis, state)
        by = {}
        for name, (start, end) in (("cell", cell), ("reference", reference)):
            one = _cells_of(rows, start, end)
            if one["cell"].nunique() != 1:
                raise ValueError(f"[{start:g}, {end:g}) s is not one cell.")
            by[name] = one.set_index("animal")["rate"]
        ratio = (by["cell"] / by["reference"].where(by["reference"] > 0)).dropna()
        if ratio.empty:
            raise ValueError(f"No animal has a {kind} rate in both cells.")
        out.append(
            {
                "kind": kind,
                "lowest": float(ratio.min()),
                "highest": float(ratio.max()),
                "lowest_animal": ratio.idxmin(),
                "highest_animal": ratio.idxmax(),
                "n_animals": len(ratio),
                "n_animals_below_one": int((ratio < 1).sum()),
            }
        )
    return pd.DataFrame(out)


def visits_at_risk_shares(
    rates: pd.DataFrame, axis: str, state: str, starts_s: tuple[float, ...]
) -> pd.DataFrame:
    """The share of visits still at risk in later cells of a visit clock:
    the visits with at-risk time in the cell that starts at each of
    ``starts_s``, summed over the animals, over those of the clock's first
    cell, by kind.

    Parameters
    ----------
    rates : pd.DataFrame
        :func:`observed_rates` (each animal's cells, with ``visits``).
    axis, state : str
        The clock and the reward state, as :func:`window_rates`.
    starts_s : tuple of float
        The cells' starts (s on the clock).

    Returns
    -------
    pd.DataFrame
        One row per kind and cell: ``kind``, ``cell_start_s``,
        ``cell_end_s``, ``visits`` (summed over the animals),
        ``visits_first_cell`` and ``share``.

    Raises
    ------
    ValueError
        If a start is not the start of one cell of the clock, or the first
        cell has no visit.
    """
    out = []
    for kind in sorted(rates["kind"].unique()):
        rows = _line(rates, kind, axis, state)
        by_cell = rows.groupby(["cell_start_s", "cell_end_s"], as_index=False)[
            "visits"
        ].sum()
        by_cell = by_cell.sort_values("cell_start_s")
        first = float(by_cell["visits"].iloc[0])
        if not first > 0:
            raise ValueError(f"The first cell of {kind} ({axis}) has no visit.")
        for start in starts_s:
            cell = by_cell[np.isclose(by_cell["cell_start_s"], start)]
            if len(cell) != 1:
                raise ValueError(f"{start:g} s is not the start of one cell.")
            row = cell.iloc[0]
            out.append(
                {
                    "kind": kind,
                    "cell_start_s": float(row["cell_start_s"]),
                    "cell_end_s": float(row["cell_end_s"]),
                    "visits": float(row["visits"]),
                    "visits_first_cell": first,
                    "share": float(row["visits"]) / first,
                }
            )
    return pd.DataFrame(out)
