"""The drop of the rate before leaving that the event rule alone gives.

An analyzed event is immobile as a whole and lies wholly outside excluded
time (``event_definition.immobility``, ``event_definition.analyzed_time``).
So an event that starts in a bin is analyzed only if it ends before the bin's
limit: the end of the bin's stop (the animal moves) or the start of the next
excluded time, whichever is first. An event that starts inside a visit and
ends after the final poke-out is analyzed (``spans_visit_end``); the limit is
the stop's end, not the poke-out. Near the limit some events that start are
not analyzed, so the rate of analyzed events falls there even if the rate of
event starts does not change. On the leaving clock (the time until the final
poke-out) this gives a drop in the last moments of a visit.

This module gives that drop from the design alone: the bins' room to their
limit and the durations of the kind's analyzed events. No event count and no
fit is read: every number is a design count. With a constant rate of starts
and durations independent of the start time, the share of starts in a bin
that the rule loses is the mean over the durations ``d`` of the share of the
bin from which an event of length ``d`` ends past the limit
(:func:`lost_share`); in a cell of the leaving clock the drop of the log rate
is ``log(1 - s)``, ``s`` the share averaged over the cell's bins weighted by
their at-risk seconds (:func:`expected_drop`). An event is analyzed when it
ends before the limit; the dead time after its end
(``parameters.NON_LOCAL_DEAD_TIME_S``) need not, so the lost share does not
depend on it, and only the weights (the bins' at-risk seconds, which exclude
the dead time) do. The model's exposure is not corrected for it: the drop is drawn beside the fitted leaving curve. The
fitted curve sums to zero over its unit's bins (each bin once), so only its
shape compares with the drop; ``expected_drop(..., center=True)`` puts the
drop on the same centering.

What the drop leaves out, so that it is a lower bound of the drop's size:

- The time that a lost event holds. A non-local run that the rule drops is
  dropped whole where the events are detected
  (``nonlocal_event_rule.detect_nonlocal_events`` ->
  ``immobility.build_speed_eligible_event_cohort`` ->
  ``immobility.filter_event_intervals_by_speed``, which logs only how many it
  removed), so it is in no label, no event table and no list of dropped
  events; an event dropped for excluded time is listed only in the decode
  frames (``analyzed_time.artifact_event_drops``), not in the canonical
  tables. Its time and the dead time after it therefore stay in the at-risk
  seconds, while no analyzed event can start in them. Lost events of BOTH kinds do this. In simulation
  (``tests/analysis/replay_models/rate/test_event_rule_drop.py``: 2 events/s
  of the kind and 4/s of the other) the drop within 0.1 s of the poke-out
  was 0.07 larger than this function's (simulation, not a result). The
  module does not model it from rates.
- The durations of the events that are analyzed are those that fit before
  their limit, so they are a little short of the durations of every event
  that starts; the drop is a little small for that reason too.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_analyzed_events,
)
from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval
from continuum_swr_replay.columns import require_columns

from ..visit_design import EVENT_KINDS, TIME_TOLERANCE_S
from .models import EXPOSURE, LEAVING, VisitRateSettings, cell_index, clock_cells

__all__ = [
    "ROOM_END",
    "ROOM_START",
    "bin_rooms",
    "drop_over_animals",
    "event_durations",
    "expected_drop",
    "lost_share",
]

#: The seconds from a bin's start to its limit.
ROOM_START = "room_start_s"

#: The seconds from a bin's end to its limit.
ROOM_END = "room_end_s"

#: The smallest bin width the lost share divides by.
_MIN_WIDTH_S = 1e-12


def bin_rooms(
    rows: pd.DataFrame, stop_table: pd.DataFrame, excluded_intervals: pd.DataFrame
) -> pd.DataFrame:
    """Each bin's room to its limit, at its start and at its end.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's bins (``visit_cohort.cohort_rows``): ``stop_id``,
        ``bin_start_s`` and ``bin_end_s``.
    stop_table : pd.DataFrame
        The session's stops: ``stop_id`` (one row per stop) and ``stop_end``.
    excluded_intervals : pd.DataFrame
        The session's excluded time (``start_time``, ``end_time``;
        ``event_definition.analyzed_time.excluded_intervals``).

    Returns
    -------
    pd.DataFrame, shape (n_bins, 2)
        :data:`ROOM_START` and :data:`ROOM_END` (s), indexed as ``rows``: the
        limit (the bin's stop's end, or the start of the first excluded time
        at or after the bin's end, whichever is first) less the bin's start
        and end.

    Raises
    ------
    ValueError
        If a column is missing, a stop has more than one row in
        ``stop_table``, or a bin's stop is not in it.
    """
    require_columns(rows, ["stop_id", "bin_start_s", "bin_end_s"], "the bins")
    require_columns(stop_table, ["stop_id", "stop_end"], "the stops")
    require_columns(excluded_intervals, ["start_time"], "the excluded time")
    start = rows["bin_start_s"].to_numpy(dtype=float)
    end = rows["bin_end_s"].to_numpy(dtype=float)
    stop_end = (
        rows[["stop_id"]]
        .merge(
            stop_table[["stop_id", "stop_end"]],
            on="stop_id",
            how="left",
            validate="many_to_one",
        )
        .loc[:, "stop_end"]
        .to_numpy(dtype=float)
    )
    if not np.isfinite(stop_end).all():
        raise ValueError("a bin's stop is not in the stop table")
    excluded = np.sort(excluded_intervals["start_time"].to_numpy(dtype=float))
    after = np.searchsorted(excluded, end - TIME_TOLERANCE_S, side="left")
    next_excluded = np.append(excluded, np.inf)[after]
    limit = np.minimum(stop_end, next_excluded)
    return pd.DataFrame(
        {ROOM_START: limit - start, ROOM_END: limit - end}, index=rows.index
    )


def event_durations(
    events: pd.DataFrame,
    kind: str,
    *,
    cap_s: float | None,
    active_exclusions: Sequence[str] | None,
) -> np.ndarray:
    """The durations (s, end less start) of the analyzed events of a kind:
    those that start inside a visit, no later than the run's cap, without an
    active analysis exclusion (``cohort_selection.select_analyzed_events`` with
    the run's ``cap_s`` and ``active_exclusions``): the events the run
    analyzes.

    The span from the first to the last sample, not ``event_duration_s`` (one
    sample longer): the question is whether the event's last sample comes
    before the bin's limit. The time an event takes out of the at-risk time is
    another quantity, ``[start, end + dead time)``, the span plus the dead
    time (``visit_design.visit_timebins``).

    Parameters
    ----------
    events : pd.DataFrame
        The non-local event table, or a part: ``is_swr``, ``visit_context``,
        ``event_start_s`` and ``event_end_s``.
    kind : {"SWR", "No SWR"}
    cap_s : float or None
        The run's cap on the time since arrival (``VisitRateSettings.
        visit_time_cap_s``; None, no cap).
    active_exclusions : sequence of str or None
        The run's active analysis exclusions (``VisitRateSettings.
        analysis_exclusions``; None, the default set).

    Returns
    -------
    np.ndarray, shape (n_events,)
    """
    require_columns(events, ["is_swr", "event_start_s", "event_end_s"], "the events")
    selected = select_analyzed_events(
        events, cap_s=cap_s, active_exclusions=active_exclusions
    )
    of_kind = selected[selected["is_swr"] == EVENT_KINDS[kind]]
    return (of_kind["event_end_s"] - of_kind["event_start_s"]).to_numpy(dtype=float)


def _mean_excess(sorted_durations: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The mean over the durations of ``max(d - x, 0)``, for each ``x``."""
    n = sorted_durations.size
    total = np.concatenate([[0.0], np.cumsum(sorted_durations)])
    below = np.searchsorted(sorted_durations, x, side="right")
    return ((total[n] - total[below]) - (n - below) * x) / n


def lost_share(
    room_start_s: np.ndarray, room_end_s: np.ndarray, durations_s: np.ndarray
) -> np.ndarray:
    """The share of each bin's starts that the event rule loses.

    A start at time ``t`` of the bin, with the room ``r(t)`` to the limit
    (from ``room_start_s`` down to ``room_end_s``), is lost when its event's
    duration ``d`` is more than ``r(t)``. Over a bin of width ``w`` that
    share is ``clip(d - r_end, 0, w) / w``; this is its mean over the
    durations, in closed form:
    ``(E[(d - r_end)+] - E[(d - r_start)+]) / w``.

    Parameters
    ----------
    room_start_s, room_end_s : np.ndarray, shape (n_bins,)
        The room at the bin's start and end (s).
    durations_s : np.ndarray, shape (n_durations,)
        The durations of the kind's analyzed events (s; :func:`event_durations`).

    Returns
    -------
    np.ndarray, shape (n_bins,)
        In [0, 1].

    Raises
    ------
    ValueError
        With no duration, or a duration that is not finite.
    """
    durations = np.sort(np.asarray(durations_s, dtype=float))
    if durations.size == 0 or not np.isfinite(durations).all():
        raise ValueError("the lost share needs finite durations")
    r_start = np.asarray(room_start_s, dtype=float)
    r_end = np.asarray(room_end_s, dtype=float)
    width = np.maximum(r_start - r_end, _MIN_WIDTH_S)
    lost = _mean_excess(durations, r_end) - _mean_excess(durations, r_start)
    return np.clip(lost / width, 0.0, 1.0)


def expected_drop(
    rows: pd.DataFrame,
    durations_s: np.ndarray,
    *,
    settings: VisitRateSettings | None = None,
    edges: np.ndarray | None = None,
    center: bool = False,
) -> pd.DataFrame:
    """The drop of the log rate on the leaving clock that the event rule
    alone gives, in each cell: a design count.

    Parameters
    ----------
    rows : pd.DataFrame
        Bins of one kind's rows: ``series_form.LEAVING`` (s),
        ``visit_cohort.EXPOSURE`` (at-risk s), :data:`ROOM_START` and
        :data:`ROOM_END` (:func:`bin_rooms`).
    durations_s : np.ndarray, shape (n_durations,)
        The kind's durations (:func:`event_durations`).
    settings : VisitRateSettings, optional
        When ``edges`` is None, the cells are the leaving clock's
        (``series_form.clock_cells``) at these settings (the default
        settings if None), so that the drop joins the fitted leaving curve
        (``summaries.clock_curves``) on ``point``.
    edges : np.ndarray, shape (n_cells + 1,), optional
        Other cells (s): cell ``j`` is ``[edges[j], edges[j + 1])``.
    center : bool
        False (the default): the drop against no loss. True: the drop less
        its mean over the rows' bins, each bin once at its cell's value, the
        centering of the fitted leaving curve (which sums to zero over its
        unit's bins), so that the two are drawn on one axis; ``rows`` are
        then the unit's rows. The mean is over the bins of the cells with a
        finite drop: a cell that loses every start (``lost_share`` 1, a drop
        of ``-inf``) or has no at-risk second (NaN) keeps its value, and its
        bins are counted in ``bins_not_centered``.

    Returns
    -------
    pd.DataFrame
        One row per cell: ``point`` (the leaving curve's grid point; NaN for
        cells given by ``edges``), ``cell_low_s``, ``cell_high_s``, ``bins``,
        ``at_risk_s``, ``lost_share`` (the at-risk weighted mean of
        :func:`lost_share` over the cell's bins), ``log_rate_drop``
        (``log(1 - lost_share)``, less its mean over the bins of the cells
        with a finite drop with ``center``; NaN for a cell with no at-risk
        second, ``-inf`` for a cell that loses every start) and
        ``bins_not_centered`` (with ``center``, the bins of a cell whose drop
        is not finite, which the mean leaves out; 0 without ``center``). The
        last cell also holds the bins beyond the last edge.

    Raises
    ------
    ValueError
        If a bin's leaving clock is below the first edge or not finite.
    """
    require_columns(rows, [LEAVING, EXPOSURE, ROOM_START, ROOM_END], "the bins")
    if edges is None:
        points, edges = clock_cells(LEAVING, settings or VisitRateSettings())
    else:
        edges = np.asarray(edges, dtype=float)
        points = np.full(edges.size - 1, np.nan)
    cell = cell_index(rows[LEAVING].to_numpy(dtype=float), edges, name=LEAVING)
    weight = rows[EXPOSURE].to_numpy(dtype=float)
    share = lost_share(
        rows[ROOM_START].to_numpy(dtype=float),
        rows[ROOM_END].to_numpy(dtype=float),
        durations_s,
    )
    n_cells = edges.size - 1
    at_risk = np.bincount(cell, weights=weight, minlength=n_cells)
    lost = np.bincount(cell, weights=weight * share, minlength=n_cells)
    mean_share = np.divide(
        lost, at_risk, out=np.full(n_cells, np.nan), where=at_risk > 0
    )
    with np.errstate(divide="ignore"):
        drop = np.log1p(-mean_share)
    bins = np.bincount(cell, minlength=n_cells)
    not_centered = np.zeros(n_cells, dtype=int)
    if center:
        finite = np.isfinite(drop)
        if finite.any():
            drop = np.where(finite, drop - drop[cell[finite[cell]]].mean(), drop)
        not_centered = np.where(finite, 0, bins)
    return pd.DataFrame(
        {
            "point": points,
            "cell_low_s": edges[:-1],
            "cell_high_s": edges[1:],
            "bins": bins,
            "at_risk_s": at_risk,
            "lost_share": mean_share,
            "log_rate_drop": drop,
            "bins_not_centered": not_centered,
        }
    )


def drop_over_animals(drop: pd.DataFrame, kind: str) -> pd.Series:
    """The mean over the animals of the centered drop of one kind, at each
    point of the leaving clock: what S4m draws beside the leaving curve.

    Parameters
    ----------
    drop : pd.DataFrame
        The stored drops (``summaries/event_rule_drop.parquet``): one row per
        unit, kind, centering and cell, with ``animal``, ``fit_by``, ``kind``,
        ``centered``, ``point`` and ``log_rate_drop`` (:func:`expected_drop`).
    kind : str

    Returns
    -------
    pd.Series
        By ``point`` (sorted), the mean of the animal units' centered
        ``log_rate_drop``. A drop that is not finite at a point (a cell that
        loses every start, or has no at-risk second) makes the mean there not
        finite.

    Raises
    ------
    ValueError
        If the kind has no centered animal drop, an animal has more than one
        at a point, or an animal of the kind has none at a point where another
        has one (the mean there would be over fewer animals).

    Notes
    -----
    Each animal's drop and fitted leaving curve are both centered over the
    animal's bins, and the curve over the animals is the mean of the animals'
    curves as this is the mean of their drops; but the two are not centered on
    the same values. The fitted curve sums to zero over the bins at each bin's
    own time; the drop is centered at each bin's cell value (its grid point),
    and the summaries store the curve only at the grid points, so the drop
    cannot be centered on the curve's values from them. The curve's mean over
    the bins at the grid points is therefore not exactly zero, and the drawn
    drop can sit off the curve by a constant level: in the draft run
    ``real-draft1__response-real``, up to about 0.035 on the log scale for an
    animal (the SWR curve's mean, less for No SWR), small beside the drop. Only
    the shapes compare.
    """
    require_columns(
        drop,
        ["animal", "fit_by", "kind", "centered", "point", "log_rate_drop"],
        "the drops",
    )
    rows = drop[
        (drop["kind"] == kind) & (drop["fit_by"] == "animal") & drop["centered"]
    ]
    if rows.empty:
        raise ValueError(f"No centered drop of an animal for kind {kind!r}.")
    if rows.duplicated(["animal", "point"]).any():
        raise ValueError(f"An animal has more than one drop at a point ({kind!r}).")
    grid = pd.MultiIndex.from_product(
        [sorted(rows["animal"].unique()), sorted(rows["point"].unique())],
        names=["animal", "point"],
    )
    missing = grid.difference(pd.MultiIndex.from_frame(rows[["animal", "point"]]))
    if len(missing):
        raise ValueError(
            f"{len(missing)} (animal, point) pairs of kind {kind!r} have no drop, "
            f"first {missing[0]!r}: the mean over the animals there would be "
            "over fewer animals."
        )
    return rows.groupby("point")["log_rate_drop"].mean()


def drop_contrast(
    drop: pd.DataFrame, kind: str, point: float, against: float
) -> dict[str, float]:
    """The rate ratio that the event rule alone gives between two points of
    the leaving clock: each animal's drop at ``point`` less its drop at
    ``against`` (log scale; the centering cancels), then the mean over the
    animals with the t interval over them
    (``shared_statistics.animal_mean_interval``) and the lowest and highest
    animal. The model's leaving curve read at the same two points compares
    with it.

    Parameters
    ----------
    drop : pd.DataFrame
        The stored drops, as :func:`drop_over_animals` reads them.
    kind : str
    point, against : float
        Two points of the drops' grid (the leaving curve's).

    Returns
    -------
    dict
        ``estimate``, ``low``, ``high``, ``lowest``, ``highest`` (log rate
        ratios) and ``n_animals``.

    Raises
    ------
    ValueError
        If an animal lacks one of the two points, or has one twice.
    """
    rows = drop[
        (drop["kind"] == kind) & (drop["fit_by"] == "animal") & drop["centered"]
    ]
    if rows.empty:
        raise ValueError(f"No centered drop of an animal for kind {kind!r}.")
    contrast = {}
    for animal, own in rows.groupby("animal"):
        at = []
        for x in (point, against):
            hit = own[np.isclose(own["point"].to_numpy(dtype=float), x)]
            if len(hit) != 1:
                raise ValueError(
                    f"The drop of {animal} ({kind}) has {len(hit)} rows at {x:g}."
                )
            at.append(float(hit["log_rate_drop"].iloc[0]))
        contrast[animal] = at[0] - at[1]
    values = pd.Series(contrast)
    summary = animal_mean_interval(values)
    return {
        "estimate": summary["estimate"],
        "low": summary["low"],
        "high": summary["high"],
        "lowest": float(values.min()),
        "highest": float(values.max()),
        "n_animals": len(values),
    }
