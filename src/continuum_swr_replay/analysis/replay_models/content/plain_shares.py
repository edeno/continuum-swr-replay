"""Observed content shares over a visit's clocks: the model-free companion of
the reward-effect curve.

The rate series shows its reward effect beside the observed rates
(``rate.plain_rates.observed_rates``); the content series shows it beside
the observed shares (:func:`observed_shares`): in each cell of the time since
arrival (or of the time until leaving), each animal's mean share of an event's
content on each class of arm (:data:`ARM_CLASSES`), over the events of a kind
that start in the cell, for every visit and in each reward state. Nothing is
modeled or adjusted.

The classes of arm (:func:`arm_classes`) hold the nine arms, one arm in one
class, so an event's shares on the classes sum to one. They are set by the
event's current well and previous well (the well of the trial before; none
for a session's first visit) and the track:

- ``current``: the current well's arm;
- ``previous``: the previous well's arm, when there is one and it is not the
  current well's (current first, then previous). It may be the other leaf arm
  of the current patch: then it is here, and ``other_leaf_current_patch`` is
  empty for that event;
- ``other_leaf_current_patch``: the other leaf arm of the current patch, when
  it is not the previous well's;
- ``trunk_current_patch``: the trunk arm of the current patch (between its
  junction and the center);
- ``leaf_other_patches``: the leaf arms of the two other patches but the
  previous well's (their shares summed);
- ``trunk_other_patches``: the trunk arms of the two other patches (summed).

An event has no ``previous`` class when it has no previous well or the
previous well is the current one, and no ``other_leaf_current_patch`` class
when the previous well is the current patch's other well. Its share in a class
it does not have is NaN, not zero: "no such arm" is not "no content", and the
event does not enter that class's mean.

The reward states (:data:`STATES`) are those of the rate series' counts
(``series_form.STATES``) at the event's start: ``rewarded`` a rewarded visit
from its pump onset on (``rew:cur`` 1), ``unrewarded`` a visit with no reward
(an omission), ``rewarded before the pump`` a rewarded visit before its pump
onset (kept, not drawn), and ``all`` every event.

The cells of the two clocks are those of the observed rates
(``series_form.observed_cells``: equal cells on a linear axis, the lead,
2026-12-02), the last one open for the events beyond the clock's range (more
than 10 s after arrival, or more than 5 s before leaving), kept and labeled
(:data:`OPEN_CELL`); its point is NaN. An animal's mean in a cell is given only with at least
``min_events`` events there (:data:`MIN_EVENTS`: by default one, no threshold,
so the lines run to the arrival and the leaving point; the lead, 2026-12-02);
a cell with fewer keeps its counts and says why (``why_no_value``). A class's mean is over the cell's
events that have the class and is given only with at least ``min_events`` of
them; the counts of the events with and without the class are kept. An event
whose clock has no value is in no cell and is counted
(``events_without_clock``). Nothing is dropped.

The same table is read over the event's length (:data:`LENGTH`): its
duration, the number of its samples times the sample interval (the event
table's ``event_duration_s``), in equal cells on a linear axis
(:data:`LENGTH_CELLS`; the event rule's shortest event is 7 samples, 14 ms),
with an open cell beyond the last. It shows how an event's content
changes with its length, beside the length terms of the content series'
``:len`` variants, with nothing modeled.

:func:`observed_recency_shares` reads another well arm per arm, not by class:
each event's row for one other leaf arm whose well was visited before
(``oth`` 1, ``never_visited_x_oth`` 0; the lead's decision C11: visited arms
only), its share, by the trials since that well's last visit, in equal
cells on a linear axis (:func:`recency_cells`). The model-free
companion of the recency curve. Over the animals
(:func:`summarize_observed_shares`, :func:`summarize_observed_recency_shares`)
the mean of the means of the animals that have one, with the t interval over
them and their number.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    LEAF_ARMS,
    TRACK_SEGMENT_TO_PATCH,
    TRUNK_ARMS,
    WELL_PATCH_MAPPING,
)

from .. import content_cohort as cc
from .. import observed_cells
from .. import series_form as sf
from .. import series_readings as sr
from ..visit_design import TIME_TOLERANCE_S

__all__ = [
    "ARM_CLASSES",
    "AXES",
    "EVENT_DURATION",
    "FIRST_CELL_SHARE",
    "LENGTH",
    "LENGTH_CELLS",
    "MIN_EVENTS",
    "OPEN_CELL",
    "PREVIOUS_RATIO_CELL_S",
    "RECENCY_CELLS",
    "WIDE_ARRIVAL_CELL_S",
    "STATES",
    "arm_classes",
    "class_share_in_cell",
    "drawn_first_cell_ends",
    "even_class_share",
    "event_class_shares",
    "first_cell_ends",
    "mean_class_arms",
    "merge_drawn_first_cells",
    "merge_first_cells",
    "observed_recency_shares",
    "observed_shares",
    "previous_arm_ratio",
    "recency_cells",
    "share_cells",
    "stacked_class_shares",
    "summarize_observed_recency_shares",
    "summarize_observed_shares",
    "summarize_previous_arm_ratio",
]

#: The classes of arm, in order (module docstring); they hold the nine arms.
ARM_CLASSES: tuple[str, ...] = (
    "current",
    "previous",
    "other_leaf_current_patch",
    "trunk_current_patch",
    "leaf_other_patches",
    "trunk_other_patches",
)

#: The axes: name -> the clock column (``series_form.CLOCK_BASES``).
AXES: dict[str, str] = {"arrival": cc.ARRIVAL, "leaving": cc.LEAVING}

#: The event's length axis (module docstring), its column (s, the event's
#: duration, ``content_cohort.EVENT_DURATION``) and its cells: the range's end and the cells' width (s), equal cells on a
#: linear axis from 0 (``series_form.even_cells``), the last cell open. The
#: lead, 2026-12-02 ("show me everything linear"); past 0.4 s an animal has
#: a few events of a kind or none in a cell of 25 ms.
LENGTH = "length"
EVENT_DURATION = cc.EVENT_DURATION
LENGTH_CELLS: tuple[float, float] = (0.4, 0.025)
#: The width (s) of the wider cells of the time since arrival, for the
#: comparison of rewarded and unrewarded visits (S5o; the rates stage's
#: ``observed_shares_by_second``): an unrewarded visit holds few events in a
#: 0.5 s cell, so each animal's unrewarded line is read in cells of 1 s (the
#: lead, 2026-12-02: every animal drawn, both states alike).
WIDE_ARRIVAL_CELL_S = 1.0
#: The trials since an arm's last visit: the range's end and the cells' width
#: (trials), equal cells on a linear axis from 0, the last cell open (more
#: than 100 trials: about 5 % of the rows). The lead, 2026-12-02.
RECENCY_CELLS: tuple[float, float] = (100.0, 5.0)

#: Each axis' column in :func:`event_class_shares`' table.
_COLUMNS: dict[str, str] = {**AXES, LENGTH: EVENT_DURATION}

#: The fewest events of a kind in a cell for an animal's mean there (the one
#: setting of :func:`observed_shares` and :func:`observed_recency_shares`).
#: By default none: one event with the class gives a share, so the lines run
#: to the arrival and the leaving point (the lead, 2026-12-02); a caller that
#: wants a threshold passes one.
MIN_EVENTS = 1

#: The label of the open cell beyond the clock's range.
OPEN_CELL = "beyond the clock's range"

#: The reward states: name -> its place in ``series_form.STATES`` (None for
#: every event).
STATES: dict[str, int | None] = {
    "all": None,
    "rewarded": sf.STATES.index("rewarded_after_pump"),
    "unrewarded": sf.STATES.index("omission"),
    "rewarded before the pump": sf.STATES.index("rewarded_before_pump"),
}


def _too_few(min_events: int) -> str:
    return f"fewer than {min_events} events"


def arm_classes(current_well: int, previous_well: int | None) -> dict[int, str]:
    """The class of each of the nine arms (:data:`ARM_CLASSES`) for an event
    at ``current_well`` whose previous well is ``previous_well`` (None or NaN
    for none).

    Parameters
    ----------
    current_well : int
        A well (``data_loaders.constants.LEAF_ARMS``: well ``i``'s arm is
        arm ``i``).
    previous_well : int or None

    Returns
    -------
    dict of int to str
        Arm -> class, for every arm of ``ALL_ARMS``.

    Raises
    ------
    ValueError
        If a well is not one of the wells.
    """
    if current_well not in LEAF_ARMS:
        raise ValueError(f"the current well must be one of {LEAF_ARMS}")
    has_previous = previous_well is not None and np.isfinite(float(previous_well))
    previous = int(previous_well) if has_previous else None
    if previous is not None and previous not in LEAF_ARMS:
        raise ValueError(f"the previous well must be one of {LEAF_ARMS} or none")
    patch = WELL_PATCH_MAPPING[current_well]
    out = {}
    for arm in ALL_ARMS:
        here = TRACK_SEGMENT_TO_PATCH[arm] == patch
        if arm == current_well:
            out[arm] = "current"
        elif arm == previous:
            out[arm] = "previous"
        elif arm in TRUNK_ARMS:
            out[arm] = "trunk_current_patch" if here else "trunk_other_patches"
        else:
            out[arm] = "other_leaf_current_patch" if here else "leaf_other_patches"
    return out


def event_class_shares(rows: pd.DataFrame, share: str = cc.RESPONSE) -> pd.DataFrame:
    """Each event's shares on the classes of arm, and what the cells read.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's rows of the content series, of one kind or both
        (``ContentCohort.kind_rows``: nine per event, with ``role``, ``cur``,
        ``kind``, the clocks, ``rew`` and ``visit_rewarded``).
    share : str, optional
        The rows' column of the share read: the observed share
        (``content_cohort.RESPONSE``, by default), or another of the same
        form, as the model's predicted share
        (``checks.PREDICTED``).

    Returns
    -------
    pd.DataFrame
        One row per event: ``event_id``, ``well_visit_id``, ``kind`` (the
        event's own), the two clocks, :data:`EVENT_DURATION`, ``state`` (the place in
        ``series_form.STATES``) and one column per class
        (:data:`ARM_CLASSES`), the event's summed share on its arms, NaN for
        a class with no arm for the event (the shares of its classes sum to
        one), and ``arms_<class>``, the number of the event's arms in the
        class (0 for a class with no arm: the current and the previous arm
        1, the arms of wells in the other patches 3 or 4).

    Raises
    ------
    ValueError
        If an event has no current row or more than one.
    """
    require_columns(
        rows,
        [
            cc.UNIT,
            cc.VISIT,
            cc.ARM,
            cc.ROLE,
            cc.CUR,
            cc.KIND,
            share,
            EVENT_DURATION,
            *AXES.values(),
        ],
        "the content rows",
    )
    current = rows[rows[cc.CUR] == 1]
    if (
        current[cc.UNIT].duplicated().any()
        or current[cc.UNIT].nunique() != rows[cc.UNIT].nunique()
    ):
        raise ValueError("every event needs exactly one current-arm row")
    current = current.set_index(cc.UNIT)
    previous = rows[rows[cc.ROLE] == "previous"].set_index(cc.UNIT)[cc.ARM]
    events = current.index.to_numpy()
    lookup = {
        e: arm_classes(int(current.at[e, cc.ARM]), previous.get(e)) for e in events
    }
    klass = np.array(
        [lookup[e][int(a)] for e, a in zip(rows[cc.UNIT], rows[cc.ARM], strict=True)]
    )
    by_class = pd.DataFrame({cc.UNIT: rows[cc.UNIT].to_numpy(), "class": klass})
    shares = (
        by_class.assign(share=rows[share].to_numpy(dtype=float))
        .pivot_table(index=cc.UNIT, columns="class", values="share", aggfunc="sum")
        .reindex(index=events, columns=list(ARM_CLASSES))
    )
    arms = (
        pd.crosstab(by_class[cc.UNIT], by_class["class"])
        .reindex(index=events, columns=list(ARM_CLASSES), fill_value=0)
        .add_prefix("arms_")
    )
    out = pd.DataFrame(
        {
            cc.UNIT: events,
            cc.VISIT: current[cc.VISIT].to_numpy(),
            "kind": current[cc.KIND].astype(str).to_numpy(),
            **{c: current[c].to_numpy(dtype=float) for c in AXES.values()},
            EVENT_DURATION: current[EVENT_DURATION].to_numpy(dtype=float),
            "state": sf.state_index(current),
        }
    )
    return pd.concat(
        [out, shares.reset_index(drop=True), arms.reset_index(drop=True)], axis=1
    )


def share_cells(
    axis: str, width: float | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The cells of an axis: a visit clock's observed cells
    (``series_form.observed_cells``, those of the observed rates) or the
    length's (:data:`LENGTH_CELLS`): equal cells on a linear axis, each point
    its cell's middle, and the open cell beyond the range; with ``width``,
    cells of that width over the same range (``series_form.even_cells``).

    Returns
    -------
    points : np.ndarray, shape (n_cells,)
        Each cell's point (s); NaN for an open cell.
    edges : np.ndarray, shape (n_cells + 1,)
        Cell ``j`` is ``[edges[j], edges[j + 1])``; the last edge is ``inf``.
    labels : list of str
        Each cell's label: its index, or :data:`OPEN_CELL`.
    """
    if axis not in _COLUMNS:
        raise ValueError(f"axis must be one of {sorted(_COLUMNS)}: {axis!r}")
    end, default = LENGTH_CELLS if axis == LENGTH else sf.OBSERVED_CELLS[AXES[axis]]
    points, edges = sf.even_cells(end, default if width is None else width)
    labels = [str(j) for j in range(points.size - 1)] + [OPEN_CELL]
    return points, edges, labels


def observed_shares(
    cohort: Mapping[SessionKey, pd.DataFrame],
    axis: str,
    *,
    min_events: int = MIN_EVENTS,
    width: float | None = None,
    share: str = cc.RESPONSE,
) -> pd.DataFrame:
    """Each animal's observed mean share on each class of arm, by kind,
    reward state and cell of the axis. Nothing is modeled.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame
        The content rows of one kind or both (the cohort stage's), with the
        shares.
    axis : {"arrival", "leaving", "length"}
        The time since the first poke-in, or until the final poke-out, or the
        event's length (:data:`LENGTH`).
    min_events : int
        The fewest events in a cell for an animal's mean (:data:`MIN_EVENTS`
        by default).
    width : float, optional
        The cells' width (:func:`share_cells`); by default the axis'.
    share : str, optional
        The rows' share column (:func:`event_class_shares`): the observed
        share by default; the model's predicted share makes the fitted
        shares in the same cells.

    Returns
    -------
    pd.DataFrame
        One row per animal, kind, state (:data:`STATES`) and cell, every cell
        of the axis kept: ``animal``, ``kind``, ``state``, ``axis``, ``cell``
        (its label), ``point`` (s; NaN for the open cell), ``cell_start_s``,
        ``cell_end_s``, ``events``, ``visits`` (each session's visits apart),
        for each class ``share_<class>`` (the mean over the cell's events
        that have the class; NaN with fewer than ``min_events`` of them or
        fewer than ``min_events`` events in the cell),
        ``share_per_arm_<class>`` (the same mean of each event's share on the
        class divided by its arms in the class, ``arms_<class>`` of
        :func:`event_class_shares`: the share per arm, against the even
        share 1/9 of the nine arms), ``arms_<class>`` (the mean of those
        arms over the same events; NaN where the share is),
        ``events_with_<class>``
        and ``events_without_<class>``, ``why_no_value`` (about the cell's
        events; empty with enough) and ``events_without_clock``: the events
        of the animal, kind and state whose clock has no value (NaN), in no
        cell (the same on every cell of the animal, kind and state).

    Raises
    ------
    ValueError
        If an axis is unknown or ``min_events`` is below 1.
    """
    if min_events < 1:
        raise ValueError("min_events must be at least 1")
    points, edges, labels = share_cells(axis, width)
    clock = _COLUMNS[axis]
    parts = []
    for key, rows in cohort.items():
        events = event_class_shares(rows, share)
        events["animal"] = key[0]
        events["visit_key"] = [(*key, v) for v in events[cc.VISIT]]
        parts.append(events)
    events = pd.concat(parts, ignore_index=True)
    value = events[clock].to_numpy(dtype=float)
    if axis == LENGTH:
        # A length is whole samples (2 ms) made on epoch seconds, so one on a
        # cell's lower edge (a multiple of 12.5 samples) can fall a float step
        # below it: a length within TIME_TOLERANCE_S below an edge is in the
        # cell that starts there. A length off an edge is at least 1 ms from
        # one. Not for the clocks, which are not on the sample grid.
        value = value + TIME_TOLERANCE_S
    known = np.isfinite(value)
    unclocked = events.loc[~known]
    events = events.loc[known].reset_index(drop=True)
    events["cell"] = sf.cell_index(value[known], edges, name=clock)
    out = []
    share_columns = [f"share_{c}" for c in ARM_CLASSES]
    groups = pd.concat([events, unclocked])[["animal", "kind"]].drop_duplicates()
    of_cell = _rows_at(events, ["animal", "kind", "cell"])
    of_state = _rows_at(events, ["animal", "kind", "state", "cell"])
    n_none = unclocked.groupby(["animal", "kind"]).size()
    n_none_state = unclocked.groupby(["animal", "kind", "state"]).size()
    for animal, kind in sorted(groups.itertuples(index=False, name=None)):
        for state, k in STATES.items():
            if k is None:
                n_unclocked = int(n_none.get((animal, kind), 0))
            else:
                n_unclocked = int(n_none_state.get((animal, kind, k), 0))
            for j, label in enumerate(labels):
                if k is None:
                    cell = of_cell((animal, kind, j))
                else:
                    cell = of_state((animal, kind, k, j))
                n = len(cell)
                enough = n >= min_events
                has = cell[list(ARM_CLASSES)].notna().sum()
                means = cell[list(ARM_CLASSES)].mean()
                # each event's arms in a class it has (NaN where it has none)
                arms = cell[[f"arms_{c}" for c in ARM_CLASSES]].set_axis(
                    list(ARM_CLASSES), axis=1
                )
                arms = arms.where(cell[list(ARM_CLASSES)].notna())
                per_arm = (cell[list(ARM_CLASSES)] / arms).mean()
                arms = arms.mean()
                kept = {c: enough and has[c] >= min_events for c in ARM_CLASSES}
                out.append(
                    {
                        "animal": animal,
                        "kind": kind,
                        "state": state,
                        "axis": axis,
                        "cell": label,
                        "point": points[j],
                        "cell_start_s": edges[j],
                        "cell_end_s": edges[j + 1],
                        "events": n,
                        "visits": int(cell["visit_key"].nunique()),
                        **{
                            column: float(means[c]) if kept[c] else np.nan
                            for column, c in zip(
                                share_columns, ARM_CLASSES, strict=True
                            )
                        },
                        **{
                            f"share_per_arm_{c}": float(per_arm[c])
                            if kept[c]
                            else np.nan
                            for c in ARM_CLASSES
                        },
                        **{
                            f"arms_{c}": float(arms[c]) if kept[c] else np.nan
                            for c in ARM_CLASSES
                        },
                        **{f"events_with_{c}": int(has[c]) for c in ARM_CLASSES},
                        **{f"events_without_{c}": n - int(has[c]) for c in ARM_CLASSES},
                        "why_no_value": "" if enough else _too_few(min_events),
                        "events_without_clock": n_unclocked,
                    }
                )
    return pd.DataFrame(out)


def _rows_at(frame: pd.DataFrame, keys: list[str]) -> Callable[[tuple], pd.DataFrame]:
    """``key -> `` the rows of ``frame`` whose ``keys`` are ``key``, in the
    frame's order (the rows a boolean mask of ``key`` selects), from one
    groupby; no row (an empty frame with the frame's columns) for a key
    with none."""
    rows = frame.groupby(keys, sort=False).indices
    empty = frame.iloc[:0]
    return lambda key: frame.iloc[rows[key]] if key in rows else empty


def summarize_observed_shares(shares: pd.DataFrame) -> pd.DataFrame:
    """The observed shares over the animals at each kind, state and cell: for
    each class the mean of the means of the animals that have one, with the t
    interval over them (``shared_statistics.animal_mean_interval``; NaN with
    fewer than two) and their number (``n_animals_with_value_<class>``): no
    animal's missing cell hides the mean (the lead, 2026-12-02).

    Parameters
    ----------
    shares : pd.DataFrame
        :func:`observed_shares` of one axis.

    Returns
    -------
    pd.DataFrame
        One row per kind, state and cell: ``kind``, ``state``, ``axis``,
        ``cell``, ``point``, ``cell_start_s``, ``cell_end_s``, for each class
        ``share_<class>``, ``share_<class>_low``, ``share_<class>_high`` (NaN
        where no animal has a value), the same of ``share_per_arm_<class>``,
        ``arms_<class>`` (the mean of the animals' means),
        ``n_animals_with_value_<class>``,
        ``n_animals`` and ``n_animals_with_value`` (the animals with enough
        events in the cell), ``n_animals_without_value``,
        ``animals_without_value`` (comma-separated; about the cell's events),
        and ``events``,
        ``visits``, ``events_with_<class>``, ``events_without_<class>`` and
        ``events_without_clock`` summed over the animals.
    """
    animals = sorted(shares["animal"].unique())
    out = []
    for entry, rows in observed_cells.cells_over_animals(
        shares,
        ["kind", "state", "axis", "cell"],
        ["point", "cell_start_s", "cell_end_s"],
    ):
        has = rows["why_no_value"] == ""
        for c in ARM_CLASSES:
            column = f"share_{c}"
            entry.update(
                observed_cells.interval_columns(
                    animal_mean_interval(rows[column]), column
                )
            )
            entry[f"n_animals_with_value_{c}"] = int(rows[column].notna().sum())
            per_arm = animal_mean_interval(rows[f"share_per_arm_{c}"])
            entry.update(observed_cells.interval_columns(per_arm, f"share_per_arm_{c}"))
            entry[f"arms_{c}"] = rows[f"arms_{c}"].mean()
        entry.update(observed_cells.animals_without(animals, rows.index[has]))
        entry.update(
            events=int(rows["events"].sum()),
            visits=int(rows["visits"].sum()),
            **{
                f"events_{w}_{c}": int(rows[f"events_{w}_{c}"].sum())
                for w in ("with", "without")
                for c in ARM_CLASSES
            },
            events_without_clock=int(rows["events_without_clock"].sum()),
        )
        out.append(entry)
    return pd.DataFrame(out)


#: The least share of a kind's events, in the range a figure draws and summed
#: over the animals, that the first cell of a clock holds (:func:`first_cell_ends`):
#: the cells nearest the clock's zero are merged until they hold it. The
#: first second after arrival holds 13 of about 29,800 SWR events (draft 5), so
#: an animal's mean there rests on 0 to 4 events (the lead, 2026-12-04).
FIRST_CELL_SHARE = 0.05

#: The keys of a line of :func:`observed_shares`' table: its cells are merged
#: within one of them.
_LINE = ["kind", "state", "axis"]


def first_cell_ends(
    shares: pd.DataFrame, end: float, *, least: float = FIRST_CELL_SHARE
) -> pd.DataFrame:
    """Where each line's merged first cell ends: for each kind, state and
    axis of ``shares``, the cells from the clock's zero are taken in order
    until they hold at least ``least`` of the line's events in the cells that
    end by ``end`` (the range drawn), summed over the animals. Nothing is
    excluded: the cells are merged (:func:`merge_first_cells`).

    Parameters
    ----------
    shares : pd.DataFrame
        :func:`observed_shares` (each animal's rows), of one axis or more.
    end : float
        The drawn range's end (s): the cells that end by it count.
    least : float, optional
        :data:`FIRST_CELL_SHARE` by default.

    Returns
    -------
    pd.DataFrame
        One row per kind, state and axis: ``first_cell_end_s`` (the merged
        cell's end), ``cells_merged``, ``events`` (in the merged cell, summed
        over the animals) and ``events_in_range``.
    """
    out = []
    for key, rows in shares.groupby(_LINE, sort=True):
        cells = (
            rows[np.isfinite(rows["point"].to_numpy(dtype=float))]
            .groupby(["cell_start_s", "cell_end_s"], as_index=False)["events"]
            .sum()
            .sort_values("cell_start_s")
        )
        cells = cells[cells["cell_end_s"] <= end + 1e-9]
        total = int(cells["events"].sum())
        held = cells["events"].cumsum().to_numpy()
        k = int(np.argmax(held >= least * total)) if total else 0
        out.append(
            {
                **dict(zip(_LINE, key, strict=True)),
                "first_cell_end_s": float(cells["cell_end_s"].iloc[k]),
                "cells_merged": k + 1,
                "events": int(held[k]),
                "events_in_range": total,
            }
        )
    return pd.DataFrame(out)


def merge_first_cells(shares: pd.DataFrame, ends: pd.DataFrame) -> pd.DataFrame:
    """Each animal's shares with each line's first cells merged into one
    (``ends``, :func:`first_cell_ends`), every other cell as it is.

    In the merged cell an animal's mean is the mean over its events there:
    the cells' means weighted by their numbers of events with the class
    (``events_with_<class>``), for ``share_<class>``, ``share_per_arm_<class>``
    and ``arms_<class>`` alike (NaN when no event has the class); the counts
    summed (``visits`` too: a visit with events in two of the merged cells is
    counted in each); its point the cell's middle. A line ``ends`` does not
    name is kept as it is.

    Parameters
    ----------
    shares : pd.DataFrame
        :func:`observed_shares` (each animal's rows) made with one event as
        the least for a mean (:data:`MIN_EVENTS`), so that every cell with an
        event of a class has its mean.
    ends : pd.DataFrame
        :func:`first_cell_ends`' table.

    Returns
    -------
    pd.DataFrame
        The rows of ``shares``, a line's first cells one row per animal (its
        ``cell`` the first and the last label joined, ``"0-3"``), with
        ``cells_merged`` (1 for a cell kept as it is).

    Raises
    ------
    ValueError
        If a cell with an event of a class has no mean for it (a table made
        with a threshold).
    """
    for column in ("share", "share_per_arm", "arms"):
        for c in ARM_CLASSES:
            if (
                shares[f"events_with_{c}"].gt(0) & shares[f"{column}_{c}"].isna()
            ).any():
                raise ValueError(
                    f"{column}_{c} is missing in a cell with an event of the "
                    "class: a table made with a threshold cannot be merged"
                )
    rows = shares.merge(
        ends[[*_LINE, "first_cell_end_s"]], on=_LINE, how="left", validate="m:1"
    )
    inside = (
        rows["cell_end_s"].to_numpy(dtype=float)
        <= rows["first_cell_end_s"].to_numpy(dtype=float) + 1e-9
    )
    kept = rows[~inside].drop(columns="first_cell_end_s").assign(cells_merged=1)
    merged = []
    for _, cells in rows[inside].groupby([*_LINE, "animal"], sort=False):
        cells = cells.sort_values("cell_start_s")
        entry = cells.iloc[0].drop("first_cell_end_s").to_dict()
        start, stop = (
            float(cells["cell_start_s"].min()),
            float(cells["cell_end_s"].max()),
        )
        n = int(cells["events"].sum())
        labels = cells["cell"].astype(str).tolist()
        entry.update(
            cell=labels[0] if len(labels) == 1 else f"{labels[0]}-{labels[-1]}",
            point=(start + stop) / 2,
            cell_start_s=start,
            cell_end_s=stop,
            events=n,
            visits=int(cells["visits"].sum()),
            why_no_value="" if n >= MIN_EVENTS else _too_few(MIN_EVENTS),
            cells_merged=len(cells),
        )
        for c in ARM_CLASSES:
            weight = cells[f"events_with_{c}"].to_numpy(dtype=float)
            with_class = weight.sum()
            for column in ("share", "share_per_arm", "arms"):
                value = cells[f"{column}_{c}"].to_numpy(dtype=float)
                entry[f"{column}_{c}"] = (
                    float(
                        np.sum(np.where(weight > 0, value, 0.0) * weight) / with_class
                    )
                    if with_class > 0
                    else np.nan
                )
            entry[f"events_with_{c}"] = int(with_class)
            entry[f"events_without_{c}"] = int(cells[f"events_without_{c}"].sum())
        merged.append(entry)
    out = pd.concat([kept, pd.DataFrame(merged, columns=kept.columns)])
    return out.sort_values(
        [*_LINE, "animal", "cell_start_s"], kind="stable"
    ).reset_index(drop=True)


def stacked_class_shares(shares: pd.DataFrame) -> pd.DataFrame:
    """Each class's share of all the content of a cell's events, over the
    animals: each animal's mean, over the cell's events, of the event's share
    on the class (an event without the class counting 0:
    ``share_<class> * events_with_<class> / events``), and the mean of the
    animals with an event in the cell. An event's shares on the classes sum
    to one, so the classes' values do in every cell.

    Parameters
    ----------
    shares : pd.DataFrame
        :func:`observed_shares` (each animal's rows, merged or not).

    Returns
    -------
    pd.DataFrame
        One row per kind, state, axis and cell with an event: ``kind``,
        ``state``, ``axis``, ``cell``, ``point``, ``cell_start_s``,
        ``cell_end_s``, ``share_<class>`` for each class, ``n_animals`` (with an
        event in the cell) and ``events`` (summed over them).
    """
    rows = shares[shares["events"] > 0]
    events = rows["events"].to_numpy(dtype=float)
    values = {
        f"share_{c}": np.where(
            rows[f"events_with_{c}"].to_numpy() > 0,
            rows[f"share_{c}"].to_numpy(dtype=float),
            0.0,
        )
        * rows[f"events_with_{c}"].to_numpy(dtype=float)
        / events
        for c in ARM_CLASSES
    }
    keys = [*_LINE, "cell", "point", "cell_start_s", "cell_end_s"]
    return (
        rows[keys]
        .assign(**values, n_animals=1, events=rows["events"])
        .groupby(keys, sort=False, dropna=False)
        .agg(
            **{c: (c, "mean") for c in values},
            n_animals=("n_animals", "sum"),
            events=("events", "sum"),
        )
        .reset_index()
    )


def mean_class_arms(shares: pd.DataFrame, klass: str) -> float:
    """The mean number of a class's arms over the events that have it: the
    rows' ``arms_<class>`` (each the mean over its cell's events with the
    class) weighted by ``events_with_<class>``. Over :func:`observed_shares`'
    rows of one state and axis, every event counts once.

    Raises
    ------
    ValueError
        If no event has the class.
    """
    weight = shares[f"events_with_{klass}"].to_numpy(dtype=float)
    if not weight.sum() > 0:
        raise ValueError(f"No event has the class {klass!r}.")
    arms = shares[f"arms_{klass}"].to_numpy(dtype=float)
    return float(np.sum(np.where(weight > 0, arms, 0.0) * weight) / weight.sum())


def even_class_share(shares: pd.DataFrame, klass: str) -> float:
    """A class's share if content were spread evenly over the nine arms: its
    mean number of arms over the events that have it (:func:`mean_class_arms`)
    over nine. 1/9 for a class of one arm; about 0.43 for the arms of wells in
    the other patches (3 or 4 arms).

    Parameters
    ----------
    shares : pd.DataFrame
        :func:`observed_shares`' rows of one state and axis (every event once).
    klass : str
        A class of :data:`ARM_CLASSES`.
    """
    return mean_class_arms(shares, klass) / len(ALL_ARMS)


def drawn_first_cell_ends(
    shares: pd.DataFrame, ranges: Mapping[str, float]
) -> pd.DataFrame:
    """:func:`first_cell_ends` of each clock of ``ranges`` over its drawn
    range, one table: where each line's merged first cell ends.

    Parameters
    ----------
    shares : pd.DataFrame
        :func:`observed_shares` (each animal's rows), or the shares by the
        second.
    ranges : mapping of str to float
        Each clock's drawn range's end (s), by its name (:data:`AXES`).
    """
    return pd.concat(
        [
            first_cell_ends(shares[shares["axis"] == axis], end)
            for axis, end in ranges.items()
        ],
        ignore_index=True,
    )


def merge_drawn_first_cells(
    shares: pd.DataFrame, ranges: Mapping[str, float]
) -> pd.DataFrame:
    """:func:`observed_shares`' rows with each line's first cells merged as a
    figure draws them: on each clock of ``ranges``, until they hold
    :data:`FIRST_CELL_SHARE` of the line's events in the drawn range
    (:func:`drawn_first_cell_ends`, :func:`merge_first_cells`). The rows of a
    clock ``ranges`` does not name are left out.

    Parameters
    ----------
    shares : pd.DataFrame
        :func:`observed_shares` (each animal's rows).
    ranges : mapping of str to float
        Each clock's drawn range's end (s), by its name (:data:`AXES`).
    """
    ends = drawn_first_cell_ends(shares, ranges)
    return merge_first_cells(shares[shares["axis"].isin(list(ranges))], ends)


def class_share_in_cell(
    stacked: pd.DataFrame,
    klass: str,
    state: str,
    axis: str,
    cell: tuple[float, float],
) -> pd.DataFrame:
    """Each kind's share of content on a class (:func:`stacked_class_shares`)
    in the cell of ``stacked`` that holds ``cell``: the cell itself, or the
    merged first cell it lies in (:func:`merge_drawn_first_cells`).

    Parameters
    ----------
    stacked : pd.DataFrame
        :func:`stacked_class_shares`, of merged rows or not.
    klass : str
        A class of :data:`ARM_CLASSES`.
    state, axis : str
        The reward state (:data:`STATES`) and the clock.
    cell : (float, float)
        The asked cell's ``(start, end)`` (s) on the clock.

    Returns
    -------
    pd.DataFrame
        One row per kind: ``kind``, ``share``, ``cell_start_s`` and
        ``cell_end_s`` (of the cell read: wider than ``cell`` when merged),
        ``n_animals`` and ``events``.

    Raises
    ------
    ValueError
        If a kind has no one cell holding ``cell``.
    """
    start, end = cell
    out = []
    for kind in sorted(stacked["kind"].unique()):
        rows = stacked[
            (stacked["kind"] == kind)
            & (stacked["state"] == state)
            & (stacked["axis"] == axis)
            & (stacked["cell_start_s"] <= start + 1e-9)
            & (stacked["cell_end_s"] >= end - 1e-9)
        ]
        if len(rows) != 1:
            raise ValueError(
                f"{len(rows)} cells of {kind} events ({state}, {axis}) hold "
                f"[{start:g}, {end:g}) s, not one."
            )
        row = rows.iloc[0]
        out.append(
            {
                "kind": kind,
                "share": float(row[f"share_{klass}"]),
                "cell_start_s": float(row["cell_start_s"]),
                "cell_end_s": float(row["cell_end_s"]),
                "n_animals": int(row["n_animals"]),
                "events": int(row["events"]),
            }
        )
    return pd.DataFrame(out)


def recency_cells() -> tuple[np.ndarray, np.ndarray]:
    """The cells of the trials since an arm's last visit
    (:data:`RECENCY_CELLS`): equal cells on a linear axis from 0, each point
    its cell's middle (NaN for the open last cell, past the range).

    Returns
    -------
    points : np.ndarray, shape (n_cells,)
    edges : np.ndarray, shape (n_cells + 1,)
    """
    return sf.even_cells(*RECENCY_CELLS)


def _too_few_rows(min_events: int) -> str:
    return f"fewer than {min_events} rows"


def observed_recency_shares(
    cohort: Mapping[SessionKey, pd.DataFrame],
    *,
    min_events: int = MIN_EVENTS,
    share: str = cc.RESPONSE,
) -> pd.DataFrame:
    """Each animal's observed mean share of an event's content on another
    well arm, per arm, by the trials since that arm's last visit
    (:func:`recency_cells`), by kind. Nothing is modeled.

    The rows read are the other leaf arms' (``oth`` 1) whose well was
    visited before (``never_visited_x_oth`` 0), each an event and one arm;
    an animal's mean in a cell is given only with at least ``min_events`` of
    them (:data:`MIN_EVENTS`), else NaN with the reason; the never-visited
    arms' rows are counted (``rows_never_visited``), not read.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame
        The content rows of one kind or both (the cohort stage's).
    min_events : int
        The fewest rows in a cell for an animal's mean.
    share : str, optional
        The rows' column read: the observed share (``content_cohort
        .RESPONSE``, by default) or another of the same form, as the model's
        predicted share (``checks.PREDICTED``), in the same
        cells.

    Returns
    -------
    pd.DataFrame
        One row per animal, kind and cell, every cell kept: ``animal``,
        ``kind``, ``axis`` (``"trials_since_last_visit"``), ``cell``,
        ``point``, ``cell_start``, ``cell_end`` (trials), ``rows``,
        ``events``, ``visits`` (each session's visits apart), ``share`` (NaN
        with fewer than ``min_events`` rows), ``why_no_value`` and
        ``rows_never_visited`` (of the animal and kind, the same on each
        cell).
    """
    if min_events < 1:
        raise ValueError("min_events must be at least 1")
    require_columns(
        pd.concat([r.iloc[:0] for r in cohort.values()]),
        [
            cc.UNIT,
            cc.VISIT,
            cc.KIND,
            cc.OTH,
            cc.NEVER_X_OTH,
            cc.SINCE_VISIT,
            share,
        ],
        "the content rows",
    )
    points, edges = recency_cells()
    parts = []
    for key, rows in cohort.items():
        other = rows[rows[cc.OTH] == 1]
        parts.append(
            pd.DataFrame(
                {
                    "animal": key[0],
                    "kind": other[cc.KIND].astype(str).to_numpy(),
                    "event": [(*key, e) for e in other[cc.UNIT]],
                    "visit": [(*key, v) for v in other[cc.VISIT]],
                    "never": other[cc.NEVER_X_OTH].to_numpy(dtype=float) == 1,
                    "trials": np.exp(other[cc.SINCE_VISIT].to_numpy(dtype=float)),
                    "share": other[share].to_numpy(dtype=float),
                }
            )
        )
    rows = pd.concat(parts, ignore_index=True)
    # the trials are whole numbers, read back from their log
    rows["cell"] = (
        np.searchsorted(edges, np.rint(rows["trials"].to_numpy()), "right") - 1
    )
    out = []
    of_cell = _rows_at(rows[~rows["never"]], ["animal", "kind", "cell"])
    for (animal, kind), mine in rows.groupby(["animal", "kind"], sort=True):
        for j, point in enumerate(points):
            cell = of_cell((animal, kind, j))
            enough = len(cell) >= min_events
            out.append(
                {
                    "animal": animal,
                    "kind": kind,
                    "axis": "trials_since_last_visit",
                    "cell": j,
                    "point": point,
                    "cell_start": edges[j],
                    "cell_end": edges[j + 1],
                    "rows": len(cell),
                    "events": int(cell["event"].nunique()),
                    "visits": int(cell["visit"].nunique()),
                    "share": float(cell["share"].mean()) if enough else np.nan,
                    "why_no_value": "" if enough else _too_few_rows(min_events),
                    "rows_never_visited": int(mine["never"].sum()),
                }
            )
    return pd.DataFrame(out)


def summarize_observed_recency_shares(shares: pd.DataFrame) -> pd.DataFrame:
    """The recency shares over the animals at each kind and cell: the mean of
    the means of the animals that have one, with the t interval over them
    (``shared_statistics.animal_mean_interval``; NaN with fewer than two) and
    their number (``n_animals_with_value``).

    Returns
    -------
    pd.DataFrame
        One row per kind and cell: ``kind``, ``axis``, ``cell``, ``point``,
        ``cell_start``, ``cell_end``, ``share``, ``share_low``,
        ``share_high``, ``n_animals``, ``n_animals_with_value``,
        ``n_animals_without_value``,
        ``animals_without_value``, and ``rows``, ``events``, ``visits``
        summed over the animals.
    """
    animals = sorted(shares["animal"].unique())
    out = []
    for entry, rows in observed_cells.cells_over_animals(
        shares,
        ["kind", "axis", "cell"],
        ["point", "cell_start", "cell_end"],
        sort=True,
    ):
        has = rows.index[rows["why_no_value"] == ""]
        out.append(
            {
                **entry,
                **observed_cells.interval_columns(
                    animal_mean_interval(rows["share"]), "share"
                ),
                **observed_cells.animals_without(animals, has),
                **{c: int(rows[c].sum()) for c in ("rows", "events", "visits")},
            }
        )
    return pd.DataFrame(out)


#: The width (s) of the cells of :func:`previous_arm_ratio` on the time since
#: arrival: 1 s, as Figure S5e's (at 0.5 s an animal's ratio in a cell rests
#: on few events with a previous well and swings by an order of magnitude).
PREVIOUS_RATIO_CELL_S = 1.0


def previous_arm_ratio(
    cohort: Mapping[SessionKey, pd.DataFrame], *, width: float | None = None
) -> pd.DataFrame:
    """Each animal's share on the arm of the previous well against the share
    per arm on another well arm, by kind and cell of the time since arrival.
    Nothing is modeled.

    Over the events that have a previous well (a ``previous`` row): in each
    cell, the mean share on the previous well's arm divided by the mean,
    over the same events, of the event's mean share per arm on the other
    leaf arms (the rows with ``oth`` 1: the leaf arms but the current and the
    previous well's, as the classes define them). Below 1: the previous arm
    holds less content than another well arm (it is avoided); 1: parity. No
    threshold: a cell with an event has a ratio (NaN where the other arms'
    mean is 0); the counts are kept.

    Parameters
    ----------
    cohort : mapping of (animal, session_date, epoch) to pd.DataFrame
        The content rows of one kind or both (the cohort stage's).
    width : float, optional
        The cells' width (:func:`share_cells` on the arrival clock); by
        default :data:`PREVIOUS_RATIO_CELL_S`.

    Returns
    -------
    pd.DataFrame
        One row per animal, kind and cell of the axis (every cell kept):
        ``animal``, ``kind``, ``cell``, ``point``, ``cell_start_s``,
        ``cell_end_s``, ``events`` (with a previous well), ``share_previous``,
        ``share_other_per_arm``, ``ratio`` and ``why_no_value``.
    """
    points, edges, labels = share_cells(
        "arrival", PREVIOUS_RATIO_CELL_S if width is None else width
    )
    parts = []
    for key, rows in cohort.items():
        require_columns(
            rows,
            [cc.UNIT, cc.KIND, cc.ROLE, cc.OTH, cc.RESPONSE, cc.ARRIVAL],
            "the content rows",
        )
        previous = rows[rows[cc.ROLE] == "previous"].set_index(cc.UNIT)[cc.RESPONSE]
        other = rows[rows[cc.OTH] == 1].groupby(cc.UNIT)[cc.RESPONSE].mean()
        first = rows.drop_duplicates(cc.UNIT).set_index(cc.UNIT)
        has = first.index[first.index.isin(previous.index)]
        parts.append(
            pd.DataFrame(
                {
                    "animal": key[0],
                    "kind": first.loc[has, cc.KIND].astype(str).to_numpy(),
                    "clock": first.loc[has, cc.ARRIVAL].to_numpy(dtype=float),
                    "previous": previous.loc[has].to_numpy(dtype=float),
                    "other": other.reindex(has).to_numpy(dtype=float),
                }
            )
        )
    events = pd.concat(parts, ignore_index=True)
    events = events[np.isfinite(events["clock"])]
    events["cell"] = np.searchsorted(edges, events["clock"].to_numpy(), "right") - 1
    out = []
    of_cell = _rows_at(events, ["animal", "kind", "cell"])
    for (animal, kind), _ in events.groupby(["animal", "kind"], sort=True):
        for j, label in enumerate(labels):
            cell = of_cell((animal, kind, j))
            prev, oth = cell["previous"].mean(), cell["other"].mean()
            why = (
                "no event with a previous well"
                if cell.empty
                else ("no share on the other arms" if not oth > 0 else "")
            )
            out.append(
                {
                    "animal": animal,
                    "kind": kind,
                    "cell": label,
                    "point": points[j],
                    "cell_start_s": edges[j],
                    "cell_end_s": edges[j + 1],
                    "events": len(cell),
                    "share_previous": prev,
                    "share_other_per_arm": oth,
                    "ratio": prev / oth if why == "" else np.nan,
                    "why_no_value": why,
                }
            )
    return pd.DataFrame(out)


def summarize_previous_arm_ratio(ratios: pd.DataFrame) -> pd.DataFrame:
    """The previous arm's ratio over the animals at each kind and cell: the
    mean of the log ratio over the animals that have a positive ratio, with
    its t interval (``shared_statistics.animal_mean_interval``), reported
    back as a ratio (``exp``: the geometric mean of the animals' ratios),
    and their number (``n_animals_with_value``).

    Returns
    -------
    pd.DataFrame
        One row per kind and cell: ``kind``, ``cell``, ``point``,
        ``cell_start_s``, ``cell_end_s``, ``ratio``, ``ratio_low``,
        ``ratio_high``, ``n_animals_with_value``, ``animals_without_value``
        and ``events`` summed over the animals.
    """
    out = []
    for entry, rows in observed_cells.cells_over_animals(
        ratios, ["kind", "cell"], ["point", "cell_start_s", "cell_end_s"]
    ):
        ratio = rows["ratio"].to_numpy(dtype=float)
        has = np.isfinite(ratio) & (ratio > 0)
        log = pd.Series(
            np.log(ratio, where=has, out=np.full(ratio.size, np.nan)), index=rows.index
        )
        summary = sr.as_ratio(animal_mean_interval(log))
        out.append(
            {
                **entry,
                **observed_cells.interval_columns(summary, "ratio"),
                "n_animals_with_value": int(has.sum()),
                "animals_without_value": ",".join(sorted(rows.index[~has])),
                "events": int(rows["events"].sum()),
            }
        )
    return pd.DataFrame(out)
