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

The cells are the clock's (``series_form.clock_cells``) and one more, open
cell for the events beyond the clock's range (more than 20 s after arrival, or
more than 3 s before leaving), kept and labeled (:data:`OPEN_CELL`); its point
is NaN. An animal's mean in a cell is given only with at least
``min_events`` events there (:data:`MIN_EVENTS`); a cell with fewer keeps its
counts and says why (``why_no_value``). A class's mean is over the cell's
events that have the class and is given only with at least ``min_events`` of
them; the counts of the events with and without the class are kept. An event
whose clock has no value is in no cell and is counted
(``events_without_clock``). Nothing is dropped.

The same table is read over the event's length (:data:`LENGTH`): its
duration, end less start, in half-octave cells from 10 ms
(:data:`LENGTH_EDGES_S`; the event rule's shortest event is 7 samples, 12 ms),
with an open cell below the first edge (:data:`SHORT_CELL`) and one beyond the
last. It shows how an event's content
changes with its length, beside the length terms of the content series'
``:len`` variants, with nothing modeled. Over the animals
(:func:`summarize_observed_shares`) the mean of the animals' means with the t
interval over the animals, given only where every animal has a value.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.sessions import SessionKey
from continuum_swr_replay.analysis.shared_statistics import animal_mean_interval
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    LEAF_ARMS,
    TRACK_SEGMENT_TO_PATCH,
    TRUNK_ARMS,
    WELL_PATCH_MAPPING,
)
from continuum_swr_replay.tables.columns import require_columns

from .. import series_form as sf
from . import content_series as cs

__all__ = [
    "ARM_CLASSES",
    "AXES",
    "EVENT_DURATION",
    "LENGTH",
    "LENGTH_EDGES_S",
    "MIN_EVENTS",
    "OPEN_CELL",
    "SHORT_CELL",
    "STATES",
    "arm_classes",
    "event_class_shares",
    "observed_shares",
    "share_cells",
    "summarize_observed_shares",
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
AXES: dict[str, str] = {"arrival": cs.ARRIVAL, "leaving": cs.LEAVING}

#: The event's length axis (module docstring), its column (s, end less start)
#: and its cells' edges (s): half octaves from 10 ms, the last cell open.
LENGTH = "length"
EVENT_DURATION = "event_duration_s"
LENGTH_EDGES_S: tuple[float, ...] = tuple(float(0.01 * 2 ** (k / 2)) for k in range(12))

#: Each axis' column in :func:`event_class_shares`' table.
_COLUMNS: dict[str, str] = {**AXES, LENGTH: EVENT_DURATION}

#: The fewest events of a kind in a cell for an animal's mean there (the one
#: setting of :func:`observed_shares`).
MIN_EVENTS = 20

#: The label of the open cell beyond the clock's range.
OPEN_CELL = "beyond the clock's range"
#: The label of the length's open cell below its first edge.
SHORT_CELL = "below the first edge"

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


def event_class_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """Each event's shares on the classes of arm, and what the cells read.

    Parameters
    ----------
    rows : pd.DataFrame
        One session's rows of the content series, of one kind or both
        (``ContentCohort.kind_rows``: nine per event, with ``role``, ``cur``,
        ``kind``, the clocks, ``rew`` and ``visit_rewarded``).

    Returns
    -------
    pd.DataFrame
        One row per event: ``event_id``, ``well_visit_id``, ``kind`` (the
        event's own), the two clocks, :data:`EVENT_DURATION`, ``state`` (the place in
        ``series_form.STATES``) and one column per class
        (:data:`ARM_CLASSES`), the event's summed share on its arms, NaN for
        a class with no arm for the event (the shares of its classes sum to
        one).

    Raises
    ------
    ValueError
        If an event has no current row or more than one.
    """
    require_columns(
        rows,
        [
            cs.UNIT,
            cs.VISIT,
            cs.ARM,
            cs.ROLE,
            cs.CUR,
            cs.KIND,
            cs.RESPONSE,
            cs.EVENT_START,
            cs.EVENT_END,
            *AXES.values(),
        ],
        "the content rows",
    )
    current = rows[rows[cs.CUR] == 1]
    if (
        current[cs.UNIT].duplicated().any()
        or current[cs.UNIT].nunique() != rows[cs.UNIT].nunique()
    ):
        raise ValueError("every event needs exactly one current-arm row")
    current = current.set_index(cs.UNIT)
    previous = rows[rows[cs.ROLE] == "previous"].set_index(cs.UNIT)[cs.ARM]
    events = current.index.to_numpy()
    lookup = {
        e: arm_classes(int(current.at[e, cs.ARM]), previous.get(e)) for e in events
    }
    klass = np.array(
        [lookup[e][int(a)] for e, a in zip(rows[cs.UNIT], rows[cs.ARM], strict=True)]
    )
    shares = (
        pd.DataFrame({cs.UNIT: rows[cs.UNIT].to_numpy(), "class": klass})
        .assign(share=rows[cs.RESPONSE].to_numpy(dtype=float))
        .pivot_table(index=cs.UNIT, columns="class", values="share", aggfunc="sum")
        .reindex(index=events, columns=list(ARM_CLASSES))
    )
    out = pd.DataFrame(
        {
            cs.UNIT: events,
            cs.VISIT: current[cs.VISIT].to_numpy(),
            "kind": current[cs.KIND].astype(str).to_numpy(),
            **{c: current[c].to_numpy(dtype=float) for c in AXES.values()},
            EVENT_DURATION: (current[cs.EVENT_END] - current[cs.EVENT_START]).to_numpy(
                dtype=float
            ),
            "state": sf.state_index(current),
        }
    )
    return pd.concat([out, shares.reset_index(drop=True)], axis=1)


def share_cells(
    axis: str, settings: sf.VisitRateSettings | None = None
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The cells of an axis: the clock's (``series_form.clock_cells``), or
    the length's (:data:`LENGTH_EDGES_S`, each point the geometric middle of
    its cell, after an open cell from 0, :data:`SHORT_CELL`), and the open
    cell beyond its range.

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
    if axis == LENGTH:
        edges = np.asarray(LENGTH_EDGES_S)
        points = np.r_[np.nan, np.sqrt(edges[:-1] * edges[1:])]
        edges = np.r_[0.0, edges]
    else:
        points, edges = sf.clock_cells(AXES[axis], settings or sf.VisitRateSettings())
    points = np.append(points, np.nan)
    edges = np.append(edges, np.inf)
    labels = [str(j) for j in range(points.size - 1)] + [OPEN_CELL]
    if axis == LENGTH:
        labels = [SHORT_CELL] + [str(j) for j in range(points.size - 2)] + [OPEN_CELL]
    return points, edges, labels


def observed_shares(
    cohort: Mapping[SessionKey, pd.DataFrame],
    axis: str,
    *,
    min_events: int = MIN_EVENTS,
    settings: sf.VisitRateSettings | None = None,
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
    settings : VisitRateSettings, optional
        The clock's axis constant (the series' default).

    Returns
    -------
    pd.DataFrame
        One row per animal, kind, state (:data:`STATES`) and cell, every cell
        of the axis kept: ``animal``, ``kind``, ``state``, ``axis``, ``cell``
        (its label), ``point`` (s; NaN for the open cell), ``cell_start_s``,
        ``cell_end_s``, ``events``, ``visits`` (each session's visits apart),
        for each class ``share_<class>`` (the mean over the cell's events
        that have the class; NaN with fewer than ``min_events`` of them or
        fewer than ``min_events`` events in the cell), ``events_with_<class>``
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
    points, edges, labels = share_cells(axis, settings)
    clock = _COLUMNS[axis]
    parts = []
    for key, rows in cohort.items():
        events = event_class_shares(rows)
        events["animal"] = key[0]
        events["visit_key"] = [(*key, v) for v in events[cs.VISIT]]
        parts.append(events)
    events = pd.concat(parts, ignore_index=True)
    value = events[clock].to_numpy(dtype=float)
    known = np.isfinite(value)
    unclocked = events.loc[~known]
    events = events.loc[known].reset_index(drop=True)
    events["cell"] = np.searchsorted(edges, value[known], "right") - 1
    if (events["cell"] < 0).any():
        raise ValueError(f"a {clock} below the first cell's start")
    out = []
    share_columns = [f"share_{c}" for c in ARM_CLASSES]
    groups = pd.concat([events, unclocked])[["animal", "kind"]].drop_duplicates()
    for animal, kind in sorted(groups.itertuples(index=False, name=None)):
        of = events[(events["animal"] == animal) & (events["kind"] == kind)]
        none = unclocked[(unclocked["animal"] == animal) & (unclocked["kind"] == kind)]
        for state, k in STATES.items():
            mine = of if k is None else of[of["state"] == k]
            n_unclocked = len(none) if k is None else int((none["state"] == k).sum())
            for j, label in enumerate(labels):
                cell = mine[mine["cell"] == j]
                n = len(cell)
                enough = n >= min_events
                has = cell[list(ARM_CLASSES)].notna().sum()
                means = cell[list(ARM_CLASSES)].mean()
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
                            column: float(means[c])
                            if enough and has[c] >= min_events
                            else np.nan
                            for column, c in zip(
                                share_columns, ARM_CLASSES, strict=True
                            )
                        },
                        **{f"events_with_{c}": int(has[c]) for c in ARM_CLASSES},
                        **{f"events_without_{c}": n - int(has[c]) for c in ARM_CLASSES},
                        "why_no_value": "" if enough else _too_few(min_events),
                        "events_without_clock": n_unclocked,
                    }
                )
    return pd.DataFrame(out)


def summarize_observed_shares(shares: pd.DataFrame) -> pd.DataFrame:
    """The observed shares over the animals at each kind, state and cell: for
    each class the mean of the animals' means with the t interval over the
    animals (``shared_statistics.animal_mean_interval``), given only where
    every animal of ``shares`` has a value of that class there.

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
        where an animal has no value), ``n_animals``,
        ``n_animals_without_value``, ``animals_without_value``
        (comma-separated; about the cell's events), and ``events``,
        ``visits``, ``events_with_<class>``, ``events_without_<class>`` and
        ``events_without_clock`` summed over the animals.
    """
    animals = sorted(shares["animal"].unique())
    keys = ["kind", "state", "axis", "cell"]
    first = ["point", "cell_start_s", "cell_end_s"]
    out = []
    for key, rows in shares.groupby(keys, sort=False):
        rows = rows.set_index("animal")
        has = rows["why_no_value"] == ""
        without = sorted(set(animals) - set(rows.index[has]))
        entry = {
            **dict(zip(keys, key, strict=True)),
            **{c: rows[c].iloc[0] for c in first},
        }
        for c in ARM_CLASSES:
            column = f"share_{c}"
            summary = dict.fromkeys(("estimate", "low", "high"), np.nan)
            if not without and rows[column].notna().all():
                summary = animal_mean_interval(rows[column])
            entry[column] = summary["estimate"]
            entry[f"{column}_low"] = summary["low"]
            entry[f"{column}_high"] = summary["high"]
        entry.update(
            n_animals=len(animals) - len(without),
            n_animals_without_value=len(without),
            animals_without_value=",".join(without),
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
