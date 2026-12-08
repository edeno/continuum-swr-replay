"""The well-visit and tracking rules: three measurement errors and the task's edges.

A well visit runs from the animal's first nose-poke in at a well to its final
poke-out there; consecutive poke bouts at one port are one visit
(``well_visits``). Three measurement errors make that label, or the position
read inside it, physically wrong; the lead decided on 2026-12-06 that they are
fixed at the next rebuild of the tables. A fourth rule removes the time before
an epoch's first poke-in and after its last poke-out. The rules are applied in
this order by :func:`apply_visit_rules`:

1. **Turned-around beam breaks are not pokes** (:func:`turned_around_bouts`).
   A bout is ignored when the head is more than
   :data:`TURNED_AROUND_DISTANCE_CM` from the port point, points more than
   :data:`TURNED_AROUND_ANGLE_DEG` away from the port, its position is not
   filled in, and an earlier bout of the same visit was a real poke. It can
   end a visit earlier; it never changes a visit's start, because the visit's
   first bout has no earlier bout.
2. **Time away from the well is masked** (:func:`excursion_intervals`). When
   the animal goes more than :data:`EXCURSION_DISTANCE_CM` along the track
   from the port, with the beam off, for :data:`EXCURSION_MIN_DURATION_S` or
   more, and then pokes the same port again, the time away is masked. The
   visit stays one visit: it is not split and not ended at leaving.
3. **Lost position tracking is masked** (:func:`tracking_intervals`). A lost
   stretch (frames the tracker could not place, filled in by a straight line)
   is masked whole when a visit's first poke-in falls inside it with the
   tracked head more than :data:`LOST_AT_POKE_MIN_HEAD_DISTANCE_CM` from the
   well, or when it lasts :data:`LOST_STRETCH_MIN_DURATION_S` or more and the
   positions at its two ends are :data:`LOST_STRETCH_MIN_DISPLACEMENT_CM` or
   more apart (or one end is not known: a stretch at the recording's edge).
   Camera gaps of :data:`CAMERA_GAP_MIN_S` or more are masked too.
4. **The time outside the task** (:func:`outside_task_intervals`): before the
   first poke-in and after the last poke-out. Its own switch.

The rules make no decode gap: the decoder is not trained or run again. A
masked interval leaves analyzed time; the visit table keeps every visit, so the
reward history built from the visits does not change.

Rule 1 is applied when the session cache is built
(``event_tables.visit_end_rule``): each visit keeps both ends, and the setting
``session_cache.VISIT_END`` picks one. Rules 2 to 4, on the setting's visits, are stored as the
run of analysis-only intervals
(``detection.artifacts.analysis_only_run``), which analyzed time reads
(``analyzed_time.excluded_intervals``) once it is pinned. The thresholds come from the studies on the branch
``visit-and-tracking-rules`` (``.claude/research/2026-12-04-*``); the numbers
in the docstrings below are dated diagnostics of those studies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from continuum_swr_replay.analysis.constants import VISIT_WELL_RADIUS_CM
from continuum_swr_replay.intervals import contiguous_true_runs, sample_step

__all__ = [
    "CAMERA_GAP_MIN_S",
    "DLC_LIKELIHOOD_THRESHOLD",
    "EXCURSION_DISTANCE_CM",
    "EXCURSION_MIN_DURATION_S",
    "EXCURSION_RETURN_RADIUS_CM",
    "LOST_AT_POKE_MIN_HEAD_DISTANCE_CM",
    "LOST_STRETCH_MIN_DISPLACEMENT_CM",
    "LOST_STRETCH_MIN_DURATION_S",
    "MASK_REASONS",
    "PORT_POINT_MIN_ANY_BOUTS",
    "PORT_POINT_MIN_REWARDED_BOUTS",
    "TURNED_AROUND_ANGLE_DEG",
    "TURNED_AROUND_DISTANCE_CM",
    "VisitRules",
    "apply_visit_rules",
    "POKE_BOUT_COLUMNS",
    "bout_geometry",
    "camera_gaps",
    "classify_poke_bouts",
    "dlc_lost_frames",
    "excursion_intervals",
    "head_distance_at_pokes",
    "into_port_angles",
    "lost_stretches",
    "outside_task_intervals",
    "port_points",
    "track_distance_from_wells",
    "tracking_intervals",
    "turned_around_bouts",
    "visit_ends",
    "visits_from_bouts",
]

# ---------------------------------------------------------------- thresholds

TURNED_AROUND_DISTANCE_CM = 12.0
"""How far (cm) the bout's median head position must be from the port point for
the bout to be a turned-around candidate; a bout within it is a real poke.
Real pokes (the first bout of a rewarded visit) have the head within 2.2 to
3.8 cm of the port point at their 99th percentile, by animal (diagnostic,
turned-around study, 2026-12-04, ``reference_quantiles.csv``)."""

TURNED_AROUND_ANGLE_DEG = 90.0
"""How far (degrees) the head's mean direction during the bout must point away
from "into the port" (the leaf arm's direction from its patch junction to the
well) for a turned-around candidate: the head points back along the arm. Set
from the distance-by-angle histograms of every bout (turned-around study,
2026-12-04, plots G2 and G3); on a blind video check of the final rule, 43 of
51 flagged bouts were turned around, none a nose poke, 8 unclear."""

PORT_POINT_MIN_REWARDED_BOUTS = 5
"""The fewest first bouts of rewarded visits at a port from which its port point
is taken (their median head position); below it the first bouts of every visit
at the port are used (turned-around study, 2026-12-04, ``geometry.py``)."""

PORT_POINT_MIN_ANY_BOUTS = 3
"""The fewest first bouts of any visit at a port from which its port point is
taken; below it the well node of the track graph is the port point
(turned-around study, 2026-12-04, ``geometry.py``)."""

EXCURSION_DISTANCE_CM = 50.0
"""How far (cm along the track graph from the visit's well) the animal must go,
with the beam off, for an excursion. The largest distance during a visit has a
natural gap at 45 to 55 cm, and a leaf arm is 52 to 57 cm long; at 35 cm the
video showed turned-around animals and sits just down the arm (visit-excursion
study, 2026-12-04)."""

EXCURSION_MIN_DURATION_S = 1.0
"""How long (s) the animal must stay beyond :data:`EXCURSION_DISTANCE_CM` with
the beam off for an excursion (visit-excursion study, 2026-12-04: 18 of 18
excursions real on video)."""

EXCURSION_RETURN_RADIUS_CM = VISIT_WELL_RADIUS_CM
"""The masked time away runs from the last time the animal was within this
distance (cm along the track) of the well to the first time it is within it
again: the radius that places an animal at a well outside a visit
(``constants.VISIT_WELL_RADIUS_CM``)."""

LOST_AT_POKE_MIN_HEAD_DISTANCE_CM = 10.0
"""How far (cm) the tracked head must be from the well node at a visit's first
poke-in for the lost stretch that holds the poke to be masked: the beam says
the nose is at the port, so a head farther than this is a wrong position. The
lead's decision of 2026-12-07; of 27 stretches holding a first poke-in, 25 have
the head 14 to 91 cm away and 2 at 5.5 and 6.2 cm (diagnostic, tracking-rule
vetting, 2026-12-07)."""

LOST_STRETCH_MIN_DURATION_S = 2.0
"""How long (s) a lost stretch must last to be masked for the distance its
straight line covers (tracking-quality study, 2026-12-04: the lead accepted the
test in principle, "1, 2 are easy to justify")."""

LOST_STRETCH_MIN_DISPLACEMENT_CM = 10.0
"""How far apart (cm) the positions at a long lost stretch's two ends must be
for it to be masked: the straight line then crosses ground the animal covered
unseen (tracking-quality study, 2026-12-04)."""

CAMERA_GAP_MIN_S = 0.5
"""The shortest step (s) between camera timestamps that is a camera gap and is
masked (tracking-quality study, 2026-12-04)."""

DLC_LIKELIHOOD_THRESHOLD = 0.95
"""Below this likelihood (of either LED), or with the likelihood missing, a
DeepLabCut frame is lost: the
pipeline's ``DLCSmoothInterpParams`` ``default`` sets it to NaN and fills it in
(tracking-quality study, 2026-12-04, ``dlc_stretches.py``)."""

MASK_REASONS: tuple[str, ...] = (
    "excursion",
    "lost_tracking_at_first_poke",
    "lost_tracking_moved",
    "camera_gap",
    "before_first_poke_in",
    "after_last_poke_out",
)
"""Every masked interval's ``reason``. A lost stretch that passes both tests is
one row, ``lost_tracking_at_first_poke``, with both tests' numbers."""

_MASK_COLUMNS = [
    "start_s",
    "end_s",
    "reason",
    "visit",
    "max_distance_cm",
    "far_duration_s",
    "duration_s",
    "displacement_cm",
    "first_poke_in_s",
    "head_distance_cm",
]


# ---------------------------------------------------------------- visits


def visits_from_bouts(bouts: pd.DataFrame) -> pd.DataFrame:
    """Well visits from poke bouts: runs of consecutive bouts at one port.

    The project's rule (``data_loaders.trials``): consecutive bouts at the same
    port are one visit, from the first bout's start to the last bout's end.

    Parameters
    ----------
    bouts : pd.DataFrame
        One row per physical poke bout: ``start_time``, ``end_time`` (s) and
        ``port`` (well 0 to 5), in time order and disjoint.

    Returns
    -------
    pd.DataFrame
        One row per visit: ``port``, ``arrival_time``, ``departure_time`` (s),
        ``first_bout`` and ``last_bout`` (row positions in ``bouts``).
    """
    _require_ordered_bouts(bouts)
    ports = bouts["port"].to_numpy(dtype=np.int64)
    if len(ports) == 0:
        return pd.DataFrame(
            columns=[
                "port",
                "arrival_time",
                "departure_time",
                "first_bout",
                "last_bout",
            ]
        )
    visit = _bout_visit(ports)
    first = np.flatnonzero(np.r_[True, visit[1:] != visit[:-1]])
    last = np.r_[first[1:] - 1, len(ports) - 1]
    return pd.DataFrame(
        {
            "port": ports[first],
            "arrival_time": bouts["start_time"].to_numpy(dtype=float)[first],
            "departure_time": bouts["end_time"].to_numpy(dtype=float)[last],
            "first_bout": first,
            "last_bout": last,
        }
    )


def _bout_visit(ports: NDArray[np.int64]) -> NDArray[np.int64]:
    """The visit of each bout: a new visit starts where the port changes."""
    return np.r_[0, np.cumsum(ports[1:] != ports[:-1])].astype(np.int64)


def _require_ordered_bouts(bouts: pd.DataFrame) -> None:
    starts = bouts["start_time"].to_numpy(dtype=float)
    ends = bouts["end_time"].to_numpy(dtype=float)
    if (ends < starts).any() or (starts[1:] < ends[:-1]).any():
        raise ValueError("poke bouts must be in time order and disjoint")


# ---------------------------------------------------------------- rule 1


def into_port_angles(track_graph: nx.Graph) -> NDArray[np.float64]:
    """Each well's "into the port" direction: its leaf arm, junction to well.

    Parameters
    ----------
    track_graph : nx.Graph
        The task's track graph: nodes 0 to 5 are the wells (degree 1), each
        with ``pos`` (cm).

    Returns
    -------
    NDArray of float, shape (6,)
        Radians, ``arctan2`` of the well's position less its junction's.
    """
    angles = np.empty(6)
    for well in range(6):
        (junction,) = track_graph.neighbors(well)
        dx, dy = np.subtract(
            track_graph.nodes[well]["pos"], track_graph.nodes[junction]["pos"]
        )
        angles[well] = np.arctan2(dy, dx)
    return angles


def bout_geometry(
    bouts: pd.DataFrame,
    time: NDArray[np.float64],
    head_x: NDArray[np.float64],
    head_y: NDArray[np.float64],
    head_direction: NDArray[np.float64],
    filled_in: NDArray[np.bool_],
    into_port: NDArray[np.float64],
) -> pd.DataFrame:
    """The head's position and direction during each poke bout.

    The samples of a bout are those of ``time`` from its start to its end
    (both included); a bout inside the grid but shorter than a sample takes the
    sample at or after its start. A bout wholly before the grid's first sample
    or after its last has no sample of its own time: its geometry is unknown
    (``n_samples`` 0, the position and the angle NaN, ``filled_in`` False), so
    rule 1 calls it neither real nor turned around
    (:func:`turned_around_bouts`). Samples with a non-finite position or
    direction are left out.

    Parameters
    ----------
    bouts : pd.DataFrame
        ``start_time``, ``end_time`` (s) and ``port``.
    time : NDArray, shape (n_time,)
        The position's time grid (s), ascending.
    head_x, head_y : NDArray, shape (n_time,)
        Head position (cm).
    head_direction : NDArray, shape (n_time,)
        Head direction (radians, the position pipeline's orientation).
    filled_in : NDArray of bool, shape (n_time,)
        True where the position is filled in across lost tracking
        (:func:`lost_stretches`).
    into_port : NDArray, shape (6,)
        Each well's "into the port" direction (radians, :func:`into_port_angles`).

    Returns
    -------
    pd.DataFrame
        Indexed as ``bouts``: ``head_x_median``, ``head_y_median`` (cm),
        ``angle_from_port_deg`` (the absolute circular mean of the head
        direction less the into-port direction, 0 to 180), ``filled_in`` (any
        sample of the bout filled in) and ``n_samples`` (0: unknown geometry).
    """
    time = np.asarray(time, dtype=float)
    starts = bouts["start_time"].to_numpy(dtype=float)
    ends = bouts["end_time"].to_numpy(dtype=float)
    ports = bouts["port"].to_numpy(dtype=np.int64)
    lo = np.searchsorted(time, starts, side="left")
    hi = np.searchsorted(time, ends, side="right")
    outside = (ends < time[0]) | (starts > time[-1])
    short = (hi <= lo) & ~outside
    lo = np.where(short, np.clip(lo, 0, len(time) - 1), lo)
    hi = np.where(short, lo + 1, hi)
    hi = np.where(outside, lo, hi)
    rows = []
    for a, b, port in zip(lo, hi, ports, strict=True):
        x, y = head_x[a:b], head_y[a:b]
        angle = np.angle(np.exp(1j * (head_direction[a:b] - into_port[port])))
        ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(angle)
        mean = np.exp(1j * angle[ok]).mean() if ok.any() else np.nan
        rows.append(
            {
                "head_x_median": float(np.median(x[ok])) if ok.any() else np.nan,
                "head_y_median": float(np.median(y[ok])) if ok.any() else np.nan,
                "angle_from_port_deg": float(np.degrees(np.abs(np.angle(mean))))
                if ok.any()
                else np.nan,
                "filled_in": bool(np.asarray(filled_in[a:b]).any()),
                "n_samples": int(ok.sum()),
            }
        )
    return pd.DataFrame(rows, index=bouts.index, columns=_GEOMETRY_COLUMNS)


_GEOMETRY_COLUMNS = [
    "head_x_median",
    "head_y_median",
    "angle_from_port_deg",
    "filled_in",
    "n_samples",
]


def port_points(
    bouts: pd.DataFrame,
    geometry: pd.DataFrame,
    visit_is_reward: NDArray[np.bool_],
    well_xy: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Each port's point: where the head is during the epoch's real pokes.

    The median, over the reference bouts, of each bout's median head position.
    The reference bouts are the first bouts of the rewarded visits at the port
    (at least :data:`PORT_POINT_MIN_REWARDED_BOUTS`); else the first bouts of
    every visit there (at least :data:`PORT_POINT_MIN_ANY_BOUTS`); else the
    well node. A misplaced well node or a camera shift so does not move it.

    Parameters
    ----------
    bouts : pd.DataFrame
        ``start_time``, ``end_time``, ``port``: every bout of the epoch, in
        time order.
    geometry : pd.DataFrame
        :func:`bout_geometry` of ``bouts``.
    visit_is_reward : NDArray of bool, shape (n_visits,)
        Whether each visit of :func:`visits_from_bouts` was rewarded.
    well_xy : NDArray, shape (6, 2)
        The well nodes' positions (cm).

    Returns
    -------
    NDArray of float, shape (6, 2)
        Cm.
    """
    visits = visits_from_bouts(bouts)
    if len(visit_is_reward) != len(visits):
        raise ValueError(
            f"{len(visit_is_reward)} reward flags for {len(visits)} visits"
        )
    first = visits["first_bout"].to_numpy(dtype=np.int64)
    first_x = geometry["head_x_median"].to_numpy(dtype=float)[first]
    first_y = geometry["head_y_median"].to_numpy(dtype=float)[first]
    ports = visits["port"].to_numpy(dtype=np.int64)
    rewarded = np.asarray(visit_is_reward, dtype=bool)
    points = np.asarray(well_xy, dtype=float).copy()
    for port in range(6):
        reference = (ports == port) & rewarded
        if reference.sum() < PORT_POINT_MIN_REWARDED_BOUTS:
            reference = ports == port
        if reference.sum() < PORT_POINT_MIN_ANY_BOUTS:
            continue
        points[port] = (
            np.nanmedian(first_x[reference]),
            np.nanmedian(first_y[reference]),
        )
    return points


def turned_around_bouts(
    bouts: pd.DataFrame, geometry: pd.DataFrame, port_xy: NDArray[np.float64]
) -> pd.DataFrame:
    """Rule 1: which poke bouts are beam breaks by a turned-around animal.

    A bout is a real poke when its median head position is within
    :data:`TURNED_AROUND_DISTANCE_CM` of the port point and its position is not
    filled in. It is turned around when its median head position is farther
    than that, the head points more than :data:`TURNED_AROUND_ANGLE_DEG` away
    from the port, its position is not filled in, and an earlier bout of the
    same visit was a real poke. A bout of unknown geometry (no position sample
    of its own time, :func:`bout_geometry`; its distance is NaN) is neither: it
    is not the earlier real bout that lets a later bout be ignored, and it is
    never ignored. A visit whose bouts are all of unknown geometry so keeps its
    final beam break as its end (:func:`visit_ends`).

    Parameters
    ----------
    bouts : pd.DataFrame
        ``start_time``, ``end_time``, ``port``: every bout of the epoch, in
        time order.
    geometry : pd.DataFrame
        :func:`bout_geometry` of ``bouts``.
    port_xy : NDArray, shape (6, 2)
        The port points (cm, :func:`port_points`).

    Returns
    -------
    pd.DataFrame
        Indexed as ``bouts``: ``visit`` (of :func:`visits_from_bouts`),
        ``distance_from_port_cm``, ``angle_from_port_deg``, ``filled_in``,
        ``is_real`` and ``is_turned_around``.
    """
    _require_ordered_bouts(bouts)
    ports = bouts["port"].to_numpy(dtype=np.int64)
    visit = _bout_visit(ports) if len(ports) else np.empty(0, dtype=np.int64)
    distance = np.hypot(
        geometry["head_x_median"].to_numpy(dtype=float) - port_xy[ports, 0],
        geometry["head_y_median"].to_numpy(dtype=float) - port_xy[ports, 1],
    )
    angle = geometry["angle_from_port_deg"].to_numpy(dtype=float)
    filled = geometry["filled_in"].to_numpy(dtype=bool)
    real = (distance <= TURNED_AROUND_DISTANCE_CM) & ~filled
    candidate = (
        (distance > TURNED_AROUND_DISTANCE_CM)
        & (angle > TURNED_AROUND_ANGLE_DEG)
        & ~filled
    )
    real_before = (
        pd.Series(real.astype(int)).groupby(visit).cumsum().to_numpy() - real
    ) > 0
    return pd.DataFrame(
        {
            "visit": visit,
            "distance_from_port_cm": distance,
            "angle_from_port_deg": angle,
            "filled_in": filled,
            "is_real": real,
            "is_turned_around": candidate & real_before,
        },
        index=bouts.index,
    )


POKE_BOUT_COLUMNS: tuple[str, ...] = (
    "visit",
    "port",
    "start_time",
    "end_time",
    "head_x_median",
    "head_y_median",
    "port_x_cm",
    "port_y_cm",
    "distance_from_port_cm",
    "angle_from_port_deg",
    "filled_in",
    "n_samples",
    "is_real",
    "is_ignored",
)
"""The columns of :func:`classify_poke_bouts`: each bout's visit, port and
times, the head's median position and the port point (cm), the two statistics
of rule 1, whether its position is filled in, how many samples it holds, and
the rule's two calls (a real poke; ignored, turned around)."""


def classify_poke_bouts(
    bouts: pd.DataFrame,
    visit_is_reward: NDArray[np.bool_],
    time: NDArray[np.float64],
    head_x: NDArray[np.float64],
    head_y: NDArray[np.float64],
    head_direction: NDArray[np.float64],
    stretches: pd.DataFrame,
    well_xy: NDArray[np.float64],
    into_port: NDArray[np.float64],
) -> pd.DataFrame:
    """Rule 1 on every poke bout of an epoch, with the evidence for each call.

    :func:`bout_geometry` on the position, filled in where a lost stretch holds
    a sample, :func:`port_points`, then :func:`turned_around_bouts`.

    Parameters
    ----------
    bouts : pd.DataFrame
        ``start_time``, ``end_time`` (s), ``port``: every physical poke bout,
        in time order and disjoint.
    visit_is_reward : NDArray of bool, shape (n_visits,)
        Whether each visit of :func:`visits_from_bouts` was rewarded.
    time, head_x, head_y, head_direction : NDArray, shape (n_time,)
        The position's time grid (s), head position (cm) and direction
        (radians).
    stretches : pd.DataFrame
        :func:`lost_stretches` (``start_s``, ``end_s``).
    well_xy : NDArray, shape (6, 2)
        The well nodes (cm).
    into_port : NDArray, shape (6,)
        :func:`into_port_angles`.

    Returns
    -------
    pd.DataFrame
        Indexed as ``bouts``, the columns :data:`POKE_BOUT_COLUMNS`;
        ``is_ignored`` is rule 1's ``is_turned_around``.
    """
    filled = _in_any(
        time, stretches["start_s"].to_numpy(), stretches["end_s"].to_numpy()
    )
    geometry = bout_geometry(
        bouts, time, head_x, head_y, head_direction, filled, into_port
    )
    port_xy = port_points(bouts, geometry, visit_is_reward, well_xy)
    rule1 = turned_around_bouts(bouts, geometry, port_xy)
    ports = bouts["port"].to_numpy(dtype=np.int64)
    return pd.DataFrame(
        {
            "visit": rule1["visit"].to_numpy(dtype=np.int64),
            "port": ports,
            "start_time": bouts["start_time"].to_numpy(dtype=float),
            "end_time": bouts["end_time"].to_numpy(dtype=float),
            "head_x_median": geometry["head_x_median"].to_numpy(dtype=float),
            "head_y_median": geometry["head_y_median"].to_numpy(dtype=float),
            "port_x_cm": port_xy[ports, 0],
            "port_y_cm": port_xy[ports, 1],
            "distance_from_port_cm": rule1["distance_from_port_cm"].to_numpy(
                dtype=float
            ),
            "angle_from_port_deg": rule1["angle_from_port_deg"].to_numpy(dtype=float),
            "filled_in": rule1["filled_in"].to_numpy(dtype=bool),
            "n_samples": geometry["n_samples"].to_numpy(dtype=np.int64),
            "is_real": rule1["is_real"].to_numpy(dtype=bool),
            "is_ignored": rule1["is_turned_around"].to_numpy(dtype=bool),
        },
        index=bouts.index,
        columns=list(POKE_BOUT_COLUMNS),
    )


def visit_ends(classified: pd.DataFrame) -> pd.DataFrame:
    """Each visit's two ends: its final beam break and its last nose poke, the
    end of the last bout that the turned-around rule keeps.

    A visit ends at the end of its last bout that rule 1 keeps, not at its
    last ``is_real`` bout: a kept bout need not be real (a far bout pointing
    into the port, a bout of unknown geometry; the lead's
    decision of 2026-12-07); its final beam break is the end of its last bout.
    The first bout of a visit is never ignored (no earlier bout of the visit
    was real), so every visit has a last kept bout.

    Parameters
    ----------
    classified : pd.DataFrame
        :func:`classify_poke_bouts` (``visit``, ``end_time``, ``is_ignored``),
        in time order.

    Returns
    -------
    pd.DataFrame
        One row per visit, in visit order: ``final_poke_out_time``,
        ``last_nose_poke_out_time`` (s) and ``n_ignored_bouts``.
    """
    visit = classified["visit"].to_numpy(dtype=np.int64)
    ends = classified["end_time"].to_numpy(dtype=float)
    ignored = classified["is_ignored"].to_numpy(dtype=bool)
    frame = pd.DataFrame(
        {"visit": visit, "end": ends, "kept_end": np.where(ignored, np.nan, ends)}
    ).assign(ignored=ignored.astype(np.int64))
    grouped = frame.groupby("visit", sort=True)
    out = pd.DataFrame(
        {
            "final_poke_out_time": grouped["end"].max(),
            "last_nose_poke_out_time": grouped["kept_end"].max(),
            "n_ignored_bouts": grouped["ignored"].sum().astype(np.int64),
        }
    ).reset_index(drop=True)
    if out["last_nose_poke_out_time"].isna().any():
        raise ValueError("a visit has no bout that rule 1 keeps")
    return out


# ---------------------------------------------------------------- rule 2


def track_distance_from_wells(
    track_graph: nx.Graph,
    projected_x: NDArray[np.float64],
    projected_y: NDArray[np.float64],
    track_segment: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Distance along the track graph from each well to each projected point.

    A point on edge ``(u, v)`` (its ``edge_id`` equal to the segment) is at
    ``min(|p - u| + D(u, w), |p - v| + D(v, w))`` from well ``w``, ``D`` the
    graph's shortest path over the edges' ``distance``.

    Parameters
    ----------
    track_graph : nx.Graph
        Nodes with ``pos`` (cm), edges with ``distance`` (cm) and ``edge_id``.
    projected_x, projected_y : NDArray, shape (n_time,)
        Position projected onto the track (cm).
    track_segment : NDArray, shape (n_time,)
        The edge id of each point; NaN where unknown.

    Returns
    -------
    NDArray of float, shape (n_time, 6)
        Cm; NaN where the segment is unknown.
    """
    pos = nx.get_node_attributes(track_graph, "pos")
    out = np.full((len(projected_x), 6), np.nan)
    for well in range(6):
        to_well = nx.single_source_dijkstra_path_length(
            track_graph, well, weight="distance"
        )
        for u, v, data in track_graph.edges(data=True):
            on = track_segment == data["edge_id"]
            if not on.any():
                continue
            du = np.hypot(projected_x[on] - pos[u][0], projected_y[on] - pos[u][1])
            dv = np.hypot(projected_x[on] - pos[v][0], projected_y[on] - pos[v][1])
            out[on, well] = np.minimum(du + to_well[u], dv + to_well[v])
    return out


def _beam_on(
    time: NDArray[np.float64], bouts: pd.DataFrame, port: int
) -> NDArray[np.bool_]:
    """True where a bout at ``port`` holds the time (start and end included)."""
    at_port = bouts[bouts["port"].to_numpy() == port]
    starts = at_port["start_time"].to_numpy(dtype=float)
    ends = at_port["end_time"].to_numpy(dtype=float)
    k = np.searchsorted(starts, time, side="right") - 1
    return (
        (k >= 0) & (time <= ends[np.clip(k, 0, None)])
        if len(starts)
        else (np.zeros(len(time), dtype=bool))
    )


def excursion_intervals(
    time: NDArray[np.float64],
    distance_from_wells: NDArray[np.float64],
    bouts: pd.DataFrame,
    is_poke: NDArray[np.bool_],
    visits: pd.DataFrame,
) -> pd.DataFrame:
    """Rule 2: the time away from the well inside a visit, masked.

    Inside a visit, a far stretch is a run of samples more than
    :data:`EXCURSION_DISTANCE_CM` along the track from the visit's well with
    that port's beam off, lasting :data:`EXCURSION_MIN_DURATION_S` or more
    (durations count samples). A sample whose distance is unknown (no track
    segment) does not end a run: unknown samples between two samples of a run
    belong to it, at its edges they do not. The
    masked time away runs from the first sample of the enclosing run beyond
    :data:`EXCURSION_RETURN_RADIUS_CM` to the first sample back within it (or
    the visit's end). It is masked only when a poke at the same port starts
    after the far stretch: an animal that leaves and does not poke again has
    left, and the visit already ended at its last poke-out.

    Parameters
    ----------
    time : NDArray, shape (n_time,)
        The position's time grid (s), ascending and evenly spaced.
    distance_from_wells : NDArray, shape (n_time, 6)
        Distance along the track from each well (cm,
        :func:`track_distance_from_wells`); NaN where unknown (never far).
    bouts : pd.DataFrame
        ``start_time``, ``end_time``, ``port``: every bout of the epoch, the
        ignored ones too (the beam was broken).
    is_poke : NDArray of bool, shape (n_bouts,)
        Which bouts are pokes (not ignored by rule 1).
    visits : pd.DataFrame
        ``port``, ``arrival_time``, ``departure_time``: the visits after rule 1.

    Returns
    -------
    pd.DataFrame
        One row per excursion, the masked-interval columns (``reason``
        ``"excursion"``, ``visit``, ``max_distance_cm``, ``far_duration_s``:
        the longest far stretch).
    """
    time = np.asarray(time, dtype=float)
    min_samples = int(round(EXCURSION_MIN_DURATION_S / sample_step(time)))
    poke_starts = bouts["start_time"].to_numpy(dtype=float)[np.asarray(is_poke)]
    poke_ports = bouts["port"].to_numpy()[np.asarray(is_poke)]
    rows = []
    for k, visit in enumerate(visits.itertuples(index=False)):
        lo, hi = np.searchsorted(time, [visit.arrival_time, visit.departure_time])
        if hi <= lo:
            continue
        t = time[lo:hi]
        raw = distance_from_wells[lo:hi, visit.port]
        unknown = ~np.isfinite(raw)
        distance = np.nan_to_num(raw, nan=-1.0)
        beam_off = ~_beam_on(t, bouts, visit.port)
        far = _bridged(
            (distance > EXCURSION_DISTANCE_CM) & beam_off, unknown & beam_off
        )
        cores = contiguous_true_runs(far)
        cores = cores[(cores[:, 1] - cores[:, 0]) >= min_samples]
        if not len(cores):
            continue
        later_pokes = poke_starts[poke_ports == visit.port]
        away = _bridged(distance > EXCURSION_RETURN_RADIUS_CM, unknown)
        for o0, o1 in contiguous_true_runs(away):
            inside = cores[(cores[:, 0] >= o0) & (cores[:, 1] <= o1)]
            if not len(inside):
                continue
            core_end = t[inside[-1, 1] - 1]
            if not (later_pokes > core_end).any():
                continue
            rows.append(
                {
                    "start_s": float(t[o0]),
                    "end_s": float(t[o1])
                    if o1 < len(t)
                    else float(visit.departure_time),
                    "reason": "excursion",
                    "visit": k,
                    "max_distance_cm": float(distance[o0:o1].max()),
                    "far_duration_s": float(
                        (inside[:, 1] - inside[:, 0]).max() * sample_step(time)
                    ),
                }
            )
    return _mask_frame(rows)


def _bridged(flags: NDArray[np.bool_], unknown: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """``flags`` with each run of ``unknown`` samples set when the samples on
    both sides of it are set: an unknown sample does not end a run."""
    out = np.asarray(flags, dtype=bool).copy()
    for a, b in contiguous_true_runs(np.asarray(unknown, dtype=bool)):
        if a > 0 and b < len(out) and out[a - 1] and out[b]:
            out[a:b] = True
    return out


# ---------------------------------------------------------------- rule 4


def dlc_lost_frames(
    likelihoods: NDArray[np.float64], position: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """DeepLabCut frames whose position is filled in.

    Parameters
    ----------
    likelihoods : NDArray, shape (n_frames, n_parts)
        Each tracked part's likelihood (the two LEDs).
    position : NDArray, shape (n_frames, 2)
        The final position (cm); NaN where the pipeline left none.

    Returns
    -------
    NDArray of bool, shape (n_frames,)
        True where a part's likelihood is below
        :data:`DLC_LIKELIHOOD_THRESHOLD` or missing (NaN), or the position is
        not finite.
    """
    likelihoods = np.asarray(likelihoods, dtype=float)
    low = ~(likelihoods >= DLC_LIKELIHOOD_THRESHOLD).all(axis=1)
    return low | ~np.isfinite(np.asarray(position, dtype=float)).all(axis=1)


def lost_stretches(
    frame_times: NDArray[np.float64],
    lost: NDArray[np.bool_],
    position: NDArray[np.float64],
) -> pd.DataFrame:
    """Runs of lost frames, with how far apart the positions at their ends are.

    Parameters
    ----------
    frame_times : NDArray, shape (n_frames,)
        The camera frames' times (s), ascending.
    lost : NDArray of bool, shape (n_frames,)
        True where the tracker lost the animal and the position is filled in
        (in LED epochs, the frames the position pipeline rejected; in
        DeepLabCut epochs :func:`dlc_lost_frames`).
    position : NDArray, shape (n_frames, 2)
        The tracked position at each frame (cm).

    Returns
    -------
    pd.DataFrame
        One row per run: ``start_s`` (its first frame), ``end_s`` (its last
        frame plus one frame step), ``duration_s`` and ``displacement_cm``
        (between the frames just before and just after; NaN at an edge or
        where either is not finite).
    """
    frame_times = np.asarray(frame_times, dtype=float)
    position = np.asarray(position, dtype=float)
    step = sample_step(frame_times)
    rows = []
    for a, b in contiguous_true_runs(lost):
        before, after = a - 1, b
        displacement = np.nan
        if before >= 0 and after < len(frame_times):
            displacement = float(np.hypot(*(position[after] - position[before])))
        start, end = frame_times[a], frame_times[b - 1] + step
        rows.append(
            {
                "start_s": float(start),
                "end_s": float(end),
                "duration_s": float(end - start),
                "displacement_cm": displacement,
            }
        )
    return pd.DataFrame(
        rows, columns=["start_s", "end_s", "duration_s", "displacement_cm"]
    )


def camera_gaps(frame_times: NDArray[np.float64]) -> pd.DataFrame:
    """Steps between camera timestamps of :data:`CAMERA_GAP_MIN_S` or more.

    Parameters
    ----------
    frame_times : NDArray, shape (n_frames,)
        The camera frames' times (s), ascending; non-finite times dropped.

    Returns
    -------
    pd.DataFrame
        ``start_s``, ``end_s`` (the frames on either side) and ``duration_s``.
    """
    t = np.asarray(frame_times, dtype=float)
    t = t[np.isfinite(t)]
    at = np.flatnonzero(np.diff(t) >= CAMERA_GAP_MIN_S)
    return pd.DataFrame(
        {"start_s": t[at], "end_s": t[at + 1], "duration_s": t[at + 1] - t[at]}
    )


def head_distance_at_pokes(
    time: NDArray[np.float64],
    head_x: NDArray[np.float64],
    head_y: NDArray[np.float64],
    poke_times: NDArray[np.float64],
    ports: NDArray[np.integer],
    well_xy: NDArray[np.float64],
) -> NDArray[np.float64]:
    """How far the tracked head is from each poke's well node at the poke.

    The head at the first sample of ``time`` at or after the poke (the last
    sample for a poke after the grid).

    Parameters
    ----------
    time : NDArray, shape (n_time,)
        The position's time grid (s), ascending.
    head_x, head_y : NDArray, shape (n_time,)
        Head position (cm).
    poke_times : NDArray, shape (n_pokes,)
        Each poke-in (s), such as each visit's first.
    ports : NDArray of int, shape (n_pokes,)
        Each poke's well (0 to 5).
    well_xy : NDArray, shape (6, 2)
        The well nodes (cm).

    Returns
    -------
    NDArray of float, shape (n_pokes,)
        Cm; NaN where the head position is not finite.
    """
    time = np.asarray(time, dtype=float)
    at = np.clip(
        np.searchsorted(time, np.asarray(poke_times, dtype=float)), 0, len(time) - 1
    )
    wells = np.asarray(well_xy, dtype=float)[np.asarray(ports, dtype=np.int64)]
    distance: NDArray[np.float64] = np.hypot(
        np.asarray(head_x, dtype=float)[at] - wells[:, 0],
        np.asarray(head_y, dtype=float)[at] - wells[:, 1],
    )
    return distance


def tracking_intervals(
    stretches: pd.DataFrame,
    gaps: pd.DataFrame,
    first_poke_in_times: NDArray,
    head_distance_at_poke: NDArray,
) -> pd.DataFrame:
    """Rule 3: the lost stretches and camera gaps that are masked.

    A lost stretch is masked whole when a visit's first poke-in falls inside it
    (start and end included) with the tracked head more than
    :data:`LOST_AT_POKE_MIN_HEAD_DISTANCE_CM` from the well there, or when it
    lasts :data:`LOST_STRETCH_MIN_DURATION_S` or more and its ends are
    :data:`LOST_STRETCH_MIN_DISPLACEMENT_CM` or more apart. A stretch whose
    displacement is not known (it touches the recording's edge, so one end has
    no position) is masked when it lasts that long: where the animal went is
    unknown, so the filled-in position cannot be trusted. Every camera gap of
    :func:`camera_gaps` is masked.

    Parameters
    ----------
    stretches : pd.DataFrame
        :func:`lost_stretches`.
    gaps : pd.DataFrame
        :func:`camera_gaps`.
    first_poke_in_times : NDArray, shape (n_visits,)
        Each visit's first poke-in (s).
    head_distance_at_poke : NDArray, shape (n_visits,)
        The tracked head's distance (cm) from the visit's well node at its
        first poke-in (:func:`head_distance_at_pokes`); NaN is not far.

    Returns
    -------
    pd.DataFrame
        The masked-interval columns; ``first_poke_in_s`` and
        ``head_distance_cm`` are the first poke-in with the head far from its
        well that a stretch holds, and the head's distance there (NaN if
        none).
    """
    pokes = np.asarray(first_poke_in_times, dtype=float)
    heads = np.asarray(head_distance_at_poke, dtype=float)
    if pokes.shape != heads.shape:
        raise ValueError(f"{heads.size} head distances for {pokes.size} first poke-ins")
    order = np.argsort(pokes, kind="stable")
    pokes, heads = pokes[order], heads[order]
    with np.errstate(invalid="ignore"):
        far = heads > LOST_AT_POKE_MIN_HEAD_DISTANCE_CM
    pokes, heads = pokes[far], heads[far]
    rows: list[dict[str, Any]] = []
    for s in stretches.itertuples(index=False):
        held = (pokes >= s.start_s) & (pokes <= s.end_s)
        displacement = float(s.displacement_cm)
        moved = (s.duration_s >= LOST_STRETCH_MIN_DURATION_S) and (
            not np.isfinite(displacement)
            or displacement >= LOST_STRETCH_MIN_DISPLACEMENT_CM
        )
        if not (held.any() or moved):
            continue
        first = int(np.flatnonzero(held)[0]) if held.any() else -1
        rows.append(
            {
                "start_s": s.start_s,
                "end_s": s.end_s,
                "reason": "lost_tracking_at_first_poke"
                if held.any()
                else "lost_tracking_moved",
                "duration_s": s.duration_s,
                "displacement_cm": displacement,
                "first_poke_in_s": float(pokes[first]) if first >= 0 else np.nan,
                "head_distance_cm": float(heads[first]) if first >= 0 else np.nan,
            }
        )
    for g in gaps.itertuples(index=False):
        rows.append(
            {
                "start_s": g.start_s,
                "end_s": g.end_s,
                "reason": "camera_gap",
                "duration_s": g.duration_s,
            }
        )
    return _mask_frame(rows)


# ---------------------------------------------------------------- rule 5


def outside_task_intervals(
    epoch_start_s: float, epoch_end_s: float, visits: pd.DataFrame
) -> pd.DataFrame:
    """The time before the epoch's first poke-in and after its last poke-out.

    Parameters
    ----------
    epoch_start_s, epoch_end_s : float
        The analyzed epoch's bounds (s), such as its decode frame's.
    visits : pd.DataFrame
        ``arrival_time``, ``departure_time`` (after rule 1).

    Returns
    -------
    pd.DataFrame
        The masked-interval columns, reasons ``before_first_poke_in`` and
        ``after_last_poke_out``; the whole epoch, as ``before_first_poke_in``,
        when it has no visit.
    """
    if not len(visits):
        return _mask_frame(
            [
                {
                    "start_s": epoch_start_s,
                    "end_s": epoch_end_s,
                    "reason": "before_first_poke_in",
                }
            ]
        )
    first = float(visits["arrival_time"].min())
    last = float(visits["departure_time"].max())
    rows = []
    if first > epoch_start_s:
        rows.append(
            {"start_s": epoch_start_s, "end_s": first, "reason": "before_first_poke_in"}
        )
    if last < epoch_end_s:
        rows.append(
            {"start_s": last, "end_s": epoch_end_s, "reason": "after_last_poke_out"}
        )
    return _mask_frame(rows)


# ---------------------------------------------------------------- all rules


def _mask_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=_MASK_COLUMNS)
    frame["visit"] = frame["visit"].fillna(-1).astype(np.int64)
    return frame


@dataclass(frozen=True)
class VisitRules:
    """What the rules give for one epoch.

    Attributes
    ----------
    visits : pd.DataFrame
        One row per visit, in time order: ``port``, ``arrival_time``,
        ``departure_time`` (after rule 1), ``departure_before_rules`` and
        ``n_ignored_bouts``. No visit is added, removed or split.
    bouts : pd.DataFrame
        The input bouts with the rule-1 columns of :func:`turned_around_bouts`.
    masked_intervals : pd.DataFrame
        One row per masked interval, in time order: ``start_s``, ``end_s``,
        ``reason`` (one of :data:`MASK_REASONS`), ``visit`` (-1 when none) and
        the numbers that fired it. Rows may overlap; a reader takes the union.
    """

    visits: pd.DataFrame
    bouts: pd.DataFrame
    masked_intervals: pd.DataFrame


def apply_visit_rules(
    bouts: pd.DataFrame,
    visit_is_reward: NDArray[np.bool_],
    time: NDArray[np.float64],
    head_x: NDArray[np.float64],
    head_y: NDArray[np.float64],
    head_direction: NDArray[np.float64],
    distance_from_wells: NDArray[np.float64],
    well_xy: NDArray[np.float64],
    into_port: NDArray[np.float64],
    stretches: pd.DataFrame,
    gaps: pd.DataFrame,
    *,
    mask_outside_task: bool = True,
) -> VisitRules:
    """Apply the rules to one epoch in order: 1, 2, 3, then the task's edges.

    Parameters
    ----------
    bouts : pd.DataFrame
        ``start_time``, ``end_time`` (s), ``port``: every physical poke bout,
        in time order and disjoint.
    visit_is_reward : NDArray of bool, shape (n_visits,)
        Whether each visit of :func:`visits_from_bouts` was rewarded (for the
        port points).
    time, head_x, head_y, head_direction : NDArray, shape (n_time,)
        The position's time grid (s) and head position (cm) and direction
        (radians) on it.
    distance_from_wells : NDArray, shape (n_time, 6)
        :func:`track_distance_from_wells` on the same grid.
    well_xy : NDArray, shape (6, 2)
        The well nodes (cm).
    into_port : NDArray, shape (6,)
        :func:`into_port_angles`.
    stretches, gaps : pd.DataFrame
        :func:`lost_stretches` and :func:`camera_gaps`.
    mask_outside_task : bool
        Whether to mask the time before the first poke-in and after the last
        poke-out (:func:`outside_task_intervals`), within ``time``'s span.

    Returns
    -------
    VisitRules
    """
    classified = classify_poke_bouts(
        bouts,
        visit_is_reward,
        time,
        head_x,
        head_y,
        head_direction,
        stretches,
        well_xy,
        into_port,
    )
    is_poke = ~classified["is_ignored"].to_numpy()
    ends = visit_ends(classified)
    rule1 = classified[
        [
            "visit",
            "distance_from_port_cm",
            "angle_from_port_deg",
            "filled_in",
            "is_real",
        ]
    ].assign(is_turned_around=~is_poke)

    visits = visits_from_bouts(bouts)
    visits = visits.assign(
        departure_before_rules=visits["departure_time"],
        departure_time=ends["last_nose_poke_out_time"].to_numpy(dtype=float),
        n_ignored_bouts=ends["n_ignored_bouts"].to_numpy(dtype=np.int64),
    )[
        [
            "port",
            "arrival_time",
            "departure_time",
            "departure_before_rules",
            "n_ignored_bouts",
        ]
    ]

    masks = [
        excursion_intervals(time, distance_from_wells, bouts, is_poke, visits),
        tracking_intervals(
            stretches,
            gaps,
            visits["arrival_time"].to_numpy(dtype=float),
            head_distance_at_pokes(
                time,
                head_x,
                head_y,
                visits["arrival_time"].to_numpy(dtype=float),
                visits["port"].to_numpy(dtype=np.int64),
                well_xy,
            ),
        ),
    ]
    if mask_outside_task:
        masks.append(outside_task_intervals(float(time[0]), float(time[-1]), visits))
    masked = (
        pd.concat([m for m in masks if len(m)], ignore_index=True)
        if any(len(m) for m in masks)
        else _mask_frame([])
    )
    masked = masked.sort_values(["start_s", "end_s"], kind="stable").reset_index(
        drop=True
    )
    return VisitRules(
        visits=visits, bouts=pd.concat([bouts, rule1], axis=1), masked_intervals=masked
    )


def _in_any(
    time: NDArray[np.float64], starts: NDArray[np.float64], ends: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """True where a time lies in ``[start, end)`` of any interval."""
    time = np.asarray(time, dtype=float)
    if not len(starts):
        return np.zeros(len(time), dtype=bool)
    order = np.argsort(starts)
    starts = np.asarray(starts, dtype=float)[order]
    ends = np.maximum.accumulate(np.asarray(ends, dtype=float)[order])
    k = np.searchsorted(starts, time, side="right") - 1
    return (k >= 0) & (time < ends[np.clip(k, 0, None)])
