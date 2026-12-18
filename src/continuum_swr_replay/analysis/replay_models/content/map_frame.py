"""The common frame of the content maps: each analyzed event's content placed by
the role each arm has for it.

An event is placed by role, not by a rotation of coordinates. The nine roles
(:data:`ROLES`) are the current patch's three arms (its trunk arm, the arm of
the animal's current well, the arm of the other well of the patch), then the
three arms of each other patch (its trunk arm, its "near" well's arm, its
"far" well's arm). In each other patch the near well is the one next to a well
of the current patch around the track, the far well the other
(:func:`track_roles`, from the track graph's node positions).

The two other patches are placed by history (:func:`arms_by_role`): the patch
just left (the patch of the last visit in another patch before the current
one, ``content_cohort.left_patch_of``) in the first three of them, the third
patch in the last three. Before an epoch's first patch switch there is no
patch just left, and the patch next to the current well takes its place. The
strict frame, a mirror image of the track, is the same roles with the two
other patches exchanged where the patch just left is not the one next to the
current well (:data:`SWAPPED_ROLES`).

A leaf arm ends at its well and carries the well's id
(``data_loaders.constants.LEAF_ARMS``: arm ``i`` ends at well ``i``); a trunk
arm is no well's arm. A junction place bin (``edge_id`` -1) is no arm: the
content-mass run holds the real place bins only, and :func:`content_by_role`
refuses a row on any other arm.

An event's content (:func:`content_by_role`) is the stored posterior mass at
each place of each arm (the content-mass run, the measure of Figure 3e and
3f), spread evenly over its place bin and cut into :data:`STORED_SEGMENTS`
equal segments of the arm, as ``content_along_arms.content_density_along_arms``
spreads it; a role's segments run from the arm's first node in the
linearization order (the center on a trunk arm, the patch junction on a leaf
arm). The content is kept in float32, the precision of the stored weights.

Each event also carries its visit's history (:func:`visit_history`): the
patch just left, the visits since the last patch switch and until the next one
(``visit_covariates``), the patch moved to next, the visits since each well was
last visited (:func:`visits_since_well_visit`), and the reward
(``series_form.outcome_columns``). The animal's head position over the event,
in the frame of its current well, is :func:`animal_in_well_frame`.

The frame's drawn track (:data:`FRAME_NODES`, :data:`ROLE_ENDS`) is part of
the definition: content spread evenly over the track means spread evenly over
the drawn arms' lengths (:data:`ROLE_ARM_CM`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple

import networkx as nx
import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import (
    ALL_ARMS,
    LEAF_ARMS,
    TRACK_SEGMENT_TO_PATCH,
)

from ...event_properties.content_along_arms import CENTER_NODE
from .. import series_form as sf
from ..content_cohort import left_patch_of, next_patch_of
from ..visit_covariates import visits_since_patch_entry, visits_until_patch_switch

__all__ = [
    "EVENT_COLUMNS",
    "FRAME_NODES",
    "JUNCTION_CM",
    "MASS_COLUMNS",
    "NEIGHBOR_ROLES",
    "OTHER_LEAF_ROLES",
    "PATCH_OF_ARM",
    "ROLES",
    "ROLE_ARM_CM",
    "ROLE_ENDS",
    "STORED_SEGMENTS",
    "SWAPPED_ROLES",
    "WELL_CM",
    "WellRoles",
    "animal_in_well_frame",
    "arms_by_role",
    "content_by_role",
    "epoch_frame",
    "frame_animal_xy",
    "track_roles",
    "visit_history",
    "visits_since_well_visit",
]

#: The nine roles of the arms, in the frame's order: the current patch's, the
#: patch just left's (by history) and the third patch's, each its trunk arm
#: first.
ROLES: tuple[str, ...] = (
    "trunk_current",
    "leaf_current",
    "leaf_sibling",
    "trunk_left",
    "leaf_left_near",
    "leaf_left_far",
    "trunk_third",
    "leaf_third_near",
    "leaf_third_far",
)
#: The five leaf roles that are not the current well's arm.
OTHER_LEAF_ROLES: tuple[str, ...] = (
    "leaf_sibling",
    "leaf_left_near",
    "leaf_left_far",
    "leaf_third_near",
    "leaf_third_far",
)
#: The roles with the two other patches exchanged (the strict frame's mirror).
SWAPPED_ROLES: tuple[int, ...] = (0, 1, 2, 6, 7, 8, 3, 4, 5)
#: Segments per arm of the stored content.
STORED_SEGMENTS = 20

#: The drawn frame's patch junctions and wells, their distance from the center
#: (cm), about as on the real tracks.
JUNCTION_CM, WELL_CM = 54.0, 95.0


def _polar(r: float, degrees: float) -> np.ndarray:
    return r * np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


_CENTER = np.zeros(2)
#: The drawn frame's nodes (cm): the current patch at the bottom, the patch
#: just left at the upper left and the third patch at the upper right.
FRAME_NODES: dict[str, np.ndarray] = {
    "junction_current": _polar(JUNCTION_CM, -90),
    "well_current": _polar(WELL_CM, -120),
    "well_sibling": _polar(WELL_CM, -60),
    "junction_left": _polar(JUNCTION_CM, 150),
    "well_left_near": _polar(WELL_CM, 180),
    "well_left_far": _polar(WELL_CM, 120),
    "junction_third": _polar(JUNCTION_CM, 30),
    "well_third_near": _polar(WELL_CM, 0),
    "well_third_far": _polar(WELL_CM, 60),
}
#: Each role's drawn arm, from its first node to its second, as the content's
#: segments run.
ROLE_ENDS: dict[str, tuple[np.ndarray, np.ndarray]] = {
    "trunk_current": (_CENTER, FRAME_NODES["junction_current"]),
    "leaf_current": (FRAME_NODES["junction_current"], FRAME_NODES["well_current"]),
    "leaf_sibling": (FRAME_NODES["junction_current"], FRAME_NODES["well_sibling"]),
    "trunk_left": (_CENTER, FRAME_NODES["junction_left"]),
    "leaf_left_near": (FRAME_NODES["junction_left"], FRAME_NODES["well_left_near"]),
    "leaf_left_far": (FRAME_NODES["junction_left"], FRAME_NODES["well_left_far"]),
    "trunk_third": (_CENTER, FRAME_NODES["junction_third"]),
    "leaf_third_near": (FRAME_NODES["junction_third"], FRAME_NODES["well_third_near"]),
    "leaf_third_far": (FRAME_NODES["junction_third"], FRAME_NODES["well_third_far"]),
}
#: The leaf roles whose drawn wells are neighbors around the drawn ring of
#: wells though in different patches: the current well and the near well of
#: the patch just left, the two far wells, the third patch's near well and
#: the other well of the current patch.
NEIGHBOR_ROLES: tuple[tuple[str, str], ...] = (
    ("leaf_current", "leaf_left_near"),
    ("leaf_left_far", "leaf_third_far"),
    ("leaf_third_near", "leaf_sibling"),
)
#: Each role's drawn arm length (cm), shape (9,), in :data:`ROLES` order.
ROLE_ARM_CM: np.ndarray = np.array(
    [np.hypot(*(b - a)) for a, b in (ROLE_ENDS[r] for r in ROLES)]
)

#: The columns of an event's row in the frame (:func:`epoch_frame`), besides
#: ``arm_<role>`` and ``since_<leaf role>``.
EVENT_COLUMNS: tuple[str, ...] = (
    "event_id",
    "animal",
    "session_date",
    "epoch",
    "is_swr",
    "event_start_s",
    "event_duration_s",
    "time_since_visit_start_s",
    "time_until_visit_end_s",
    "is_rewarded_outcome",
    "well_visit_id",
)


class WellRoles(NamedTuple):
    """The arms and wells around one well.

    ``beside_well`` and ``beside_sibling`` are the other patches as (trunk
    arm, near well, far well): the patch next to this well around the track,
    and the patch next to the other well of its patch.
    """

    junction: int
    sibling: int
    trunk: int
    beside_well: tuple[int, int, int]
    beside_sibling: tuple[int, int, int]


def track_roles(
    graph: nx.Graph,
) -> tuple[dict[int, np.ndarray], dict[int, WellRoles]]:
    """Each well's junction, other well, trunk arm and the two other patches.

    The wells are the degree-1 nodes; their ring around the track is their
    order by angle about the center junction
    (``content_along_arms.CENTER_NODE``). In each other patch the near well is
    the one next to this well (or to its other well) around the ring.

    Parameters
    ----------
    graph : networkx.Graph
        The track graph: node attribute ``pos`` (x, y), edge attribute
        ``edge_id`` (the arm).

    Returns
    -------
    positions : dict of int to np.ndarray, shape (2,)
        Each node's position.
    roles : dict of int to WellRoles
        Each well's arms and wells.

    Raises
    ------
    ValueError
        If the wells are not ``LEAF_ARMS``, a leaf arm does not carry its
        well's id, a trunk arm is not the arm of its wells' patch
        (``TRACK_SEGMENT_TO_PATCH``; naming how many and the first), or the
        ring does not alternate patches as the track does.
    """
    pos = {n: np.asarray(graph.nodes[n]["pos"], float) for n in graph.nodes}
    wells = sorted(n for n in graph.nodes if graph.degree(n) == 1)
    if wells != list(LEAF_ARMS):
        raise ValueError(f"the track's wells are {wells}, not {list(LEAF_ARMS)}")
    junction = {w: next(iter(graph.neighbors(w))) for w in wells}
    sibling = {
        w: next(s for s in wells if s != w and junction[s] == junction[w])
        for w in wells
    }
    edge = {frozenset((a, b)): int(i) for a, b, i in graph.edges(data="edge_id")}
    for w in wells:
        if edge[frozenset((w, junction[w]))] != w:
            raise ValueError(f"the leaf arm of well {w} does not carry its id")
    trunk = {w: edge[frozenset((junction[w], CENTER_NODE))] for w in wells}
    # a trunk arm's patch (TRACK_SEGMENT_TO_PATCH) is its wells' patch
    off = [
        (w, sibling[w], trunk[w])
        for w in wells
        if w < sibling[w]
        and TRACK_SEGMENT_TO_PATCH.get(trunk[w]) != TRACK_SEGMENT_TO_PATCH[w]
    ]
    if off:
        a, b, arm = off[0]
        raise ValueError(
            f"{len(off)} trunk arms do not carry the id of their wells' patch; "
            f"the first: arm {arm}, joining wells [{a}, {b}] to the center"
        )
    angle = {w: np.arctan2(*(pos[w] - pos[CENTER_NODE])[::-1]) for w in wells}
    ring = sorted(wells, key=angle.__getitem__)
    out = {}
    for w in wells:
        i = ring.index(w)
        before, after = ring[i - 1], ring[(i + 1) % len(ring)]
        s = sibling[w]
        if s not in (before, after):
            raise ValueError(f"well {w}'s other well is not next to it: {ring}")
        a1 = after if s == before else before  # next to this well, in another patch
        j = ring.index(s)
        a4 = next(x for x in (ring[j - 1], ring[(j + 1) % len(ring)]) if x != w)
        if len({junction[a1], junction[w], junction[a4]}) != 3:
            raise ValueError(f"the ring does not alternate the patches: {ring}")
        out[w] = WellRoles(
            junction=junction[w],
            sibling=s,
            trunk=trunk[w],
            beside_well=(trunk[a1], a1, sibling[a1]),
            beside_sibling=(trunk[a4], a4, sibling[a4]),
        )
    return pos, out


def visits_since_well_visit(port: np.ndarray) -> np.ndarray:
    """The visits since each well was last visited, at each visit.

    Parameters
    ----------
    port : np.ndarray of int, shape (n_visits,)
        The well of each visit of an epoch, in order.

    Returns
    -------
    np.ndarray of int, shape (n_visits, n_wells)
        Column ``w`` (``LEAF_ARMS``): 1 when well ``w`` was the visit just
        before, ``k`` when it was ``k`` visits before; -1 when it was not
        visited yet. The visit itself is not counted: the current well's
        column is its previous visit's distance, not 0. The count of the
        content series' recency curve (``content.design.visits_since_last_visit``).
    """
    port = np.asarray(port, dtype=np.int64)
    last = np.full(len(LEAF_ARMS), -1)
    count = np.full((port.size, len(LEAF_ARMS)), -1)
    for k, w in enumerate(port):
        seen = last >= 0
        count[k, seen] = k - last[seen]
        last[w] = k
    return count


def visit_history(port: np.ndarray, patch: np.ndarray) -> pd.DataFrame:
    """Each visit's place in the epoch's history of patches.

    Parameters
    ----------
    port, patch : np.ndarray of int, shape (n_visits,)
        Each visit's well and patch, in order.

    Returns
    -------
    pd.DataFrame
        One row per visit: ``left_patch`` (the patch left at the last switch,
        ``content_cohort.left_patch_of``; -1 before the first switch),
        ``visits_since_patch_switch`` (0 on the first visit in a patch,
        ``visit_covariates.visits_since_patch_entry``),
        ``visits_until_patch_switch`` (0 on the last visit before a move to
        another patch, ``visit_covariates.visits_until_patch_switch``; -1 after
        the epoch's last switch, where no move follows), ``next_patch`` (the
        patch moved to at the next switch, ``content_cohort.next_patch_of``; -1
        where none follows).
    """
    patch = np.asarray(patch, dtype=np.int64)
    next_patch = next_patch_of(patch)
    no_move = np.isnan(next_patch)
    return pd.DataFrame(
        {
            "left_patch": np.nan_to_num(left_patch_of(patch), nan=-1).astype(int),
            "visits_since_patch_switch": visits_since_patch_entry(patch).astype(int),
            "visits_until_patch_switch": np.where(
                no_move, -1, visits_until_patch_switch(patch)
            ).astype(int),
            "next_patch": np.nan_to_num(next_patch, nan=-1).astype(int),
        }
    )


#: Each arm's patch, indexed by the arm's id (``ALL_ARMS``: the ids 0 to 8,
#: ascending).
PATCH_OF_ARM: np.ndarray = np.array([TRACK_SEGMENT_TO_PATCH[a] for a in ALL_ARMS])


def arms_by_role(
    well: np.ndarray, left_patch: np.ndarray, roles: Mapping[int, WellRoles]
) -> tuple[np.ndarray, np.ndarray]:
    """The arm of each role (:data:`ROLES`) for each event, in the frame by
    history.

    Parameters
    ----------
    well : np.ndarray of int, shape (n_events,)
        The animal's current well.
    left_patch : np.ndarray of int, shape (n_events,)
        The patch just left (-1: none, before the epoch's first switch).
    roles : mapping of int to WellRoles
        :func:`track_roles`' second output.

    Returns
    -------
    arm_of_role : np.ndarray of int, shape (n_events, 9)
    left_beside_well : np.ndarray of bool, shape (n_events,)
        The patch just left is the one next to the current well (True also
        where there is no patch just left: that patch then takes its place).

    Raises
    ------
    ValueError
        If a patch just left is the current patch.
    """
    well = np.asarray(well, dtype=np.int64)
    left_patch = np.asarray(left_patch, dtype=np.int64)
    arm_of_role = np.zeros((well.size, len(ROLES)), dtype=np.int64)
    beside = np.zeros(well.size, dtype=bool)
    for w in np.unique(well):
        r = roles[int(w)]
        rows = well == w
        a, b = r.beside_well, r.beside_sibling
        patch_a, patch_b = PATCH_OF_ARM[a[0]], PATCH_OF_ARM[b[0]]
        lp = left_patch[rows]
        if not np.isin(lp[lp >= 0], [patch_a, patch_b]).all():
            raise ValueError(f"a patch just left at well {w} is its own patch")
        near = (lp < 0) | (lp == patch_a)
        first = np.where(near[:, None], a, b)
        second = np.where(near[:, None], b, a)
        own = np.broadcast_to([r.trunk, int(w), r.sibling], (near.size, 3))
        arm_of_role[rows] = np.hstack([own, first, second])
        beside[rows] = near
    return arm_of_role, beside


#: The columns of the content-mass run's rows that :func:`content_by_role` reads.
MASS_COLUMNS: tuple[str, ...] = (
    "event_id",
    "weight",
    "arm",
    "place_bin",
    "n_place_bins",
)


def content_by_role(
    mass: pd.DataFrame,
    event_ids: np.ndarray,
    arm_of_role: np.ndarray,
    n_segments: int = STORED_SEGMENTS,
) -> np.ndarray:
    """Each event's content time in each segment of each role's arm.

    A place's mass is spread evenly over its place bin (``place_bin`` of the
    arm's ``n_place_bins``), and each of the arm's ``n_segments`` equal
    segments takes the part of the place bin that lies in it, as
    ``content_along_arms.content_density_along_arms`` spreads the content of
    an epoch.

    Parameters
    ----------
    mass : pd.DataFrame
        The content-mass run's rows of one epoch: ``event_id``, ``weight``
        (time bins), ``arm``, ``place_bin``, ``n_place_bins``; rows of other
        events are not read.
    event_ids : np.ndarray, shape (n_events,)
        The events, in the output's order.
    arm_of_role : np.ndarray of int, shape (n_events, 9)
        :func:`arms_by_role`' first output.
    n_segments : int, optional
        Segments per arm.

    Returns
    -------
    np.ndarray of float32, shape (n_events, 9, n_segments)

    Raises
    ------
    ValueError
        If a row's arm is not one of the nine arms (a junction place bin is
        no arm), a row's place bin is outside 0 to ``n_place_bins`` - 1, its
        weight is not finite or is negative (naming how many rows and the
        first's event), an arm's rows disagree on its number of place bins, or
        the rows do not cover exactly the events.
    """
    require_columns(mass, list(MASS_COLUMNS), "the content-mass rows")
    row = pd.Series(np.arange(len(event_ids)), index=np.asarray(event_ids))
    mass = mass[mass["event_id"].isin(row.index)]
    missing = sorted(set(row.index) - set(mass["event_id"]))
    if missing:
        raise ValueError(
            f"the content-mass rows do not cover exactly the events: {len(missing)} "
            f"events have none; the first: event {missing[0]}"
        )
    arms = mass["arm"].to_numpy()
    off = ~np.isin(arms, ALL_ARMS)
    if off.any():
        bad = sorted(set(arms[off].tolist()))
        raise ValueError(
            f"{int(off.sum())} content-mass rows on places that are no arm {bad} "
            f"(the nine are {ALL_ARMS}); the first: event "
            f"{mass['event_id'].to_numpy()[np.argmax(off)]}"
        )
    place_bin = mass["place_bin"].to_numpy()
    weight = mass["weight"].to_numpy(float)
    for bad, what in (
        (
            (place_bin < 0) | (place_bin >= mass["n_place_bins"].to_numpy()),
            "a place bin outside 0 to n_place_bins - 1",
        ),
        (
            ~np.isfinite(weight) | (weight < 0),
            "a weight that is not finite or is negative",
        ),
    ):
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} content-mass rows have {what}; the first: "
                f"event {mass['event_id'].to_numpy()[np.argmax(bad)]}"
            )
    by_arm = np.zeros((len(event_ids), len(ALL_ARMS), n_segments))
    edges = np.arange(n_segments + 1) / n_segments
    for arm, g in mass.groupby("arm"):
        n = int(g["n_place_bins"].iloc[0])
        if not (g["n_place_bins"] == n).all():
            raise ValueError(
                f"arm {arm}'s rows disagree on its number of place bins: "
                f"{sorted(set(g['n_place_bins'].tolist()))}"
            )
        per_place = np.zeros((len(event_ids), n))
        np.add.at(
            per_place,
            (row.loc[g["event_id"]].to_numpy(), g["place_bin"].to_numpy()),
            g["weight"].to_numpy(float),
        )
        low = np.arange(n)[:, None] / n
        high = (np.arange(n)[:, None] + 1) / n
        cover = (
            np.clip(np.minimum(high, edges[1:]) - np.maximum(low, edges[:-1]), 0, None)
            * n
        )
        by_arm[:, ALL_ARMS.index(int(arm))] = per_place @ cover
    order = np.searchsorted(ALL_ARMS, arm_of_role)
    return np.take_along_axis(by_arm, order[:, :, None], axis=1).astype(np.float32)


def animal_in_well_frame(
    times: np.ndarray,
    head_xy: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    well: np.ndarray,
    positions: Mapping[int, np.ndarray],
    roles: Mapping[int, WellRoles],
) -> np.ndarray:
    """The animal's mean head position over each event, in the frame of its
    current well.

    Parameters
    ----------
    times : np.ndarray, shape (n_time,)
        The decode frame's times (s), ascending.
    head_xy : np.ndarray, shape (n_time, 2)
        The head position (cm) at each time.
    starts, ends : np.ndarray, shape (n_events,)
        Each event's first and last sample time (s).
    well : np.ndarray of int, shape (n_events,)
        The current well.
    positions, roles
        :func:`track_roles`' outputs.

    Returns
    -------
    np.ndarray, shape (n_events, 2)
        ``u`` (cm along the leaf arm, positive past the well, away from the
        patch junction) and ``v`` (cm across it, negative toward the other
        well of the patch): the mean over the event's samples, NaN ignored.
    """
    i0, i1 = _event_samples(times, starts, ends)
    uv = np.full((len(starts), 2), np.nan)
    for i, (a, b, w) in enumerate(zip(i0, i1, well, strict=True)):
        # each coordinate's mean on its own: the same sum whatever the array's
        # memory layout (a mean over axis 0 sums in another order in C order)
        p = np.array([np.nanmean(head_xy[a:b, j]) for j in range(2)])
        r = roles[int(w)]
        u_hat, v_hat = _well_axes(
            positions[int(w)], positions[r.junction], positions[r.sibling]
        )
        uv[i] = (p - positions[int(w)]) @ u_hat, (p - positions[int(w)]) @ v_hat
    return uv


def _event_samples(
    times: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Each event's decode samples, ``times[i0:i1]``: from its first sample
    time to its last, both included. Returns ``i0``, ``i1``, each shape
    (n_events,)."""
    return np.searchsorted(times, starts, "left"), np.searchsorted(times, ends, "right")


def _well_axes(
    well: np.ndarray, junction: np.ndarray, sibling: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The unit vectors of a well's frame, each shape (2,): ``u`` from the
    patch junction through the well, ``v`` across it, away from the other
    well of the patch."""
    u_hat = (well - junction) / np.hypot(*(well - junction))
    v_hat = np.array([-u_hat[1], u_hat[0]])
    if (sibling - well) @ v_hat > 0:
        v_hat = -v_hat
    return u_hat, v_hat


def frame_animal_xy(uv: np.ndarray) -> np.ndarray:
    """Each event's animal position (:func:`animal_in_well_frame`'s ``u``,
    ``v``, shape (n_events, 2)) in the drawn frame (cm), shape (n_events, 2)."""
    w = FRAME_NODES["well_current"]
    u_hat, v_hat = _well_axes(
        w, FRAME_NODES["junction_current"], FRAME_NODES["well_sibling"]
    )
    xy: np.ndarray = w + uv[:, [0]] * u_hat + uv[:, [1]] * v_hat
    return xy


def epoch_frame(
    events: pd.DataFrame,
    visits: pd.DataFrame,
    graph: nx.Graph,
    mass: pd.DataFrame,
    times: np.ndarray,
    head_xy: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """One epoch's analyzed events in the common frame.

    Parameters
    ----------
    events : pd.DataFrame
        The epoch's analyzed events (``cohort_selection.select_analyzed_events``):
        :data:`EVENT_COLUMNS`, ``event_end_s`` and ``occupancy_well_arm`` (the
        current well's arm, which an event crossing its visit's end takes from
        the visit).
    visits : pd.DataFrame
        The epoch's port experiences, prepared
        (``visit_intervals.prepared_port_experiences``).
    graph : networkx.Graph
        The epoch's track graph.
    mass : pd.DataFrame
        The epoch's rows of the content-mass run.
    times, head_xy : np.ndarray, shapes (n_time,), (n_time, 2)
        The decode frame's times and head positions.

    Returns
    -------
    table : pd.DataFrame
        One row per event, in start order: :data:`EVENT_COLUMNS`, ``well``,
        ``patch``, :func:`visit_history`'s columns, ``left_patch_beside_well``,
        ``animal_u_cm``, ``animal_v_cm``, ``content_time_bins`` (the content's
        sum), ``arm_<role>`` for each of :data:`ROLES`, ``since_<role>`` for
        each of :data:`OTHER_LEAF_ROLES` (:func:`visits_since_well_visit` of
        the role's well), ``visit_rewarded`` and ``after_reward`` (the event
        starts at or after the pump's onset on a rewarded visit;
        ``series_form.outcome_columns``).
    content : np.ndarray of float32, shape (n_events, 9, STORED_SEGMENTS)
        :func:`content_by_role`.

    Raises
    ------
    ValueError
        If an event is not inside a visit of its well, its visit id is not
        the visit's, another well's visits since its last visit is 0, its
        outcome disagrees with the visit's reward, its content is not one
        time bin per decode sample from ``event_start_s`` to ``event_end_s``
        (to a relative 1e-4), the head position over it is not finite, or
        the inputs fail :func:`track_roles` or :func:`content_by_role`;
        naming how many events and the first.
    """
    require_columns(
        events,
        [*EVENT_COLUMNS, "event_end_s", "occupancy_well_arm"],
        "the epoch's events",
    )
    events = events.sort_values("event_start_s").reset_index(drop=True)
    positions, roles = track_roles(graph)
    port = visits["port"].to_numpy(int)
    patch = visits["patch"].to_numpy(int)
    history = visit_history(port, patch)
    starts = events["event_start_s"].to_numpy(float)

    def refuse(bad: np.ndarray, what: str) -> None:
        if bad.any():
            first = events["event_id"].to_numpy()[np.argmax(bad)]
            raise ValueError(
                f"{int(bad.sum())} events {what}; the first: event {first}"
            )

    k = np.searchsorted(visits["arrival_time"].to_numpy(float), starts, "right") - 1
    refuse(
        (k < 0)
        | (starts >= visits["departure_time"].to_numpy(float)[np.maximum(k, 0)]),
        "do not start inside a visit",
    )
    well = events["occupancy_well_arm"].to_numpy(int)  # arm i ends at well i
    refuse(port[k] != well, "have a current arm that is not their visit's well")
    refuse(
        visits["experience_id"].to_numpy(int)[k]
        != events["well_visit_id"].to_numpy(int),
        "have a well_visit_id that is not the visit they start in",
    )
    left = history["left_patch"].to_numpy()[k]
    arm_of_role, beside = arms_by_role(well, left, roles)
    content = content_by_role(mass, events["event_id"].to_numpy(), arm_of_role)
    ends = events["event_end_s"].to_numpy(float)
    i0, i1 = _event_samples(times, starts, ends)
    # each decode sample's content is one time bin; the stored weights are
    # float32 (a relative rounding of 6e-8 each), so an event's total is its
    # number of samples to within far less than a relative 1e-4
    refuse(
        ~np.isclose(content.sum(axis=(1, 2), dtype=float), i1 - i0, rtol=1e-4, atol=0),
        "have content of other than one time bin per decode sample",
    )
    uv = animal_in_well_frame(times, head_xy, starts, ends, well, positions, roles)
    refuse(
        ~np.isfinite(uv).all(axis=1),
        "have no finite head position over them (no animal's mark)",
    )

    out = events[list(EVENT_COLUMNS)].copy()
    out["well"], out["patch"] = well, patch[k]
    for column in history.columns:
        out[column] = history[column].to_numpy()[k]
    out["left_patch_beside_well"] = beside
    out["animal_u_cm"], out["animal_v_cm"] = uv[:, 0], uv[:, 1]
    out["content_time_bins"] = content.sum(axis=(1, 2))
    for j, name in enumerate(ROLES):
        out[f"arm_{name}"] = arm_of_role[:, j]
    since = visits_since_well_visit(port)
    for name in OTHER_LEAF_ROLES:
        # a leaf arm's id is its well's (LEAF_ARMS)
        values = since[k, arm_of_role[:, ROLES.index(name)]]
        refuse(values == 0, f"have {name}'s visits since its last visit 0")
        out[f"since_{name}"] = values
    outcome = sf.outcome_columns(
        pd.DataFrame({sf.UNIT: k, "bin_start_s": starts}), visits
    )
    out["visit_rewarded"] = outcome[sf.VISIT_REWARDED].to_numpy() == 1
    out["after_reward"] = outcome[sf.REWARD].to_numpy() == 1
    known = out["is_rewarded_outcome"].notna().to_numpy()
    disagree = np.zeros(len(out), bool)
    disagree[known] = (
        out.loc[known, "is_rewarded_outcome"].astype(bool).to_numpy()
        != out.loc[known, "visit_rewarded"].to_numpy()
    )
    refuse(disagree, "have an outcome that disagrees with their visit's reward")
    return out, content
