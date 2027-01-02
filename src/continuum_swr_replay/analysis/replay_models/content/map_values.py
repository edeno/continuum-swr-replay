"""The values of the content maps: where the events' content lies in the common
frame (``map_frame``), for each kind, at each step of a page's comparison.

The pages (:func:`content_map_pages`): the page of all visits first, then
Figure 5's comparisons in the order of its panels, with the page across a
patch switch after the first-visit page. Each has the kinds in rows (No SWR,
SWR; the drawing adds a third row, SWR minus No SWR in log2) and its steps in
columns. Every page leaves out the events with no patch just left (the visits
before an epoch's first patch switch); the events in the frame keep them. The
pages ``all_visits``, ``since_arrival`` and ``until_leaving`` draw the stored
:data:`map_frame.STORED_SEGMENTS` segments an arm; the others draw
:data:`DRAWN_SEGMENTS`.

Two frames (:data:`FRAMES`, made by :func:`frame_view`): ``history``, the
other two patches placed by history (the patch just left at the upper left,
the third patch at the upper right); ``strict``, a mirror image of the track
(the patch next to the current well at the upper left), where the pages about
history are drawn once for each side the animal came from.

Two weightings (:data:`WEIGHTINGS`): ``epochs``, event -> epoch -> animal, as
Figure 3e and 3f (an epoch's share is of its events' pooled content time, and
every epoch of an animal counts the same); ``events``, an animal's events
pooled. The mean of animals is over the animals with an event in the cell; a
cell's ``counts`` say how many each has, and the drawing flags a mean over
fewer than all animals (``visualization.content_map_panels._count_text``,
which counts them with :func:`animals_with_events`).

The values. Against even (:func:`against_even`): log2 of the mean over the
animals of each animal's content time per cm over that of content spread
evenly over the frame's track. Against the same arm in another patch, on the
pages by place (:func:`against_same_arm`): the mean over the animals of each
animal's log2 ratio of the share of content on a physical arm in the events in
which it has a role over its share in the events in which its patch is not the
animal's (the comparison of S5u's models), averaged over the
arms. A contrast's third column is the difference of its first two (log2).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns

from .. import series_form as sf
from .map_frame import (
    NEIGHBOR_ROLES,
    OTHER_LEAF_ROLES,
    PATCH_OF_ARM,
    ROLE_ARM_CM,
    ROLES,
    SWAPPED_ROLES,
)

__all__ = [
    "ACROSS_SWITCH",
    "ALL_VISITS",
    "BY_ANIMAL",
    "DRAWN_SEGMENTS",
    "FIRST_VISIT_TITLES",
    "FRAMES",
    "KINDS",
    "RECENCY",
    "REWARD_TITLES",
    "SINCE_ARRIVAL",
    "SINCE_SWITCH",
    "UNTIL_LEAVING",
    "UNTIL_SWITCH",
    "WEIGHTINGS",
    "Cell",
    "FrameView",
    "MapEvents",
    "MapPage",
    "Page",
    "RecencyPage",
    "against_even",
    "against_same_arm",
    "animal_mark",
    "animals_with_events",
    "check_reward_onset",
    "coarser_log",
    "by_animal_values",
    "content_map_pages",
    "content_shares",
    "drawn_values",
    "drawn_marks",
    "even_share",
    "frame_note",
    "frame_view",
    "map_events",
    "strict_roles",
]

#: The kinds, ``is_swr``, in the order of the rows.
KINDS: tuple[bool, bool] = (False, True)
#: The frames and the weightings.
FRAMES: tuple[str, str] = ("history", "strict")
WEIGHTINGS: tuple[str, str] = ("epochs", "events")
#: Segments per arm of the coarser maps (of the stored 20).
DRAWN_SEGMENTS = 10
_N_ROLES = len(ROLES)

Step = tuple[float, float, str]
#: The steps of each clock and count: (column, [(low, high, title)]), a step
#: holding ``low <= value < high``.
SINCE_ARRIVAL: tuple[str, list[Step]] = (
    sf.ARRIVAL,
    [
        (0, 2, "under 2 s\nafter arrival"),
        (2, 3.5, "2 to 3.5 s\nafter arrival"),
        (3.5, 5, "3.5 to 5 s\nafter arrival"),
        (5, np.inf, "over 5 s\nafter arrival"),
    ],
)
UNTIL_LEAVING: tuple[str, list[Step]] = (
    sf.LEAVING,
    [
        (3, np.inf, "over 3 s\nbefore leaving"),
        (1.5, 3, "1.5 to 3 s\nbefore leaving"),
        (0.5, 1.5, "0.5 to 1.5 s\nbefore leaving"),
        (0, 0.5, "under 0.5 s\nbefore leaving"),
    ],
)
UNTIL_SWITCH: tuple[str, list[Step]] = (
    "visits_until_patch_switch",
    [
        (6, np.inf, "6 or more visits\nbefore the last"),
        (3, 6, "3 to 5 visits\nbefore the last"),
        (2, 3, "2 visits\nbefore the last"),
        (1, 2, "1 visit\nbefore the last"),
        (0, 1, "last visit\nbefore a move"),
    ],
)
SINCE_SWITCH: tuple[str, list[Step]] = (
    "visits_since_patch_switch",
    [
        (0, 1, "first visit\nin a new patch"),
        (1, 2, "1 visit\nafter the first"),
        (2, 3, "2 visits\nafter the first"),
        (3, 6, "3 to 5 visits\nafter the first"),
        (6, np.inf, "6 or more visits\nafter the first"),
    ],
)
#: The visits before a patch switch (counted until it) and after it (since it).
ACROSS_SWITCH: list[tuple[str, float, float, str]] = [
    ("visits_until_patch_switch", 3, 6, "3 to 5 visits\nbefore the last"),
    ("visits_until_patch_switch", 2, 3, "2 visits\nbefore the last"),
    ("visits_until_patch_switch", 1, 2, "1 visit\nbefore the last"),
    ("visits_until_patch_switch", 0, 1, "last visit\nbefore the move"),
    ("visits_since_patch_switch", 0, 1, "first visit\nafter the move"),
    ("visits_since_patch_switch", 1, 2, "1 visit\nafter the first"),
    ("visits_since_patch_switch", 2, 3, "2 visits\nafter the first"),
    ("visits_since_patch_switch", 3, 6, "3 to 5 visits\nafter the first"),
]
#: Every event, as one step (its content is never negative).
ALL_VISITS: tuple[str, list[Step]] = (
    "content_time_bins",
    [(0, np.inf, "all visits")],
)
#: The columns of the contrast pages: the first visit in a new patch against
#: the later visits there, and rewarded visits against unrewarded visits.
FIRST_VISIT_TITLES: tuple[str, str, str] = (
    "first visit\nin a new patch",
    "later visits\nthere",
    "first visit\nover later visits",
)
REWARD_TITLES: tuple[str, str, str] = (
    "rewarded\nvisits",
    "unrewarded\nvisits",
    "rewarded\nover unrewarded",
)
#: The steps of the visits since a well was last visited: (low, high, title),
#: ``low <= count <= high``.
RECENCY: list[Step] = [
    (1, 1, "1 visit"),
    (2, 3, "2 or 3 visits"),
    (4, 7, "4 to 7 visits"),
    (8, 15, "8 to 15 visits"),
    (16, np.inf, "16 or more visits"),
]
#: The pages also drawn animal by animal (a strict frame's page by its name
#: before ``_from_``).
BY_ANIMAL: tuple[str, ...] = (
    "all_visits",
    "since_arrival",
    "until_leaving",
    "place",
    "across_switch",
    "first_visit",
    "reward",
)

#: The roles of the two other patches.
_OTHER = [r for r, role in enumerate(ROLES) if "left" in role or "third" in role]
_LEAF_ROLES = [ROLES.index(leaf) for leaf in OTHER_LEAF_ROLES]
#: The exchange of the two other patches among the leaf roles.
_LEAVES_SWAPPED = [_LEAF_ROLES.index(SWAPPED_ROLES[r]) for r in _LEAF_ROLES]


class Cell(NamedTuple):
    """One map and what it rests on.

    ``log``: the map's log2 values, shape (9, n_segments): the mean over the
    animals with an event (:func:`against_even`, :func:`against_same_arm`),
    or a contrast's difference of two such maps. ``by_animal``: each animal's,
    shape (n_animals, 9, n_segments), NaN for an animal with no event in the
    cell. ``counts``: each animal's number of events, shape (n_animals,) (a
    contrast's: the smaller of its two sets').
    """

    log: np.ndarray
    by_animal: np.ndarray
    counts: np.ndarray


def animals_with_events(counts: np.ndarray) -> int:
    """The number of animals with an event, of each animal's count of events
    (``Cell.counts``, shape (n_animals,)): the drawing flags a mean of animals
    over fewer than all of them."""
    return int((counts > 0).sum())


def _log2(values: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        log: np.ndarray = np.log2(values)
    return log


def even_share(n_segments: int) -> np.ndarray:
    """Each segment's share of the frame's track length, shape (9,
    n_segments): content spread evenly over the drawn arms."""
    share: np.ndarray = (
        np.repeat(ROLE_ARM_CM / n_segments, n_segments).reshape(_N_ROLES, n_segments)
        / ROLE_ARM_CM.sum()
    )
    return share


def content_shares(
    events: pd.DataFrame, content: np.ndarray, rows: np.ndarray, weighting: str
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Each animal's share of its content time in each segment, over the
    events ``rows`` selects.

    Parameters
    ----------
    events : pd.DataFrame
        ``animal`` and ``epoch_id``, indexed 0 to n_events - 1.
    content : np.ndarray, shape (n_events, 9, n_segments)
    rows : np.ndarray of bool, shape (n_events,)
    weighting : str
        ``"epochs"``: an epoch's share, then the mean over the animal's
        epochs (event -> epoch -> animal). ``"events"``: the share over the
        animal's pooled events.

    Returns
    -------
    shares : dict of str to np.ndarray, shape (9, n_segments)
        By animal, for the animals with an event.
    counts : dict of str to int
        Each such animal's number of events.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}: {weighting!r}")
    shares, counts = {}, {}
    for animal, group in events.loc[rows, ["animal", "epoch_id"]].groupby("animal"):
        if weighting == "epochs":
            units = [epoch.index.to_numpy() for _, epoch in group.groupby("epoch_id")]
        else:
            units = [group.index.to_numpy()]
        of_units = [content[i].sum(axis=0) / content[i].sum() for i in units]
        shares[str(animal)] = np.mean(of_units, axis=0)
        counts[str(animal)] = len(group)
    return shares, counts


def against_even(
    events: pd.DataFrame,
    content: np.ndarray,
    rows: np.ndarray,
    weighting: str,
    animals: Sequence[str],
) -> Cell:
    """log2 of the content against content spread evenly over the track: the
    mean of the animals with an event, and each animal (NaN for one without).

    Parameters
    ----------
    events, content, rows, weighting
        As :func:`content_shares`.
    animals : sequence of str
        Every animal, in the order of ``by_animal`` and ``counts``.

    Returns
    -------
    Cell
        All NaN where no animal has an event.
    """
    shares, counts = content_shares(events, content, rows, weighting)
    even = even_share(content.shape[2])
    by_animal = np.full((len(animals), *content.shape[1:]), np.nan)
    for animal, share in shares.items():
        by_animal[list(animals).index(animal)] = share / even
    mean = np.mean(list(shares.values()), axis=0) / even if shares else by_animal[0]
    return Cell(
        _log2(mean),
        _log2(by_animal),
        np.array([counts.get(animal, 0) for animal in animals]),
    )


@dataclass(frozen=True, eq=False)
class MapEvents:
    """The analyzed events in the frame by history and what the pages read
    of them (:func:`map_events`).

    Attributes
    ----------
    events : pd.DataFrame, shape (n_events, n_columns)
        ``map_frame.epoch_frame``'s tables, indexed 0 to n_events - 1.
    content : np.ndarray, shape (n_events, 9, n_segments)
        Each event's content time by role (``map_frame.content_by_role``).
    animals : list of str
        Every animal, sorted: the order of each ``Cell``'s animal axis.
    has_left : np.ndarray of bool, shape (n_events,)
        The event has a patch just left (every page reads only these).
    beside : np.ndarray of bool, shape (n_events,)
        The patch just left is the one next to the current well
        (``left_patch_beside_well``).
    is_swr : np.ndarray of bool, shape (n_events,)
    xy : np.ndarray, shape (n_events, 2)
        The animal's position in the drawn frame (cm).
    arm_of_role : np.ndarray of int, shape (n_events, 9)
        Each role's arm in the frame by history.
    since : np.ndarray of int, shape (n_events, 5)
        The visits since the well of each of ``map_frame.OTHER_LEAF_ROLES``
        was last visited (-1: not yet).
    epoch_code : np.ndarray of int, shape (n_events,)
        Each event's epoch, an index into ``epoch_names``.
    epoch_names : np.ndarray of str, shape (n_epochs,)
    animal_of_epoch : np.ndarray of str, shape (n_epochs,)
    animal_code : np.ndarray of int, shape (n_events,)
        Each event's animal, an index into ``animals``.
    """

    events: pd.DataFrame
    content: np.ndarray
    animals: list[str]
    has_left: np.ndarray
    beside: np.ndarray
    is_swr: np.ndarray
    xy: np.ndarray
    arm_of_role: np.ndarray
    since: np.ndarray
    epoch_code: np.ndarray
    epoch_names: np.ndarray
    animal_of_epoch: np.ndarray
    animal_code: np.ndarray


def map_events(events: pd.DataFrame, content: np.ndarray, xy: np.ndarray) -> MapEvents:
    """The events the pages read.

    Parameters
    ----------
    events : pd.DataFrame
        ``map_frame.epoch_frame``'s tables, concatenated (indexed 0 to
        n_events - 1).
    content : np.ndarray, shape (n_events, 9, n_segments)
        Their content, in the same order.
    xy : np.ndarray, shape (n_events, 2)
        Each event's animal in the drawn frame (``map_frame.frame_animal_xy``).

    Raises
    ------
    ValueError
        If the rows and the content disagree, or a column is missing.
    """
    require_columns(
        events,
        [
            "animal",
            "epoch_id",
            "is_swr",
            "left_patch",
            "left_patch_beside_well",
            *(f"arm_{role}" for role in ROLES),
            *(f"since_{leaf}" for leaf in OTHER_LEAF_ROLES),
        ],
        "the events in the frame",
    )
    if len(events) != len(content) or len(events) != len(xy):
        raise ValueError(
            "the events, their content and their positions differ in length"
        )
    if not (events.index.to_numpy() == np.arange(len(events))).all():
        raise ValueError("the events must be indexed 0 to n_events - 1")
    animals = sorted(events["animal"].unique())
    epoch_code, epoch_names = pd.factorize(events["epoch_id"])
    return MapEvents(
        events=events,
        content=content,
        animals=animals,
        has_left=(events["left_patch"] >= 0).to_numpy(),
        beside=events["left_patch_beside_well"].to_numpy(),
        is_swr=events["is_swr"].to_numpy(),
        xy=xy,
        arm_of_role=events[[f"arm_{role}" for role in ROLES]].to_numpy(int),
        since=events[[f"since_{leaf}" for leaf in OTHER_LEAF_ROLES]].to_numpy(),
        epoch_code=epoch_code,
        epoch_names=np.asarray(epoch_names),
        animal_of_epoch=events.groupby("epoch_id")["animal"]
        .first()
        .loc[epoch_names]
        .to_numpy(),
        animal_code=events["animal"]
        .map({animal: a for a, animal in enumerate(animals)})
        .to_numpy(),
    )


@dataclass(frozen=True, eq=False)
class FrameView:
    """The events' content, arms and visit counts by role in one frame, the
    names of the two upper patches, and the frame's cases of the pages about
    history: (file suffix, heading line, events, the upper patches' names)."""

    frame: str
    content: np.ndarray
    arm_of_role: np.ndarray
    since: np.ndarray
    upper: tuple[str, ...]
    cases: Sequence[tuple[str, str, np.ndarray, tuple[str, ...]]]


def strict_roles(has_left: np.ndarray, beside: np.ndarray) -> np.ndarray:
    """The role of the frame by history that each role of the strict frame
    takes, for each event: the two other patches exchanged
    (``map_frame.SWAPPED_ROLES``) where the patch just left is not the one
    next to the current well.

    Parameters
    ----------
    has_left, beside : np.ndarray of bool, shape (n_events,)
        The event has a patch just left; that patch is the one next to the
        current well (``left_patch_beside_well``).

    Returns
    -------
    np.ndarray of int, shape (n_events, 9)
        Indices into ``map_frame.ROLES``.
    """
    swap = np.asarray(has_left, bool) & ~np.asarray(beside, bool)
    roles: np.ndarray = np.where(swap[:, None], SWAPPED_ROLES, np.arange(_N_ROLES))
    return roles


def frame_view(data: MapEvents, frame: str) -> FrameView:
    """The events in ``frame`` (:data:`FRAMES`): by history as stored; strict,
    the two other patches exchanged where the patch just left is not the one
    next to the current well (``map_frame.SWAPPED_ROLES``): the strict frame
    is made here.

    Raises
    ------
    ValueError
        If ``frame`` is not one of :data:`FRAMES`.
    """
    if frame == "history":
        upper = ("patch\njust left", "third\npatch")
        every = np.ones(len(data.events), bool)
        return FrameView(
            frame, data.content, data.arm_of_role, data.since, upper,
            [("", "", every, upper)],
        )  # fmt: skip
    if frame != "strict":
        raise ValueError(f"frame must be one of {FRAMES}: {frame!r}")
    swap = (data.has_left & ~data.beside)[:, None]
    roles = strict_roles(data.has_left, data.beside)
    content = np.take_along_axis(data.content, roles[:, :, None], axis=1)
    arm_of_role = np.take_along_axis(data.arm_of_role, roles, axis=1)
    since = np.take_along_axis(
        data.since,
        np.where(swap, _LEAVES_SWAPPED, np.arange(len(OTHER_LEAF_ROLES))),
        axis=1,
    )
    cases = [
        ("_from_beside_well", "The animal came from the patch next to the current well", data.beside,
         ("just left:\nnext to\ncurrent\nwell", "third:\nnext to\nother\nwell")),
        ("_from_beside_other", "The animal came from the patch next to the other well", ~data.beside,
         ("third:\nnext to\ncurrent\nwell", "just left:\nnext to\nother\nwell")),
    ]  # fmt: skip
    return FrameView(
        frame, content, arm_of_role, since,
        ("next to\ncurrent\nwell", "next to\nother\nwell"), cases,
    )  # fmt: skip


def against_same_arm(
    data: MapEvents,
    coarse: np.ndarray,
    arm_of_role: np.ndarray,
    rows: np.ndarray,
    weighting: str,
) -> Cell:
    """log2 of the content on each role's arm over the content on the same
    physical arm in the events in which its patch is not the animal's.

    The share of content on a physical arm over the events in which the arm
    has the role (an epoch's, then the mean over the animal's epochs that
    have the arm both in the role and in another patch's; or the animal's
    pooled events), over the same for the arm in the other patches' roles;
    the log ratio's mean over the arms, then over the animals with an event.

    Parameters
    ----------
    data : MapEvents
    coarse : np.ndarray, shape (n_events, 9, n_segments)
        The content by role in the frame.
    arm_of_role : np.ndarray of int, shape (n_events, 9)
        The arms by role in the frame.
    rows : np.ndarray of bool, shape (n_events,)
    weighting : str
        As :func:`content_shares`.

    Returns
    -------
    Cell
        An arm that has no content, in the role or in the other patches'
        roles, in an animal's selected events (or, weighting by epochs, in
        none of its epochs) has no ratio and is left out of that animal's
        mean over the arms; a segment with no ratio on any arm is NaN for the
        animal. The mean over the animals with an event is NaN on a segment
        where any of them is NaN.
    """
    total = coarse.sum(axis=(1, 2))
    animals, n_epochs = data.animals, len(data.epoch_names)
    picked = np.flatnonzero(rows)
    on_arm = np.zeros((_N_ROLES, n_epochs, _N_ROLES, coarse.shape[2]))
    in_all = np.zeros((_N_ROLES, n_epochs, _N_ROLES))
    for r in range(_N_ROLES):
        key = (data.epoch_code[picked], arm_of_role[picked, r])
        np.add.at(on_arm[r], key, coarse[picked, r])
        np.add.at(in_all[r], key, total[picked])
    counts = np.bincount(data.animal_code[picked], minlength=len(animals))
    by_animal = np.full((len(animals), _N_ROLES, coarse.shape[2]), np.nan)
    # an arm never in a role, or a cell with no animal, has no mean: NaN
    with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        for a in np.flatnonzero(counts):
            epochs = data.animal_of_epoch == animals[a]
            on, whole = on_arm[:, epochs], in_all[:, epochs]
            if weighting == "epochs":
                share = on / whole[..., None]
                reference = np.broadcast_to(
                    on[_OTHER].sum(axis=0) / whole[_OTHER].sum(axis=0)[..., None],
                    share.shape,
                )
                both = np.isfinite(share) & np.isfinite(reference)
                share = np.nanmean(np.where(both, share, np.nan), axis=1)
                reference = np.nanmean(np.where(both, reference, np.nan), axis=1)
            else:
                share = on.sum(axis=1) / whole.sum(axis=1)[..., None]
                reference = (
                    on[_OTHER].sum(axis=(0, 1))
                    / whole[_OTHER].sum(axis=(0, 1))[..., None]
                )
            ratio = np.log2(share / reference)
            ratio[~np.isfinite(ratio)] = np.nan
            by_animal[a] = np.nanmean(ratio, axis=1)  # over the physical arms
        mean = np.mean(by_animal[counts > 0], axis=0)
    return Cell(mean, by_animal, counts)


@dataclass(frozen=True, eq=False)
class MapPage:
    """One page of maps: its name and heading, its columns' titles and cells,
    and what the drawing needs beside them.

    Attributes
    ----------
    name : str
        The page's file name (a strict frame's page about history ends in
        ``_from_<side>``).
    heading : str
    titles : list of str, length n_columns
    columns : list of dict of bool to Cell, length n_columns
        Each column's cell of each kind (``is_swr``).
    styles : list of str, length n_columns
        Each column's scale: ``"level"`` (against even), ``"place"`` (against
        the same arm in another patch) or ``"change"`` (a contrast's
        difference).
    layout : {"steps", "contrast", "across_switch"}
    upper : tuple of str
        The names of the frame's upper parts (two, or four with the patch left
        split by well).
    marks : list, length n_columns
        Each column's animal positions of each kind's events, shape (n, 2),
        for the animal's mark; None where none is drawn.
    animal_heading : str
        The heading of the page's columns drawn animal by animal.
    animal_uppers : list of tuple of str, length n_columns
        Each column's ``upper`` when drawn animal by animal.
    ratio_label : str, optional
        A contrast's bar label.
    corner : str, optional
        The page's own corner note (else the frame's).
    dots : list, optional
        The page across a switch in the strict frame: each column's (role
        slots, shares) of each kind, the share of the column's events at each
        well (in the frame by history the animal's well is held in place, and
        ``marks`` place the animal).
    upper_after : tuple of str, optional
        The page across a switch: ``upper`` after the move.
    """

    name: str
    heading: str
    titles: list[str]
    columns: list[dict[bool, Cell]]
    styles: list[str]
    layout: Literal["steps", "contrast", "across_switch"]
    upper: tuple[str, ...]
    marks: Sequence[dict[bool, np.ndarray] | None]
    animal_heading: str
    animal_uppers: Sequence[tuple[str, ...]]
    ratio_label: str | None = None
    corner: str | None = None
    dots: list[dict[bool, tuple[np.ndarray, np.ndarray]]] | None = None
    upper_after: tuple[str, ...] | None = None

    @property
    def by_animal(self) -> bool:
        """The page is also drawn animal by animal (:data:`BY_ANIMAL`)."""
        return self.name.split("_from_")[0] in BY_ANIMAL


@dataclass(frozen=True, eq=False)
class RecencyPage:
    """The page of the visits since each other well was last visited: each
    leaf arm's map over the events of its own count, so the arms of one map
    come from different events and it keeps no animal's values.

    Attributes
    ----------
    name, heading : str
    titles : list of str, length n_columns
    logs : list of dict of bool to np.ndarray, length n_columns
        Each column's log2 map of each kind, shape (9, n_segments), finite on
        the other leaf arms only.
    leaf_counts : list of dict of bool to list of np.ndarray, length n_columns
        Each column's and kind's counts of events per animal, shape
        (n_animals,), for each of ``map_frame.OTHER_LEAF_ROLES``.
    upper : tuple of str
        The names of the frame's upper parts.
    """

    name: str
    heading: str
    titles: list[str]
    logs: list[dict[bool, np.ndarray]]
    leaf_counts: list[dict[bool, list[np.ndarray]]]
    upper: tuple[str, ...]


#: A page of the content maps.
Page = MapPage | RecencyPage


def frame_note(frame: str, weighting: str) -> str:
    """The pages' corner note: the frame and the weighting."""
    return (
        f"frame: {'by history' if frame == 'history' else 'strict mirror'}\n"
        f"weight: {'each epoch equal' if weighting == 'epochs' else 'events pooled in an animal'}"
    )


#: The columns of the events :func:`content_map_pages` reads, besides those
#: of :func:`map_events`.
PAGE_COLUMNS: tuple[str, ...] = (
    "event_id",
    "well",
    "patch",
    "next_patch",
    "visits_since_patch_switch",
    "visits_until_patch_switch",
    sf.ARRIVAL,
    sf.LEAVING,
    "content_time_bins",
    "after_reward",
    "visit_rewarded",
)


def content_map_pages(data: MapEvents, frame: str, weighting: str) -> list[Page]:
    """Every page in one frame with one weighting: the page of all visits,
    then Figure 5's comparisons in the order of its panels, with the page
    across a patch switch after the first-visit page (module docstring).

    Parameters
    ----------
    data : MapEvents
    frame : str
        One of :data:`FRAMES`.
    weighting : str
        One of :data:`WEIGHTINGS`.

    Returns
    -------
    list of Page

    Raises
    ------
    ValueError
        If ``frame`` or ``weighting`` is not one of its values, a column is
        missing, an event's patches are not where the page across a switch
        places them (or, in the strict frame, it does not keep the track's
        neighbors), or an event with a patch just left starts before the
        pump's onset on a rewarded visit.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}: {weighting!r}")
    events, has_left, is_swr, xy = data.events, data.has_left, data.is_swr, data.xy
    require_columns(events, list(PAGE_COLUMNS), "the events of the pages")
    check_reward_onset(events)
    view = frame_view(data, frame)
    content, arm_of_role, since, plain = (
        view.content, view.arm_of_role, view.since, view.upper,
    )  # fmt: skip
    coarse = content.reshape(len(content), _N_ROLES, DRAWN_SEGMENTS, -1).sum(axis=3)
    every = np.ones(len(events), bool)
    pages: list[Page] = []

    def even(mask: np.ndarray, values: np.ndarray) -> Cell:
        return against_even(events, values, mask, weighting, data.animals)

    def steps_page(
        name: str,
        heading: str,
        column: str,
        steps: Sequence[Step],
        reference: str = "even",
        values: np.ndarray = content,
        case: np.ndarray = every,
        upper: tuple[str, ...] = plain,
    ) -> None:
        t = events[column].to_numpy()
        columns: list[dict[bool, Cell]] = []
        marks: list[dict[bool, np.ndarray] | None] = []
        for low, high, _ in steps:
            masks = {
                swr: has_left & case & (is_swr == swr) & (t >= low) & (t < high)
                for swr in KINDS
            }
            columns.append(
                {
                    swr: even(masks[swr], values)
                    if reference == "even"
                    else against_same_arm(
                        data, coarse, arm_of_role, masks[swr], weighting
                    )
                    for swr in KINDS
                }
            )
            marks.append({swr: xy[masks[swr]] for swr in KINDS})
        style = "level" if reference == "even" else "place"
        pages.append(MapPage(
            name, heading, [title for _, _, title in steps], columns, [style] * len(steps),
            "steps", upper, marks, animal_heading=heading, animal_uppers=[upper] * len(steps),
        ))  # fmt: skip

    def contrast_page(
        name: str,
        heading: str,
        pick: np.ndarray,
        titles: Sequence[str],
        ratio_label: str,
        case: np.ndarray = every,
        upper: tuple[str, ...] = plain,
    ) -> None:
        columns: list[dict[bool, Cell]] = []
        marks: list[dict[bool, np.ndarray] | None] = []
        for chosen in (pick, ~pick):
            masks = {swr: has_left & case & (is_swr == swr) & chosen for swr in KINDS}
            columns.append({swr: even(masks[swr], coarse) for swr in KINDS})
            marks.append({swr: xy[masks[swr]] for swr in KINDS})
        one, other = columns  # the change, with the events of the smaller set
        with np.errstate(invalid="ignore"):  # no content in either set: no change
            columns.append({
                swr: Cell(one[swr].log - other[swr].log, one[swr].by_animal - other[swr].by_animal,
                          np.minimum(one[swr].counts, other[swr].counts))
                for swr in KINDS
            })  # fmt: skip
        marks.append(None)
        pages.append(MapPage(
            name, heading, list(titles), columns, ["level", "level", "change"], "contrast", upper,
            marks, ratio_label=ratio_label, animal_heading=heading, animal_uppers=[upper] * 3,
        ))  # fmt: skip

    def recency_page(
        name: str, heading: str, case: np.ndarray, upper: tuple[str, ...]
    ) -> None:
        all_logs: list[dict[bool, np.ndarray]] = []
        leaf_counts: list[dict[bool, list[np.ndarray]]] = []
        for low, high, _ in RECENCY:
            logs = {swr: np.full(coarse.shape[1:], np.nan) for swr in KINDS}
            counts: dict[bool, list[np.ndarray]] = {swr: [] for swr in KINDS}
            for swr in KINDS:
                of_kind = has_left & case & (is_swr == swr)
                for j, r in enumerate(_LEAF_ROLES):
                    cell = even(
                        of_kind & (since[:, j] >= low) & (since[:, j] <= high), coarse
                    )
                    # of the events' content, the part on this arm
                    logs[swr][r] = cell.log[r]
                    counts[swr].append(cell.counts)
            all_logs.append(logs)
            leaf_counts.append(counts)
        titles = [
            f"{label} since\nthe arm's well was visited" for _, _, label in RECENCY
        ]
        pages.append(RecencyPage(name, heading, titles, all_logs, leaf_counts, upper))

    # where content lies, over all visits (the measure of Figure 3e, f in the common frame)
    steps_page("all_visits", "All visits: where content lies", *ALL_VISITS)
    # Figure 5c and 5b: the time within a visit
    steps_page("since_arrival", "Figure 5c: time since arrival", *SINCE_ARRIVAL)
    steps_page("until_leaving", "Figure 5b: time until leaving", *UNTIL_LEAVING)
    # S5u (left): each place against the same arm in another patch; Figure 5b, c (right): by the time until leaving
    steps_page(
        "place",
        "Figure S5u: each place against\nthe same arm in another patch",
        *ALL_VISITS,
        reference="same arm",
    )
    heading = "Figure 5b: each place against the same arm in another patch,\nby the time until leaving"
    steps_page("place_until_leaving", heading, *UNTIL_LEAVING, reference="same arm")
    # the pages about history, once for each side the animal came from in the strict frame
    first = (events["visits_since_patch_switch"] == 0).to_numpy()
    for tag, came_from, case, upper in view.cases:
        tail = f"\n{came_from}" if came_from else ""
        # Figure 5d (right): the visits since each other well was last visited
        heading = (
            "Figure 5d: visits since a well was last visited (each arm over the events of its own count)\n"
            "Numbers, the arm's events; magenta, the current well; gray, an arm with no count or no events"
            + tail
        )
        recency_page(f"recent_visits{tag}", heading, case, upper)
        # Figure 5a and S5t: the visits until the next patch switch and since the last one
        steps_page(f"until_patch_switch{tag}", "Figure S5t: visits until the next patch switch" + tail,
                   *UNTIL_SWITCH, values=coarse, case=case, upper=upper)  # fmt: skip
        steps_page(f"since_patch_switch{tag}", "Figure 5a, S5t: visits since the last patch switch" + tail,
                   *SINCE_SWITCH, values=coarse, case=case, upper=upper)  # fmt: skip
        # Figure 5a: the first visit in a new patch against the later visits there
        contrast_page(f"first_visit{tag}", "Figure 5a: the first visit in a new patch" + tail,
                      first, FIRST_VISIT_TITLES, "first visit over\nlater visits", case, upper)  # fmt: skip
    # Figure 5a: one page across the switch (in the frame by history the
    # animal's patch at the bottom, in the strict frame the patch left)
    pages.append(_across_switch_page(data, frame, weighting, arm_of_role, coarse))
    # S5v: rewarded visits against unrewarded visits, with no account of the time within the visit
    rewarded = events["after_reward"].to_numpy()
    contrast_page("reward", "Figure S5v: rewarded visits against\nunrewarded visits", rewarded,
                  REWARD_TITLES, "rewarded over\nunrewarded visits")  # fmt: skip
    return pages


def _across_switch_page(
    data: MapEvents,
    frame: str,
    weighting: str,
    arm_of_role: np.ndarray,
    coarse: np.ndarray,
) -> MapPage:
    """The page across a patch switch (:func:`content_map_pages`): in the frame
    by history the animal's patch at the bottom, in the strict frame the patch
    left; ``arm_of_role`` and ``coarse`` (the content by role, of
    :data:`DRAWN_SEGMENTS` segments) in ``frame``."""
    events, has_left, is_swr = data.events, data.has_left, data.is_swr
    patch, moves_to, left, well = (
        events[c].to_numpy() for c in ("patch", "next_patch", "left_patch", "well")
    )
    upper_left_patch = PATCH_OF_ARM[arm_of_role[:, ROLES.index("trunk_left")]]
    same = np.arange(_N_ROLES)
    # each event's roles in the page's places, where the condition holds and not
    before: tuple[np.ndarray | Sequence[int], np.ndarray | Sequence[int]]
    after: tuple[np.ndarray | Sequence[int], np.ndarray | Sequence[int]]
    upper: tuple[str, ...]
    upper_after: tuple[str, ...]
    if frame == "history":
        # the role placed in each place; after the move the frame as it is
        before, after = (same, SWAPPED_ROLES), (same, same)
        placed = {
            "visits_until_patch_switch": (patch, moves_to),
            "visits_since_patch_switch": (patch, left),
        }
        where = "the animal's well held in place"
        upper = ("patch\nmoved to\nnext", "third\npatch")
        upper_after = ("patch\njust left", "third\npatch")
        detail = "Magenta: the animal over the column's events. Upper left: the other patch of the move, the one moved to (before) and the one left (after)"
        corner = "frame: the animal's patch at the bottom, the other patch of the move at the upper left"
    else:  # the well of the patch left that is next to the patch moved to at the bottom left
        before = (same, [0, 2, 1, 6, 7, 8, 3, 4, 5])
        after = ([3, 4, 5, 0, 1, 2, 6, 8, 7], [6, 7, 8, 0, 2, 1, 3, 5, 4])
        placed = {
            "visits_until_patch_switch": (patch, moves_to),
            "visits_since_patch_switch": (left, patch),
        }
        where = "the track held still"
        upper = upper_after = (
            "patch\nmoved to",
            "third\npatch",
            "patch left:\nwell next to\nthe new patch",
            "patch left:\nits other well",
        )
        detail = "Magenta: the wells the animal is at, by the share of the column's events at each"
        corner = "frame: the patch left at the bottom, the patch moved to at the upper left, the track held still"
    frames: dict[str, np.ndarray] = {
        "visits_until_patch_switch": np.where((moves_to == upper_left_patch)[:, None], before[0], before[1]),
        "visits_since_patch_switch": np.where((left == upper_left_patch)[:, None], after[0], after[1]),
    }  # fmt: skip
    values = {
        column: np.take_along_axis(coarse, roles[:, :, None], axis=1)
        for column, roles in frames.items()
    }
    at = {  # where the animal's arm is placed
        column: (roles == ROLES.index("leaf_current")).argmax(axis=1)
        for column, roles in frames.items()
    }
    # each event's patches and its animal are where the page says, by the arms' own numbers
    for column, (bottom, upper_left) in placed.items():
        rows = has_left & (events[column].to_numpy() >= 0)
        arms = np.take_along_axis(arm_of_role, frames[column], axis=1)[rows]
        misplaced = ~(
            (PATCH_OF_ARM[arms[:, :3]] == bottom[rows, None]).all(axis=1)
            & (PATCH_OF_ARM[arms[:, 3:6]] == upper_left[rows, None]).all(axis=1)
            & (arms[np.arange(len(arms)), at[column][rows]] == well[rows])
        )
        if misplaced.any():
            first = events.loc[rows].iloc[int(np.argmax(misplaced))]
            raise ValueError(
                f"{int(misplaced.sum())} events' patches are not where the "
                f"{column} page places them; the first: event "
                f"{first['event_id']} of {first['epoch_id']}"
            )
        if frame == "strict":
            # the wells that are neighbors on the track are neighbors on the page
            pairs = [(ROLES.index(a), ROLES.index(b)) for a, b in NEIGHBOR_ROLES]
            neighbors = {frozenset(pair) for pair in pairs}
            for roles in np.unique(frames[column][rows], axis=0):
                if {frozenset((roles[a], roles[b])) for a, b in pairs} != neighbors:
                    raise ValueError(
                        "the strict frame does not keep the track's neighbors: "
                        f"roles {roles.tolist()} on the {column} page"
                    )
    heading = f"Figure 5a: across a patch switch, {where}\n{detail}"
    corner = f"{corner}\n{frame_note(frame, weighting).splitlines()[1]}"
    titles = [title for *_, title in ACROSS_SWITCH]
    columns: list[dict[bool, Cell]] = []
    dots: list[dict[bool, tuple[np.ndarray, np.ndarray]]] = []
    marks: list[dict[bool, np.ndarray] | None] = []
    uppers: list[tuple[str, ...]] = []
    for column, low, high, _ in ACROSS_SWITCH:
        t = events[column].to_numpy()
        masks = {
            swr: has_left & (is_swr == swr) & (t >= low) & (t < high) for swr in KINDS
        }
        columns.append(
            {
                swr: against_even(
                    events, values[column], masks[swr], weighting, data.animals
                )
                for swr in KINDS
            }
        )
        spots = {}
        for swr in KINDS:
            slots, n = np.unique(at[column][masks[swr]], return_counts=True)
            spots[swr] = (slots, n / n.sum())
        dots.append(spots)
        # by history the animal's patch keeps its place: its position is the frame's
        marks.append(
            {swr: data.xy[masks[swr]] for swr in KINDS} if frame == "history" else None
        )
        uppers.append(upper if column == "visits_until_patch_switch" else upper_after)
    return MapPage(
        "across_switch", heading, titles, columns, ["level"] * len(ACROSS_SWITCH), "across_switch", upper,
        marks, animal_heading=heading.splitlines()[0], animal_uppers=uppers,
        corner=corner, dots=dots if frame == "strict" else None, upper_after=upper_after,
    )  # fmt: skip


def check_reward_onset(events: pd.DataFrame) -> None:
    """Refuse an event with a patch just left that starts before the pump's
    onset on a rewarded visit: the reward page compares visits by
    ``after_reward``, which would then not be the visit's reward.

    Raises
    ------
    ValueError
        Naming the count and the first such event.
    """
    require_columns(
        events,
        ["event_id", "epoch_id", "left_patch", "after_reward", "visit_rewarded"],
        "the events of the reward page",
    )
    early = (events["left_patch"] >= 0).to_numpy() & (
        events["after_reward"].to_numpy() != events["visit_rewarded"].to_numpy()
    )
    if early.any():
        first = events.iloc[int(np.argmax(early))]
        raise ValueError(
            f"{int(early.sum())} events start before the pump's onset on a rewarded "
            f"visit; the first: event {first['event_id']} of {first['epoch_id']}"
        )


def _page_logs(page: Page) -> list[dict[bool, np.ndarray]]:
    if isinstance(page, RecencyPage):
        return page.logs
    return [{swr: cells[swr].log for swr in KINDS} for cells in page.columns]


def drawn_values(pages: Sequence[Page]) -> dict[str, tuple[list[str], np.ndarray]]:
    """Each page's column titles and its maps' log2 values, shape (n_columns,
    2 kinds, 9, n_segments)."""
    return {
        page.name: (
            page.titles,
            np.array([[logs[swr] for swr in KINDS] for logs in _page_logs(page)]),
        )
        for page in pages
    }


def by_animal_values(
    pages: Sequence[Page],
) -> dict[str, tuple[list[str], np.ndarray, np.ndarray]]:
    """Each page's column titles, each animal's log2 values, shape (n_columns,
    2 kinds, n_animals, 9, n_segments), and its events, shape (n_columns, 2,
    n_animals); not for the recency pages (:class:`RecencyPage`), whose arms
    come from different events."""
    return {
        page.name: (
            page.titles,
            np.array(
                [[cells[swr].by_animal for swr in KINDS] for cells in page.columns]
            ),
            np.array([[cells[swr].counts for swr in KINDS] for cells in page.columns]),
        )
        for page in pages
        if isinstance(page, MapPage)
    }


def animal_mark(xy: np.ndarray) -> np.ndarray:
    """The animal over a set of events, from its positions ``xy``, shape (n,
    2) (cm, the drawn frame): its median position and the 2.5th and 97.5th
    percentiles of its positions in x and in y, shape (3, 2), in that order;
    NaN with no event."""
    if not len(xy):
        return np.full((3, 2), np.nan)
    mark: np.ndarray = np.vstack(
        [np.median(xy, axis=0), np.percentile(xy, [2.5, 97.5], axis=0)]
    )
    return mark


def drawn_marks(pages: Sequence[Page]) -> dict[str, np.ndarray]:
    """Each page's animal marks (:func:`animal_mark`), shape (n_columns, 2
    kinds, 3, 2), NaN for a column that draws none (a contrast's change, the
    recency pages, the page across a switch in the strict frame), in the
    order of :func:`drawn_values`' maps."""
    marks: dict[str, np.ndarray] = {}
    for page in pages:
        page_marks = (
            page.marks if isinstance(page, MapPage) else [None] * len(page.titles)
        )
        marks[page.name] = np.array(
            [
                [
                    animal_mark(np.empty((0, 2)) if of_kinds is None else of_kinds[swr])
                    for swr in KINDS
                ]
                for of_kinds in page_marks
            ]
        )
    return marks


def coarser_log(log: np.ndarray, n_segments: int) -> np.ndarray:
    """A map of fewer segments per arm, from log2 values against even (or
    against any reference spread evenly along an arm), shape (..., 9,
    n_stored): each coarser segment is the log2 of the mean of the ratios
    (not of their logs) of the ``n_stored / n_segments`` equal segments it
    joins, which is the ratio a map of ``n_segments`` would have.

    Raises
    ------
    ValueError
        If ``n_segments`` does not divide the stored segments.
    """
    n_stored = log.shape[-1]
    if n_segments < 1 or n_stored % n_segments:
        raise ValueError(
            f"{n_segments} segments do not divide the map's {n_stored} segments"
        )
    joined = (2.0**log).reshape(*log.shape[:-1], n_segments, n_stored // n_segments)
    return _log2(joined.mean(axis=-1))
