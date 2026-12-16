"""The values of the content maps: where the events' content lies in the common
frame (``map_frame``), for each kind, at each step of a page's comparison.

Each page is one comparison of Figure 5, with the kinds in rows (No SWR, SWR;
the drawing adds SWR over No SWR) and its steps in columns
(:func:`content_map_pages`, in the order of Figure 5's panels). Every page
leaves out the events with no patch just left (the visits before an epoch's
first patch switch).

Two frames (:data:`FRAMES`): ``history``, the other two patches placed by
history (the patch just left at the upper left, the third patch at the upper
right); ``strict``, a mirror image of the track (the patch next to the current
well at the upper left), where the pages about history are drawn once for each
side the animal came from.

Two weightings (:data:`WEIGHTINGS`): ``epochs``, event -> epoch -> animal, as
Figure 3e and 3f (every epoch of an animal counts the same); ``events``, an
animal's events pooled. The mean of animals is over the animals with an event
in the cell; a cell's ``counts`` say how many each has, so a mean over fewer
than all animals is known (:func:`animals_in_cell`).

Two references. Against even (:func:`against_even`): content time per cm over
that of content spread evenly over the frame's track. Against the same arm in
another patch (:func:`against_same_arm`): the share of content on a physical
arm in the events in which it has a role, over its share in the events in
which its patch is not the animal's (the comparison of Figure 5c and 5d's
models), the log ratio's mean over the arms, then over the animals. Every
value is log2.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
import pandas as pd

from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import TRACK_SEGMENT_TO_PATCH

from .map_frame import OTHER_LEAF_ROLES, ROLE_ARM_CM, ROLES, SWAPPED_ROLES

__all__ = [
    "ACROSS_SWITCH",
    "BY_ANIMAL",
    "DRAWN_SEGMENTS",
    "FRAMES",
    "KINDS",
    "RECENCY",
    "SINCE_ARRIVAL",
    "SINCE_SWITCH",
    "UNTIL_LEAVING",
    "UNTIL_SWITCH",
    "WEIGHTINGS",
    "Cell",
    "FrameView",
    "MapEvents",
    "MapPage",
    "against_even",
    "against_same_arm",
    "animals_in_cell",
    "by_animal_values",
    "content_map_pages",
    "content_shares",
    "drawn_values",
    "even_share",
    "frame_note",
    "frame_view",
    "map_events",
]

#: The kinds, ``is_swr``, in the order of the rows.
KINDS: tuple[bool, bool] = (False, True)
#: The frames and the weightings.
FRAMES: tuple[str, str] = ("history", "strict")
WEIGHTINGS: tuple[str, str] = ("epochs", "events")
#: Segments per arm of the coarser maps (of the stored 20).
DRAWN_SEGMENTS = 10

Step = tuple[float, float, str]
#: The steps of each clock and count: (column, [(low, high, title)]), a step
#: holding ``low <= value < high``.
SINCE_ARRIVAL: tuple[str, list[Step]] = (
    "time_since_visit_start_s",
    [
        (0, 2, "under 2 s\nafter arrival"),
        (2, 3.5, "2 to 3.5 s\nafter arrival"),
        (3.5, 5, "3.5 to 5 s\nafter arrival"),
        (5, np.inf, "over 5 s\nafter arrival"),
    ],
)
UNTIL_LEAVING: tuple[str, list[Step]] = (
    "time_until_visit_end_s",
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
_ALL: tuple[str, list[Step]] = ("content_time_bins", [(0, np.inf, "all visits")])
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
_PATCH_OF_ARM = np.array([TRACK_SEGMENT_TO_PATCH[arm] for arm in range(len(ROLES))])


class Cell(NamedTuple):
    """One map and what it rests on.

    ``log``: log2 values of the mean of animals, shape (9, n_segments).
    ``by_animal``: each animal's, shape (n_animals, 9, n_segments), NaN for an
    animal with no event in the cell (None where a page keeps none).
    ``counts``: each animal's number of events, shape (n_animals,) (None as
    ``by_animal``).
    """

    log: np.ndarray
    by_animal: np.ndarray | None
    counts: np.ndarray | None


def animals_in_cell(cell: Cell) -> int:
    """The number of animals with an event in a cell: a mean of animals over
    fewer than all of them is flagged on the page."""
    if cell.counts is None:
        raise ValueError("the cell keeps no counts")
    return int((cell.counts > 0).sum())


def _log2(values: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2(values)


def even_share(n_segments: int) -> np.ndarray:
    """Each segment's share of the frame's track length, shape (9,
    n_segments): content spread evenly over the drawn arms."""
    return (
        np.repeat(ROLE_ARM_CM / n_segments, n_segments).reshape(9, n_segments)
        / ROLE_ARM_CM.sum()
    )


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
        of_units = []
        for i in units:
            v = content[i]
            of_units.append(v.sum(axis=0) / v.sum())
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


@dataclass(frozen=True)
class MapEvents:
    """The analyzed events in the frame by history and what the pages read
    of them (:func:`map_events`)."""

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


@dataclass(frozen=True)
class FrameView:
    """The events' content, arms and visit counts by role in one frame, the
    names of the two upper patches, and the frame's cases of the pages about
    history: (file suffix, heading line, events, the upper patches' names)."""

    frame: str
    content: np.ndarray
    arm_of_role: np.ndarray
    since: np.ndarray
    upper: tuple[str, ...]
    cases: list[tuple[str, str, np.ndarray, tuple[str, ...]]]


def frame_view(data: MapEvents, frame: str) -> FrameView:
    """The events in ``frame`` (:data:`FRAMES`): by history as stored; strict,
    the two other patches exchanged where the patch just left is not the one
    next to the current well."""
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
    roles = np.where(swap, SWAPPED_ROLES, np.arange(9))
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
    """
    total = coarse.sum(axis=(1, 2))
    animals, n_epochs = data.animals, len(data.epoch_names)
    picked = np.flatnonzero(rows)
    on_arm = np.zeros((9, n_epochs, 9, coarse.shape[2]))
    in_all = np.zeros((9, n_epochs, 9))
    for r in range(9):
        key = (data.epoch_code[picked], arm_of_role[picked, r])
        np.add.at(on_arm[r], key, coarse[picked, r])
        np.add.at(in_all[r], key, total[picked])
    counts = np.bincount(data.animal_code[picked], minlength=len(animals))
    by_animal = np.full((len(animals), 9, coarse.shape[2]), np.nan)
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


@dataclass
class MapPage:
    """One page: its name and heading, its columns' titles and cells, and
    what the drawing needs beside them.

    ``layout`` is ``"steps"``, ``"contrast"``, ``"recency"`` or
    ``"across_switch"``. ``styles``: each column's scale, ``"level"`` (against
    even), ``"place"`` (against the same arm in another patch) or ``"change"``
    (a contrast's ratio). ``marks``: each column's animal positions of each
    kind's events, shape (n, 2), for the animal's mark (None: none drawn).
    ``upper``: the names of the frame's parts (two or four).
    """

    name: str
    heading: str
    titles: list[str]
    columns: list[dict[bool, Cell]]
    styles: list[str]
    layout: str
    upper: tuple[str, ...]
    marks: list[dict[bool, np.ndarray] | None]
    ratio_label: str | None = None
    corner: str | None = None
    leaf_counts: list[dict[bool, list[np.ndarray]]] | None = None
    dots: list[dict[bool, tuple[np.ndarray, np.ndarray]]] | None = None
    upper_after: tuple[str, ...] | None = None
    animal_heading: str | None = None
    animal_uppers: list[tuple[str, ...]] = field(default_factory=list)

    @property
    def by_animal(self) -> bool:
        """The page is also drawn animal by animal (:data:`BY_ANIMAL`)."""
        return self.name.split("_from_")[0] in BY_ANIMAL


def frame_note(frame: str, weighting: str) -> str:
    """The pages' corner note: the frame and the weighting."""
    return (
        f"frame: {'by history' if frame == 'history' else 'strict mirror'}\n"
        f"weight: {'each epoch equal' if weighting == 'epochs' else 'events pooled in an animal'}"
    )


def content_map_pages(data: MapEvents, frame: str, weighting: str) -> list[MapPage]:
    """Every page in one frame with one weighting, in the order of Figure 5's
    panels (module docstring).

    Parameters
    ----------
    data : MapEvents
    frame : str
        One of :data:`FRAMES`.
    weighting : str
        One of :data:`WEIGHTINGS`.

    Returns
    -------
    list of MapPage
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}: {weighting!r}")
    view = frame_view(data, frame)
    events, has_left, is_swr, xy = data.events, data.has_left, data.is_swr, data.xy
    content, arm_of_role, since, plain = (
        view.content, view.arm_of_role, view.since, view.upper,
    )  # fmt: skip
    coarse = content.reshape(len(content), 9, DRAWN_SEGMENTS, -1).sum(axis=3)
    every = np.ones(len(events), bool)
    note = frame_note(frame, weighting)
    pages: list[MapPage] = []

    def even(mask: np.ndarray, values: np.ndarray) -> Cell:
        return against_even(events, values, mask, weighting, data.animals)

    def steps_page(
        name,
        heading,
        column,
        steps,
        reference="even",
        values=content,
        case=every,
        upper=plain,
    ):
        t, columns, marks = events[column].to_numpy(), [], []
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
        name, heading, pick, titles, ratio_label, case=every, upper=plain
    ):
        columns, marks = [], []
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
            name, heading, titles, columns, ["level", "level", "change"], "contrast", upper, marks,
            ratio_label=ratio_label, animal_heading=heading, animal_uppers=[upper] * 3,
        ))  # fmt: skip

    def recency_page(name, heading, case, upper):
        columns, leaf_counts = [], []
        for low, high, _ in RECENCY:
            logs = {swr: np.full(coarse.shape[1:], np.nan) for swr in KINDS}
            counts: dict[bool, list[np.ndarray]] = {swr: [] for swr in KINDS}
            for swr in KINDS:
                of_kind = has_left & case & (is_swr == swr)
                for j, r in enumerate(_LEAF_ROLES):
                    cell = even(
                        of_kind & (since[:, j] >= low) & (since[:, j] <= high), coarse
                    )
                    logs[swr][r] = cell.log[
                        r
                    ]  # of the events' content, the part on this arm
                    counts[swr].append(cell.counts)
            columns.append({swr: Cell(logs[swr], None, None) for swr in KINDS})
            leaf_counts.append(counts)
        titles = [
            f"{label} since\nthe arm's well was visited" for _, _, label in RECENCY
        ]
        pages.append(MapPage(
            name, heading, titles, columns, ["level"] * len(RECENCY), "recency", upper,
            [None] * len(RECENCY), leaf_counts=leaf_counts,
        ))  # fmt: skip

    def across_switch_page(name):
        patch, moves_to, left, well = (
            events[c].to_numpy() for c in ("patch", "next_patch", "left_patch", "well")
        )
        upper_left_patch = _PATCH_OF_ARM[arm_of_role[:, ROLES.index("trunk_left")]]
        if (
            frame == "history"
        ):  # the role placed in each place; after the move the frame as it is
            before, after = (np.arange(9), SWAPPED_ROLES), (np.arange(9), np.arange(9))
            placed = {
                "visits_until_patch_switch": (patch, moves_to),
                "visits_since_patch_switch": (patch, left),
            }
            where = "the animal's well held in place"
            upper = ("patch\nmoved to\nnext", "third\npatch")
            upper_after = ("patch\njust left", "third\npatch")
            detail = "Magenta: the animal's well. Upper left: the other patch of the move, the one moved to (before) and the one left (after)"
            corner = "frame: the animal's patch at the bottom, the other patch of the move at the upper left"
        else:  # the well of the patch left that is next to the patch moved to at the bottom left
            before = (np.arange(9), [0, 2, 1, 6, 7, 8, 3, 4, 5])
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
        frames = {
            "visits_until_patch_switch": np.where((moves_to == upper_left_patch)[:, None], *before),
            "visits_since_patch_switch": np.where((left == upper_left_patch)[:, None], *after),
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
            if not (
                (_PATCH_OF_ARM[arms[:, :3]] == bottom[rows, None]).all()
                and (_PATCH_OF_ARM[arms[:, 3:6]] == upper_left[rows, None]).all()
                and (arms[np.arange(len(arms)), at[column][rows]] == well[rows]).all()
            ):
                raise ValueError(
                    f"an event's patches are not where the {column} page places them"
                )
            if (
                frame == "strict"
            ):  # the wells that are neighbors on the track are neighbors on the page
                pairs = ((1, 4), (5, 8), (7, 2))
                neighbors = {frozenset(pair) for pair in pairs}
                for roles in np.unique(frames[column][rows], axis=0):
                    if {frozenset((roles[a], roles[b])) for a, b in pairs} != neighbors:
                        raise ValueError(
                            "the strict frame does not keep the track's neighbors"
                        )
        heading = f"Figure 5e: across a patch switch, {where}\n{detail}"
        corner = f"{corner}\n{note.splitlines()[1]}"
        titles = [title for *_, title in ACROSS_SWITCH]
        columns, dots, uppers = [], [], []
        for column, low, high, _ in ACROSS_SWITCH:
            t = events[column].to_numpy()
            masks = {
                swr: has_left & (is_swr == swr) & (t >= low) & (t < high)
                for swr in KINDS
            }
            columns.append({swr: even(masks[swr], values[column]) for swr in KINDS})
            spots = {}
            for swr in KINDS:
                slots, n = np.unique(at[column][masks[swr]], return_counts=True)
                spots[swr] = (slots, n / n.sum())
            dots.append(spots)
            uppers.append(
                upper if column == "visits_until_patch_switch" else upper_after
            )
        pages.append(MapPage(
            name, heading, titles, columns, ["level"] * len(ACROSS_SWITCH), "across_switch", upper,
            [None] * len(ACROSS_SWITCH), corner=corner, dots=dots, upper_after=upper_after,
            animal_heading=heading.splitlines()[0], animal_uppers=uppers,
        ))  # fmt: skip

    # where content lies, over all visits (the measure of Figure 3e, f in the common frame)
    steps_page("all_visits", "All visits: where content lies", *_ALL)
    # Figure 5a, b: the time within a visit
    steps_page("since_arrival", "Figure 5a, b: time since arrival", *SINCE_ARRIVAL)
    steps_page("until_leaving", "Figure 5a, b: time until leaving", *UNTIL_LEAVING)
    # Figure 5c, d (left): each place against the same arm in another patch; 5c (right): by the time until leaving
    steps_page(
        "place",
        "Figure 5c, d: each place against\nthe same arm in another patch",
        *_ALL,
        reference="same arm",
    )
    heading = "Figure 5c: each place against the same arm in another patch,\nby the time until leaving"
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
        # Figure 5e: the visits until the next patch switch and since the last one
        steps_page(f"until_patch_switch{tag}", "Figure 5e: visits until the next patch switch" + tail,
                   *UNTIL_SWITCH, values=coarse, case=case, upper=upper)  # fmt: skip
        steps_page(f"since_patch_switch{tag}", "Figure 5e: visits since the last patch switch" + tail,
                   *SINCE_SWITCH, values=coarse, case=case, upper=upper)  # fmt: skip
        # Figure 5f: the first visit in a new patch against the later visits there
        titles = [
            "first visit\nin a new patch",
            "later visits\nthere",
            "first visit\nover later visits",
        ]
        contrast_page(f"first_visit{tag}", "Figure 5f: the first visit in a new patch" + tail,
                      first, titles, "first visit over\nlater visits", case, upper)  # fmt: skip
    across_switch_page(
        "across_switch"
    )  # one page across the switch, the patch left at the bottom
    # Figure 5g: rewarded visits against unrewarded visits, with no account of the time within the visit
    rewarded = events["after_reward"].to_numpy()
    if not (rewarded == events["visit_rewarded"].to_numpy())[has_left].all():
        raise ValueError("an event starts before the pump's onset on a rewarded visit")
    titles = ["rewarded\nvisits", "unrewarded\nvisits", "rewarded\nover unrewarded"]
    contrast_page("reward", "Figure 5g: rewarded visits against\nunrewarded visits", rewarded,
                  titles, "rewarded over\nunrewarded visits")  # fmt: skip
    return pages


def drawn_values(pages: Sequence[MapPage]) -> dict[str, tuple[list[str], np.ndarray]]:
    """Each page's column titles and its maps' log2 values, shape (n_columns,
    2 kinds, 9, n_segments)."""
    return {
        page.name: (
            page.titles,
            np.array([[cells[swr].log for swr in KINDS] for cells in page.columns]),
        )
        for page in pages
    }


def by_animal_values(
    pages: Sequence[MapPage],
) -> dict[str, tuple[list[str], np.ndarray, np.ndarray]]:
    """Each page's column titles, each animal's log2 values, shape (n_columns,
    2 kinds, n_animals, 9, n_segments), and its events, shape (n_columns, 2,
    n_animals); not for the recency pages, whose arms come from different
    events."""
    return {
        page.name: (
            page.titles,
            np.array(
                [[cells[swr].by_animal for swr in KINDS] for cells in page.columns]
            ),
            np.array([[cells[swr].counts for swr in KINDS] for cells in page.columns]),
        )
        for page in pages
        if page.layout != "recency"
    }
