"""Figure 6a: an example visit, every event of it decoded on the track.

One visit is drawn in one band (:func:`draw_example_visit`):

1. a thin strip over the whole visit, from its first poke-in to its end, on the
   time since arrival: every event a block from its start to its end in its
   kind's color, the time axis above the strip;
2. under the strip, one small track per event of the visit, evenly spaced in
   the events' order: the session's track seen from above, in light gray, and
   on it the event's decoded position (the posterior summed over the states
   with a position, ``example_event_panels.summed_posterior``, as Figure 2a,
   averaged over the event's time bins), each place bin drawn at its place on
   the track (the decode environment's, :func:`bin_places`) as a dot wider
   than the bin, with the animal's place as a magenta dot, a bar in the
   event's kind's color above the track and a thin leader in that color from
   the event's block on the strip;
3. in the figure's margin left of the tracks, the decode's color key and the
   magenta dot's name.

The visit is chosen by a stated rule (:class:`ExampleVisitRule`,
:func:`choose_example_visit`) among the content series run's cohort rows of
both kinds (:func:`visit_events`): a visit that shows what the later panels
say (bursts of events, No SWR events that repeat the previous No SWR event's
content, SWR events that do not; :func:`visit_criteria`, read from the cohort
rows), every event clearly decoded (:func:`event_clarity`) and away from the
animal (:func:`event_near_animal`), both read from the decode of each visit
that passes the first criteria; the figure's record names it and the numbers
of visits after each criterion. The decodes are read from the epochs' decode
files (:class:`VisitDecodeReader`); no database is read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.data_loaders.constants import ALL_ARMS
from continuum_swr_replay.decoding.encoding_model import interior_bin_distances_cm
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.simulated_run_panels import ANIMAL_POS_COLOR

__all__ = [
    "ANIMAL_COLUMNS",
    "CRITERIA",
    "EXAMPLE_VISIT_RULE",
    "ExampleVisitRule",
    "SHARES",
    "VISIT_ROW_IN",
    "VisitDecode",
    "VisitDecodeReader",
    "bin_places",
    "choose_example_visit",
    "clarity_of",
    "decode_inputs",
    "draw_event_on_track",
    "draw_example_visit",
    "event_clarity",
    "event_near_animal",
    "near_animal_of",
    "per_event",
    "read_animal",
    "read_example_visit",
    "read_visit_decode",
    "read_visit_rows",
    "track_probability",
    "visit_criteria",
    "visit_events",
    "visit_is_whole",
    "visit_record",
]

#: The columns of :func:`visit_events` that hold an event's share of content
#: on each of the nine arms (``ALL_ARMS``, the track graph's ``edge_id``).
SHARES: tuple[str, ...] = tuple(f"share_{arm}" for arm in ALL_ARMS)
#: The columns that name a visit: its session and its well visit.
VISIT_KEY: tuple[str, ...] = (*SESSION_COLUMNS, "visit")


@dataclass(frozen=True)
class ExampleVisitRule:
    """How the example visit is chosen (:func:`choose_example_visit`): a
    visit that shows what the later panels say, its events clearly decoded
    away from the animal. Every threshold of the rule is here, so that
    changing it is one edit.

    Attributes
    ----------
    min_events, max_events : int
        The fewest and the most events of a visit (a).
    min_each_kind : int
        The fewest events of each kind (a).
    short_gap_s : float
        The longest gap (s, from an event's end to the next event's start)
        that counts as short (b).
    min_short_gaps : int
        The fewest short gaps (b).
    repeat_overlap : float
        The least overlap of a No SWR event with the previous No SWR event
        that counts as a repeat (c).
    min_repeats : int
        The fewest repeats (c).
    min_repeat_share : float
        The least share of the No SWR events that follow a No SWR event that
        repeat it (c).
    avoid_overlap : float
        An SWR event's overlap with the previous SWR event below which it
        avoids it (d).
    min_avoid_pairs : int
        The fewest SWR events that follow an SWR event (d).
    min_avoid_share : float
        The least share of those that avoid it (d).
    clarity_cm : float
        How far (cm, along the decode's track graph) from a time bin's most
        likely position its probability counts toward the event's clarity
        (:func:`event_clarity`, e).
    min_clarity : float
        The least clarity of every event (e).
    near_animal_cm : float
        How far (cm, along the decode's track graph) from the animal's
        linearized position a place bin counts as near it
        (:func:`event_near_animal`, f).
    max_near_animal : float
        The most of every event's decoded probability near the animal (f).
    """

    min_events: int = 6
    max_events: int = 12
    min_each_kind: int = 2
    short_gap_s: float = 0.15
    min_short_gaps: int = 3
    repeat_overlap: float = 0.5
    min_repeats: int = 2
    min_repeat_share: float = 0.5
    avoid_overlap: float = 0.1
    min_avoid_pairs: int = 2
    min_avoid_share: float = 0.8
    clarity_cm: float = 20.0
    min_clarity: float = 0.70
    near_animal_cm: float = 30.0
    max_near_animal: float = 0.15

    def criteria(self) -> list[str]:
        """The rule in words, for the figure's record."""
        overlap = "the overlap of two events: the sum over arms of the product of their shares of content"
        return [
            f"a: a visit of {self.min_events} to {self.max_events} events, at "
            f"least {self.min_each_kind} of each kind",
            f"b: bursts: at least {self.min_short_gaps} gaps of at most "
            f"{self.short_gap_s:g} s from an event's end to the next event's start",
            "c: No SWR events repeat: of the No SWR events that follow an earlier "
            f"No SWR event of the visit, at least {self.min_repeats}, and at least "
            f"{self.min_repeat_share:g} of them, overlap the most recent one by at "
            f"least {self.repeat_overlap:g} ({overlap})",
            "d: SWR events do not: at least "
            f"{self.min_avoid_pairs} SWR events follow an earlier SWR event of the "
            f"visit, and at least {self.min_avoid_share:g} of them overlap the most "
            f"recent one by less than {self.avoid_overlap:g}",
            "e: every event clear: at least "
            f"{self.min_clarity:g} of the decoded probability over its time bins "
            f"within {self.clarity_cm:g} cm, along the track graph, of each "
            "bin's most likely position",
            "f: every event decoded away from the animal: at most "
            f"{self.max_near_animal:g} of its decoded probability (averaged over its "
            "time bins, over the place bins on the track) within "
            f"{self.near_animal_cm:g} cm, along the track graph, of the animal's "
            "linearized position",
            "the distances along the track graph are the decode environment's "
            "(get_distances_to_interior_bins, from the place bin of a position)",
            "g: the visit is whole: the cohort holds every event of the visit in "
            "the event table (the same event ids among the rows of its session "
            "whose well_visit_id is the visit), and every event ends by the "
            "visit's end",
            "a non-finite clarity or share near the animal does not pass e or f",
            "a to d read from the content cohort rows; e from the decode, read for "
            "the visits that pass a to d; f also from the decode frame (the "
            "animal's position), read for the visits that pass e; g from the "
            "event table, read for the visits that pass f",
            "the visit drawn: of those that pass, the one with the most events, "
            "then of the earliest session and visit",
        ]


EXAMPLE_VISIT_RULE = ExampleVisitRule()
"""The rule Figure 6a draws by."""


#: The columns of the content cohort rows :func:`visit_events` reads.
_COHORT_COLUMNS = (
    cc.UNIT, cc.VISIT, cc.KIND, cc.ARM, cc.RESPONSE, cc.EVENT_START, cc.EVENT_END,
    cc.ARRIVAL, cc.LEAVING,
)  # fmt: skip


def visit_events(cohorts: Iterable[Mapping[tuple, pd.DataFrame]]) -> pd.DataFrame:
    """One row per event of the content cohort rows ``cohorts`` (each a
    mapping of session key, ``(animal, date, epoch)``, to its rows, as a
    stored cohort holds them; one per kind), in the order of their sessions,
    visits and starts.

    Returns
    -------
    pd.DataFrame
        ``animal``, ``session_date``, ``epoch``, ``visit`` (the well visit),
        ``event_id``, ``kind``, ``start`` and ``end`` (s, the session's
        clock), ``arrival`` and ``visit_end`` (s: the visit's first poke-in
        and end, from the event's time since arrival and until the end), and
        :data:`SHARES` (the event's share of content on each arm,
        ``content_cohort.RESPONSE``).

    Raises
    ------
    ValueError
        If an event has not one row on each of the nine arms, or its rows
        hold two kinds.
    """
    keys, parts = [], []
    for cohort in cohorts:
        for key, rows in cohort.items():
            parts.append(rows[list(_COHORT_COLUMNS)].assign(part=len(keys)))
            keys.append(key)
    rows = pd.concat(parts, ignore_index=True)
    event = ["part", cc.UNIT]
    shares = rows.pivot(index=event, columns=cc.ARM, values=cc.RESPONSE)
    shares = shares.reindex(columns=list(ALL_ARMS))
    no_arm = {*rows.loc[~rows[cc.ARM].isin(ALL_ARMS), "part"]}
    no_arm |= {*shares.index[shares.isna().any(axis=1)].get_level_values("part")}
    if no_arm:
        raise ValueError(f"{keys[min(no_arm)]}: an event has not one row on each arm")
    two_kinds = rows.groupby(event)[cc.KIND].nunique() != 1
    if two_kinds.any():
        part = min(two_kinds.index[two_kinds].get_level_values("part"))
        raise ValueError(f"{keys[part]}: an event's rows hold two kinds")
    first = rows.drop_duplicates(event)
    start = first[cc.EVENT_START].to_numpy(float)
    sessions = pd.DataFrame(keys, columns=list(SESSION_COLUMNS), dtype=object)
    events = pd.DataFrame(
        {
            **{k: sessions[k].to_numpy()[first["part"]] for k in SESSION_COLUMNS},
            "visit": first[cc.VISIT].to_numpy(),
            "event_id": first[cc.UNIT].to_numpy(),
            "kind": first[cc.KIND].to_numpy(),
            "start": start,
            "end": first[cc.EVENT_END].to_numpy(float),
            "arrival": start - first[cc.ARRIVAL].to_numpy(float),
            "visit_end": start + first[cc.LEAVING].to_numpy(float),
        }
    )
    index = pd.MultiIndex.from_frame(first[event])
    events[list(SHARES)] = shares.loc[index].to_numpy(float)
    return events.sort_values([*VISIT_KEY, "start"], kind="stable").reset_index(
        drop=True
    )


#: :func:`visit_criteria`' columns that say whether a visit passes the rule's
#: criteria a to d, in order.
CRITERIA = ("events", "bursts", "no_swr_repeat", "swr_avoid")


def visit_criteria(
    events: pd.DataFrame, rule: ExampleVisitRule = EXAMPLE_VISIT_RULE
) -> pd.DataFrame:
    """The rule's criteria a to d, read from the events alone, for every
    visit of :func:`visit_events`' rows.

    An event's previous event of its kind is the most recent earlier event
    of that kind in the visit; two events' overlap is the sum over the arms
    of the product of their shares of content. The previous event is found
    among the visit's events in the content cohort, the events the panel
    draws, so that a repeat the rule counts is one the reader can see; the
    content model's stored previous event (``prev_self_arm``) also counts
    events left out of the cohort as not at risk.

    Returns
    -------
    pd.DataFrame
        One row per visit, in the order of :data:`VISIT_KEY`: its key,
        ``n_events``, ``n_swr``, ``n_no_swr``, ``n_short_gaps`` (gaps from
        an event's end to the next's start of at most ``rule.short_gap_s``),
        ``n_repeat_pairs`` (No SWR events after an earlier No SWR event),
        ``n_repeats`` (those that overlap it by at least
        ``rule.repeat_overlap``), ``n_avoid_pairs`` (SWR events after an
        earlier SWR event), ``n_avoids`` (those that overlap it by less than
        ``rule.avoid_overlap``), and :data:`CRITERIA`, whether it passes a
        to d.
    """
    events = events.sort_values([*VISIT_KEY, "start"], kind="stable")
    by_visit = events.groupby(list(VISIT_KEY), sort=True)
    visit = by_visit.ngroup().to_numpy()
    n_visits = int(visit.max()) + 1 if len(visit) else 0
    kind = events["kind"].to_numpy()
    shares = events[list(SHARES)].to_numpy(float)
    # the previous event of the same kind in the visit, and the two overlaps
    previous = (
        events.assign(row=np.arange(len(events)))
        .groupby([*VISIT_KEY, "kind"], sort=False)["row"]
        .shift()
        .to_numpy()
    )
    paired = ~np.isnan(previous)
    overlap = np.full(len(events), np.nan)
    overlap[paired] = np.einsum(
        "ij,ij->i", shares[paired], shares[previous[paired].astype(int)]
    )
    gap = events["start"].to_numpy()[1:] - events["end"].to_numpy()[:-1]
    short = np.r_[False, (visit[1:] == visit[:-1]) & (gap <= rule.short_gap_s)]
    repeat = paired & (kind == "No SWR")
    avoid = paired & (kind == "SWR")

    def count(rows: np.ndarray) -> np.ndarray:
        return np.bincount(visit[rows], minlength=n_visits)

    table = by_visit.size().reset_index(name="n_events")
    table["n_swr"] = count(kind == "SWR")
    table["n_no_swr"] = count(kind == "No SWR")
    table["n_short_gaps"] = count(short)
    table["n_repeat_pairs"] = count(repeat)
    table["n_repeats"] = count(repeat & (overlap >= rule.repeat_overlap))
    table["n_avoid_pairs"] = count(avoid)
    table["n_avoids"] = count(avoid & (overlap < rule.avoid_overlap))
    events_ok, bursts, repeats, avoids = CRITERIA
    table[events_ok] = (
        table["n_events"].between(rule.min_events, rule.max_events)
        & (table["n_swr"] >= rule.min_each_kind)
        & (table["n_no_swr"] >= rule.min_each_kind)
    )
    table[bursts] = table["n_short_gaps"] >= rule.min_short_gaps
    table[repeats] = (table["n_repeats"] >= rule.min_repeats) & (
        table["n_repeats"] >= rule.min_repeat_share * table["n_repeat_pairs"]
    )
    table[avoids] = (table["n_avoid_pairs"] >= rule.min_avoid_pairs) & (
        table["n_avoids"] >= rule.min_avoid_share * table["n_avoid_pairs"]
    )
    return table


def visit_record(events: pd.DataFrame) -> dict:
    """A visit and its events (:func:`visit_events`' rows of one visit, in
    order), for the figure's record."""
    first = events.iloc[0]
    return {
        **{k: str(first[k]) for k in SESSION_COLUMNS},
        "visit": int(first["visit"]),
        "event_ids": [int(e) for e in events["event_id"]],
        "kinds": list(events["kind"]),
    }


@dataclass(frozen=True)
class VisitDecode:
    """The decode over a visit's events: ``time`` (s, shape ``(n_time,)``),
    the place bins' ``places`` on the track seen from above (``(n_bins,
    2)``, NaN for a bin in a gap between arms), ``probability`` (``(n_time,
    n_bins)``, the posterior summed over the states with a position, NaN off
    the track), the session's track (``track_graph``, its arms
    ``edge_order``), the fitted decode ``environment`` (its place bins and
    their distances along the track graph), and the ``animal``'s position (a
    time-indexed frame: its linearized position and its projected x and y
    on the track seen from above; None until it is read,
    :func:`read_animal`)."""

    time: np.ndarray
    places: np.ndarray
    probability: np.ndarray
    track_graph: nx.Graph
    edge_order: Sequence
    environment: Any
    animal: pd.DataFrame | None = None


def event_clarity(
    probability: np.ndarray, distance: np.ndarray, clarity_cm: float
) -> float:
    """How clearly an event's decode names a place: over its time bins, the
    summed probability within ``clarity_cm``, along the track graph, of each
    bin's most likely position, over the summed probability (a ratio of sums
    over the bins; NaN probability counts as 0).

    Parameters
    ----------
    probability : np.ndarray, shape (n_time, n_interior_bins)
        The event's time bins' probability over the track's interior place
        bins.
    distance : np.ndarray, shape (n_interior_bins, n_interior_bins)
        The distance (cm) along the track graph between every two interior
        bins (``encoding_model.interior_bin_distances_cm``).
    clarity_cm : float
        How far (cm) from a bin's most likely position its probability
        counts.

    Returns
    -------
    float
        Between 0 and 1; NaN when the bins hold no probability, which does
        not pass criterion e (:func:`choose_example_visit`).
    """
    p = np.nan_to_num(np.asarray(probability, dtype=float))
    near = np.asarray(distance)[p.argmax(axis=1)] <= clarity_cm
    total = p.sum()
    return float((p * near).sum() / total) if total > 0 else np.nan


def event_near_animal(mean: np.ndarray, distance: np.ndarray, near_cm: float) -> float:
    """How much of an event's decode lies at the animal: of its probability
    on the track (:func:`track_probability`), the share within ``near_cm`` of
    the animal's position, along the track graph.

    Parameters
    ----------
    mean : np.ndarray, shape (n_interior_bins,)
        The event's probability on each interior place bin.
    distance : np.ndarray, shape (n_interior_bins,)
        The distance (cm) along the track graph from the animal's position to
        each interior bin (the environment's
        ``get_distances_to_interior_bins``; NaN off the track).
    near_cm : float

    Returns
    -------
    float
        Between 0 and 1; NaN with no distance from the animal or no
        probability on the track, which does not pass criterion f
        (:func:`choose_example_visit`).
    """
    total = mean.sum()
    if not (total > 0 and np.isfinite(distance).all()):
        return np.nan
    return float(mean[distance <= near_cm].sum() / total)


def _event_bins(decode: VisitDecode, start: float, end: float) -> np.ndarray:
    """Which of the decode's time bins lie in an event, from its start to
    its end, both included, shape ``(n_time,)``."""
    return (decode.time >= start) & (decode.time <= end)


def track_probability(decode: VisitDecode, start: float, end: float) -> np.ndarray:
    """An event's decoded probability on the track, the quantity its track
    draws: the probability averaged in double precision over the event's
    time bins, from its start to its end (both included; NaN counts as 0;
    the stored posterior is single precision), and 0 at a place bin
    with no place on the track, shape ``(n_bins,)``."""
    inside = _event_bins(decode, start, end)
    mean = np.nan_to_num(decode.probability[inside].astype(float)).mean(axis=0)
    return np.where(np.isfinite(decode.places).all(axis=1), mean, 0.0)


#: The decode frame's columns of the animal's position :func:`read_animal`
#: copies: its linearized position (criterion f) and its place on the track
#: seen from above (the drawn dot).
ANIMAL_COLUMNS = ("linear_position", "projected_x_position", "projected_y_position")


def _animal_place(decode: VisitDecode, start: float, end: float) -> np.ndarray:
    """The animal's place on the track seen from above during an event: the
    median of its projected x and of its projected y from the event's start
    to its end, shape ``(2,)``; NaN with no position."""
    return (
        decode.animal.loc[start:end, list(ANIMAL_COLUMNS[1:])].median().to_numpy(float)
    )


def _interior(decode: VisitDecode) -> np.ndarray:
    """Which place bins are inside the track, shape ``(n_bins,)``: the
    environment's ``is_track_interior_``, the order of its distances."""
    return np.asarray(decode.environment.is_track_interior_).ravel()


def clarity_of(
    decode: VisitDecode, start: float, end: float, clarity_cm: float
) -> float:
    """An event's :func:`event_clarity` over the decode's time bins from its
    start to its end (both included, the bins its track draws), on the
    environment's interior bins and their distances along the track graph
    (``encoding_model.interior_bin_distances_cm``)."""
    inside = _event_bins(decode, start, end)
    return event_clarity(
        decode.probability[inside][:, _interior(decode)],
        interior_bin_distances_cm(decode.environment),
        clarity_cm,
    )


def near_animal_of(
    decode: VisitDecode, start: float, end: float, near_cm: float
) -> float:
    """An event's :func:`event_near_animal`: of its probability on the track
    (:func:`track_probability`), the share within ``near_cm`` of the
    animal's position during it (the median of its linearized position from
    the event's start to its end) along the track graph, by the
    environment's ``get_distances_to_interior_bins`` (from the place bin of
    the position; a position past a well's end or in a gap between arms is
    taken to the nearest interior bin). NaN with no position."""
    animal = decode.animal.loc[start:end, ANIMAL_COLUMNS[0]].median()
    if not np.isfinite(animal):
        return np.nan
    distance = decode.environment.get_distances_to_interior_bins(np.array([[animal]]))
    return event_near_animal(
        track_probability(decode, start, end)[_interior(decode)],
        np.asarray(distance, dtype=float)[0],
        near_cm,
    )


def per_event(
    events: pd.DataFrame,
    decode: VisitDecode,
    measure: Callable[[VisitDecode, float, float], float],
) -> np.ndarray:
    """``measure(decode, start, end)`` of each of a visit's ``events``, in
    their order, shape ``(n_events,)``."""
    return np.array(
        [
            measure(decode, start, end)
            for start, end in zip(events["start"], events["end"], strict=True)
        ]
    )


def visit_is_whole(events: pd.DataFrame, table_rows: pd.DataFrame) -> bool:
    """Criterion g: the panel draws every event of the visit. The cohort's
    events of the visit (``events``, :func:`visit_events`' rows) are those of
    the event table (``table_rows``: its rows of the visit's session whose
    ``well_visit_id`` is the visit, with ``event_id`` and ``event_end_s``),
    the same ``event_id``s, and every event ends by the visit's end
    (``visit_end``, its final poke-out). The content cohort leaves out the
    events the rate design does not count (an event at a stop's start, in an
    analysis exclusion, away from the well, after the cap on the time since
    arrival), and the strip ends at the visit's end."""
    same = {int(e) for e in events["event_id"]} == {
        int(e) for e in table_rows["event_id"]
    }
    visit_end = float(events["visit_end"].iloc[0])
    return same and bool((table_rows["event_end_s"].to_numpy(float) <= visit_end).all())


def _every_finite(values: np.ndarray, within: np.ndarray) -> bool:
    """Whether every one of an event's ``values`` is finite and within its
    threshold (``within``, the comparison): a non-finite value fails."""
    return bool((np.isfinite(values) & within).all())


def choose_example_visit(
    events: pd.DataFrame,
    decode_of: Callable[[pd.DataFrame], VisitDecode],
    animal_of: Callable[[pd.DataFrame], pd.DataFrame],
    rows_of: Callable[[pd.DataFrame], pd.DataFrame],
    rule: ExampleVisitRule = EXAMPLE_VISIT_RULE,
) -> tuple[pd.DataFrame, VisitDecode, dict]:
    """The visit Figure 6a draws (its events, :func:`visit_events`' rows),
    its decode, and a record of the choice: of the visits that pass
    ``rule``'s criteria a to d (:func:`visit_criteria`), those whose every
    event is clear (e, :func:`clarity_of`), decoded away from the animal
    (f, :func:`near_animal_of`) and drawn (g, the visit whole,
    :func:`visit_is_whole`), the one with the most events, then of the
    earliest session and visit. An event whose clarity or share near the
    animal is not finite (no decoded probability on the track, no distance
    from the animal) does not pass e or f. The record holds the rule, the
    number of visits after each criterion, and the visit with its counts,
    its events' clarity and share near the animal.

    ``decode_of`` gives a visit's decode from its events, ``animal_of`` the
    animal's place over them (:class:`VisitDecodeReader` and its
    :meth:`~VisitDecodeReader.animal` for the figure), and ``rows_of`` the
    event table's rows of the visit (:func:`read_visit_rows`); ``decode_of``
    is called only for the visits that pass a to d, ``animal_of`` only for
    those that pass e and ``rows_of`` only for those that pass f, once each,
    in their sessions' order, so that a reader can keep one epoch's files
    open at a time and read a decode frame only for criterion f.

    Raises
    ------
    ValueError
        If no visit passes, with the rule.
    """
    table = visit_criteria(events, rule)
    passing = np.ones(len(table), dtype=bool)
    counts = {"n_visits": len(table)}
    for letter, name in zip("abcd", CRITERIA, strict=True):
        passing &= table[name].to_numpy()
        counts[f"n_after_{letter}"] = int(passing.sum())
    groups = events.groupby(list(VISIT_KEY))
    candidates = {}
    for i in table.index[passing]:
        visit = groups.get_group(tuple(table.loc[i, list(VISIT_KEY)])).sort_values(
            "start", kind="stable"
        )
        decode = decode_of(visit)
        clarity = per_event(
            visit, decode, partial(clarity_of, clarity_cm=rule.clarity_cm)
        )
        near = None
        if _every_finite(clarity, clarity >= rule.min_clarity):
            decode = replace(decode, animal=animal_of(visit))
            near = per_event(
                visit, decode, partial(near_animal_of, near_cm=rule.near_animal_cm)
            )
        candidates[i] = {
            "visit": visit, "decode": decode, "clarity": clarity, "near_animal": near
        }  # fmt: skip
    clear = [i for i, c in candidates.items() if c["near_animal"] is not None]
    away = []
    for i in clear:
        near = candidates[i]["near_animal"]
        if _every_finite(near, near <= rule.max_near_animal):
            away.append(i)
    whole = [
        i
        for i in away
        if visit_is_whole(candidates[i]["visit"], rows_of(candidates[i]["visit"]))
    ]
    counts |= {"n_after_e": len(clear), "n_after_f": len(away), "n_after_g": len(whole)}
    if not whole:
        raise ValueError("no visit meets the rule: " + "; ".join(rule.criteria()))
    best = (
        table.loc[whole]
        .sort_values(
            ["n_events", *SESSION_COLUMNS[1:], "visit", "animal"],
            ascending=[False, True, True, True, True],
            kind="stable",
        )
        .index[0]
    )
    chosen = candidates[best]
    columns = [
        "n_short_gaps",
        "n_repeats",
        "n_repeat_pairs",
        "n_avoids",
        "n_avoid_pairs",
    ]
    record = {
        "rule": rule.criteria(),
        **counts,
        "visit": {
            **visit_record(chosen["visit"]),
            **{c: int(table.loc[best, c]) for c in columns},
            **{
                name: [round(float(v), 4) for v in chosen[key]]
                for name, key in (
                    ("event_clarity", "clarity"),
                    ("near_animal", "near_animal"),
                )
            },
        },
    }
    return chosen["visit"], chosen["decode"], record


def _decode_files(events: pd.DataFrame):
    """The decode files of the epoch of a visit's ``events``
    (``covariate_stretch.decode_files``)."""
    from continuum_swr_replay.visualization.covariate_stretch import decode_files

    first = events.iloc[0]
    return decode_files(*(str(first[k]) for k in SESSION_COLUMNS))


def _window(events: pd.DataFrame) -> tuple[float, float]:
    """The time (s) a visit's decode covers: from its first event's start
    to its last event's end."""
    return float(events["start"].min()), float(events["end"].max())


class VisitDecodeReader:
    """Reads visits' decodes (:meth:`__call__`, ``choose_example_visit``'
    ``decode_of``) and the animal's places (:meth:`animal`, its
    ``animal_of``), one epoch's environment and ``results.nc`` open at a
    time and its decode frame (0.3 to 0.5 GB) read only when the animal's
    places are asked for, and names every file it read (:attr:`read`)."""

    def __init__(self) -> None:
        self._results_path: Path | None = None
        self._environment = None
        self._results = None
        self._frame: pd.DataFrame | None = None
        self.read: list[str] = []

    def _open(self, events: pd.DataFrame):
        """The epoch's decode files, its environment and ``results.nc``
        opened when it is not the open one."""
        from continuum_swr_replay.decoding.results import open_results

        files = _decode_files(events)
        if self._results_path != files.results:
            self.close()
            self._results_path = files.results
            self._environment = pd.read_pickle(files.environment)
            self._results = open_results(files.results)
            self.read += [files.results.name, files.environment.name]
        return files

    def __call__(self, events: pd.DataFrame) -> VisitDecode:
        """The decode of a visit's ``events`` (:func:`read_visit_decode`)."""
        self._open(events)
        return read_visit_decode(events, self._environment, self._results)

    def animal(self, events: pd.DataFrame) -> pd.DataFrame:
        """The animal's place over a visit's ``events`` (:func:`read_animal`),
        from the epoch's decode frame (read through the SWR source,
        ``read_dot_with_swr_source``)."""
        from continuum_swr_replay.analysis.event_definition.analyzed_time import (
            read_dot_with_swr_source,
        )

        files = self._open(events)
        if self._frame is None:
            self._frame = read_dot_with_swr_source(files.data_over_time)
            self.read.append(files.data_over_time.name)
        return read_animal(events, self._frame)

    def close(self) -> None:
        """Close the open ``results.nc`` and let the epoch's files go."""
        if self._results is not None:
            self._results.close()
        self._results_path = self._environment = self._results = self._frame = None


def bin_places(environment) -> np.ndarray:
    """Each place bin's place on the track seen from above, from the decode
    ``environment``'s ``place_bin_centers_nodes_df_``, shape ``(n_bins, 2)``:
    NaN for a bin in a gap between arms (``edge_id`` -1)."""
    nodes = environment.place_bin_centers_nodes_df_
    places = nodes[["x_position", "y_position"]].to_numpy(float)
    places[nodes["edge_id"].to_numpy() < 0] = np.nan
    return places


def read_visit_decode(events: pd.DataFrame, environment, results) -> VisitDecode:
    """The decode over a visit's ``events``: the posterior of ``results`` (an
    open ``results.nc``; ``acausal_posterior`` summed over Local and the two
    non-local states, ``example_event_panels.summed_posterior``) from the
    visit's first event's start to its last event's end, the place bins,
    their places (:func:`bin_places`) and the track of the decode
    ``environment``; the animal's place is read apart (:func:`read_animal`)."""
    from continuum_swr_replay.visualization.example_event_panels import (
        posterior_window,
    )

    time, _, probability = posterior_window(results, environment, *_window(events))
    return VisitDecode(
        time=time,
        places=bin_places(environment),
        probability=probability,
        track_graph=environment.track_graph,
        edge_order=environment.edge_order,
        environment=environment,
    )


def read_animal(events: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """The animal's position (:data:`ANIMAL_COLUMNS`: its linearized position
    and its projected place on the track) in an epoch's decode ``frame`` from
    a visit's first event's start to its last event's end, copied, so that
    the frame is not kept."""
    lo, hi = _window(events)
    return frame.loc[lo:hi, list(ANIMAL_COLUMNS)].copy()


def decode_inputs(events: pd.DataFrame) -> tuple[list[Path], dict]:
    """The files whose content the drawing of a visit's ``events`` shows (its epoch's decode
    frame and environment, the figure's hashed inputs), and a record naming
    ``results.nc`` (not hashed: several gigabytes) and the window read."""
    from continuum_swr_replay.visualization.example_event_panels import (
        POSTERIOR_RECORD,
    )

    files = _decode_files(events)
    record = {
        "decode_results": {"path": files.results.name},
        "window_s": list(_window(events)),
        "posterior": POSTERIOR_RECORD,
    }
    return [files.data_over_time, files.environment], record


def read_visit_rows(events: pd.DataFrame, table: Path) -> pd.DataFrame:
    """The canonical event table's rows (``table``, read through
    ``analyzed_time.read_swr_table``) of a visit's session whose
    ``well_visit_id`` is the visit (``events``, :func:`visit_events`' rows):
    their ``event_id`` and ``event_end_s``, for criterion g
    (:func:`visit_is_whole`)."""
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_swr_table,
    )

    first = events.iloc[0]
    rows = read_swr_table(
        table,
        columns=["session_date", "event_id", "event_end_s"],
        filters=[
            ("animal", "==", str(first["animal"])),
            ("epoch", "==", str(first["epoch"])),
            ("well_visit_id", "==", int(first["visit"])),
        ],
    )
    return rows[rows["session_date"].astype(str) == str(first["session_date"])]


def read_example_visit(
    run_dir: Path, rule: ExampleVisitRule = EXAMPLE_VISIT_RULE
) -> tuple[pd.DataFrame, VisitDecode, list[Path], dict]:
    """Figure 6a's visit and its decode: the visit chosen by ``rule``
    (:func:`choose_example_visit`, the decodes read by a
    :class:`VisitDecodeReader`, criterion g from the canonical event table,
    :func:`read_visit_rows`) among the content series run ``run_dir``'s
    cohort rows of every animal and both kinds; the files read whole (the
    cohort files, the event table, then the visit's decode frame and
    environment, :func:`decode_inputs`); and the record of the choice, of
    the decode drawn and of the decode files criteria e and f read (named,
    not hashed).

    Raises
    ------
    ValueError
        If the event table was built under other rules than the code's
        (``cohort_selection.table_staleness``), or as
        :func:`choose_example_visit`.
    """
    from continuum_swr_replay import paths
    from continuum_swr_replay.analysis.event_definition.cohort_selection import (
        table_staleness,
    )
    from continuum_swr_replay.analysis.replay_models.content.family import (
        read_content_cohort,
    )
    from continuum_swr_replay.analysis.replay_models.series_runner import RATE_KINDS
    from continuum_swr_replay.runs.series_pieces import cohort_path
    from continuum_swr_replay.visualization.covariate_stretch import cohort_animals

    files = [
        cohort_path(run_dir, a, k) for a in cohort_animals(run_dir) for k in RATE_KINDS
    ]
    table = paths.table_path("event_table")
    stale = table_staleness(table)
    if stale is not None:
        raise ValueError(stale)
    events = visit_events(read_content_cohort(f)["cohort"] for f in files)
    reader = VisitDecodeReader()
    try:
        visit, decode, record = choose_example_visit(
            events, reader, reader.animal, partial(read_visit_rows, table=table), rule
        )
    finally:
        reader.close()
    read, decode_record = decode_inputs(visit)
    record |= {"decode": decode_record, "decode_read": reader.read}
    return visit, decode, [*files, table, *read], record


#: The decode's color map and its upper limit: an event's probability,
#: averaged over its time bins, spreads over more place bins than one time
#: bin's (Figure 2a's limit is 0.1).
POSTERIOR_CMAP, POSTERIOR_VMAX = "bone_r", 0.05
#: The least averaged probability of a place bin that is drawn.
PROBABILITY_FLOOR = 0.004
#: The track's color, under the decode, and the strip's ground.
TRACK_COLOR, STRIP_COLOR = "#e6e6e6", "0.95"
#: The area (pt^2) of a place bin's dot: wider than the bin (a bin of a few
#: cm is under a point long at a track's size), and the size (pt) of the
#: animal's dot.
BIN_DOT_PT2, ANIMAL_DOT_PT = 11.0, 2.6

#: The band's parts, top to bottom (in): the time axis's tick labels, the
#: strip, the leaders from each event to its track, the tracks (square at
#: most).
TICKS_IN, STRIP_IN, LEAD_IN, TRACK_IN = 0.14, 0.07, 0.17, 0.56
VISIT_ROW_IN = TICKS_IN + STRIP_IN + LEAD_IN + TRACK_IN
"""The band's height (in): the axes height the figure gives it."""
#: The least room (in) between two tracks.
TRACK_GAP_IN = 0.04
#: The kind's bar above a track: its width and height (in).
BAR_W_IN, BAR_H_IN = 0.22, 0.022
#: How far (in) the axis name, the color key and the animal's dot's name
#: reach left of the band's axes, into the figure's left margin
#: (``series_figure_standards.LEFT_IN``).
MARGIN_IN = 0.56


def _inches(ax: Axes) -> tuple[float, float]:
    """The size (in) of ``ax``."""
    box = ax.get_position()
    width, height = ax.figure.get_size_inches()
    return box.width * width, box.height * height


def _inset(ax: Axes, x: float, top: float, w: float, h: float) -> Axes:
    """An inset of ``ax`` at ``x`` (in from its left), ``top`` (in from its
    top), ``w`` by ``h`` (in)."""
    width, height = _inches(ax)
    return ax.inset_axes([x / width, 1 - (top + h) / height, w / width, h / height])


def _at(ax: Axes, x, top) -> tuple:
    """The axes fraction of points ``x`` (in from ``ax``'s left), ``top``
    (in from its top)."""
    width, height = _inches(ax)
    return np.divide(x, width), 1 - np.divide(top, height)


def draw_event_on_track(ax: Axes, event, decode: VisitDecode) -> None:
    """One event's decode on the track seen from above: the track's arms in
    light gray; each place bin whose probability, averaged over the event's
    time bins (:func:`track_probability`), is at least
    :data:`PROBABILITY_FLOOR` a dot at its place (a bin in a gap between
    arms has none), colored by that probability (:data:`POSTERIOR_CMAP`, 0
    to :data:`POSTERIOR_VMAX`), the likeliest drawn last (gid
    ``"decode"``); the animal's median place over the event, a magenta dot
    (gid ``"animal"``)."""
    graph = decode.track_graph
    arms = np.array(
        [[graph.nodes[u]["pos"], graph.nodes[v]["pos"]] for u, v in decode.edge_order],
        dtype=float,
    )
    ax.add_collection(
        LineCollection(
            arms, colors=TRACK_COLOR, linewidths=1.5, capstyle="round", gid="track"
        )
    )
    mean = track_probability(decode, event.start, event.end)
    keep = np.isfinite(decode.places).all(axis=1) & (mean >= PROBABILITY_FLOOR)
    order = np.flatnonzero(keep)[np.argsort(mean[keep], kind="stable")]
    norm = Normalize(0, POSTERIOR_VMAX, clip=True)
    ax.scatter(
        decode.places[order, 0], decode.places[order, 1], s=BIN_DOT_PT2,
        c=plt.get_cmap(POSTERIOR_CMAP)(norm(mean[order])), lw=0, zorder=3,
        gid="decode",
    )  # fmt: skip
    animal = _animal_place(decode, event.start, event.end)
    if np.isfinite(animal).all():
        ax.plot(
            *animal, "o", color=ANIMAL_POS_COLOR, ms=ANIMAL_DOT_PT, mew=0, zorder=5,
            gid="animal",
        )  # fmt: skip
    ends = arms.reshape(-1, 2)
    pad = 0.07 * np.ptp(ends, axis=0).max()
    ax.set_xlim(ends[:, 0].min() - pad, ends[:, 0].max() + pad)
    ax.set_ylim(ends[:, 1].min() - pad, ends[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def _draw_strip(ax: Axes, events: pd.DataFrame) -> None:
    """The strip over the whole visit, a light ground (gid ``"visit"``, a
    patch, so that a transparent save keeps it): every event a block from
    its start to its end in its kind's color (gid ``"<kind> event"``), the
    time since arrival's axis above, named in the margin left of it."""
    arrival = float(events["arrival"].iloc[0])
    end = float(events["visit_end"].iloc[0]) - arrival
    ax.axvspan(0, end, color=STRIP_COLOR, lw=0, zorder=0, gid="visit")
    for event in events.itertuples(index=False):
        ax.axvspan(
            event.start - arrival, event.end - arrival, color=COLORS[event.kind],
            lw=0.4, gid=f"{event.kind} event",
        )  # fmt: skip
    ax.set_xlim(0, end)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines[["left", "right", "bottom"]].set_visible(False)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", labelsize=SMALL_SIZE, length=2, pad=1)
    ax.grid(False)
    ax.text(
        -0.05 / _inches(ax)[0], 0.5, "Time since\narrival (s)",
        transform=ax.transAxes, ha="right", va="center", fontsize=SMALL_SIZE,
        linespacing=0.95, gid="time axis name",
    )  # fmt: skip


def draw_example_visit(
    ax: Axes, events: pd.DataFrame, decode: VisitDecode
) -> list[Axes]:
    """Figure 6a, drawn in insets of ``ax`` (whose own frame is hidden; its
    height :data:`VISIT_ROW_IN`): the strip over the visit, and under it one
    track per event of the visit (:func:`draw_event_on_track`), evenly
    spaced over the row in the events' order, each with a bar in its kind's
    color above it (gid ``"<kind> bar"``) and a leader in that color from
    the event's block on the strip (gid ``"<kind> leader"``); the decode's
    color key (gid ``"probability key"``) and the animal's dot's name in the
    figure's margin left of ``ax``.

    Returns
    -------
    list of Axes
        The strip, then the tracks.
    """
    ax.axis("off")
    width, height = _inches(ax)
    strip = _inset(ax, 0.0, TICKS_IN, width, STRIP_IN)
    _draw_strip(strip, events)
    arrival = float(events["arrival"].iloc[0])
    duration = float(events["visit_end"].iloc[0]) - arrival
    pitch = width / len(events)
    size = min(TRACK_IN, pitch - TRACK_GAP_IN)
    strip_bottom = TICKS_IN + STRIP_IN
    top = strip_bottom + LEAD_IN
    tracks = []
    for k, event in enumerate(events.itertuples(index=False)):
        center = (k + 0.5) * pitch
        track = _inset(ax, center - size / 2, top, size, size)
        draw_event_on_track(track, event, decode)
        tracks.append(track)
        color = COLORS[event.kind]
        block = ((event.start + event.end) / 2 - arrival) / duration * width
        ax.plot(
            *_at(
                ax, [block, block, center, center],
                [strip_bottom, strip_bottom + 0.04, top - 0.035, top],
            ),
            transform=ax.transAxes, color=color, lw=0.5, clip_on=False,
            solid_joinstyle="round", gid=f"{event.kind} leader",
        )  # fmt: skip
        ax.add_patch(
            Rectangle(
                _at(ax, center - BAR_W_IN / 2, top), BAR_W_IN / width,
                BAR_H_IN / height, transform=ax.transAxes, color=color, lw=0,
                clip_on=False, gid=f"{event.kind} bar",
            )
        )  # fmt: skip
    _draw_key(ax, top)
    return [strip, *tracks]


def _draw_key(ax: Axes, top: float) -> None:
    """The decode's color key and the animal's dot's name in the figure's
    margin left of ``ax``, beside the tracks (whose top is ``top`` in from
    ``ax``'s top)."""
    key = _inset(ax, -MARGIN_IN, top + 0.255, MARGIN_IN - 0.22, 0.045)
    key.imshow(
        np.linspace(0, 1, 64)[None, :], aspect="auto", cmap=POSTERIOR_CMAP,
        extent=(0, POSTERIOR_VMAX, 0, 1),
    )  # fmt: skip
    key.set_yticks([])
    key.set_xticks([0, POSTERIOR_VMAX], ["0", f"≥{POSTERIOR_VMAX:g}"])
    key.tick_params(axis="x", labelsize=SMALL_SIZE, length=1.5, pad=1)
    for spine in key.spines.values():
        spine.set_linewidth(0.5)
    key.set_title(
        "Decoded\nprobability", fontsize=SMALL_SIZE, pad=2, linespacing=0.95,
        loc="left",
    )  # fmt: skip
    key.set_gid("probability key")
    y = top + 0.52
    ax.plot(
        *_at(ax, -MARGIN_IN + 0.03, y), "o", transform=ax.transAxes,
        color=ANIMAL_POS_COLOR, ms=ANIMAL_DOT_PT, mew=0, clip_on=False,
        gid="animal key",
    )  # fmt: skip
    ax.text(
        *_at(ax, -MARGIN_IN + 0.08, y), "animal", transform=ax.transAxes,
        fontsize=SMALL_SIZE, va="center", ha="left", gid="animal name",
    )  # fmt: skip
