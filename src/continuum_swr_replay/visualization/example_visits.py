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
   the track (:func:`track_positions`) as a dot wider than the bin, with the
   animal's position as a magenta dot, a bar in the event's kind's color above
   the track and a thin leader in that color from the event's block on the
   strip;
3. in the figure's margin left of the tracks, the decode's color key and the
   magenta dot's name.

The visit is chosen by a stated rule (:class:`ExampleVisitRule`,
:func:`choose_example_visits`) among the content series run's cohort rows of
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
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.rate_covariate_diagram import arm_ranges
from continuum_swr_replay.visualization.simulated_run_panels import ANIMAL_POS_COLOR

__all__ = [
    "CRITERIA",
    "EXAMPLE_VISIT_RULE",
    "SHARES",
    "VISIT_ROW_IN",
    "ExampleVisit",
    "ExampleVisitRule",
    "VisitDecode",
    "VisitDecodeReader",
    "choose_example_visits",
    "decode_inputs",
    "draw_example_visit",
    "draw_event_on_track",
    "event_clarity",
    "event_near_animal",
    "read_example_visits",
    "read_visit_decode",
    "track_positions",
    "visit_clarity",
    "visit_criteria",
    "visit_events",
    "visit_near_animal",
]

#: The two kinds.
KINDS: tuple[str, ...] = ("SWR", "No SWR")
#: The nine arms (the track graph's ``edge_id``): leaf arms 0 to 5, each
#: its well's, then the trunk arms 6 to 8.
ARMS: tuple[int, ...] = tuple(range(9))
#: The columns of :func:`visit_events` that hold an event's share of content
#: on each arm.
SHARES: tuple[str, ...] = tuple(f"share_{arm}" for arm in ARMS)
#: The columns that name a visit: its session and its well visit.
VISIT_KEY: tuple[str, ...] = (*SESSION_COLUMNS, "visit")


@dataclass(frozen=True)
class ExampleVisitRule:
    """How the example visit is chosen (:func:`choose_example_visits`): a
    visit that shows what the later panels say, its events clearly decoded
    away from the animal. Every threshold of the rule is here, so that
    changing it is one edit.

    Attributes
    ----------
    min_events, max_visit_events : int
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
        How far (cm, along the linearized track) from a time bin's most
        likely position its probability counts toward the event's clarity
        (:func:`event_clarity`, e).
    min_clarity : float
        The least clarity of every event (e).
    near_animal_cm : float
        How far (cm, on the track seen from above) from the animal's place a
        place bin counts as near it (:func:`event_near_animal`, f).
    max_near_animal : float
        The most of every event's decoded probability near the animal (f).
    n_visits : int
        How many visits are drawn, each of another animal.
    """

    min_events: int = 6
    max_visit_events: int = 12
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
    n_visits: int = 1

    def criteria(self) -> list[str]:
        """The rule in words, for the figure's record."""
        overlap = "the overlap of two events: the sum over arms of the product of their shares of content"
        return [
            f"a: a visit of {self.min_events} to {self.max_visit_events} events, at "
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
            f"within {self.clarity_cm:g} cm, along the linearized track, of each "
            "bin's most likely position",
            "f: every event decoded away from the animal: at most "
            f"{self.max_near_animal:g} of its decoded probability (averaged over its "
            "time bins, over the place bins on the track) within "
            f"{self.near_animal_cm:g} cm of the animal's place, on the track seen "
            "from above",
            "a to d read from the content cohort rows; e and f from the decode, "
            "read for the visits that pass a to d",
            "visits ranked by their number of events (more first), then the "
            "earliest session and visit",
            f"each animal's best visit; the {self.n_visits} best animals in the same "
            "order",
        ]


EXAMPLE_VISIT_RULE = ExampleVisitRule()
"""The rule Figure 6a draws by."""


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
    parts = []
    for cohort in cohorts:
        for key, rows in cohort.items():
            shares = rows.pivot(index=cc.UNIT, columns=cc.ARM, values=cc.RESPONSE)
            if list(shares.columns) != list(ARMS) or shares.isna().any().any():
                raise ValueError(f"{key}: an event has not one row on each arm")
            if (rows.groupby(cc.UNIT)[cc.KIND].nunique() != 1).any():
                raise ValueError(f"{key}: an event's rows hold two kinds")
            first = rows.drop_duplicates(cc.UNIT).set_index(cc.UNIT)
            start = first[cc.EVENT_START].to_numpy(float)
            table = pd.DataFrame(
                {
                    **dict(zip(SESSION_COLUMNS, key, strict=True)),
                    "visit": first[cc.VISIT].to_numpy(),
                    "event_id": first.index.to_numpy(),
                    "kind": first[cc.KIND].to_numpy(),
                    "start": start,
                    "end": first[cc.EVENT_END].to_numpy(float),
                    "arrival": start - first[cc.ARRIVAL].to_numpy(float),
                    "visit_end": start + first[cc.LEAVING].to_numpy(float),
                }
            )
            table[list(SHARES)] = shares.loc[first.index].to_numpy(float)
            parts.append(table)
    events = pd.concat(parts, ignore_index=True)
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
    of the product of their shares of content.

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
    rows = []
    for key, visit in events.groupby(list(VISIT_KEY), sort=True):
        visit = visit.sort_values("start", kind="stable")
        kinds = visit["kind"].to_numpy()
        shares = visit[list(SHARES)].to_numpy(float)
        gap = visit["start"].to_numpy()[1:] - visit["end"].to_numpy()[:-1]
        overlaps: dict[str, list[float]] = {kind: [] for kind in KINDS}
        last: dict[str, int] = {}
        for i, kind in enumerate(kinds):
            if kind in last:
                overlaps[kind].append(float(shares[i] @ shares[last[kind]]))
            last[kind] = i
        repeat, avoid = np.array(overlaps["No SWR"]), np.array(overlaps["SWR"])
        rows.append(
            {
                **dict(zip(VISIT_KEY, key, strict=True)),
                "n_events": len(visit),
                "n_swr": int((kinds == "SWR").sum()),
                "n_no_swr": int((kinds == "No SWR").sum()),
                "n_short_gaps": int((gap <= rule.short_gap_s).sum()),
                "n_repeat_pairs": len(repeat),
                "n_repeats": int((repeat >= rule.repeat_overlap).sum()),
                "n_avoid_pairs": len(avoid),
                "n_avoids": int((avoid < rule.avoid_overlap).sum()),
            }
        )
    table = pd.DataFrame(rows)
    events_ok, bursts, repeats, avoids = CRITERIA
    table[events_ok] = (
        table["n_events"].between(rule.min_events, rule.max_visit_events)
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


@dataclass(frozen=True)
class ExampleVisit:
    """A visit: its events (:func:`visit_events`' rows, in order)."""

    events: pd.DataFrame

    def record(self) -> dict:
        """The visit and its events, for the figure's record."""
        first = self.events.iloc[0]
        return {
            **{k: str(first[k]) for k in SESSION_COLUMNS},
            "visit": int(first["visit"]),
            "event_ids": [int(e) for e in self.events["event_id"]],
            "kinds": list(self.events["kind"]),
        }


@dataclass(frozen=True)
class VisitDecode:
    """The decode over a visit's events: ``time`` (s, shape ``(n_time,)``),
    the place bins' centers ``position`` (cm, ``(n_bins,)``),
    ``probability`` (``(n_time, n_bins)``, the posterior summed over the
    states with a position, NaN off the track), the animal's
    ``linear_position`` (cm, a time-indexed series), and the session's
    track (``track_graph``, with ``edge_order`` and ``edge_spacing`` of the
    linearization)."""

    time: np.ndarray
    position: np.ndarray
    probability: np.ndarray
    linear_position: pd.Series
    track_graph: nx.Graph
    edge_order: Sequence
    edge_spacing: object


def event_clarity(
    probability: np.ndarray, position: np.ndarray, clarity_cm: float
) -> float:
    """How clearly an event's decode names a place: over its time bins, the
    summed probability within ``clarity_cm`` of each bin's most likely
    position, over the summed probability (a ratio of sums over the bins;
    NaN probability, off the track, counts as 0).

    The distance is along the linearized track (``position``), on which the
    arms are laid end to end with gaps between them (the track's
    ``edge_spacing``), so a peak near an arm's end counts the next arm in
    the linear order only beyond the gap: with the decodes' 15 cm gaps and a
    ``clarity_cm`` of 20 cm, at most about 5 cm of it, which may lie
    elsewhere in the room; with a gap of at least ``clarity_cm``, none.

    Parameters
    ----------
    probability : np.ndarray, shape (n_time, n_bins)
        The event's time bins' probability over the place bins.
    position : np.ndarray, shape (n_bins,)
        The place bins' centers (cm, the linearized track).
    clarity_cm : float
        How far (cm) from a bin's most likely position its probability
        counts.

    Returns
    -------
    float
        Between 0 and 1; NaN when the bins hold no probability.
    """
    p = np.nan_to_num(np.asarray(probability, dtype=float))
    position = np.asarray(position, dtype=float)
    peak = position[p.argmax(axis=1)]
    near = np.abs(position[None, :] - peak[:, None]) <= clarity_cm
    total = p.sum()
    return float((p * near).sum() / total) if total > 0 else np.nan


def event_near_animal(
    probability: np.ndarray, places: np.ndarray, animal: np.ndarray, near_cm: float
) -> float:
    """How much of an event's decode lies at the animal: of its probability
    averaged over its time bins (the quantity its track draws; NaN counts as
    0), over the place bins with a place on the track, the share within
    ``near_cm`` of the animal's place, on the track seen from above.

    Parameters
    ----------
    probability : np.ndarray, shape (n_time, n_bins)
        The event's time bins' probability over the place bins.
    places : np.ndarray, shape (n_bins, 2)
        Each place bin's place on the track (:func:`track_positions`; NaN
        for a bin with none).
    animal : np.ndarray, shape (2,)
        The animal's place on the track.
    near_cm : float

    Returns
    -------
    float
        Between 0 and 1; NaN with no animal's place or no probability on
        the track.
    """
    mean = np.nan_to_num(np.asarray(probability, dtype=float)).mean(axis=0)
    on_track = np.isfinite(places).all(axis=1)
    total = mean[on_track].sum()
    if not (total > 0 and np.isfinite(animal).all()):
        return np.nan
    distance = np.hypot(*(places[on_track] - animal).T)
    return float(mean[on_track][distance <= near_cm].sum() / total)


def _event_bins(decode: VisitDecode, start: float, end: float) -> np.ndarray:
    """Which of the decode's time bins lie in an event, from its start to
    its end, both included, shape ``(n_time,)``."""
    return (decode.time >= start) & (decode.time <= end)


def _animal_place(decode: VisitDecode, start: float, end: float) -> np.ndarray:
    """The animal's place on the track during an event: its median linear
    position from the event's start to its end at its nearest place on the
    track (``track_positions``' ``nearest``), shape ``(2,)``; NaN with no
    position."""
    position = decode.linear_position.loc[start:end]
    if not len(position):
        return np.full(2, np.nan)
    (place,), _ = track_positions(
        [float(position.median())], decode.track_graph, decode.edge_order,
        decode.edge_spacing, nearest=True,
    )  # fmt: skip
    return place


def visit_clarity(
    events: pd.DataFrame, decode: VisitDecode, clarity_cm: float
) -> np.ndarray:
    """Each event's :func:`event_clarity` over the decode's time bins from
    its start to its end (both included, the bins its track draws), in the
    order of ``events``, shape ``(n_events,)``."""
    return np.array(
        [
            event_clarity(
                decode.probability[_event_bins(decode, start, end)],
                decode.position,
                clarity_cm,
            )
            for start, end in zip(events["start"], events["end"], strict=True)
        ]
    )


def visit_near_animal(
    events: pd.DataFrame, decode: VisitDecode, near_cm: float
) -> np.ndarray:
    """Each event's :func:`event_near_animal` over the decode's time bins
    from its start to its end, the place bins placed by
    :func:`track_positions` (a bin in a gap between arms has none), in the
    order of ``events``, shape ``(n_events,)``."""
    places, _ = track_positions(
        decode.position, decode.track_graph, decode.edge_order, decode.edge_spacing
    )
    return np.array(
        [
            event_near_animal(
                decode.probability[_event_bins(decode, start, end)],
                places,
                _animal_place(decode, start, end),
                near_cm,
            )
            for start, end in zip(events["start"], events["end"], strict=True)
        ]
    )


def choose_example_visits(
    events: pd.DataFrame,
    decode_of: Callable[[ExampleVisit], VisitDecode],
    rule: ExampleVisitRule = EXAMPLE_VISIT_RULE,
) -> tuple[list[tuple[ExampleVisit, VisitDecode]], dict]:
    """The visits Figure 6a draws, with their decodes, and a record of the
    choice: of the visits that pass ``rule``'s criteria a to d
    (:func:`visit_criteria`), those whose every event is clear
    (:func:`visit_clarity`, e) and decoded away from the animal
    (:func:`visit_near_animal`, f), ranked by their number of events, then
    the earliest session and visit; each animal's best, the
    ``rule.n_visits`` best animals, best first. The record holds the rule,
    the number of visits after each criterion, and the chosen visits with
    their counts, their events' clarity and share near the animal.

    ``decode_of`` gives a visit's decode with the animal's position
    (:class:`VisitDecodeReader` for the figure); it is called only for the
    visits that pass a to d, once each, in their sessions' order, so that a
    reader can keep one epoch's files open at a time.

    Raises
    ------
    ValueError
        If fewer than ``rule.n_visits`` animals have a visit that passes.
    """
    table = visit_criteria(events, rule)
    passing = np.ones(len(table), dtype=bool)
    counts = {"n_visits": len(table)}
    for letter, name in zip("abcd", CRITERIA, strict=True):
        passing &= table[name].to_numpy()
        counts[f"n_after_{letter}"] = int(passing.sum())
    groups = events.groupby(list(VISIT_KEY))
    visits: dict[int, ExampleVisit] = {}
    decodes: dict[int, VisitDecode] = {}
    clarity: dict[int, np.ndarray] = {}
    near: dict[int, np.ndarray] = {}
    for i in table.index[passing]:
        key = tuple(table.loc[i, list(VISIT_KEY)])
        visits[i] = ExampleVisit(
            groups.get_group(key).sort_values("start", kind="stable")
        )
        decodes[i] = decode_of(visits[i])
        clarity[i] = visit_clarity(visits[i].events, decodes[i], rule.clarity_cm)
        near[i] = visit_near_animal(visits[i].events, decodes[i], rule.near_animal_cm)
    clear = [i for i in visits if np.all(clarity[i] >= rule.min_clarity)]
    away = [i for i in clear if np.all(near[i] <= rule.max_near_animal)]
    counts |= {"n_after_e": len(clear), "n_after_f": len(away)}
    ranked = table.loc[away].sort_values(
        ["n_events", *SESSION_COLUMNS[1:], "visit", "animal"],
        ascending=[False, True, True, True, True],
        kind="stable",
    )
    best = ranked.drop_duplicates("animal")
    if len(best) < rule.n_visits:
        raise ValueError(
            f"{len(best)} animals have a visit that meets the rule, fewer than "
            f"{rule.n_visits}: " + "; ".join(rule.criteria())
        )
    chosen = best.index[: rule.n_visits]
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
        "animals_after_f": sorted(table.loc[away, "animal"].unique()),
        "visits": [
            {
                **visits[i].record(),
                **{c: int(table.loc[i, c]) for c in columns},
                "event_clarity": [round(float(c), 4) for c in clarity[i]],
                "near_animal": [round(float(c), 4) for c in near[i]],
            }
            for i in chosen
        ],
    }
    return [(visits[i], decodes[i]) for i in chosen], record


def _decode_files(visit: ExampleVisit):
    """The decode files of ``visit``'s epoch (``decode_paths``, under
    ``paths.processed_data_dir()``)."""
    from continuum_swr_replay.decoding.files import decode_paths
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier

    first = visit.events.iloc[0]
    animal, date, epoch = (str(first[k]) for k in SESSION_COLUMNS)
    identifier = format_epoch_identifier(f"{animal}{date}_.nwb", epoch, "HPC")
    return decode_paths(identifier, paths.processed_data_dir())


def _window(visit: ExampleVisit) -> tuple[float, float]:
    """The time (s) a visit's decode covers: from its first event's start
    to its last event's end."""
    return float(visit.events["start"].min()), float(visit.events["end"].max())


class VisitDecodeReader:
    """Reads visits' decodes (:meth:`__call__`, ``choose_example_visits``'
    ``decode_of``), one epoch's environment, ``results.nc`` and decode frame
    open at a time, and names every epoch's files it read (:attr:`read`)."""

    def __init__(self) -> None:
        self._epoch: tuple | None = None
        self.read: list[str] = []

    def __call__(self, visit: ExampleVisit) -> VisitDecode:
        """``visit``'s decode (:func:`read_visit_decode`)."""
        from continuum_swr_replay.analysis.event_definition.analyzed_time import (
            read_dot_with_swr_source,
        )
        from continuum_swr_replay.decoding.results import open_results

        files = _decode_files(visit)
        if self._epoch is None or self._epoch[0] != files.results:
            self.close()
            self._epoch = (
                files.results,
                pd.read_pickle(files.environment),
                open_results(files.results),
                read_dot_with_swr_source(files.data_over_time),
            )
            self.read += [
                files.results.name, files.environment.name, files.data_over_time.name
            ]  # fmt: skip
        _, environment, results, frame = self._epoch
        return read_visit_decode(visit, environment, results, frame)

    def close(self) -> None:
        """Close the open ``results.nc``."""
        if self._epoch is not None:
            self._epoch[2].close()
            self._epoch = None


def read_visit_decode(
    visit: ExampleVisit, environment, results, frame: pd.DataFrame
) -> VisitDecode:
    """The decode over ``visit``'s events: the posterior of ``results`` (an
    open ``results.nc``; ``acausal_posterior`` summed over Local and the two
    non-local states, ``example_event_panels.summed_posterior``) from the
    visit's first event's start to its last event's end, the place bins and
    the track of the decode ``environment``, and the animal's linear
    position over that time from the epoch's decode ``frame`` (read through
    the SWR source, ``read_dot_with_swr_source``)."""
    from continuum_swr_replay.visualization.example_event_panels import (
        summed_posterior,
    )

    lo, hi = _window(visit)
    window = results.sel(time=slice(lo, hi)).load()
    return VisitDecode(
        time=window.time.to_numpy(),
        position=np.asarray(environment.place_bin_centers_).ravel(),
        probability=summed_posterior(window, environment),
        linear_position=frame.loc[lo:hi, "linear_position"],
        track_graph=environment.track_graph,
        edge_order=environment.edge_order,
        edge_spacing=environment.edge_spacing,
    )


def decode_inputs(visit: ExampleVisit) -> tuple[list[Path], dict]:
    """The files whose content ``visit``'s drawing shows (its epoch's decode
    frame and environment, the figure's hashed inputs), and a record naming
    ``results.nc`` (not hashed: several gigabytes) and the window read."""
    files = _decode_files(visit)
    record = {
        "decode_results": {"path": files.results.name},
        "window_s": list(_window(visit)),
        "posterior": "acausal_posterior summed over Local, Non-Local Continuous "
        "and Non-Local Fragmented",
    }
    return [files.data_over_time, files.environment], record


def read_example_visits(
    run_dir: Path, rule: ExampleVisitRule = EXAMPLE_VISIT_RULE
) -> tuple[list[tuple[ExampleVisit, VisitDecode]], list[Path], dict]:
    """Figure 6a's visits and their decodes: the visits chosen by ``rule``
    (:func:`choose_example_visits`, the decodes read by a
    :class:`VisitDecodeReader`) among the content series run ``run_dir``'s
    cohort rows of every animal and both kinds; the files read whole (the
    cohort files, then each chosen visit's decode frame and environment,
    :func:`decode_inputs`); and the record of the choice, of the decodes
    drawn and of the decode files the criteria e and f read (named, not
    hashed).
    """
    from continuum_swr_replay.analysis.replay_models.content.family import (
        read_content_cohort,
    )
    from continuum_swr_replay.runs.series_pieces import COHORT_HEADER, cohort_path

    end = f"__swr{COHORT_HEADER}"
    animals = sorted(
        p.name.removesuffix(end) for p in (Path(run_dir) / "cohorts").glob(f"*{end}")
    )
    files = [cohort_path(run_dir, a, k) for a in animals for k in ("swr", "no_swr")]
    events = visit_events(read_content_cohort(f)["cohort"] for f in files)
    reader = VisitDecodeReader()
    try:
        visits, record = choose_example_visits(events, reader, rule)
    finally:
        reader.close()
    decodes = []
    for visit, _ in visits:
        read, decode_record = decode_inputs(visit)
        files.extend(read)
        decodes.append(decode_record)
    return visits, files, {**record, "decodes": decodes, "decode_read": reader.read}


def track_positions(
    linear_position: np.ndarray,
    track_graph: nx.Graph,
    edge_order: Sequence,
    edge_spacing: float | Sequence[float],
    nearest: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """The places on the track seen from above of positions on the
    linearized track.

    The linearization lays the arms of ``edge_order`` end to end from 0,
    each its edge's ``distance`` long, ``edge_spacing`` cm between successive
    arms (``rate_covariate_diagram.arm_ranges``); an edge ``(u, v)`` runs from
    node ``u`` at its start to ``v`` at its end. A position on an arm is
    placed on the straight line between its nodes' ``pos``, as far along it
    as it is along the arm; a position in a gap between arms, or off the
    linearized track, has no place (a decode's place bin there is not on the
    track). With ``nearest``, such a position takes the nearest place on the
    arms instead, the nearer arm end along the linearized track: the
    animal's position, which is always on the track, but which the
    linearization can put past an arm's end by its rounding (1e-13 cm past
    the summed ends at the last wells).

    Parameters
    ----------
    linear_position : np.ndarray, shape (n_positions,)
        Positions on the linearized track (cm).
    track_graph : nx.Graph
        The track, with ``pos`` on each node and ``distance`` and
        ``edge_id`` on each edge.
    edge_order : sequence of 2-tuples
    edge_spacing : float or sequence of float
        One gap for all, or one per pair of successive arms.
    nearest : bool, optional
        Place a position off the arms at the nearest arm end (default: no
        place).

    Returns
    -------
    xy : np.ndarray, shape (n_positions, 2)
        Each position's place (the nodes' coordinates); NaN with no place.
    arm : np.ndarray, shape (n_positions,)
        The ``edge_id`` of each position's arm; -1 with no place.
    """
    linear = np.asarray(linear_position, dtype=float)
    xy = np.full((linear.size, 2), np.nan)
    arm = np.full(linear.size, -1)
    ranges = arm_ranges(track_graph, list(edge_order), edge_spacing)
    if nearest:
        starts, ends = ranges["start_cm"].to_numpy(), ranges["end_cm"].to_numpy()
        off = np.maximum(starts - linear[:, None], 0) + np.maximum(
            linear[:, None] - ends, 0
        )
        closest = off.argmin(axis=1)
        linear = np.clip(linear, starts[closest], ends[closest])
    for (u, v), row in zip(edge_order, ranges.itertuples(index=False), strict=True):
        on = (linear >= row.start_cm) & (linear <= row.end_cm)
        along = (linear[on] - row.start_cm) / (row.end_cm - row.start_cm)
        start, end = (np.asarray(track_graph.nodes[n]["pos"], float) for n in (u, v))
        xy[on] = start + along[:, None] * (end - start)
        arm[on] = row.arm
    return xy, arm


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
    time bins, is at least :data:`PROBABILITY_FLOOR` a dot at its place
    (:func:`track_positions`; a bin in a gap between arms has none), colored
    by that probability (:data:`POSTERIOR_CMAP`, 0 to
    :data:`POSTERIOR_VMAX`), the likeliest drawn last (gid ``"decode"``);
    the animal's median position over the event, a magenta dot at its
    nearest place on the track (``track_positions``' ``nearest``; gid
    ``"animal"``)."""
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
    inside = _event_bins(decode, event.start, event.end)
    probability = decode.probability[inside]
    mean = np.nan_to_num(probability).mean(axis=0)
    xy, arm = track_positions(
        decode.position, graph, decode.edge_order, decode.edge_spacing
    )
    keep = np.isfinite(probability).any(axis=0) & (arm >= 0)
    keep &= mean >= PROBABILITY_FLOOR
    order = np.flatnonzero(keep)[np.argsort(mean[keep], kind="stable")]
    norm = Normalize(0, POSTERIOR_VMAX, clip=True)
    ax.scatter(
        xy[order, 0], xy[order, 1], s=BIN_DOT_PT2,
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


def _draw_strip(ax: Axes, visit: ExampleVisit) -> None:
    """The strip over the whole visit, a light ground (gid ``"visit"``, a
    patch, so that a transparent save keeps it): every event a block from
    its start to its end in its kind's color (gid ``"<kind> event"``), the
    time since arrival's axis above, named in the margin left of it."""
    arrival = float(visit.events["arrival"].iloc[0])
    end = float(visit.events["visit_end"].iloc[0]) - arrival
    ax.axvspan(0, end, color=STRIP_COLOR, lw=0, zorder=0, gid="visit")
    for event in visit.events.itertuples(index=False):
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
    ax: Axes, visit: ExampleVisit, decode: VisitDecode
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
    _draw_strip(strip, visit)
    events = visit.events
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
