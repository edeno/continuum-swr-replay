"""Figure 6a: example visits, each a run of successive events close in time.

For each example visit, three things are drawn (:func:`draw_example_visit`):

1. a thin strip over the whole visit, from its first poke-in to its end, on the
   time since arrival: a tick at every event's start in its kind's color, the
   run drawn below shaded gray;
2. the run's events side by side, each a cell as wide as its duration: the
   decoded position during the event (the posterior summed over the states
   with a position, ``example_event_panels.summed_posterior``, as Figure 2a)
   with the animal's position in magenta, the linearized track as the y key
   left of the first cell, a bar in the kind's color above each cell and the
   time from the previous event's end to this event's start between cells, in
   ms;
3. under each cell, the event's content on the track: the session's track
   graph, each arm shaded by the event's share of content on it (the content
   series' response, ``content_cohort.RESPONSE``: the share of the event's
   time bins whose most likely position is on the arm), a magenta dot at the
   animal's well.

The visits are chosen by a stated rule (:class:`ExampleVisitRule`,
:func:`choose_example_visits`) among the content series run's cohort rows of
both kinds (:func:`visit_events`); the figure's record names them and the
number of candidates. The decode is read from the epoch's decode files
(:func:`read_visit_decode`); no database is read.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
from continuum_swr_replay.visualization.content_covariate_diagram import (
    spread_columns,
)
from continuum_swr_replay.visualization.palettes import COLORS, REFERENCE_COLOR
from continuum_swr_replay.visualization.plots import plot_linear_track_graph_strip
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.simulated_run_panels import ANIMAL_POS_COLOR

__all__ = [
    "ARMS",
    "EXAMPLE_VISIT_RULE",
    "SHARE_CMAP",
    "VISIT_ROW_IN",
    "ExampleVisit",
    "ExampleVisitRule",
    "VisitDecode",
    "choose_example_visits",
    "draw_example_visit",
    "example_runs",
    "read_example_visits",
    "read_visit_decode",
    "visit_events",
]

#: The nine arms (the track graph's ``edge_id``): leaf arms 0 to 5, each
#: its well's, then the trunk arms 6 to 8.
ARMS: tuple[int, ...] = tuple(range(9))
#: The columns of :func:`visit_events` that hold an event's share on each arm.
SHARES: tuple[str, ...] = tuple(f"share_{arm}" for arm in ARMS)
#: The two kinds, in the order the rule counts them.
KINDS: tuple[str, ...] = ("SWR", "No SWR")
#: The columns that name a visit: its session and its well visit.
VISIT_KEY: tuple[str, ...] = (*SESSION_COLUMNS, "visit")


@dataclass(frozen=True)
class ExampleVisitRule:
    """How the example visits are chosen (:func:`choose_example_visits`); every
    threshold of the rule is here, so that changing it is one edit.

    Attributes
    ----------
    max_gap_s : float
        The longest time (s) from an event's end to the next event's start
        within a run.
    max_events : int
        A run longer than this is cut to its first ``max_events`` events.
    min_events : int
        The fewest events of a (cut) run.
    min_each_kind : int
        The fewest events of each kind in a (cut) run.
    n_visits : int
        How many visits are drawn, each of another animal.
    """

    max_gap_s: float = 0.5
    max_events: int = 10
    min_events: int = 6
    min_each_kind: int = 2
    n_visits: int = 2

    def criteria(self) -> list[str]:
        """The rule in words, for the figure's record."""
        return [
            "a run: successive events of one visit (both kinds), each starting at "
            f"most {self.max_gap_s:g} s after the previous one's end",
            f"a run longer than {self.max_events} events is cut to its first "
            f"{self.max_events}",
            f"a candidate: a (cut) run of at least {self.min_events} events, at "
            f"least {self.min_each_kind} of each kind",
            "candidates ranked by their number of events, then the number of "
            "changes of kind between successive events (more first), then the "
            "earliest session, visit and run",
            f"each animal's best run; the {self.n_visits} best animals in the same "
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
        and end, from the event's time since arrival and until the end),
        ``well_arm`` (the arm of the animal's well, the row of role
        ``current``) and :data:`SHARES` (the event's share of content on each
        arm, ``content_cohort.RESPONSE``).

    Raises
    ------
    ValueError
        If an event has not one row on each of the nine arms or not one row
        of role ``current``, or its rows hold two kinds.
    """
    parts = []
    for cohort in cohorts:
        for key, rows in cohort.items():
            shares = rows.pivot(index=cc.UNIT, columns=cc.ARM, values=cc.RESPONSE)
            if list(shares.columns) != list(ARMS) or shares.isna().any().any():
                raise ValueError(f"{key}: an event has not one row on each arm")
            first = rows.drop_duplicates(cc.UNIT).set_index(cc.UNIT)
            current = rows.loc[rows[cc.ROLE] == "current"].set_index(cc.UNIT)[cc.ARM]
            if not current.index.is_unique or set(current.index) != set(first.index):
                raise ValueError(f"{key}: an event has not one arm of its well")
            if (rows.groupby(cc.UNIT)[cc.KIND].nunique() != 1).any():
                raise ValueError(f"{key}: an event's rows hold two kinds")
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
                    "well_arm": current.loc[first.index].to_numpy(int),
                }
            )
            table[list(SHARES)] = shares.loc[first.index].to_numpy(float)
            parts.append(table)
    events = pd.concat(parts, ignore_index=True)
    return events.sort_values([*VISIT_KEY, "start"], kind="stable").reset_index(
        drop=True
    )


def example_runs(
    events: pd.DataFrame, rule: ExampleVisitRule = EXAMPLE_VISIT_RULE
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Every candidate run of ``rule`` among :func:`visit_events`' rows, best
    first.

    Returns
    -------
    candidates : pd.DataFrame
        One row per candidate: its visit (:data:`VISIT_KEY`), ``run_start_s``,
        ``n_events``, ``n_changes`` (changes of kind between successive
        events), ``n_swr`` and ``n_no_swr``, ranked as ``rule`` states.
    runs : list of pd.DataFrame
        Each candidate's events, in the candidates' order.
    """
    found, runs = [], []
    for key, visit in events.groupby(list(VISIT_KEY), sort=True):
        visit = visit.sort_values("start", kind="stable")
        gap = visit["start"].to_numpy()[1:] - visit["end"].to_numpy()[:-1]
        for part in np.split(
            np.arange(len(visit)), np.flatnonzero(gap > rule.max_gap_s) + 1
        ):
            run = visit.iloc[part[: rule.max_events]]
            kinds = run["kind"].to_numpy()
            counts = {kind: int((kinds == kind).sum()) for kind in KINDS}
            if len(run) < rule.min_events or min(counts.values()) < rule.min_each_kind:
                continue
            found.append(
                {
                    **dict(zip(VISIT_KEY, key, strict=True)),
                    "run_start_s": float(run["start"].iloc[0]),
                    "n_events": len(run),
                    "n_changes": int((kinds[1:] != kinds[:-1]).sum()),
                    "n_swr": counts["SWR"],
                    "n_no_swr": counts["No SWR"],
                }
            )
            runs.append(run.reset_index(drop=True))
    columns = [*VISIT_KEY, "run_start_s", "n_events", "n_changes", "n_swr", "n_no_swr"]
    candidates = pd.DataFrame(found, columns=columns)
    order = candidates.sort_values(
        [
            "n_events",
            "n_changes",
            *SESSION_COLUMNS[1:],
            "visit",
            "run_start_s",
            "animal",
        ],
        ascending=[False, False, True, True, True, True, True],
        kind="stable",
    ).index.to_numpy()
    return candidates.loc[order].reset_index(drop=True), [runs[i] for i in order]


@dataclass(frozen=True)
class ExampleVisit:
    """A chosen visit: its run (``run``, the events drawn as cells) and every
    event of the visit (``visit``, the strip's ticks), both
    :func:`visit_events`' rows."""

    run: pd.DataFrame
    visit: pd.DataFrame

    def record(self) -> dict:
        """The visit and its run, for the figure's record."""
        first = self.run.iloc[0]
        return {
            **{k: str(first[k]) for k in SESSION_COLUMNS},
            "visit": int(first["visit"]),
            "run_event_ids": [int(e) for e in self.run["event_id"]],
            "run_kinds": list(self.run["kind"]),
            "visit_events": len(self.visit),
        }


def choose_example_visits(
    events: pd.DataFrame, rule: ExampleVisitRule = EXAMPLE_VISIT_RULE
) -> tuple[list[ExampleVisit], dict]:
    """The visits Figure 6a draws: each animal's best candidate run
    (:func:`example_runs`), the ``rule.n_visits`` best animals, best first;
    and a record of the choice (the rule, the number of candidates and of
    animals with one, the visits).

    Raises
    ------
    ValueError
        If fewer than ``rule.n_visits`` animals have a candidate.
    """
    candidates, runs = example_runs(events, rule)
    best = candidates.drop_duplicates("animal")
    if len(best) < rule.n_visits:
        raise ValueError(
            f"{len(best)} animals have a run that meets the rule, fewer than "
            f"{rule.n_visits}: " + "; ".join(rule.criteria())
        )
    chosen = []
    for i in best.index[: rule.n_visits]:
        run = runs[i]
        key = run.iloc[0][list(VISIT_KEY)]
        visit = events.groupby(list(VISIT_KEY)).get_group(tuple(key))
        chosen.append(ExampleVisit(run, visit.reset_index(drop=True)))
    record = {
        "rule": rule.criteria(),
        "n_candidates": len(candidates),
        "n_animals_with_a_candidate": int(candidates["animal"].nunique()),
        "visits": [visit.record() for visit in chosen],
    }
    return chosen, record


@dataclass(frozen=True)
class VisitDecode:
    """The decode over a run: ``time`` (s, shape ``(n_time,)``), the place
    bins' centers ``position`` (cm, ``(n_bins,)``), ``probability``
    (``(n_time, n_bins)``, the posterior summed over the states with a
    position, NaN off the track), the animal's ``linear_position`` (cm, a
    time-indexed series), and the session's track (``track_graph``, with
    ``edge_order`` and ``edge_spacing`` of the linearization)."""

    time: np.ndarray
    position: np.ndarray
    probability: np.ndarray
    linear_position: pd.Series
    track_graph: nx.Graph
    edge_order: Sequence
    edge_spacing: object


def read_visit_decode(visit: ExampleVisit) -> tuple[VisitDecode, list[Path], dict]:
    """The decode over ``visit``'s run, from its epoch's decode files under
    ``paths.processed_data_dir()``: the posterior from
    ``results.nc`` (``acausal_posterior`` summed over Local and the two
    non-local states, ``example_event_panels.summed_posterior``), the
    animal's position from the decode frame (read through the SWR source,
    ``read_dot_with_swr_source``), the track from the decode environment.
    Returns also the two files read whole (the frame and the environment, the
    figure's hashed inputs) and a record naming ``results.nc`` (not hashed:
    several gigabytes) and the window read.
    """
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_dot_with_swr_source,
    )
    from continuum_swr_replay.decoding.files import decode_paths
    from continuum_swr_replay.decoding.identifiers import format_epoch_identifier
    from continuum_swr_replay.decoding.results import open_results
    from continuum_swr_replay.visualization.example_event_panels import (
        summed_posterior,
    )

    first = visit.run.iloc[0]
    animal, date, epoch = (str(first[k]) for k in SESSION_COLUMNS)
    identifier = format_epoch_identifier(f"{animal}{date}_.nwb", epoch, "HPC")
    files = decode_paths(identifier, paths.processed_data_dir())
    lo, hi = float(visit.run["start"].min()), float(visit.run["end"].max())
    environment = pd.read_pickle(files.environment)
    frame = read_dot_with_swr_source(files.data_over_time)
    results = open_results(files.results)
    try:
        window = results.sel(time=slice(lo, hi)).load()
    finally:
        results.close()
    decode = VisitDecode(
        time=window.time.to_numpy(),
        position=np.asarray(environment.place_bin_centers_).ravel(),
        probability=summed_posterior(window, environment),
        linear_position=frame.loc[lo:hi, "linear_position"],
        track_graph=environment.track_graph,
        edge_order=environment.edge_order,
        edge_spacing=environment.edge_spacing,
    )
    record = {
        "decode_results": {"path": files.results.name},
        "window_s": [lo, hi],
        "posterior": "acausal_posterior summed over Local, Non-Local Continuous "
        "and Non-Local Fragmented",
    }
    return decode, [files.data_over_time, files.environment], record


def read_example_visits(
    run_dir: Path, rule: ExampleVisitRule = EXAMPLE_VISIT_RULE
) -> tuple[list[tuple[ExampleVisit, VisitDecode]], list[Path], dict]:
    """Figure 6a's visits and their decodes: the visits chosen by ``rule``
    (:func:`choose_example_visits`) among the content series run
    ``run_dir``'s cohort rows of every animal and both kinds, each with
    :func:`read_visit_decode`; the files read (the cohort files, then each
    visit's decode frame and environment); and the record of the choice and
    of the decodes read.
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
    visits, record = choose_example_visits(events, rule)
    drawn, decodes = [], []
    for visit in visits:
        decode, read, decode_record = read_visit_decode(visit)
        drawn.append((visit, decode))
        files.extend(read)
        decodes.append(decode_record)
    return drawn, files, {**record, "decodes": decodes}


#: The shading of an arm by the event's share of content on it: light gray
#: (none) to black (all).
SHARE_CMAP = LinearSegmentedColormap.from_list("arm_share", ["#e3e3e3", "#000000"])
#: The decode's color map and its upper limit, as Figure 2a's.
POSTERIOR_CMAP, POSTERIOR_VMAX = "bone_r", 0.1

#: The parts of one visit's row, top to bottom (in): the strip, the room
#: under it for its time axis, the kinds' bars (and the room above them), the
#: decode cells, the room between the cells and the track maps, the maps
#: (square).
STRIP_IN, STRIP_AXIS_IN, BAR_IN = 0.08, 0.27, 0.04
DECODE_IN, MAP_GAP_IN, MAP_IN = 0.34, 0.03, 0.34
VISIT_ROW_IN = STRIP_IN + STRIP_AXIS_IN + 1.5 * BAR_IN + DECODE_IN + MAP_GAP_IN + MAP_IN
"""One visit's row height (in): the axes height the figure gives it."""
#: The room left of the cells (in): the linearized track, the decode's y key.
KEY_IN = 0.13
#: The time (in) between two cells, where the gap is written in ms.
CELL_GAP_IN = 0.14
#: The least distance (in) between two maps' centers.
MAP_PITCH_IN = MAP_IN + 0.03
#: How far (in) the row's name and the maps' shading key reach left of the
#: row's axes, into the figure's left margin
#: (``series_figure_standards.LEFT_IN``).
MARGIN_IN = 0.58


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


def _at(ax: Axes, x: float, top: float) -> tuple[float, float]:
    """The axes fraction of a point ``x`` (in from ``ax``'s left), ``top``
    (in from its top)."""
    width, height = _inches(ax)
    return x / width, 1 - top / height


def _arm_segments(track_graph: nx.Graph) -> tuple[np.ndarray, dict[int, int]]:
    """Each arm's two ends (``(9, 2, 2)``, in :data:`ARMS`' order) and each
    leaf arm's well node (degree 1)."""
    pos = nx.get_node_attributes(track_graph, "pos")
    ends, wells = {}, {}
    for u, v, arm in track_graph.edges(data="edge_id"):
        ends[int(arm)] = (pos[u], pos[v])
        for node in (u, v):
            if track_graph.degree[node] == 1:
                wells[int(arm)] = node
    if sorted(ends) != list(ARMS):
        raise ValueError(f"the track graph's arms are {sorted(ends)}, not 0 to 8")
    return np.array([ends[arm] for arm in ARMS], dtype=float), wells


def draw_track_map(
    ax: Axes, track_graph: nx.Graph, shares: np.ndarray, well_arm: int
) -> None:
    """The track seen from above, each arm shaded by ``shares`` (one per arm
    of :data:`ARMS`, 0 to 1, :data:`SHARE_CMAP`), a magenta dot at the well
    of ``well_arm``."""
    segments, wells = _arm_segments(track_graph)
    ax.add_collection(
        LineCollection(
            segments, colors=SHARE_CMAP(np.clip(shares, 0, 1)), linewidths=1.5,
            capstyle="round", gid="arms",
        )
    )  # fmt: skip
    x, y = track_graph.nodes[wells[well_arm]]["pos"]
    ax.plot(x, y, "o", color=ANIMAL_POS_COLOR, ms=2.2, mew=0, gid="animal's well")
    xy = segments.reshape(-1, 2)
    pad = 0.06 * np.ptp(xy, axis=0).max()
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")


def _draw_strip(ax: Axes, visit: ExampleVisit) -> None:
    """The strip over the whole visit: a tick at each event's start, the run
    shaded."""
    arrival = float(visit.visit["arrival"].iloc[0])
    for kind, part in visit.visit.groupby("kind"):
        ax.vlines(
            part["start"] - arrival, 0, 1, color=COLORS[kind], lw=0.6,
            gid=f"{kind} starts",
        )  # fmt: skip
    run = visit.run
    ax.axvspan(
        run["start"].iloc[0] - arrival, run["end"].iloc[-1] - arrival,
        color="0.84", lw=0, zorder=0, gid="run",
    )  # fmt: skip
    ax.set_xlim(0, float(visit.visit["visit_end"].iloc[0]) - arrival)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.tick_params(axis="x", labelsize=SMALL_SIZE, length=2, pad=1)
    ax.set_xlabel("Time since arrival (s)", fontsize=SMALL_SIZE, labelpad=1)
    ax.grid(False)


def _draw_cell(ax: Axes, event, decode: VisitDecode, top: float) -> None:
    """One event's decode over the place bins' edges, up to ``top`` (cm, the
    last bin's upper edge), with the animal's position, its kind's bar
    above."""
    inside = (decode.time >= event.start) & (decode.time <= event.end)
    half = (decode.position[-1] - decode.position[-2]) / 2
    cmap = plt.get_cmap(POSTERIOR_CMAP).copy()
    cmap.set_bad("#e6e6e6")
    ax.imshow(
        decode.probability[inside].T, aspect="auto", origin="lower",
        extent=[event.start, event.end, decode.position[0] - half, top],
        cmap=cmap, vmin=0, vmax=POSTERIOR_VMAX, interpolation="none",
        rasterized=True,
    )  # fmt: skip
    position = decode.linear_position.loc[event.start : event.end]
    ax.scatter(
        position.index, position.to_numpy(), color=ANIMAL_POS_COLOR, s=0.4, lw=0,
        rasterized=True, gid="animal's position",
    )  # fmt: skip
    ax.set_xlim(event.start, event.end)
    ax.set_ylim(0, top)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.add_patch(
        Rectangle(
            (0, 1 + 0.5 * BAR_IN / DECODE_IN), 1, BAR_IN / DECODE_IN,
            transform=ax.transAxes, color=COLORS[event.kind], clip_on=False,
            lw=0, gid=f"{event.kind} bar",
        )
    )  # fmt: skip


def draw_example_visit(
    ax: Axes,
    visit: ExampleVisit,
    decode: VisitDecode,
    name: str | None = None,
    key: bool = False,
) -> list[Axes]:
    """One visit's row of Figure 6a, drawn in insets of ``ax`` (whose own
    frame is hidden; its height :data:`VISIT_ROW_IN`): the strip over the
    visit, the run's decode cells (each as wide as its event, the linearized
    track left of the first, the time from the previous event's end between
    them in ms, gid ``"gap"``), and a track map under each cell, the maps at
    least :data:`MAP_PITCH_IN` apart and as near their cells as can be
    (``spread_columns``). ``name`` names the row in the figure's margin left
    of ``ax``; ``key`` adds the maps' shading key there.

    Returns
    -------
    list of Axes
        The strip, the cells, then the maps.
    """
    ax.axis("off")
    width, _ = _inches(ax)
    strip = _inset(ax, KEY_IN, 0.0, width - KEY_IN, STRIP_IN)
    _draw_strip(strip, visit)
    run = visit.run
    duration = (run["end"] - run["start"]).to_numpy(float)
    scale = (width - KEY_IN - CELL_GAP_IN * (len(run) - 1)) / duration.sum()
    top = float(1.5 * decode.position[-1] - 0.5 * decode.position[-2])
    cell_top = STRIP_IN + STRIP_AXIS_IN + 1.5 * BAR_IN
    cells, x = [], KEY_IN
    for i, event in enumerate(run.itertuples(index=False)):
        w = duration[i] * scale
        cell = _inset(ax, x, cell_top, w, DECODE_IN)
        _draw_cell(cell, event, decode, top)
        if i:
            gap_ms = 1000 * (event.start - run["end"].iloc[i - 1])
            ax.text(
                *_at(ax, x - CELL_GAP_IN / 2, cell_top + DECODE_IN / 2),
                f"{gap_ms:.0f}", transform=ax.transAxes, rotation=90,
                ha="center", va="center", fontsize=SMALL_SIZE,
                color=REFERENCE_COLOR, gid="gap",
            )  # fmt: skip
        cells.append(cell)
        x += w + CELL_GAP_IN
    track = _inset(ax, 0.02, cell_top, KEY_IN - 0.05, DECODE_IN)
    plot_linear_track_graph_strip(
        decode.track_graph, decode.edge_order, decode.edge_spacing, ax=track,
        max_position=top, edge_linewidth=1.2, node_size=2,
    )  # fmt: skip
    track.set_ylabel("")
    track.set_yticks([])
    track.spines["left"].set_visible(False)
    track.set_ylim(0, top)
    fig_width = ax.figure.get_figwidth()
    x0 = ax.get_position().x0
    centers = np.array(
        [(c.get_position().x0 + c.get_position().width / 2 - x0) for c in cells]
    )
    centers = spread_columns(centers * fig_width, MAP_PITCH_IN)
    centers += max(0.0, KEY_IN + MAP_IN / 2 - centers[0])
    centers -= max(0.0, centers[-1] - (width - MAP_IN / 2))
    map_top = cell_top + DECODE_IN + MAP_GAP_IN
    maps = []
    for center, event in zip(centers, run.itertuples(index=False), strict=True):
        tracks = _inset(ax, center - MAP_IN / 2, map_top, MAP_IN, MAP_IN)
        shares = np.array([getattr(event, column) for column in SHARES])
        draw_track_map(tracks, decode.track_graph, shares, event.well_arm)
        maps.append(tracks)
    if name is not None:
        ax.text(
            *_at(ax, -MARGIN_IN, cell_top + DECODE_IN / 2), name,
            transform=ax.transAxes, ha="left", va="center", fontsize=SMALL_SIZE,
            gid="visit name",
        )  # fmt: skip
    if key:
        _draw_share_key(ax, map_top + 0.75 * MAP_IN)
    return [strip, *cells, *maps]


def _draw_share_key(ax: Axes, middle: float) -> None:
    """The maps' shading key in the figure's margin left of ``ax``, at
    ``middle`` (in from its top): a bar from none of the event's content
    (0) to all of it (1), titled "Share of content"."""
    key = _inset(ax, -MARGIN_IN, middle - 0.025, MARGIN_IN - 0.12, 0.05)
    key.imshow(
        np.linspace(0, 1, 64)[None, :], aspect="auto", cmap=SHARE_CMAP,
        extent=(0, 1, 0, 1),
    )  # fmt: skip
    key.set_yticks([])
    key.set_xticks([0, 1], ["0", "1"], fontsize=SMALL_SIZE)
    key.tick_params(axis="x", length=1.5, pad=1)
    for spine in key.spines.values():
        spine.set_linewidth(0.5)
    key.set_title("Share of\ncontent", fontsize=SMALL_SIZE, pad=1.5, loc="left")
    key.set_gid("share key")
