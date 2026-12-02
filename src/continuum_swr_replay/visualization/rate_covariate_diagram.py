"""The covariates of the rate series drawn over real visits: panel a of the
supplement to Figure 4 (``scripts/figures/generate_supp_figure04.py``).

The drawing reads the stored cohort rows of a rate series run
(``<run>/cohorts/<animal>__<kind>.pkl``: per session, the model's in-visit
bins with every covariate column, ``visit_rate.CohortRows``), one stretch of
consecutive well visits of one session, chosen by stated criteria
(:func:`choose_stretch`). Each covariate track draws one column of those rows
as the model has it (:data:`TRACK_COLUMNS`); nothing is computed but where to
draw it. The event starts are the bins of each kind's rows that hold a start
(the response, ``count``), so they are placed on the model's bins.

Above the covariates, the animal's behavior over the same time
(:class:`Behavior`): its linearized position on the track, keyed by the
project's two track keys (the linearized track as a strip at its left, the
2D track with the wells numbered at the panel's left), its speed, the
beam breaks at the wells and the reward pump's onsets; then what the
hippocampus did, from the epoch's decode frame: the decoder's non-local
probability and the ripple power, which the event starts below come from.
All tracks share one real time axis, in seconds from the stretch's first
poke-in, and show the same window (:func:`time_window`); the time between
visits is drawn as it was.

The event history (the times since the ends of a bin's past events, up to
5 s back) is too short to see on that axis: an inset right of the event rows
enlarges a window of a second or two of them (:func:`choose_history_window`),
linked to its place on the rows by a box and two leader lines, with an arrow
from each past event's end to one moment, the lags that moment's bin stores
(:func:`draw_history_inset`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.transforms import blended_transform_factory

from continuum_swr_replay.analysis.detection.swr_detectors import DETECTOR_SETTINGS
from continuum_swr_replay.analysis.event_definition.nonlocal_event_rule import (
    nonlocal_probability,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_history import MAX_LAG_S
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    TRIAL,
    UNCERTAINTY,
    VALUE,
)
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import (
    TRACK_SEGMENT_TO_PATCH,
    WELL_PATCH_MAPPING,
)
from continuum_swr_replay.parameters import (
    DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC,
    DEFAULT_NON_LOCAL_THRESHOLD,
)
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.plots import (
    plot_linear_track_graph_strip,
    plot_track_graph_2d,
)
from continuum_swr_replay.visualization.publication_style import LINE_WIDTH_LIMITS_PT

__all__ = [
    "Behavior",
    "DECODE_COLUMNS",
    "HISTORY_PAD_S",
    "HistoryWindow",
    "MARGIN_S",
    "N_VISITS",
    "PATCH_COLORS",
    "POSITION_STEP_S",
    "SESSION_KEY",
    "Stretch",
    "TRACKS",
    "TRACK_COLUMNS",
    "VISIT_BOX",
    "WINDOW_S",
    "arm_ranges",
    "choose_history_window",
    "choose_stretch",
    "draw_history_inset",
    "draw_stretch",
    "event_intervals",
    "figure_axes",
    "lag_cells",
    "max_in_windows",
    "one_rule_change",
    "stretch_of",
    "thin_by_time",
    "time_window",
    "visit_table",
]

#: The columns that name a session, in the order the stretches are searched.
SESSION_KEY: tuple[str, ...] = ("animal", "session_date", "epoch")

#: The stretch's number of consecutive visits, the longest visit it may hold
#: (s), and the fewest visits on each side of its patch move and of its rule
#: change, so that each restart is seen with the counts before and after it.
N_VISITS = 12
MAX_VISIT_S = 20.0
MIN_VISITS_EACH_SIDE = 3

#: The tracks of the panel, top to bottom: name, label at the left (None: the
#: track names its rows by its tick labels) and height (in). Where the animal
#: is (its position and the well it visits), what it does, what the
#: hippocampus does, the event starts that come from it, then the covariates.
TRACKS: tuple[tuple[str, str | None, float], ...] = (
    ("position", "Position on\nthe track", 0.5),
    ("visits", "Well visit (well)", 0.12),
    ("speed", "Speed (cm/s)", 0.16),
    ("ports", None, 0.18),
    ("nonlocal", "Non-local probability", 0.155),
    ("ripple", "Ripple power (z)", 0.14),
    ("events", None, 0.18),
    ("reward", "Reward on this visit", 0.155),
    ("arrival", "Time since arrival (s)", 0.155),
    ("leaving", "Time until leaving (s)", 0.155),
    ("value", "Value of the well", 0.155),
    ("uncertainty", "Uncertainty of the well", 0.155),
    ("visit_number", "Visit number in the session", 0.095),
    ("patch_switch", "Visits since a patch switch", 0.095),
    ("rule_change", "Trials since a rule change", 0.095),
    ("earlier", "Reward on earlier visits\n(filled: rewarded)", 0.37),
)

#: The cohort column each covariate track draws. The event starts are the
#: response of each kind's rows; the reward on earlier visits the lags of
#: ``visit_rate.PAST_OUTCOME_COLUMNS`` (+1/2 a reward, -1/2 an omission, 0 no
#: such visit).
TRACK_COLUMNS: dict[str, str] = {
    "visits": vr.WELL,
    "events": vr.RESPONSE,
    "reward": vr.REWARD,
    "arrival": vr.ARRIVAL,
    "leaving": vr.LEAVING,
    "value": VALUE,
    "uncertainty": UNCERTAINTY,
    "visit_number": TRIAL,
    "patch_switch": SINCE_PATCH_SWITCH,
    "rule_change": SINCE_RULE_CHANGE,
    "earlier": "past_visit_reward_lag_<k>",
}

#: The decode frame's columns each decode track draws: the non-local
#: probability (Continuous plus Fragmented, ``nonlocal_probability``, the sum
#: the event rule thresholds) and the ripple power the SWR detector
#: thresholds (the Kay consensus z-score), with the detected SWRs (the
#: samples' SWR label, ``SWR_event`` > 0).
DECODE_COLUMNS: dict[str, tuple[str, ...]] = {
    "nonlocal": ("Non-Local_Continuous_prob", "Non-Local_Fragmented_prob"),
    "ripple": ("SWR_zscore", "SWR_event"),
}
#: The window (s) over which the decode's 2 ms samples are reduced to their
#: maximum before drawing, so that a brief event stays visible.
WINDOW_S = 0.02
#: The SWR detector's threshold on the ripple power (z).
SWR_THRESHOLD_Z = float(DETECTOR_SETTINGS["kay"]["zscore_threshold"])
#: The ripple track's range (z), as Figure 2 draws it; higher peaks are cut.
RIPPLE_RANGE_Z = (-2.0, 8.0)

#: The counts written as a number at each visit, and where a count applies:
#: the rows after the session's first real change (``visit_rate.APPLIES``).
#: Before it nothing is written, and the words say why, once.
_COUNTS = ("visit_number", "patch_switch", "rule_change")
_APPLIES = {"patch_switch": AFTER_PATCH_SWITCH, "rule_change": AFTER_RULE_CHANGE}
_NOT_YET = {"patch_switch": "no patch switch yet", "rule_change": "no rule change yet"}

#: The no-SWR rows' response, joined to the SWR rows.
NO_SWR_COUNT = "no_swr_count"
#: The time drawn before the stretch's first poke-in and after its final
#: poke-out (s), the same on every track.
MARGIN_S = 1.0
#: The width of a column of the earlier-visit cells (s of the time axis).
CELL_S = 1.4
#: Thin lines (pt), the light gray of the visits' shading, the text size.
THIN = 0.6
VISIT_SHADE = "#f0f0f0"
#: Every well visit's box: one neutral color, so that the arms' colors are
#: the track keys' alone (the keys' tab10 colors hold an orange near the SWR
#: color and a gray near the plain marks).
VISIT_BOX = "0.82"
SMALL = 6
#: The animal's position: magenta, the project's convention.
ANIMAL_COLOR = "magenta"
#: The position's points: one per step of time (s), and their size (pt^2).
POSITION_STEP_S = 0.02
POSITION_POINT_SIZE = 0.6
#: Each patch's tint behind the position: three light, muted colors that are
#: not the two event colors, drawn at :data:`PATCH_ALPHA`.
PATCH_COLORS: dict[int, str] = {1: "#9db4cf", 2: "#a9c7a0", 3: "#d8cc96"}
PATCH_ALPHA = 0.3
#: The track keys' size (in): the strip's width and its gap to the position
#: row; the 2D map's box, from the figure's left at the position row's top,
#: and how far each well's number stands from its node (pt).
STRIP_IN, STRIP_GAP_IN = 0.07, 0.01
MAP_LEFT_IN, MAP_WIDTH_IN, MAP_HEIGHT_IN = 0.02, 0.5, 0.5
WELL_NUMBER_PT = 5.0

#: The event history inset: the longest window it enlarges, from its first
#: event's start to its last event's end (s), the time drawn on each side of
#: them (s), the tolerance within which a lag gives a known event's end (s,
#: the history rule's), its gap right of the event rows, its width and its
#: height from the top of the event rows (in), and its grays.
HISTORY_WINDOW_MAX_S = 3.0
HISTORY_PAD_S = 0.1
END_TOLERANCE_S = 1e-5
INSET_GAP_IN, INSET_WIDTH_IN, INSET_HEIGHT_IN = 0.04, 0.55, 1.05
ZOOM_GRAY, ARROW_GRAY = "0.65", "0.45"
#: The words under each kind's arrows, in the words of Figure 4's history
#: panels ("After a SWR event", "Time since the past event's end"), broken to
#: the inset's width.
HISTORY_LABELS = {
    "SWR": "since a past\nSWR event",
    "No SWR": "since a past\nNo SWR\nevent",
}
#: Each kind of event: its response column in the stretch's rows, the column
#: of the SWR rows that holds the lags of its past events, and its level on
#: the event rows.
_KINDS: tuple[tuple[str, str, str, float], ...] = (
    ("SWR", vr.RESPONSE, "history_lags_same_kind_s", 1.0),
    ("No SWR", "no_swr_count", "history_lags_other_kind_s", 0.0),
)

_ROW_COLUMNS = (
    *SESSION_KEY,
    vr.UNIT,
    "bin_start_s",
    "bin_end_s",
    "risk_start_s",
    "history_lags_same_kind_s",
    "history_lags_other_kind_s",
    vr.RESPONSE,
    vr.REWARD,
    vr.VISIT_REWARDED,
    vr.ARRIVAL,
    vr.LEAVING,
    vr.WELL,
    TRIAL,
    VALUE,
    UNCERTAINTY,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    *vr.PAST_OUTCOME_COLUMNS,
)


def _with_no_swr(swr_rows: pd.DataFrame, no_swr_rows: pd.DataFrame) -> pd.DataFrame:
    """The SWR rows with the No SWR rows' response beside them; the two kinds
    share their bins (the shared risk set), which this checks."""
    require_columns(swr_rows, _ROW_COLUMNS, "the SWR rows")
    require_columns(no_swr_rows, ["bin_start_s", vr.RESPONSE], "the No SWR rows")
    if len(swr_rows) != len(no_swr_rows) or not np.array_equal(
        swr_rows["bin_start_s"].to_numpy(), no_swr_rows["bin_start_s"].to_numpy()
    ):
        raise ValueError("the SWR and No SWR rows are not the same bins")
    rows = swr_rows.reset_index(drop=True).copy()
    rows[NO_SWR_COUNT] = no_swr_rows[vr.RESPONSE].to_numpy(dtype=float)
    rows["mid_s"] = (rows["bin_start_s"] + rows["bin_end_s"]) / 2
    return rows


def visit_table(swr_rows: pd.DataFrame, no_swr_rows: pd.DataFrame) -> pd.DataFrame:
    """One row per visit of the cohort rows of one or more sessions.

    Parameters
    ----------
    swr_rows, no_swr_rows : pd.DataFrame
        The rows of the SWR and the No SWR cohort (``CohortRows.rows``), the
        same bins in the same order.

    Returns
    -------
    pd.DataFrame
        By :data:`SESSION_KEY` and visit (``well_visit_id``): ``visit_index``,
        ``well``, ``patch``, ``start_s`` (the first poke-in, the first bin's
        middle less its time since arrival), ``end_s`` (the final poke-out),
        ``duration_s``, ``rewarded``, ``pump_s`` (the left edge of the first
        bin with ``rew`` 1, NaN for a visit with no reward or no such bin),
        ``n_swr`` and ``n_no_swr`` (event starts), and the visit's
        ``value``, ``uncertainty``, ``since_patch_switch`` and
        ``since_rule_change`` (NaN where missing).

    Raises
    ------
    ValueError
        If the two kinds' rows are not the same bins.
    """
    rows = _with_no_swr(swr_rows, no_swr_rows)
    rows["_pump"] = rows["bin_start_s"].where(rows[vr.REWARD] == 1)
    keys = [*SESSION_KEY, vr.UNIT]
    visits = (
        rows.sort_values([*keys, "bin_start_s"])
        .groupby(keys, sort=True)
        .agg(
            visit_index=(TRIAL, "first"),
            well=(vr.WELL, "first"),
            first_mid=("mid_s", "first"),
            arrival=(vr.ARRIVAL, "first"),
            leaving=(vr.LEAVING, "first"),
            rewarded=(vr.VISIT_REWARDED, "first"),
            pump_s=("_pump", "min"),
            n_swr=(vr.RESPONSE, "sum"),
            n_no_swr=(NO_SWR_COUNT, "sum"),
            value=(VALUE, "first"),
            uncertainty=(UNCERTAINTY, "first"),
            since_patch_switch=(SINCE_PATCH_SWITCH, "first"),
            since_rule_change=(SINCE_RULE_CHANGE, "first"),
        )
        .reset_index()
    )
    visits["start_s"] = visits["first_mid"] - visits["arrival"]
    visits["end_s"] = visits["first_mid"] + visits["leaving"]
    visits["duration_s"] = visits["end_s"] - visits["start_s"]
    visits["patch"] = visits["well"].map(WELL_PATCH_MAPPING)
    return visits.drop(columns=["first_mid", "arrival", "leaving"])


def _changes(values: np.ndarray) -> np.ndarray:
    """The places (1 to n - 1) where a count restarts: a value below the one
    before it."""
    return np.flatnonzero(np.diff(values) < 0) + 1


def _qualifies(window: pd.DataFrame, n_visits: int) -> tuple[bool, bool]:
    """Whether a window of visits qualifies, and whether it has one rule
    change (see :func:`choose_stretch`)."""
    if not np.array_equal(
        np.diff(window["visit_index"].to_numpy()), np.ones(n_visits - 1)
    ):
        return False, False
    covariates = ["value", "uncertainty", "since_patch_switch", "since_rule_change"]
    if window[covariates].isna().any(axis=None):
        return False, False
    rewarded = window["rewarded"].to_numpy() == 1
    if (
        (window["duration_s"] >= MAX_VISIT_S).any()
        or rewarded.all()
        or not rewarded.any()
        or window.loc[rewarded, "pump_s"].isna().any()
        or window["n_swr"].sum() == 0
        or window["n_no_swr"].sum() == 0
        or not ((window["n_swr"] > 0) & (window["n_no_swr"] > 0) & rewarded).any()
    ):
        return False, False
    inner = range(MIN_VISITS_EACH_SIDE, n_visits - MIN_VISITS_EACH_SIDE + 1)
    moves = np.flatnonzero(np.diff(window["patch"].to_numpy()) != 0) + 1
    if len(moves) != 1 or moves[0] not in inner:
        return False, False
    rule_changes = _changes(window["since_rule_change"].to_numpy())
    one_rule_change = len(rule_changes) == 1 and rule_changes[0] in inner
    return True, one_rule_change


def one_rule_change(window: pd.DataFrame) -> bool:
    """Whether a qualifying stretch has exactly one change of the reward rule,
    with :data:`MIN_VISITS_EACH_SIDE` visits on each side of it."""
    return _qualifies(window.reset_index(drop=True), len(window))[1]


def choose_stretch(visits: pd.DataFrame, n_visits: int = N_VISITS) -> pd.DataFrame:
    """The stretch of visits the diagram draws, chosen by stated criteria.

    A stretch is ``n_visits`` consecutive visits of one session (their
    ``visit_index`` one apart) that qualifies when

    - every visit is shorter than :data:`MAX_VISIT_S` (ordinary visits);
    - it has rewarded and unrewarded visits, and every rewarded visit has its
      pump onset among its bins;
    - it has event starts of both kinds, and a rewarded visit with starts of
      both kinds;
    - every visit has its value, uncertainty and both counts;
    - it has exactly one move to another patch (the well's patch changes from
      one visit to the next once), with at least
      :data:`MIN_VISITS_EACH_SIDE` visits on each side of it.

    A qualifying stretch that also has exactly one change of the reward rule
    (``since_rule_change`` restarts once, with as many visits on each side) is
    preferred. Among the stretches of the preferred group, the first in the
    order animal, day, epoch, first visit is taken.

    Parameters
    ----------
    visits : pd.DataFrame
        :func:`visit_table`'s rows.
    n_visits : int, optional

    Returns
    -------
    pd.DataFrame
        The stretch's visits, in order.

    Raises
    ------
    ValueError
        If no stretch qualifies.
    """
    order = [*SESSION_KEY, "visit_index"]
    visits = visits.sort_values(order).reset_index(drop=True)
    first_without_change = None
    for _, session in visits.groupby(list(SESSION_KEY), sort=True):
        for start in range(len(session) - n_visits + 1):
            window = session.iloc[start : start + n_visits]
            qualifies, one_rule_change = _qualifies(window, n_visits)
            if qualifies and one_rule_change:
                return window.reset_index(drop=True)
            if qualifies and first_without_change is None:
                first_without_change = window.reset_index(drop=True)
    if first_without_change is None:
        raise ValueError(
            f"no stretch of {n_visits} consecutive visits qualifies (visits under "
            f"{MAX_VISIT_S:g} s, rewarded and unrewarded, events of both kinds, "
            "every covariate known, exactly one patch move)"
        )
    return first_without_change


@dataclass(frozen=True)
class Stretch:
    """The stretch the diagram draws.

    Attributes
    ----------
    visits : pd.DataFrame
        Its visits (:func:`choose_stretch`).
    rows : pd.DataFrame
        Its bins: the SWR cohort's rows with the No SWR rows' response
        (``no_swr_count``) and each bin's middle (``mid_s``).
    """

    visits: pd.DataFrame
    rows: pd.DataFrame

    def record(self) -> dict:
        """The stretch, JSON-ready, for the figure's provenance."""
        first = self.visits.iloc[0]
        return {
            **{key: str(first[key]) for key in SESSION_KEY},
            "well_visit_ids": [int(v) for v in self.visits[vr.UNIT]],
            "visit_indices": [int(v) for v in self.visits["visit_index"]],
            "start_s": float(self.visits["start_s"].iloc[0]),
            "end_s": float(self.visits["end_s"].iloc[-1]),
            "criteria": {
                "n_visits": len(self.visits),
                "max_visit_s": MAX_VISIT_S,
                "min_visits_each_side": MIN_VISITS_EACH_SIDE,
            },
        }


def stretch_of(
    swr_rows: pd.DataFrame, no_swr_rows: pd.DataFrame, visits: pd.DataFrame
) -> Stretch:
    """The bins of the stretch ``visits`` from one session's rows of each kind."""
    rows = _with_no_swr(swr_rows, no_swr_rows)
    first = visits.iloc[0]
    same_session = np.logical_and.reduce(
        [rows[key].astype(str) == str(first[key]) for key in SESSION_KEY]
    )
    rows = rows[same_session & rows[vr.UNIT].isin(visits[vr.UNIT])]
    rows = rows.sort_values("bin_start_s").reset_index(drop=True)
    return Stretch(visits=visits.reset_index(drop=True), rows=rows)


def time_window(stretch: Stretch) -> tuple[float, float]:
    """The times every track draws (s): the stretch's first poke-in less
    :data:`MARGIN_S` to its final poke-out plus :data:`MARGIN_S`."""
    return (
        float(stretch.visits["start_s"].iloc[0]) - MARGIN_S,
        float(stretch.visits["end_s"].iloc[-1]) + MARGIN_S,
    )


def max_in_windows(
    time: np.ndarray, values: np.ndarray, window_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """A trace reduced to its maximum in consecutive windows.

    Each window holds the number of samples nearest to ``window_s`` at the
    trace's median sampling step (at least one); the last window may be
    shorter. A NaN is ignored unless the whole window is NaN.

    Parameters
    ----------
    time : np.ndarray, shape (n_samples,)
        Increasing times (s).
    values : np.ndarray, shape (n_samples,)
    window_s : float
        The window's length (s).

    Returns
    -------
    window_time : np.ndarray, shape (n_windows,)
        Each window's first time.
    peak : np.ndarray, shape (n_windows,)
        Each window's maximum.
    """
    time = np.asarray(time, dtype=float)
    values = np.asarray(values, dtype=float)
    step = float(np.median(np.diff(time))) if time.size > 1 else window_s
    n = max(1, int(round(window_s / step)))
    starts = np.arange(0, time.size, n)
    with np.errstate(invalid="ignore"):
        peak = np.fmax.reduceat(values, starts) if starts.size else values[:0]
    return time[starts], peak


# --- The animal's behavior ---------------------------------------------------


@dataclass(frozen=True)
class Behavior:
    """What the animal and its hippocampus did over the stretch's
    :func:`time_window`.

    Attributes
    ----------
    position : pd.DataFrame
        Indexed by time (s): ``linear_position`` (cm, the decode's
        linearization) and ``head_speed`` (cm/s).
    pokes : pd.DataFrame
        One row per beam break at a well (a nose in the port): ``start_time``,
        ``end_time`` (s) and ``well``.
    pumps : pd.DataFrame
        One row per reward pump onset: ``start_time`` (s) and ``well``.
    track_graph : nx.Graph
        The decode's track, with ``distance``, ``edge_id`` on each edge and
        ``pos`` (cm, in the room) on each node.
    edge_order : list of 2-tuples
        The decode's linearization edge order.
    edge_spacing : float or list of float
        The decode's linearization edge spacing (cm).
    head_position : pd.DataFrame
        The session's head in the room, ``head_position_x`` and
        ``head_position_y`` (cm), drawn faintly under the 2D track.
    decode : pd.DataFrame
        Indexed by time (s), the decode frame's columns of
        :data:`DECODE_COLUMNS`.
    """

    position: pd.DataFrame
    pokes: pd.DataFrame
    pumps: pd.DataFrame
    track_graph: nx.Graph
    edge_order: list
    edge_spacing: float | list[float]
    head_position: pd.DataFrame
    decode: pd.DataFrame

    @property
    def arms(self) -> pd.DataFrame:
        """:func:`arm_ranges` of the decode's track."""
        return arm_ranges(self.track_graph, self.edge_order, self.edge_spacing)


def arm_ranges(
    track_graph: nx.Graph, edge_order: list, edge_spacing: float | list[float]
) -> pd.DataFrame:
    """Where each arm lies on the linearized track.

    The arms follow ``edge_order``, each its edge's ``distance`` long, with
    ``edge_spacing`` cm between consecutive arms, as the linearization lays
    them out. An edge ``(u, v)`` runs from ``u`` at its start to ``v`` at its
    end.

    Parameters
    ----------
    track_graph : nx.Graph
        The track, with ``distance`` and ``edge_id`` on each edge.
    edge_order : list of 2-tuples
    edge_spacing : float or list of float
        One gap for all, or one per pair of consecutive arms.

    Returns
    -------
    pd.DataFrame
        One row per arm in ``edge_order``: ``arm`` (the edge id),
        ``start_cm``, ``end_cm``, ``patch`` and ``well`` (the well at the
        arm's end, -1 for an arm between two junctions) and ``well_cm`` (the
        well's place, NaN for no well).
    """
    n = len(edge_order)
    gaps = (
        [float(edge_spacing)] * (n - 1)
        if np.isscalar(edge_spacing)
        else [float(g) for g in edge_spacing]
    )
    rows = []
    start = 0.0
    for k, (u, v) in enumerate(edge_order):
        end = start + float(track_graph.edges[u, v]["distance"])
        arm = int(track_graph.edges[u, v]["edge_id"])
        well = next((node for node in (v, u) if track_graph.degree(node) == 1), -1)
        rows.append(
            {
                "arm": arm,
                "start_cm": start,
                "end_cm": end,
                "patch": TRACK_SEGMENT_TO_PATCH[arm],
                "well": int(well),
                "well_cm": np.nan if well == -1 else (end if well == v else start),
            }
        )
        if k < n - 1:
            start = end + gaps[k]
    return pd.DataFrame(rows)


# --- The event history -------------------------------------------------------


def _distinct(values: np.ndarray) -> np.ndarray:
    """The sorted values, one of each group within :data:`END_TOLERANCE_S`."""
    values = np.sort(values)
    if values.size == 0:
        return values
    return values[np.concatenate([[True], np.diff(values) > END_TOLERANCE_S])]


def event_intervals(rows: pd.DataFrame) -> pd.DataFrame:
    """Each event start of the rows with its end, from the rows' lags.

    A start is a bin of a kind's response; it is placed at that bin's first
    at-risk instant (``risk_start_s``), the model's 15 ms grid. The ends of a
    kind are the times that the lags of every bin of the visit give
    (``risk_start_s`` less each lag of the kind's column of :data:`_KINDS`);
    an event's end is the first of its kind after its start, if it comes
    before the next start of either kind. Otherwise (no later bin of the
    visit within 5 s of it) the end is not known.

    Parameters
    ----------
    rows : pd.DataFrame
        A stretch's rows (:class:`Stretch`), the SWR rows' lags with the No
        SWR rows' response (``no_swr_count``).

    Returns
    -------
    pd.DataFrame
        One row per event in time order: ``well_visit_id``, ``kind``,
        ``start_s``, ``end_s`` (NaN if not known) and ``row`` (the label of
        its start bin in ``rows``).
    """
    events = []
    for visit, part in rows.sort_values("bin_start_s").groupby(vr.UNIT, sort=False):
        risk = part["risk_start_s"].to_numpy(dtype=float)
        starts = []
        for kind, column, lags, _ in _KINDS:
            ends = _distinct(
                np.concatenate(
                    [r - np.asarray(lag, dtype=float)
                     for r, lag in zip(risk, part[lags], strict=True)]
                )
            )  # fmt: skip
            for label in part.index[part[column].to_numpy(dtype=float) > 0]:
                starts.append(
                    (float(part.at[label, "risk_start_s"]), kind, ends, label)
                )
        starts.sort(key=lambda start: start[0])
        for i, (start, kind, ends, label) in enumerate(starts):
            after = ends[ends > start + END_TOLERANCE_S]
            limit = starts[i + 1][0] if i + 1 < len(starts) else np.inf
            end = float(after[0]) if after.size and after[0] <= limit else np.nan
            events.append({vr.UNIT: visit, "kind": kind, "start_s": start,
                           "end_s": end, "row": label})  # fmt: skip
    return pd.DataFrame(events, columns=[vr.UNIT, "kind", "start_s", "end_s", "row"])


@dataclass(frozen=True)
class HistoryWindow:
    """The window the event history inset enlarges.

    Attributes
    ----------
    events : pd.DataFrame
        Its events (:func:`event_intervals`), the last the one whose start
        bin is the moment.
    now : pd.Series
        The moment: the bin of the last event's start, whose lags the arrows
        draw; it is read at its first at-risk instant (``risk_start_s``).
    start_s, end_s : float
        The window's time (s): its first event's start less
        :data:`HISTORY_PAD_S` to its last event's end plus it.
    """

    events: pd.DataFrame
    now: pd.Series
    start_s: float
    end_s: float


def choose_history_window(rows: pd.DataFrame) -> HistoryWindow:
    """The window of the event history inset.

    The moments are the starts of the events of the rewarded visits whose bin
    holds a past event of each kind. A moment's window holds its past events
    (each lag of its bin is a known event's end) and its own event; it is
    taken only if every event of the visit between them is one of these and
    every end is known, so that the arrows are all the lags the bin stores,
    and if it spans at most :data:`HISTORY_WINDOW_MAX_S`. Of these, the
    window with the fewest events, so that it stays readable; the first in
    time on ties.

    Raises
    ------
    ValueError
        If no moment has such a window.
    """
    events = event_intervals(rows)
    best = None
    for _, part in events.groupby(vr.UNIT, sort=False):
        part = part.reset_index(drop=True)
        for i, event in part.iterrows():
            now = rows.loc[event["row"]]
            if now[vr.VISIT_REWARDED] != 1 or not np.isfinite(event["end_s"]):
                continue
            lags = {kind: np.asarray(now[column], dtype=float)
                    for kind, _, column, _ in _KINDS}  # fmt: skip
            if any(lag.size == 0 for lag in lags.values()):
                continue
            past = []
            for kind, lag in lags.items():
                mine = part.iloc[:i][part["kind"].iloc[:i] == kind]
                for end in float(now["risk_start_s"]) - lag:
                    match = mine.index[np.abs(mine["end_s"] - end) <= END_TOLERANCE_S]
                    past += list(match)
            if len(past) != sum(lag.size for lag in lags.values()) or not past:
                continue
            window = part.iloc[min(past) : i + 1]
            if len(window) != len(past) + 1 or window["end_s"].isna().any():
                continue
            if event["end_s"] - window["start_s"].iloc[0] > HISTORY_WINDOW_MAX_S:
                continue
            if best is None or len(window) < len(best[0]):
                best = (window, now)
    if best is None:
        raise ValueError(
            "no moment of a rewarded visit has a past event of each kind within "
            f"{HISTORY_WINDOW_MAX_S:g} s and every end known"
        )
    window, now = best
    return HistoryWindow(
        events=window.reset_index(drop=True),
        now=now,
        start_s=float(window["start_s"].iloc[0]) - HISTORY_PAD_S,
        end_s=float(window["end_s"].iloc[-1]) + HISTORY_PAD_S,
    )


# --- Drawing -----------------------------------------------------------------


def lag_cells(stretch: Stretch) -> pd.DataFrame:
    """The cells of the reward-on-earlier-visits raster.

    For each visit of the stretch, read from its first row, one cell per lag
    ``k`` (1 to 10, the visit ``k`` back) with an outcome: ``rewarded`` True
    for +1/2 (a reward), False for -1/2 (an omission). A lag of 0 (no such
    visit) has no cell.

    Returns
    -------
    pd.DataFrame
        ``well_visit_id``, ``lag``, ``rewarded``.
    """
    first = stretch.rows.groupby(vr.UNIT, sort=False).first()
    cells = []
    for visit in stretch.visits[vr.UNIT]:
        for k, column in enumerate(vr.PAST_OUTCOME_COLUMNS, start=1):
            value = float(first.loc[visit, column])
            if value != 0 and np.isfinite(value):
                cells.append({vr.UNIT: int(visit), "lag": k, "rewarded": value > 0})
    return pd.DataFrame(cells, columns=[vr.UNIT, "lag", "rewarded"])


def _frame(
    ax: Axes, label: str | None, lo: float, hi: float, ticks, names=None
) -> None:
    """A track's frame: no x axis, the y range and its ticks (named by
    ``names`` when given), the label at the left."""
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks)
    ax.tick_params(axis="y", labelsize=SMALL, length=1.5, pad=1)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    for side in ("bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    if names is not None:
        ax.set_yticklabels(names)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    elif ticks:
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        labels = ax.get_yticklabels()
        if len(labels) == 2:
            labels[0].set_va("bottom")
            labels[1].set_va("top")
    else:
        ax.tick_params(axis="y", left=False)
        ax.spines["left"].set_visible(False)
    if label is not None:
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=SMALL)


def _round_top(value: float) -> float:
    """A round top for an axis: 1, 2 or 5 times a power of ten."""
    if not np.isfinite(value) or value <= 0:
        return 1.0
    power = 10 ** np.floor(np.log10(value))
    return float(next(m * power for m in (1, 2, 5, 10) if value <= m * power))


def _right_note(ax: Axes, y: float, text: str, **style) -> None:
    """A note in the margin right of a track, at ``y`` in data units."""
    ax.annotate(
        text, (1.0, y), xycoords=ax.get_yaxis_transform(), xytext=(3, 0),
        textcoords="offset points", ha="left", va="center", fontsize=SMALL,
        annotation_clip=False, **style,
    )  # fmt: skip


def _within(frame: pd.DataFrame, window: tuple[float, float]) -> pd.DataFrame:
    """The rows of a time-indexed frame inside ``window`` (s)."""
    return frame.loc[window[0] : window[1]]


def _inch_box(ax: Axes, left: float, bottom: float, width: float, height: float):
    """A box in inches from the figure's lower left, as an inset's bounds in
    ``ax``'s axes fraction."""
    fig = ax.figure
    to_axes = fig.dpi_scale_trans + ax.transAxes.inverted()
    (x0, y0), (x1, y1) = to_axes.transform(
        [(left, bottom), (left + width, bottom + height)]
    )
    return [x0, y0, x1 - x0, y1 - y0]


def _draw_track_map(ax: Axes, behavior: Behavior) -> Axes:
    """The 2D track over the session's faint head positions, each arm in its
    strip color (``plot_track_graph_2d``), in a box at the figure's left from
    the position row's top; each well's number just outside its node, away
    from its junction."""
    fig = ax.figure
    top_in = ax.get_position().y1 * fig.get_figheight()
    track_map = ax.inset_axes(
        _inch_box(ax, MAP_LEFT_IN, top_in - MAP_HEIGHT_IN, MAP_WIDTH_IN, MAP_HEIGHT_IN),
        label="a|position|map",
    )
    graph = behavior.track_graph
    plot_track_graph_2d(graph, behavior.head_position, track_map,
                        edge_order=behavior.edge_order, reward_well_size=6,
                        occupancy_linewidth=LINE_WIDTH_LIMITS_PT[0])  # fmt: skip
    for line in track_map.lines[1:]:
        line.set_linewidth(1.0)
    track_map.set_anchor("NW")
    for well in (n for n in graph.nodes if graph.degree(n) == 1):
        (junction,) = graph.neighbors(well)
        away = np.subtract(graph.nodes[well]["pos"], graph.nodes[junction]["pos"])
        offset = WELL_NUMBER_PT * away / np.hypot(*away)
        track_map.annotate(
            f"{well}", graph.nodes[well]["pos"], xytext=tuple(offset),
            textcoords="offset points", ha="center", va="center", fontsize=SMALL,
            annotation_clip=False, gid=f"map|well|{well}",
        )  # fmt: skip
    return track_map


def thin_by_time(time: np.ndarray, step: float) -> np.ndarray:
    """Which samples to keep: the first of each ``step`` of time.

    Parameters
    ----------
    time : np.ndarray, shape (n_time,)
        Increasing sample times (s).
    step : float
        The step (s), counted from the first sample.

    Returns
    -------
    np.ndarray of bool, shape (n_time,)
    """
    if time.size == 0:
        return np.zeros(0, dtype=bool)
    bins = np.floor((time - time[0]) / step + 1e-9)
    return np.r_[True, np.diff(bins) > 0]


def _draw_position(
    ax: Axes, behavior: Behavior, zero: float, window: tuple[float, float], label: str
) -> None:
    """The animal's linearized position as magenta points, one per
    :data:`POSITION_STEP_S` (a line would join the samples across the gaps
    between arms), over the arms, each a light band in its patch's tint with
    each patch named at the right; keyed by the linearized track as a strip
    flush to its left (the same edge order, spacing and y limits, no ticks),
    and by the 2D track with the wells numbered at the panel's left."""
    arms = behavior.arms
    top = float(arms["end_cm"].max())
    for arm in arms.itertuples():
        ax.axhspan(arm.start_cm, arm.end_cm, color=PATCH_COLORS[arm.patch],
                   alpha=PATCH_ALPHA, lw=0, zorder=0,
                   gid=f"position|arm|{arm.arm}")  # fmt: skip
    for patch, group in arms.groupby("patch"):
        middle = (group["start_cm"].min() + group["end_cm"].max()) / 2
        _right_note(ax, middle, f"patch {patch}", gid=f"position|patch|{patch}")
    position = _within(behavior.position, window)
    time = position.index.to_numpy()
    kept = thin_by_time(time, POSITION_STEP_S)
    ax.scatter(time[kept] - zero, position["linear_position"].to_numpy()[kept],
               s=POSITION_POINT_SIZE, color=ANIMAL_COLOR, lw=0, zorder=2,
               rasterized=True, gid="position|animal")  # fmt: skip
    _frame(ax, None, 0.0, top, [])
    fig = ax.figure
    box = ax.get_position()
    left_in = box.x0 * fig.get_figwidth()
    strip = ax.inset_axes(
        _inch_box(ax, left_in - STRIP_GAP_IN - STRIP_IN, box.y0 * fig.get_figheight(),
                  STRIP_IN, box.height * fig.get_figheight()),
        label="a|position|strip",
    )  # fmt: skip
    plot_linear_track_graph_strip(
        behavior.track_graph, behavior.edge_order, behavior.edge_spacing, ax=strip,
        max_position=top, node_size=4, edge_linewidth=1.5,
    )  # fmt: skip
    # the strip is the key: no ticks, which would crowd the 2D map
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    strip.patch.set_visible(False)
    strip.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=SMALL,
                     labelpad=2)  # fmt: skip
    _draw_track_map(ax, behavior)


def _draw_speed(
    ax: Axes, behavior: Behavior, zero: float, window: tuple[float, float], label: str
) -> None:
    """The speed as a filled gray trace, with the line the event rule uses."""
    position = _within(behavior.position, window)
    speed = position["head_speed"].to_numpy(dtype=float)
    top = _round_top(float(np.nanmax(speed)))
    ax.fill_between(position.index.to_numpy() - zero, speed, color="0.7",
                    lw=0, gid="speed")  # fmt: skip
    threshold = DEFAULT_IMMOBILITY_THRESHOLD_CM_PER_SEC
    ax.axhline(threshold, color="black", lw=0.5, ls=(0, (1, 1)), gid="speed|threshold")
    _right_note(ax, threshold, f"{threshold:g} cm/s")
    _frame(ax, label, 0, top, [0, top])


def _draw_ports(
    ax: Axes, behavior: Behavior, zero: float, window: tuple[float, float]
) -> None:
    """Each beam break at a well as a bar, each pump onset as a tick, cut to
    the window."""
    lo, hi = window
    pokes = behavior.pokes
    pokes = pokes[(pokes["end_time"] > lo) & (pokes["start_time"] < hi)]
    starts = pokes["start_time"].clip(lower=lo)
    ends = pokes["end_time"].clip(upper=hi)
    ax.broken_barh(
        list(zip(starts - zero, ends - starts, strict=True)),
        (-0.3, 0.6), facecolors="0.3", lw=0, gid="ports|poke",
    )  # fmt: skip
    pumps = behavior.pumps["start_time"].to_numpy(dtype=float)
    pumps = pumps[(pumps >= lo) & (pumps <= hi)] - zero
    ax.plot(pumps, np.ones(pumps.size), "|", ms=5, mew=THIN, color="black",
            gid="ports|pump")  # fmt: skip
    _frame(ax, None, -0.6, 1.6, [0, 1], names=["Nose in port", "Reward pump"])


def _draw_visit_boxes(
    ax: Axes, rows: pd.DataFrame, visits: pd.DataFrame, zero: float, label: str
) -> None:
    """A box per well visit, first poke-in to final poke-out, in the one
    neutral :data:`VISIT_BOX` with its well's number (the visit's rows'
    ``visit_well``)."""
    wells = rows.groupby(vr.UNIT, sort=False)[vr.WELL].first()
    for visit in visits.itertuples():
        unit = int(getattr(visit, vr.UNIT))
        well = int(wells.loc[unit])
        left = visit.start_s - zero
        ax.add_patch(
            Rectangle((left, 0.0), visit.duration_s, 1.0,
                      facecolor=VISIT_BOX,
                      edgecolor="none", gid=f"visits|{unit}")
        )  # fmt: skip
        ax.text(left + visit.duration_s / 2, 0.5, f"{well}", ha="center",
                va="center", fontsize=SMALL, gid="visits|well")  # fmt: skip
    _frame(ax, label, 0, 1, [])


def _draw_nonlocal(
    ax: Axes, behavior: Behavior, zero: float, window: tuple[float, float], label: str
) -> None:
    """The decoder's non-local probability (Continuous plus Fragmented), its
    maximum in each :data:`WINDOW_S`, filled in the non-local states' color,
    with the line the event rule uses."""
    decode = _within(behavior.decode, window)
    time, peak = max_in_windows(
        decode.index.to_numpy(), nonlocal_probability(decode).to_numpy(), WINDOW_S
    )
    ax.fill_between(time - zero, peak, step="post", color=COLORS["Non-Local"], lw=0,
                    rasterized=True, gid="nonlocal")  # fmt: skip
    ax.axhline(DEFAULT_NON_LOCAL_THRESHOLD, color="black", lw=0.5, ls=(0, (1, 1)),
               gid="nonlocal|threshold")  # fmt: skip
    _right_note(ax, DEFAULT_NON_LOCAL_THRESHOLD, f"{DEFAULT_NON_LOCAL_THRESHOLD:g}")
    _frame(ax, label, 0, 1, [0, 1])


def _draw_ripple(
    ax: Axes, behavior: Behavior, zero: float, window: tuple[float, float], label: str
) -> None:
    """The ripple power (z), its maximum in each :data:`WINDOW_S`, as a thin
    dark trace, the windows that hold a detected SWR drawn over it as bars in
    the SWR color, with the SWR detector's threshold as Figure 2 draws it."""
    decode = _within(behavior.decode, window)
    power, swr_label = DECODE_COLUMNS["ripple"]
    time, peak = max_in_windows(
        decode.index.to_numpy(), decode[power].to_numpy(), WINDOW_S
    )
    _, detected = max_in_windows(
        decode.index.to_numpy(),
        (decode[swr_label].to_numpy() > 0).astype(float),
        WINDOW_S,
    )
    ax.plot(time - zero, peak, color="black", lw=0.5, drawstyle="steps-post",
            rasterized=True, gid="ripple")  # fmt: skip
    swr = detected > 0
    ax.vlines(time[swr] - zero, RIPPLE_RANGE_Z[0], peak[swr], color=COLORS["SWR"],
              lw=0.5, rasterized=True, gid="ripple|swr")  # fmt: skip
    ax.axhline(SWR_THRESHOLD_Z, color=COLORS["SWR"], lw=0.5, ls="--",
               gid="ripple|threshold")  # fmt: skip
    _right_note(ax, SWR_THRESHOLD_Z, "threshold", color=COLORS["SWR"])
    _frame(ax, label, *RIPPLE_RANGE_Z, [0, 5])
    # a thin track names one tick, as Figure 2's ripple strip does
    ax.set_yticklabels(["", "5"])
    ax.get_yticklabels()[1].set_va("center")


def _draw_events(ax: Axes, x: np.ndarray, rows: pd.DataFrame) -> None:
    """A tick at each bin that holds an event start, SWR above No SWR, the
    rows named in the kinds' colors."""
    for kind, column, y in (("SWR", vr.RESPONSE, 1.0), ("No SWR", NO_SWR_COUNT, 0.0)):
        starts = rows[column].to_numpy(dtype=float) > 0
        ax.plot(x[starts], np.full(starts.sum(), y), "|", ms=5, mew=THIN,
                color=COLORS[kind], gid=f"events|{kind}")  # fmt: skip
    _frame(ax, None, -0.6, 1.6, [0, 1], names=["No SWR start", "SWR start"])
    for text, kind in zip(ax.get_yticklabels(), ("No SWR", "SWR"), strict=True):
        text.set_color(COLORS[kind])


def _per_visit_lines(
    ax: Axes, x: np.ndarray, rows: pd.DataFrame, column: str, gid: str
) -> None:
    """One line per visit of ``column`` against ``x`` (no line between
    visits)."""
    for visit in pd.unique(rows[vr.UNIT]):
        mask = (rows[vr.UNIT] == visit).to_numpy()
        ax.plot(x[mask], rows.loc[mask, column].to_numpy(dtype=float),
                color="black", lw=THIN, gid=gid, clip_on=False)  # fmt: skip


def _draw_reward(ax: Axes, rows: pd.DataFrame, zero: float, label: str) -> None:
    """The reward on this visit, a step per visit from its first bin's start
    to its last bin's end."""
    for visit in pd.unique(rows[vr.UNIT]):
        part = rows[rows[vr.UNIT] == visit]
        x = np.append(part["bin_start_s"].to_numpy(), part["bin_end_s"].iloc[-1]) - zero
        y = part[vr.REWARD].to_numpy(dtype=float)
        ax.step(x, np.append(y, y[-1]), where="post", color="black", lw=THIN,
                gid="reward", clip_on=False)  # fmt: skip
    _frame(ax, label, 0, 1, [0, 1])


def _draw_count(
    ax: Axes, rows: pd.DataFrame, visits: pd.DataFrame, track: str, zero: float,
    label: str,
) -> None:  # fmt: skip
    """A count written as a number at the middle of each visit; nothing where
    it does not apply, and the words saying so once."""
    first = rows.groupby(vr.UNIT, sort=False).first()
    middles = ((visits["start_s"] + visits["end_s"]) / 2 - zero).to_numpy()
    missing = []
    for visit, middle in zip(visits[vr.UNIT], middles, strict=True):
        if track in _APPLIES and first.loc[visit, _APPLIES[track]] != 1:
            missing.append(middle)
            continue
        value = float(first.loc[visit, TRACK_COLUMNS[track]])
        ax.text(middle, 0.5, f"{value:g}", ha="center", va="center", fontsize=SMALL,
                gid=f"{track}|{int(visit)}")  # fmt: skip
    if missing:
        ax.text((min(missing) + max(missing)) / 2, 0.5, _NOT_YET[track], ha="center",
                va="center", fontsize=SMALL, color="0.4", gid=f"{track}|not yet")  # fmt: skip
    _frame(ax, label, 0, 1, [])


def _draw_earlier(
    ax: Axes, stretch: Stretch, zero: float, label: str
) -> None:  # fmt: skip
    """For each visit a column of cells at its middle, the row ``k`` the
    visit ``k`` back (1 at the top): filled where that visit was rewarded,
    open where it was not, none where there was no such visit."""
    visits = stretch.visits.set_index(vr.UNIT)
    n_lags = len(vr.PAST_OUTCOME_COLUMNS)
    for cell in lag_cells(stretch).itertuples():
        visit = visits.loc[getattr(cell, vr.UNIT)]
        middle = (visit["start_s"] + visit["end_s"]) / 2 - zero
        ax.add_patch(
            Rectangle(
                (middle - CELL_S / 2, cell.lag - 0.32), CELL_S, 0.64,
                facecolor="0.2" if cell.rewarded else "white",
                edgecolor="0.2" if cell.rewarded else "0.55",
                lw=0.5, gid=f"earlier|{getattr(cell, vr.UNIT)}|{cell.lag}|"
                f"{'rewarded' if cell.rewarded else 'not'}",
            )
        )  # fmt: skip
    ax.set_ylim(n_lags + 0.6, 0.4)
    for side in ("top", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.yaxis.tick_right()
    ax.set_yticks([1, 5, 10])
    ax.tick_params(axis="y", labelsize=SMALL, length=1.5, pad=1)
    ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=SMALL)
    ax.yaxis.set_label_position("left")
    ax.annotate(
        "visits\nback", (1.0, 0.5), xycoords="axes fraction", xytext=(12, 0),
        textcoords="offset points", ha="left", va="center", fontsize=SMALL,
        annotation_clip=False,
    )  # fmt: skip


def draw_history_inset(
    events_ax: Axes, window: HistoryWindow, zero: float
) -> Axes:  # fmt: skip
    """The event history inset, right of the event rows.

    A light box marks the window on the event rows (time on their axis, from
    ``zero``); the same box holds the inset's events, and two dotted leader
    lines join the boxes. The inset's time is from the moment
    (``window.now``); its two levels sit at the heights of the rows' two
    levels. Each event is a bar in its kind's color from its start to its
    end. A gray line marks the moment, and a gray arrow on each past event's
    level runs from its end to the moment (an older one of the same kind a
    little lower). Each kind's words are written below in its color, then a
    scale bar and the history's reach.

    Raises
    ------
    ValueError
        If an arrow's length is not the lag the moment's bin stores.

    Returns
    -------
    Axes
        The inset, labeled ``a|history``.
    """
    fig = events_ax.figure
    fig_w, fig_h = fig.get_size_inches()
    rows_box = events_ax.get_position()
    lo, hi = events_ax.get_ylim()
    per_in = (hi - lo) / (rows_box.height * fig_h)
    left_in = rows_box.x1 * fig_w + INSET_GAP_IN
    top_in = rows_box.y1 * fig_h
    ax = fig.add_axes(
        (left_in / fig_w, (top_in - INSET_HEIGHT_IN) / fig_h,
         INSET_WIDTH_IN / fig_w, INSET_HEIGHT_IN / fig_h),
        label="a|history",
    )  # fmt: skip
    ax.axis("off")
    now = float(window.now["risk_start_s"])
    x0, x1 = window.start_s - now, window.end_s - now
    ax.set_xlim(x0, x1)
    ax.set_ylim(hi - INSET_HEIGHT_IN * per_in, hi)
    line = 1.15 * SMALL / 72 * per_in  # one line of text, in the rows' units

    box = {"facecolor": "none", "edgecolor": ZOOM_GRAY, "lw": 0.5, "clip_on": False}
    ax.add_patch(Rectangle((x0, lo), x1 - x0, hi - lo, gid="history|box", **box))
    events_ax.add_patch(
        Rectangle((window.start_s - zero, lo), window.end_s - window.start_s, hi - lo,
                  gid="history|window", **box)
    )  # fmt: skip
    for y in (lo, hi):
        fig.add_artist(
            ConnectionPatch((window.end_s - zero, y), (x0, y), coordsA=events_ax.transData,
                            coordsB=ax.transData, color=ZOOM_GRAY, lw=0.5, ls=(0, (1, 2)),
                            gid="history|leader")
        )  # fmt: skip

    levels = {kind: level for kind, _, _, level in _KINDS}
    for event in window.events.itertuples():
        ax.add_patch(
            Rectangle((event.start_s - now, levels[event.kind] - 0.3),
                      event.end_s - event.start_s, 0.6, facecolor=COLORS[event.kind],
                      edgecolor="none", gid=f"history|bar|{event.kind}")
        )  # fmt: skip

    arrow = {"arrowstyle": "-|>", "color": ARROW_GRAY, "lw": 0.5, "shrinkA": 0,
             "shrinkB": 0, "mutation_scale": 4}  # fmt: skip
    past = window.events.iloc[:-1]
    for kind, _, column, level in _KINDS:
        mine = past[past["kind"] == kind].sort_values("end_s", ascending=False)
        lengths = now - mine["end_s"].to_numpy()
        stored = np.sort(np.asarray(window.now[column], dtype=float))
        if not np.allclose(np.sort(lengths), stored, atol=END_TOLERANCE_S, rtol=0):
            raise ValueError(
                f"the {kind} arrows {lengths} are not the stored lags {stored}"
            )
        # on the kind's level from each end to the moment; an older one lower
        for k, end in enumerate(mine["end_s"] - now):
            y = level - 0.2 * k
            ax.annotate("", xy=(0.0, y), xytext=(end, y), arrowprops=arrow,
                        gid=f"history|arrow|{kind}", annotation_clip=False)  # fmt: skip
    ax.plot([0.0, 0.0], [hi, lo - 0.2 * line], color=ARROW_GRAY, lw=0.5,
            gid="history|now")  # fmt: skip
    ax.text(-0.02 * (x1 - x0), lo - 0.1 * line, "now", fontsize=SMALL,
            color=ARROW_GRAY, ha="right", va="top", gid="history|moment")  # fmt: skip
    y = lo - 1.2 * line
    for kind, _, _, _ in _KINDS:
        label = HISTORY_LABELS[kind]
        ax.text(x0, y, label, fontsize=SMALL, color=COLORS[kind], ha="left",
                va="top", gid=f"history|label|{kind}")  # fmt: skip
        y -= (label.count("\n") + 1.3) * line
    scale = 0.5 if x1 - x0 >= 1.0 else 0.1
    y -= 0.3 * line
    ax.plot([x0, x0 + scale], [y, y], color="black", lw=0.5, gid="history|scale")
    ax.text(x0 + scale + 0.04 * (x1 - x0), y, f"{scale:g} s", fontsize=SMALL,
            ha="left", va="center")  # fmt: skip
    ax.text(x0, y - 0.6 * line, f"counted up\nto {MAX_LAG_S:g} s back",
            fontsize=SMALL, ha="left", va="top", gid="history|reach")  # fmt: skip
    return ax


def draw_stretch(
    axes: Mapping[str, Axes], stretch: Stretch, behavior: Behavior
) -> None:
    """The panel: every track of :data:`TRACKS` over the stretch, on one real
    time axis in seconds from the stretch's first poke-in, each visit shaded
    in one light column from the well-visit row (its key) down.

    Parameters
    ----------
    axes : Mapping[str, Axes]
        Each track's axes, by name (:func:`figure_axes`).
    stretch : Stretch
    behavior : Behavior
        The animal's behavior over :func:`time_window` of the stretch.
    """
    rows, visits = stretch.rows, stretch.visits
    zero = float(visits["start_s"].iloc[0])
    x = rows["mid_s"].to_numpy() - zero
    labels = {name: label for name, label, _ in TRACKS}
    window = time_window(stretch)

    _draw_position(axes["position"], behavior, zero, window, labels["position"])
    _draw_visit_boxes(axes["visits"], rows, visits, zero, labels["visits"])
    _draw_speed(axes["speed"], behavior, zero, window, labels["speed"])
    _draw_ports(axes["ports"], behavior, zero, window)
    _draw_nonlocal(axes["nonlocal"], behavior, zero, window, labels["nonlocal"])
    _draw_ripple(axes["ripple"], behavior, zero, window, labels["ripple"])
    _draw_events(axes["events"], x, rows)
    _draw_reward(axes["reward"], rows, zero, labels["reward"])

    clock_top = _round_top(float(visits["duration_s"].max()))
    for track in ("arrival", "leaving"):
        _per_visit_lines(axes[track], x, rows, TRACK_COLUMNS[track], track)
        _frame(axes[track], labels[track], 0, clock_top, [0, clock_top])
    _per_visit_lines(axes["value"], x, rows, VALUE, "value")
    _frame(axes["value"], labels["value"], 0, 1, [0, 1])
    top = _round_top(float(np.nanmax(rows[UNCERTAINTY])))
    _per_visit_lines(axes["uncertainty"], x, rows, UNCERTAINTY, "uncertainty")
    _frame(axes["uncertainty"], labels["uncertainty"], 0, top, [0, top])
    for track in _COUNTS:
        _draw_count(axes[track], rows, visits, track, zero, labels[track])
    _draw_earlier(axes["earlier"], stretch, zero, labels["earlier"])

    lo, hi = window
    for ax in axes.values():
        ax.set_xlim(lo - zero, hi - zero)
    bottom = axes["earlier"]
    _shade_visits(axes, visits, zero)
    bottom.spines["bottom"].set_visible(True)
    bottom.tick_params(axis="x", bottom=True, labelbottom=True, labelsize=SMALL)
    bottom.set_xticks(np.arange(0.0, hi - zero, 10.0))
    bottom.set_xlabel("Time from the first visit's poke-in (s)", fontsize=SMALL)
    draw_history_inset(axes["events"], choose_history_window(rows), zero)


def _shade_visits(axes: Mapping[str, Axes], visits: pd.DataFrame, zero: float) -> None:
    """One light column per visit behind the tracks, from the top of the
    well-visit row to the bottom of the last track, gaps between the tracks
    included; the tracks' backgrounds are left out so that it shows."""
    top, bottom = axes["visits"], axes[TRACKS[-1][0]]
    fig = bottom.figure
    transform = blended_transform_factory(bottom.transData, fig.transFigure)
    y0, y1 = bottom.get_position().y0, top.get_position().y1
    for ax in axes.values():
        ax.patch.set_visible(False)
    for visit in visits.itertuples():
        fig.add_artist(
            Rectangle((visit.start_s - zero, y0), visit.duration_s, y1 - y0,
                      transform=transform, facecolor=VISIT_SHADE, edgecolor="none",
                      zorder=-1, gid=f"shade|{int(getattr(visit, vr.UNIT))}")
        )  # fmt: skip


def figure_axes(
    fig: Figure, top_in: float, left_in: float, width_in: float, gap_in: float = 0.025
) -> dict[str, Axes]:
    """One axes per row of :data:`TRACKS`, top to bottom from ``top_in`` (in)
    below the figure's top, ``left_in`` (in) from its left and ``width_in``
    wide, ``gap_in`` between rows; each labeled ``a|<track>``."""
    width, height = fig.get_size_inches()
    axes: dict[str, Axes] = {}
    y = top_in
    for name, _, h in TRACKS:
        axes[name] = fig.add_axes(
            (left_in / width, (height - y - h) / height, width_in / width, h / height),
            label=f"a|{name}",
        )
        y += h + gap_in
    return axes
