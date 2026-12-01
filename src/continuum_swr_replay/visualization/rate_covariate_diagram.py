"""The covariates of the rate series drawn over real visits: panels a and b of
the supplement to Figure 4 (``scripts/figures/generate_supp_figure04.py``).

The drawing reads the stored cohort rows of a rate series run
(``<run>/cohorts/<animal>__<kind>.pkl``: per session, the model's in-visit
bins with every covariate column, ``visit_rate.CohortRows``), one stretch of
consecutive well visits of one session, chosen by stated criteria
(:func:`choose_stretch`). Each track draws one column of those rows as the
model has it (:data:`TRACK_COLUMNS`); nothing is computed but where to draw
it. The event starts are the bins of each kind's rows that hold a start (the
response, ``count``), so they are placed on the model's bins.

Panel a (:func:`draw_stretch`) stacks the tracks on one time axis, the time in
each visit, with the runs between visits drawn short (gray); the visit panel b
enlarges is outlined dashed, the visit whose earlier rewards are drawn solid. Panel b
(:func:`draw_inside_visit`) enlarges one rewarded visit of the stretch and
draws the event history of one moment of it: the time from each past event's
end of each kind, up to the 5 s the model reaches back
(``history_lags_same_kind_s`` and ``history_lags_other_kind_s`` of the SWR
rows: the same kind is SWR, the other No SWR).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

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
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING
from continuum_swr_replay.visualization.palettes import COLORS

__all__ = [
    "ARRIVAL_HELD_S",
    "LEAVING_HELD_S",
    "N_VISITS",
    "PATCH_COLORS",
    "SESSION_KEY",
    "Stretch",
    "TRACKS",
    "TRACK_COLUMNS",
    "choose_moment",
    "choose_stretch",
    "choose_visit",
    "one_rule_change",
    "draw_inside_visit",
    "draw_stretch",
    "draw_track_map",
    "stretch_of",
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

#: Each patch's color: three muted colors that are not the two event colors.
PATCH_COLORS: dict[int, str] = {1: "#9db4cf", 2: "#a9c7a0", 3: "#d8cc96"}

#: Where each clock is held in the model (s): beyond it the curve is flat
#: (``visit_rate.CLOCK_BASES``).
ARRIVAL_HELD_S = vr.CLOCK_BASES[vr.ARRIVAL][1]
LEAVING_HELD_S = vr.CLOCK_BASES[vr.LEAVING][1]

#: The tracks of panel a, top to bottom: name, label (Figure 4's words) and
#: height (in).
TRACKS: tuple[tuple[str, str, float], ...] = (
    ("well", "Well", 0.24),
    ("events", "Event starts", 0.15),
    ("reward", "Reward on this visit", 0.17),
    ("arrival", "Time since arrival (s)\nheld at 20 s", 0.2),
    ("leaving", "Time until leaving (s)\nheld at 3 s", 0.2),
    ("value", "Value", 0.16),
    ("uncertainty", "Uncertainty", 0.16),
    ("visit_number", "Visit number in the session", 0.16),
    ("patch_switch", "Visits since a patch switch", 0.16),
    ("rule_change", "Trials since a rule change", 0.16),
    ("earlier", "Reward on earlier visits", 0.36),
)

#: The cohort column each track draws. The event starts are the response of
#: each kind's rows; the reward on earlier visits the lags of
#: ``visit_rate.PAST_OUTCOME_COLUMNS`` (+1/2 a reward, -1/2 an omission).
TRACK_COLUMNS: dict[str, str] = {
    "well": vr.WELL,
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

#: Where a count curve applies: the rows after the session's first real
#: change (``visit_rate.APPLIES``); before it the count is drawn dashed.
_APPLIES = {"patch_switch": AFTER_PATCH_SWITCH, "rule_change": AFTER_RULE_CHANGE}

#: The no-SWR rows' response, joined to the SWR rows.
NO_SWR_COUNT = "no_swr_count"
#: The drawn width of each run between two visits (s of the time axis).
RUN_GAP_S = 2.5
#: The scale bar of panel a's time axis (s).
SCALE_S = 5.0
#: The thin lines' width (pt) and the gray of the runs and arrows.
THIN = 0.6
RUN_GRAY = "#efefef"
ARROW_GRAY = "0.35"
SMALL = 6

_ROW_COLUMNS = (
    *SESSION_KEY,
    vr.UNIT,
    "bin_start_s",
    "bin_end_s",
    "risk_start_s",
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
    "history_lags_same_kind_s",
    "history_lags_other_kind_s",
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
      both kinds (the visit panel b enlarges);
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
            "enlarged_visit": int(choose_visit(self)),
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


def choose_visit(stretch: Stretch) -> int:
    """The visit panel b enlarges (its ``well_visit_id``): of the rewarded
    visits with event starts of both kinds, the one with the most starts of
    the rarer kind, the first if tied."""
    visits = stretch.visits
    both = visits[
        (visits["rewarded"] == 1) & (visits["n_swr"] > 0) & (visits["n_no_swr"] > 0)
    ]
    if both.empty:
        raise ValueError("the stretch has no rewarded visit with events of both kinds")
    rarer = np.minimum(both["n_swr"], both["n_no_swr"])
    return int(both.loc[rarer.idxmax(), vr.UNIT])


def choose_moment(stretch: Stretch, visit: int) -> pd.Series:
    """The bin of ``visit`` whose event history panel b draws: of its bins
    with a past event of each kind, those at least the history's reach
    (5 s) after the poke-in if any, the one with the fewest past events, the
    first if tied."""
    rows = stretch.rows[stretch.rows[vr.UNIT] == visit]
    n_same = rows["history_lags_same_kind_s"].map(len)
    n_other = rows["history_lags_other_kind_s"].map(len)
    both = rows[(n_same > 0) & (n_other > 0)]
    if both.empty:
        raise ValueError(f"visit {visit} has no bin with past events of both kinds")
    late = both[both[vr.ARRIVAL] >= MAX_LAG_S]
    if not late.empty:
        both = late
    total = (n_same + n_other).loc[both.index]
    return both.loc[total.idxmin()]


# --- Drawing -----------------------------------------------------------------


def _offsets(visits: pd.DataFrame) -> dict[int, float]:
    """Each visit's place on panel a's axis: the drawn time of its poke-in,
    the visits' durations with :data:`RUN_GAP_S` between them."""
    durations = visits["duration_s"].to_numpy()
    starts = np.concatenate([[0.0], np.cumsum(durations[:-1] + RUN_GAP_S)])
    return dict(zip(visits[vr.UNIT].astype(int), starts, strict=True))


def _drawn(stretch: Stretch, times: np.ndarray, visit_ids: np.ndarray) -> np.ndarray:
    """Panel a's x of ``times`` in the visits ``visit_ids``."""
    offsets = _offsets(stretch.visits)
    start = stretch.visits.set_index(vr.UNIT)["start_s"]
    ids = np.asarray(visit_ids, dtype=int)
    return (
        np.asarray([offsets[v] for v in ids], dtype=float)
        + np.asarray(times, dtype=float)
        - start.loc[ids].to_numpy()
    )


def _track_axis(ax: Axes, label: str | None, lo: float, hi: float, ticks) -> None:
    """A track's frame: no x axis, the y range and its ticks, the label at the
    left."""
    ax.set_ylim(lo, hi)
    ax.set_yticks(ticks)
    ax.tick_params(axis="y", labelsize=SMALL, length=1.5, pad=1)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    for side in ("bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    if label is None:
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)
    else:
        ax.set_yticklabels([f"{t:g}" for t in ticks])
        labels = ax.get_yticklabels()
        if len(labels) == 2:
            labels[0].set_va("bottom")
            labels[1].set_va("top")
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=SMALL)


def _blank(ax: Axes, label: str | None) -> None:
    _track_axis(ax, label, 0, 1, [])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", left=False)


def _draw_visits_box(
    ax: Axes, visits: pd.DataFrame, x0: np.ndarray, x_pump: np.ndarray
) -> None:
    """The well track: a box per visit in its patch's color with its well
    number, a filled mark at the pump onset of a rewarded visit and an open
    mark on an unrewarded visit."""
    for (_, visit), left, pump in zip(visits.iterrows(), x0, x_pump, strict=True):
        ax.add_patch(
            Rectangle(
                (left, 0.0),
                visit["duration_s"],
                0.55,
                facecolor=PATCH_COLORS[int(visit["patch"])],
                edgecolor="none",
                gid=f"well|{int(visit[vr.UNIT])}",
            )
        )
        ax.text(
            left + visit["duration_s"] / 2, 0.27, f"{int(visit['well'])}",
            ha="center", va="center", fontsize=SMALL, gid="well|label",
        )  # fmt: skip
        if visit["rewarded"] == 1:
            ax.plot(pump, 0.82, "v", ms=3, color="black", mew=0, gid="well|pump")
        else:
            center = left + visit["duration_s"] / 2
            ax.plot(center, 0.82, "v", ms=3, mfc="white", mec="black", mew=0.5,
                    gid="well|no pump")  # fmt: skip


def _per_visit_lines(
    ax: Axes, x: np.ndarray, rows: pd.DataFrame, column: str, gid: str, **style
) -> None:
    """One line per visit of ``column`` against ``x`` (a line does not cross a
    run)."""
    for visit in pd.unique(rows[vr.UNIT]):
        mask = (rows[vr.UNIT] == visit).to_numpy()
        ax.plot(x[mask], rows.loc[mask, column].to_numpy(dtype=float),
                color="black", lw=THIN, gid=gid, clip_on=False, **style)  # fmt: skip


def _draw_events(ax: Axes, x: np.ndarray, rows: pd.DataFrame) -> None:
    """A tick at each bin that holds an event start, SWR above No SWR."""
    for kind, column, y in (("SWR", vr.RESPONSE, 0.72), ("No SWR", NO_SWR_COUNT, 0.25)):
        starts = rows[column].to_numpy(dtype=float) > 0
        ax.plot(x[starts], np.full(starts.sum(), y), "|", ms=4, mew=0.6,
                color=COLORS[kind], gid=f"events|{kind}")  # fmt: skip


def _count_lines(
    ax: Axes, x: np.ndarray, rows: pd.DataFrame, track: str, gid: str
) -> None:
    """A count, solid where its curve applies (after the session's first real
    change) and dashed before."""
    applies = rows[_APPLIES[track]].to_numpy(dtype=float) == 1
    for flag, style in ((True, "-"), (False, (0, (1.5, 1.5)))):
        part = rows[applies == flag]
        if len(part):
            _per_visit_lines(ax, x[applies == flag], part, TRACK_COLUMNS[track],
                             f"{gid}|{'applies' if flag else 'before'}", ls=style)  # fmt: skip


def _nice_top(value: float) -> float:
    """A round top for a count's axis."""
    for step in (5, 10, 20, 50, 100, 200, 500):
        if value <= step:
            return float(step)
    return float(np.ceil(value / 100) * 100)


def draw_stretch(axes: Mapping[str, Axes], stretch: Stretch) -> None:
    """Panel a: every track of :data:`TRACKS` over the stretch.

    Parameters
    ----------
    axes : Mapping[str, Axes]
        Each track's axes, by name, sharing one x axis.
    stretch : Stretch
    """
    rows, visits = stretch.rows, stretch.visits
    x = _drawn(stretch, rows["mid_s"].to_numpy(), rows[vr.UNIT].to_numpy())
    x_start = _drawn(stretch, rows["bin_start_s"].to_numpy(), rows[vr.UNIT].to_numpy())
    offsets = _offsets(visits)
    x0 = np.asarray([offsets[int(v)] for v in visits[vr.UNIT]])
    x_pump = x0 + (visits["pump_s"] - visits["start_s"]).to_numpy()
    end = x0[-1] + visits["duration_s"].iloc[-1]
    labels = {name: label for name, label, _ in TRACKS}

    _blank(axes["well"], labels["well"])
    _draw_visits_box(axes["well"], visits, x0, x_pump)
    axes["well"].add_patch(
        Rectangle((x0[-1], 0.0), visits["duration_s"].iloc[-1], 0.55, facecolor="none",
                  edgecolor="black", lw=0.6, gid="well|highlighted")
    )  # fmt: skip
    enlarged = int(
        np.flatnonzero(visits[vr.UNIT].to_numpy() == choose_visit(stretch))[0]
    )
    axes["well"].add_patch(
        Rectangle((x0[enlarged], 0.0), visits["duration_s"].iloc[enlarged], 0.55,
                  facecolor="none", edgecolor="black", lw=0.6, ls=(0, (2, 1.5)),
                  gid="well|enlarged")
    )  # fmt: skip
    _blank(axes["events"], labels["events"])
    _draw_events(axes["events"], x, rows)

    ax = axes["reward"]
    _track_axis(ax, labels["reward"], 0, 1, [0, 1])
    for visit in pd.unique(rows[vr.UNIT]):
        mask = (rows[vr.UNIT] == visit).to_numpy()
        ax.step(x_start[mask], rows.loc[mask, vr.REWARD].to_numpy(dtype=float),
                where="post", color="black", lw=THIN, gid="reward", clip_on=False)  # fmt: skip

    for track, held in (("arrival", ARRIVAL_HELD_S), ("leaving", LEAVING_HELD_S)):
        ax = axes[track]
        _track_axis(ax, labels[track], 0, MAX_VISIT_S, [0, 20])
        _per_visit_lines(ax, x, rows, TRACK_COLUMNS[track], track)
        ax.axhline(
            held, color=ARROW_GRAY, lw=0.5, ls=(0, (1.5, 1.5)), gid=f"{track}|held"
        )

    _track_axis(axes["value"], labels["value"], 0, 1, [0, 1])
    _per_visit_lines(axes["value"], x, rows, VALUE, "value")
    top = (
        float(np.nanmax(rows[UNCERTAINTY])) if rows[UNCERTAINTY].notna().any() else 0.1
    )
    top = 0.1 if top <= 0.1 else float(np.ceil(top * 10) / 10)
    _track_axis(axes["uncertainty"], labels["uncertainty"], 0, top, [0, top])
    _per_visit_lines(axes["uncertainty"], x, rows, UNCERTAINTY, "uncertainty")

    lo = float(np.nanmin(rows[TRIAL]))
    hi = float(np.nanmax(rows[TRIAL]))
    _track_axis(axes["visit_number"], labels["visit_number"], lo, hi,
                [int(lo), int(hi)])  # fmt: skip
    _per_visit_lines(axes["visit_number"], x, rows, TRIAL, "visit_number")
    for track in ("patch_switch", "rule_change"):
        top = _nice_top(float(np.nanmax(rows[TRACK_COLUMNS[track]])))
        _track_axis(axes[track], labels[track], 0, top, [0, int(top)])
        _count_lines(axes[track], x, rows, track, track)

    _draw_earlier(axes["earlier"], stretch, x0, labels["earlier"])

    for ax in axes.values():
        ax.set_xlim(-0.5, end + 0.5)
        for left in x0[1:]:
            ax.axvspan(left - RUN_GAP_S, left, color=RUN_GRAY, lw=0, zorder=0)


def _draw_earlier(ax: Axes, stretch: Stretch, x0: np.ndarray, label: str) -> None:
    """For the stretch's last visit, an arc back to each earlier visit of the
    stretch that the reward history reaches (lag 1 the visit before), marked
    by its value in that visit's rows: filled +1/2 (a reward), open -1/2 (an
    omission)."""
    visits, rows = stretch.visits, stretch.rows
    centers = x0 + visits["duration_s"].to_numpy() / 2
    last = visits.iloc[-1]
    first_row = rows[rows[vr.UNIT] == last[vr.UNIT]].iloc[0]
    n_lags = min(len(vr.PAST_OUTCOME_COLUMNS), len(visits) - 1)
    _blank(ax, label)
    ax.set_ylim(-1.45, 1.15)
    ax.plot([0, SCALE_S], [-1.2, -1.2], color="black", lw=THIN, gid="scale")
    ax.text(SCALE_S + 0.5, -1.2, f"{SCALE_S:g} s; gray: the runs between visits, "
            "drawn short", fontsize=SMALL, ha="left", va="center")  # fmt: skip
    here = centers[-1]
    ax.plot(here, 0.0, "o", ms=3.0, color="black", mew=0, gid="earlier|this visit")
    for k in range(1, n_lags + 1):
        value = float(first_row[vr.PAST_OUTCOME_COLUMNS[k - 1]])
        there = centers[-1 - k]
        height = 0.25 + 0.75 * k / n_lags
        t = np.linspace(0, np.pi, 40)
        ax.plot(
            here + (there - here) * (1 - np.cos(t)) / 2, height * np.sin(t),
            color=ARROW_GRAY, lw=0.5, gid=f"earlier|arc|{k}",
        )  # fmt: skip
        filled = value > 0
        ax.plot(there, 0.0, "o", ms=3.0, mew=0.5, mec="black",
                mfc="black" if filled else "white",
                gid=f"earlier|lag|{k}|{value:+g}")  # fmt: skip
        ax.text(there, -0.2, f"{k} back" if k == 1 else f"{k}", fontsize=SMALL,
                ha="center", va="top")  # fmt: skip


def draw_track_map(ax: Axes) -> None:
    """A schematic of the track (not to scale): three patches around the
    center, each a hallway that splits into two hallways to a well; the wells
    numbered and the patches in :data:`PATCH_COLORS`."""
    angles = {1: 90.0, 2: 210.0, 3: 330.0}
    wells = {
        patch: [w for w, p in WELL_PATCH_MAPPING.items() if p == patch]
        for patch in angles
    }
    for patch, angle in angles.items():
        a = np.deg2rad(angle)
        junction = np.array([np.cos(a), np.sin(a)])
        ax.plot([0, junction[0]], [0, junction[1]], color=PATCH_COLORS[patch], lw=1.5,
                solid_capstyle="round", gid=f"map|patch|{patch}")  # fmt: skip
        for well, side in zip(sorted(wells[patch]), (-1, 1), strict=True):
            b = a + side * np.deg2rad(35)
            tip = junction + 0.8 * np.array([np.cos(b), np.sin(b)])
            ax.plot([junction[0], tip[0]], [junction[1], tip[1]], color=PATCH_COLORS[patch],
                    lw=1.5, solid_capstyle="round")  # fmt: skip
            label = tip + 0.42 * np.array([np.cos(b), np.sin(b)])
            ax.text(label[0], label[1], f"{well}", fontsize=SMALL, ha="center",
                    va="center", gid=f"map|well|{well}")  # fmt: skip
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-1.75, 2.3)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_inside_visit(
    axes: Mapping[str, Axes], history_ax: Axes, stretch: Stretch, visit: int
) -> pd.Series:
    """Panel b: one visit enlarged, on the time since its poke-in.

    The tracks well (poke-in, pump, final poke-out), event starts, reward on
    this visit and the two clocks, drawn as in panel a, and below them the
    event history of one moment (:func:`choose_moment`): an arrow from each
    past event's end of each kind to the moment, and the 5 s the model reaches
    back.

    Returns
    -------
    pd.Series
        The moment's bin.
    """
    visits = stretch.visits[stretch.visits[vr.UNIT] == visit]
    rows = stretch.rows[stretch.rows[vr.UNIT] == visit]
    start = float(visits["start_s"].iloc[0])
    duration = float(visits["duration_s"].iloc[0])
    x = rows["mid_s"].to_numpy() - start
    x_start = rows["bin_start_s"].to_numpy() - start
    pump = float(visits["pump_s"].iloc[0]) - start

    _blank(axes["well"], None)
    _draw_visits_box(axes["well"], visits, np.array([0.0]), np.array([pump]))
    well_ax = axes["well"]
    well_ax.text(0.05, 0.27, "poke-in", fontsize=SMALL, ha="left", va="center")
    well_ax.text(duration - 0.05, 0.27, "poke-out", fontsize=SMALL, ha="right",
                 va="center")  # fmt: skip
    well_ax.text(pump + 0.2, 0.82, "pump", fontsize=SMALL, ha="left", va="center")
    _blank(axes["events"], None)
    _draw_events(axes["events"], x, rows)
    _track_axis(axes["reward"], None, -0.15, 1.15, [])
    axes["reward"].step(x_start, rows[vr.REWARD].to_numpy(dtype=float), where="post",
                        color="black", lw=THIN, gid="reward")  # fmt: skip
    for track, held in (("arrival", ARRIVAL_HELD_S), ("leaving", LEAVING_HELD_S)):
        _track_axis(axes[track], None, 0, MAX_VISIT_S, [])
        axes[track].plot(x, rows[TRACK_COLUMNS[track]].to_numpy(dtype=float),
                         color="black", lw=THIN, gid=track)  # fmt: skip
        axes[track].axhline(held, color=ARROW_GRAY, lw=0.5, ls=(0, (1.5, 1.5)))

    moment = choose_moment(stretch, visit)
    at = float(moment["risk_start_s"]) - start
    ax = history_ax
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    for y, kind, column in (
        (1.0, "SWR", "history_lags_same_kind_s"),
        (0.0, "No SWR", "history_lags_other_kind_s"),
    ):
        lags = np.asarray(moment[column], dtype=float)
        for lag in lags:
            ax.annotate(
                "", xy=(at, y), xytext=(at - lag, y),
                arrowprops={"arrowstyle": "-|>", "color": ARROW_GRAY, "lw": 0.5,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 4},
            )  # fmt: skip
        ax.plot(at - lags, np.full(lags.size, y), "o", ms=2.5, mew=0, color=COLORS[kind],
                gid=f"history|{kind}")  # fmt: skip
        ax.text(0.0, y + 0.25, f"Time since each past\n{kind} event's end",
                fontsize=SMALL, ha="left", va="bottom")  # fmt: skip
    reach = max(at - MAX_LAG_S, -0.5)
    ax.plot([reach, at], [-0.75, -0.75], color="black", lw=THIN, gid="history|reach")
    ax.plot([at - MAX_LAG_S] * 2, [-0.88, -0.62], color="black", lw=THIN)
    ax.text((reach + at) / 2, -0.9, f"{MAX_LAG_S:g} s back", fontsize=SMALL,
            ha="center", va="top")  # fmt: skip
    for a in (*axes.values(), ax):
        a.axvline(at, color=ARROW_GRAY, lw=0.5, ls=(0, (1, 1)), zorder=0)
        a.set_xlim(-0.5, duration + 0.5)
    ax.set_ylim(-1.5, 2.2)
    ax.text(at + 0.1, 2.2, "one moment", fontsize=SMALL, ha="left", va="top",
            color=ARROW_GRAY)  # fmt: skip
    ax.set_xlabel("Time since the poke-in (s)", fontsize=SMALL)
    ax.tick_params(axis="x", labelsize=SMALL)
    return moment


def figure_axes(
    fig: Figure, top_in: float, left_in: float, a_width_in: float, gap_in: float,
    b_width_in: float,
) -> tuple[dict[str, Axes], dict[str, Axes], Axes, Axes]:  # fmt: skip
    """The axes of panels a and b: a track per row of :data:`TRACKS` for
    panel a, beside it the same first five rows for panel b and one axes
    under them for its event history, and the track map's axes left of
    panel a's first rows.

    Returns
    -------
    a_axes, b_axes : dict[str, Axes]
    history_ax, map_ax : Axes
    """
    width, height = fig.get_size_inches()
    space = 0.035
    a_axes: dict[str, Axes] = {}
    b_axes: dict[str, Axes] = {}
    y = top_in
    b_left = left_in + a_width_in + gap_in
    tops = {}
    for name, _, h in TRACKS:
        rect = (
            left_in / width,
            (height - y - h) / height,
            a_width_in / width,
            h / height,
        )
        a_axes[name] = fig.add_axes(rect, label=f"a|{name}")
        tops[name] = (y, h)
        if name in ("well", "events", "reward", "arrival", "leaving"):
            b_axes[name] = fig.add_axes(
                (b_left / width, rect[1], b_width_in / width, rect[3]),
                label=f"b|{name}",
            )
        y += h + space
    first = tops["value"][0] + 0.1
    bottom = tops["earlier"][0] + tops["earlier"][1]
    history_ax = fig.add_axes(
        (b_left / width, (height - bottom) / height, b_width_in / width,
         (bottom - first) / height), label="b|history",
    )  # fmt: skip
    map_ax = fig.add_axes(
        (0.02, (height - top_in - 0.3) / height, 0.55 / width, 0.55 / height),
        label="a|map",
    )
    return a_axes, b_axes, history_ax, map_ax
