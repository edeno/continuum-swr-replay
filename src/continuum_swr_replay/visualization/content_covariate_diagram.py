"""The content series' outcome and covariates drawn over real visits: panel a
of the supplement to Figure 5 (``scripts/figures/generate_supp_figure05.py``).

The content models' rows (``content_series.content_rows``) are one per
(event, arm): the outcome is the event's share of content on each of the nine
arms, and each arm-level covariate is one column of those rows. This module
draws, over the stretch of visits that panel a of Figure S4 draws
(``rate_covariate_diagram.choose_stretch``), on one real time axis in seconds
from the stretch's first poke-in:

- the decoded position: the posterior over the linearized track
  (:class:`Posterior`, ``bone_r``), with the animal's position on it as
  magenta points and the project's two track keys (the linearized track strip
  and the 2D track), as Figure 2a and Figure S4a draw them;
- the well visits and the event starts of each kind, as Figure S4a;
- the outcome: for each event a column of nine cells, one per arm, each at
  its arm's place on the posterior's axis and shaded by the event's share on
  the arm (``arm_fraction``, the response the series reads), at its event's
  start, with a mark of the event's kind above it; columns too close to stand
  side by side are spread sideways in time order by the least shift
  (:func:`spread_columns`);
- the arm covariates, one strip each (:data:`STRIP_COLUMNS`), whose rows are
  the nine arms at their places on the same axis and whose columns are the
  visits: a visit's block spans the visit and holds the values the model's
  rows give its events (the same for every event of the visit, which is
  checked). A visit without an event has no rows and is left empty.

Nothing is computed but where to draw: every cell is one value of the rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, ListedColormap, LogNorm, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.transforms import ScaledTranslation, blended_transform_factory

from continuum_swr_replay.analysis.replay_models.content import content_series as cs
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.data_loaders.constants import LEAF_ARMS
from continuum_swr_replay.visualization import rate_covariate_diagram as diagram
from continuum_swr_replay.visualization.palettes import COLORS
from continuum_swr_replay.visualization.plots import plot_linear_track_graph_strip
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE

__all__ = [
    "CELL_S",
    "COLUMN_PITCH_S",
    "POSTERIOR_VMAX",
    "RELAXATIONS",
    "StretchSettings",
    "visit_history",
    "choose_content_stretch",
    "event_summary",
    "pooling_window_s",
    "Posterior",
    "ROLE_COLORS",
    "STRIPS",
    "STRIP_COLUMNS",
    "TRACKS",
    "draw_content_stretch",
    "event_times",
    "figure_axes",
    "spread_columns",
    "strip_cells",
    "visit_arm_values",
]

THIN = diagram.THIN

#: The panel's rows, top to bottom: name, label at the left (None: the row
#: names its lines by its tick labels) and height (in).
STRIP_IN = 0.38
TRACKS: tuple[tuple[str, str | None, float], ...] = (
    ("posterior", "Decoded position\n(posterior) and\nthe animal's\nposition", 0.95),
    ("visits", "Well visit (well)", 0.12),
    ("events", None, 0.18),
    ("outcome", "Each event's content:\nits share on\neach arm", 0.8),
    ("role", "Role of the arm", STRIP_IN),
    ("reward", "Reward on the arm's\nlast visit", STRIP_IN),
    ("familiarity", "Earlier visits to the\narm (of the last 10)", STRIP_IN),
    ("since_visit", "Trials since the\narm's last visit", STRIP_IN),
    ("value", "Value of the\narm's well", STRIP_IN),
    ("uncertainty", "Uncertainty of\nthe arm's well", STRIP_IN),
    ("left_patch", "Arms of the\npatch just left", STRIP_IN),
)
#: The arm-by-visit strips, top to bottom.
STRIPS: tuple[str, ...] = tuple(name for name, _, _ in TRACKS[4:])

#: The rows' column each strip draws. The familiarity strip draws the number
#: of the ten ``V_arm`` columns that are 1 (the earlier visits that exist).
STRIP_COLUMNS: dict[str, str] = {
    "role": cs.ROLE,
    "reward": cs.ARM_REWARD_LAGS[0],
    "familiarity": "arm_visited_lag_<k>_x_oth",
    "since_visit": cs.SINCE_VISIT,
    "value": cs.VALUE_ARM,
    "uncertainty": cs.UNCERT_ARM,
    "left_patch": cs.LEFT_PATCH,
}
#: The columns a visit's events must agree on, arm by arm.
_VISIT_COLUMNS: tuple[str, ...] = (
    cs.ROLE,
    cs.OTH,
    cs.ARM_REWARD_LAGS[0],
    *cs.ARM_VISIT_LAGS,
    cs.SINCE_VISIT,
    cs.VALUE_ARM,
    cs.UNCERT_ARM,
    cs.LEFT_PATCH,
)
_ROW_COLUMNS = (cs.UNIT, cs.KIND, cs.VISIT, cs.ARM, cs.RESPONSE, cs.ARRIVAL)

#: The strips that the model reads on the other leaf arms only: the current
#: and the previous arm's cells are marked "not used".
OTHER_ARMS_ONLY = ("familiarity", "since_visit")

#: The roles' tints: quiet, not the event colors, not the animal's magenta.
ROLE_COLORS: dict[str, str] = {
    "current": "#4f6d8a",
    "previous": "#a3bbcf",
    "other_leaf": "#e4e4e4",
    "trunk": "#c9bd9c",
}
ROLE_NAMES = {
    "current": "current",
    "previous": "previous",
    "other_leaf": "other",
    "trunk": "trunk",
}
#: The categories of the reward and the left-patch strips: (value, name,
#: face color).
REWARD_STATES = (
    (0.5, "rewarded", "0.25"),
    (-0.5, "unrewarded", "white"),
    (0.0, "no earlier visit", "0.82"),
)
LEFT_PATCH_STATES = ((1.0, "patch just left", "0.3"), (0.0, "other", "white"))
#: The continuous strips' map: gray, its lightest end still seen on white.
GRAYS: Colormap = ListedColormap(plt.get_cmap("Greys")(np.linspace(0.08, 0.9, 256)))
#: A cell the model does not read: white, hatched.
NOT_USED_HATCH, NOT_USED_COLOR = "//////", "0.6"
CELL_EDGE, CELL_EDGE_PT = "0.7", 0.3

#: The posterior: the top of its color scale (Figure 2a's). It is drawn as
#: its maximum in windows of one pixel of the saved page
#: (:func:`pooling_window_s`), so that no brief event falls between pixels.
POSTERIOR_VMAX = 0.1
POSTERIOR_CMAP = "bone_r"
#: The outcome's map: the posterior's, so that a dark streak on an arm sits
#: above the dark cell of that arm.
SHARE_CMAP = "bone_r"
#: An event's column: its width and the distance between neighbors' centers
#: (s of the time axis).
CELL_S = 0.6
COLUMN_PITCH_S = 0.7
#: The outcome row's room above the cells (a fraction of the track's
#: length): the kind's mark, and the row's top.
KIND_MARK = (0.05, 0.13)
OUTCOME_TOP = 1.16
#: The keys at the right of the rows (in, but the left in pt from the row's
#: right edge): their width, a swatch's side, a color scale's size, the
#: first line's place below the row's top, the lines' and the columns'
#: distances.
KEY_LEFT_PT = 6.0
KEY_WIDTH_IN = 1.0
KEY_SWATCH_IN = 0.06
KEY_BAR_IN = (0.4, 0.05)
KEY_FIRST_IN = 0.06
KEY_LINE_IN = 0.095
KEY_COLUMN_IN = 0.48


@dataclass(frozen=True)
class Posterior:
    """The decoded position over the stretch's time window.

    Attributes
    ----------
    time : np.ndarray, shape (n_time,)
        Increasing times (s).
    position : np.ndarray, shape (n_position,)
        The position bins' centers on the linearized track (cm).
    probability : np.ndarray, shape (n_time, n_position)
        The posterior of each time over the position bins (NaN off the
        track).
    """

    time: np.ndarray
    position: np.ndarray
    probability: np.ndarray


# --- What is drawn -------------------------------------------------------------


def _check_rows(rows: pd.DataFrame, arms: Sequence[int]) -> None:
    """Refuse rows the outcome cannot be drawn from: an event without exactly
    one row per arm of the track, or a share that is not finite."""
    require_columns(rows, [*_ROW_COLUMNS, *_VISIT_COLUMNS], "the content rows")
    shares = rows[cs.RESPONSE].to_numpy(dtype=float)
    if not np.isfinite(shares).all():
        bad = rows.loc[~np.isfinite(shares), cs.UNIT].unique()
        raise ValueError(f"the share of event(s) {list(bad)} is not finite")
    want = sorted(int(a) for a in arms)
    for event, part in rows.groupby(cs.UNIT, sort=False):
        have = sorted(part[cs.ARM].astype(int))
        if have != want:
            missing = sorted(set(want) - set(have))
            raise ValueError(
                f"event {event} does not have one row per arm (missing arm(s) "
                f"{missing}, rows for {have})"
            )


def event_times(rows: pd.DataFrame, visits: pd.DataFrame) -> pd.DataFrame:
    """One row per event: its start (s), the visit's first poke-in plus the
    event's time since arrival (``time_since_visit_start_s``).

    Parameters
    ----------
    rows : pd.DataFrame
        The content rows of the stretch's events.
    visits : pd.DataFrame
        The stretch's visits (``well_visit_id``, ``start_s``).

    Returns
    -------
    pd.DataFrame
        ``event_id``, ``kind``, ``well_visit_id``, ``start_s``, in order of
        start (SWR before No SWR at one time, then by ``event_id``).

    Raises
    ------
    ValueError
        If an event's visit is not one of ``visits``.
    """
    events = rows.groupby(cs.UNIT, sort=False).first().reset_index()
    start = visits.set_index(vr.UNIT)["start_s"]
    visit = events[cs.VISIT].astype(int)
    if not visit.isin(start.index).all():
        raise ValueError("an event's visit is not a visit of the stretch")
    events["start_s"] = start.loc[visit].to_numpy() + events[cs.ARRIVAL].to_numpy()
    events["_kind"] = (events[cs.KIND] != "SWR").astype(int)
    events = events.sort_values(["start_s", "_kind", cs.UNIT], kind="stable")
    return events[[cs.UNIT, cs.KIND, cs.VISIT, "start_s"]].reset_index(drop=True)


def spread_columns(times: np.ndarray, pitch: float) -> np.ndarray:
    """Where to draw columns that must stand at least ``pitch`` apart, as
    near their times as can be.

    The places keep the times' order and minimize the summed squared
    distance to the times (the pool-adjacent-violators solution on
    ``times - k * pitch``): a column far from the others stands at its time;
    a run of close ones is spread evenly about its mean time.

    Parameters
    ----------
    times : np.ndarray, shape (n,)
        Non-decreasing times.
    pitch : float
        The least distance between neighbors' places.

    Returns
    -------
    np.ndarray, shape (n,)
    """
    times = np.asarray(times, dtype=float)
    if np.any(np.diff(times) < 0):
        raise ValueError("the times must be in order")
    shifted = times - pitch * np.arange(times.size)
    means: list[float] = []
    sizes: list[int] = []
    for value in shifted:
        means.append(value)
        sizes.append(1)
        while len(means) > 1 and means[-2] > means[-1]:
            size = sizes[-2] + sizes[-1]
            mean = (means[-2] * sizes[-2] + means[-1] * sizes[-1]) / size
            means[-2:], sizes[-2:] = [mean], [size]
    fitted = np.repeat(means, sizes)
    return fitted + pitch * np.arange(times.size)


def pooling_window_s(ax: Axes, window: tuple[float, float], time: np.ndarray) -> float:
    """The shortest window (s) for the posterior's maximum that is at least
    one pixel of the saved page wide, so that no event falls between pixels:
    the time ``window`` spans over the axes' width at ``savefig.dpi`` (the
    figure's dpi when that is ``"figure"``), rounded up to a whole number of
    the decode's steps (the median step of ``time``)."""
    fig = ax.figure
    dpi = plt.rcParams["savefig.dpi"]
    dpi = fig.dpi if dpi == "figure" else float(dpi)
    pixels = ax.get_position().width * fig.get_figwidth() * dpi
    per_pixel = (window[1] - window[0]) / pixels
    step = float(np.median(np.diff(time))) if time.size > 1 else per_pixel
    return step * max(1, int(np.ceil(per_pixel / step - 1e-9)))


@dataclass(frozen=True)
class StretchSettings:
    """The thresholds of the content stretch's criteria
    (:func:`choose_content_stretch`).

    Attributes
    ----------
    n_visits : tuple of int
        The fewest and the most consecutive visits.
    span_s : tuple of float
        The least and the most time (s) from the first poke-in to the last
        poke-out.
    min_events : dict of str to int
        The fewest events of each kind.
    min_spread : int
        The fewest events with spread content.
    min_familiarity_values : int
        The fewest different values the familiarity strip takes over the
        other arms.
    min_recency_ratio : float
        The least ratio of the largest to the smallest trials since an other
        arm's last visit.
    """

    n_visits: tuple[int, int] = (5, 7)
    span_s: tuple[float, float] = (30.0, 40.0)
    min_events: tuple[tuple[str, int], ...] = (("SWR", 3), ("No SWR", 3))
    min_spread: int = 2
    min_familiarity_values: int = 3
    min_recency_ratio: float = 5.0

    def criteria(self) -> list[str]:
        """The criteria in words, in the order :func:`_criteria` tests them."""
        return [
            f"{self.n_visits[0]} to {self.n_visits[1]} consecutive visits of one "
            "session",
            "every visit has an event of the content cohort, and its events "
            "agree on every arm covariate",
            "at the first visit every leaf arm has an earlier visit",
            f"the familiarity strip takes at least {self.min_familiarity_values} "
            "values over the other arms",
            "the trials since an other arm's last visit span at least a factor of "
            f"{self.min_recency_ratio:g}",
            "every visit has a patch just left",
            f"{self.span_s[0]:g} to {self.span_s[1]:g} s from the first poke-in "
            "to the last poke-out",
            "at least "
            + " and ".join(f"{n} {kind} events" for kind, n in self.min_events),
            "at least two wells and a change of patch",
            "a rewarded and an unrewarded visit",
            f"at least {self.min_spread} events with content on two or more arms "
            f"(largest share below {SPREAD_BELOW:g})",
            "the events' columns fit in the drawn window after spreading",
        ]


SPREAD_BELOW = 0.9
#: The relaxations tried in order, each on top of the ones before, when no
#: stretch meets every criterion: (words, the settings' changes).
RELAXATIONS: tuple[tuple[str, dict], ...] = (
    ("at least 2 SWR events", {"min_events": (("SWR", 2), ("No SWR", 3))}),
    ("25 to 45 s", {"span_s": (25.0, 45.0)}),
    ("4 to 7 visits", {"n_visits": (4, 7)}),
    ("at least 1 event with spread content", {"min_spread": 1}),
)


def event_summary(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per event of content rows: its session, ``event_id``,
    ``kind``, ``well_visit_id``, time since arrival, its largest share
    (``max_share``) and whether its content is spread (``spread``: the
    largest share below :data:`SPREAD_BELOW`)."""
    keys = [*diagram.SESSION_KEY, cs.UNIT]
    events = (
        rows.groupby(keys, sort=False)
        .agg(
            kind=(cs.KIND, "first"),
            visit=(cs.VISIT, "first"),
            t_arr=(cs.ARRIVAL, "first"),
            max_share=(cs.RESPONSE, "max"),
        )
        .reset_index()
        .rename(columns={"kind": cs.KIND, "visit": vr.UNIT, "t_arr": cs.ARRIVAL})
    )
    events[vr.UNIT] = events[vr.UNIT].astype(int)
    events["spread"] = events["max_share"] < SPREAD_BELOW
    return events


def visit_history(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per visit with events of content rows: what its history
    strips hold (:func:`strip_cells`).

    Returns
    -------
    pd.DataFrame
        The session, ``well_visit_id``, ``all_leaf_visited`` (every leaf arm
        has an earlier visit: no 0 in ``arm_reward_lag_1`` on a leaf row),
        ``familiarity`` (the tuple of the familiarity strip's values on the
        other arms), ``recency_min`` and ``recency_max`` (the trials since an
        other arm's last visit) and ``has_left_patch`` (a leaf arm of a patch
        just left) and ``events_agree`` (its events hold the same value of
        every arm covariate on each arm, which the drawing requires).
    """
    out = []
    history_columns = (
        cs.OTH, cs.ARM_REWARD_LAGS[0], *cs.ARM_VISIT_LAGS, cs.SINCE_VISIT,
        cs.LEFT_PATCH,
    )  # fmt: skip
    for key, part in rows.groupby(list(diagram.SESSION_KEY), sort=False):
        agree = (
            (
                part.groupby([cs.VISIT, cs.ARM])[list(_VISIT_COLUMNS)].nunique(
                    dropna=False
                )
                <= 1
            )
            .all(axis=1)
            .groupby(level=0)
            .all()
        )
        values = visit_arm_values(part, history_columns)
        leaf = values[cs.ARM].isin(LEAF_ARMS)
        other = values[cs.OTH] == 1
        values = values.assign(
            _fam=values[list(cs.ARM_VISIT_LAGS)].sum(axis=1),
            _rec=np.exp(values[cs.SINCE_VISIT]),
            _unvisited=leaf & (values[cs.ARM_REWARD_LAGS[0]] == 0),
        )
        for visit, v in values.groupby(cs.VISIT, sort=True):
            o = v[other.loc[v.index]]
            out.append(
                {
                    **dict(zip(diagram.SESSION_KEY, key, strict=True)),
                    vr.UNIT: int(visit),
                    "all_leaf_visited": not bool(v["_unvisited"].any()),
                    "familiarity": tuple(sorted(o["_fam"].astype(int))),
                    "recency_min": float(o["_rec"].min()) if len(o) else np.nan,
                    "recency_max": float(o["_rec"].max()) if len(o) else np.nan,
                    "has_left_patch": bool((v[cs.LEFT_PATCH] == 1).any()),
                    "events_agree": bool(agree.loc[visit]),
                }
            )
    return pd.DataFrame(out)


def _criteria(
    window: pd.DataFrame,
    events: pd.DataFrame,
    history: pd.DataFrame,
    settings: StretchSettings,
) -> list[bool]:
    """Whether a window of visits meets each criterion of
    :meth:`StretchSettings.criteria` after the first (the window's length,
    which the enumeration sets); ``events`` and ``history`` are its visits'
    (:func:`event_summary`, :func:`visit_history`)."""
    lo, hi = float(window["start_s"].iloc[0]), float(window["end_s"].iloc[-1])
    counts = events[cs.KIND].value_counts()
    rewarded = window["rewarded"].to_numpy() == 1
    visits = window[vr.UNIT].to_numpy()
    every = bool(np.isin(visits, events[vr.UNIT]).all()) and bool(
        np.isin(visits, history[vr.UNIT]).all()
    )
    history = history.set_index(vr.UNIT)
    every = every and bool(history.loc[visits, "events_agree"].all())
    fits, first, fam, rec, left = False, False, False, False, False
    if every:
        h = history.loc[visits]
        first = bool(h["all_leaf_visited"].iloc[0])
        fam = len({f for t in h["familiarity"] for f in t}) >= (
            settings.min_familiarity_values
        )
        low, high = h["recency_min"].min(), h["recency_max"].max()
        rec = bool(low > 0 and high / low >= settings.min_recency_ratio)
        left = bool(h["has_left_patch"].all())
    if len(events):
        start = window.set_index(vr.UNIT)["start_s"]
        times = np.sort(start.loc[events[vr.UNIT]].to_numpy() + events[cs.ARRIVAL])
        centers = spread_columns(times, COLUMN_PITCH_S)
        fits = bool(
            centers[0] - CELL_S / 2 >= lo - diagram.MARGIN_S
            and centers[-1] + CELL_S / 2 <= hi + diagram.MARGIN_S
        )
    return [
        every,
        first,
        fam,
        rec,
        left,
        settings.span_s[0] <= hi - lo <= settings.span_s[1],
        all(counts.get(kind, 0) >= n for kind, n in settings.min_events),
        window["well"].nunique() >= 2
        and bool((np.diff(window["patch"].to_numpy()) != 0).any()),
        bool(rewarded.any() and not rewarded.all()),
        int(events["spread"].sum()) >= settings.min_spread,
        fits,
    ]


def choose_content_stretch(
    visits: pd.DataFrame,
    events: pd.DataFrame,
    history: pd.DataFrame,
    settings: StretchSettings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The stretch of visits the content diagram draws, chosen by stated
    criteria.

    A candidate is a run of consecutive visits of one session
    (``visit_index`` one apart) that meets every criterion of
    :meth:`StretchSettings.criteria`. Among the candidates, the one with the
    most events with spread content is taken, ties to the first in the order
    of the sessions in ``visits``, then of the first visit, then of the
    number of visits.

    Parameters
    ----------
    visits : pd.DataFrame
        ``rate_covariate_diagram.visit_table``'s rows of the sessions
        searched, the sessions in the order they are searched.
    events : pd.DataFrame
        :func:`event_summary` of the same sessions' content rows.
    history : pd.DataFrame
        :func:`visit_history` of the same rows.
    settings : StretchSettings, optional

    Returns
    -------
    window : pd.DataFrame
        The stretch's visits, in order.
    candidates : pd.DataFrame
        Every candidate, best first: the session, ``first_visit``,
        ``last_visit``, ``seconds``, ``n_swr``, ``n_no_swr``, ``n_spread``,
        ``familiarity_min`` and ``familiarity_max``.

    Raises
    ------
    ValueError
        If no candidate meets the criteria.
    """
    settings = settings or StretchSettings()
    keys = list(diagram.SESSION_KEY)

    def by_session(table):
        return {
            tuple(str(v) for v in key): part
            for key, part in table.groupby(keys, sort=False)
        }

    events_of, history_of = by_session(events), by_session(history)
    found, windows = [], []
    for key, session in visits.groupby(keys, sort=False):
        key = tuple(str(v) for v in key)
        session = session.sort_values("visit_index").reset_index(drop=True)
        mine = events_of.get(key, events.iloc[:0])
        past = history_of.get(key, history.iloc[:0])
        index = session["visit_index"].to_numpy()
        for first in range(len(session)):
            for n in range(settings.n_visits[0], settings.n_visits[1] + 1):
                window = session.iloc[first : first + n]
                if len(window) < n or not np.array_equal(
                    np.diff(index[first : first + n]), np.ones(n - 1)
                ):
                    continue
                inside = mine[mine[vr.UNIT].isin(window[vr.UNIT])]
                if not all(_criteria(window, inside, past, settings)):
                    continue
                h = past[past[vr.UNIT].isin(window[vr.UNIT])]
                fam = [f for t in h["familiarity"] for f in t]
                counts = inside[cs.KIND].value_counts()
                found.append(
                    {
                        **dict(zip(keys, key, strict=True)),
                        "first_visit": int(window[vr.UNIT].iloc[0]),
                        "last_visit": int(window[vr.UNIT].iloc[-1]),
                        "seconds": float(
                            window["end_s"].iloc[-1] - window["start_s"].iloc[0]
                        ),
                        "n_swr": int(counts.get("SWR", 0)),
                        "n_no_swr": int(counts.get("No SWR", 0)),
                        "n_spread": int(inside["spread"].sum()),
                        "familiarity_min": min(fam),
                        "familiarity_max": max(fam),
                    }
                )
                windows.append(window.reset_index(drop=True))
    if not found:
        raise ValueError(
            "no stretch of consecutive visits meets the criteria: "
            + "; ".join(settings.criteria())
        )
    candidates = pd.DataFrame(found)
    order = np.argsort(-candidates["n_spread"].to_numpy(), kind="stable")
    return windows[order[0]], candidates.iloc[order].reset_index(drop=True)


def visit_arm_values(
    rows: pd.DataFrame, columns: Sequence[str] = _VISIT_COLUMNS
) -> pd.DataFrame:
    """The arm covariates of each visit with events: one row per (visit,
    arm), the values every event of the visit holds.

    Raises
    ------
    ValueError
        If two events of one visit hold different values of a covariate on
        one arm.
    """
    keys = [cs.VISIT, cs.ARM]
    for column in columns:
        n = rows.groupby(keys)[column].nunique(dropna=False)
        if (n > 1).any():
            visit, arm = n.index[np.argmax(n.to_numpy() > 1)]
            raise ValueError(
                f"the events of visit {visit:g} differ in {column} on arm {arm}"
            )
    return rows.groupby(keys, sort=True)[list(columns)].first().reset_index()


def strip_cells(rows: pd.DataFrame, strip: str) -> pd.DataFrame:
    """The cells of one strip: one per (visit with events, arm) that the
    strip draws (a trunk arm has no cell in the strips of a well's values).

    Parameters
    ----------
    rows : pd.DataFrame
        The content rows of the stretch's events.
    strip : str
        One of :data:`STRIPS`.

    Returns
    -------
    pd.DataFrame
        ``well_visit_id``, ``candidate_arm``, ``value`` (the column's value:
        the role's name; the reward's +1/2, -1/2 or 0; the number of earlier
        visits that exist; the trials since the last visit, ``exp`` of the
        stored log; the value; the uncertainty; the left-patch flag) and
        ``used`` (False where the model does not read the cell: the current
        and the previous arm in :data:`OTHER_ARMS_ONLY`).
    """
    values = visit_arm_values(rows)
    leaf = values[cs.ARM].isin(LEAF_ARMS).to_numpy()
    used = np.ones(len(values), dtype=bool)
    if strip == "role":
        value = values[cs.ROLE]
        keep = np.ones(len(values), dtype=bool)
    elif strip == "familiarity":
        value = values[list(cs.ARM_VISIT_LAGS)].sum(axis=1)
        keep, used = leaf, values[cs.OTH].to_numpy() == 1
    elif strip == "since_visit":
        value = np.exp(values[cs.SINCE_VISIT])
        keep, used = leaf, values[cs.OTH].to_numpy() == 1
    elif strip in STRIP_COLUMNS:
        value = values[STRIP_COLUMNS[strip]]
        keep = leaf
    else:
        raise ValueError(f"no strip {strip!r}: one of {STRIPS}")
    cells = pd.DataFrame(
        {
            vr.UNIT: values[cs.VISIT].astype(int),
            cs.ARM: values[cs.ARM].astype(int),
            "value": np.asarray(value),
            "used": used,
        }
    )
    return cells[keep].reset_index(drop=True)


# --- Drawing -------------------------------------------------------------------


def _bare(ax: Axes, top: float, label: str | None = None) -> None:
    """A row on the linearized track's axis (0 to ``top`` cm), no frame."""
    ax.set_ylim(0.0, top)
    ax.set_yticks([])
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if label is not None:
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=SMALL_SIZE)


def _arm_key(ax: Axes, behavior: diagram.Behavior, top: float, label: str) -> Axes:
    """The linearized track as a strip flush to the row's left, its rows'
    key (the posterior's own strip, on the row's y range 0 to ``top``), with
    the row's label left of it."""
    fig = ax.figure
    box = ax.get_position()
    width_in, height_in = fig.get_size_inches()
    strip = ax.inset_axes(
        diagram._inch_box(
            ax, box.x0 * width_in - diagram.STRIP_GAP_IN - diagram.STRIP_IN,
            box.y0 * height_in, diagram.STRIP_IN, box.height * height_in,
        ),
        label=f"{ax.get_label()}|strip",
    )  # fmt: skip
    plot_linear_track_graph_strip(
        behavior.track_graph, behavior.edge_order, behavior.edge_spacing, ax=strip,
        max_position=top, node_size=2, edge_linewidth=1.0,
    )  # fmt: skip
    strip.set_ylim(0.0, top)
    strip.set_yticks([])
    strip.spines["left"].set_visible(False)
    strip.patch.set_visible(False)
    strip.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=SMALL_SIZE,
                     labelpad=2)  # fmt: skip
    return strip


def _key_axes(ax: Axes) -> Axes:
    """An axes in the margin right of a row, :data:`KEY_LEFT_PT` from its
    right edge, as tall as the row and :data:`KEY_WIDTH_IN` wide, its data
    in inches (x from its left, y from its top, downward)."""
    fig = ax.figure
    box = ax.get_position()
    width_in, height_in = fig.get_size_inches()
    row_in = box.height * height_in
    key = ax.inset_axes(
        diagram._inch_box(ax, box.x1 * width_in + KEY_LEFT_PT / 72,
                          box.y0 * height_in, KEY_WIDTH_IN, row_in),
        label=f"{ax.get_label()}|key",
    )  # fmt: skip
    key.set_xlim(0.0, KEY_WIDTH_IN)
    key.set_ylim(row_in, 0.0)
    key.set_axis_off()
    return key


def _swatch(key: Axes, x: float, y: float, name: str, **style) -> None:
    """One entry of a key: a swatch at (``x``, ``y``) in, its name after it."""
    style = {"edgecolor": CELL_EDGE, "lw": CELL_EDGE_PT, **style}
    key.add_patch(
        Rectangle((x, y - KEY_SWATCH_IN / 2), KEY_SWATCH_IN, KEY_SWATCH_IN,
                  clip_on=False, gid=f"key|{name}", **style)
    )  # fmt: skip
    key.text(x + KEY_SWATCH_IN + 0.04, y, name, ha="left", va="center",
             fontsize=SMALL_SIZE)  # fmt: skip


def _swatch_key(
    ax: Axes, entries: Sequence[tuple[str, dict]], columns: int = 1
) -> None:
    """A key of swatches right of a row, entries in reading order on lines
    :data:`KEY_LINE_IN` apart from :data:`KEY_FIRST_IN` below the row's top,
    in ``columns`` columns :data:`KEY_COLUMN_IN` apart."""
    key = _key_axes(ax)
    for k, (name, style) in enumerate(entries):
        line, column = divmod(k, columns)
        _swatch(key, column * KEY_COLUMN_IN, KEY_FIRST_IN + line * KEY_LINE_IN,
                name, **style)  # fmt: skip


def _bar_key(
    ax: Axes, cmap, norm, ticks: Sequence[float], names: Sequence[str],
    not_used: bool = False, title: str | None = None,
) -> None:  # fmt: skip
    """A small horizontal color scale at the top right of a row, its ticks
    named below it (``title`` after it); with ``not_used``, under it the
    hatched swatch of a cell the model does not read."""
    fig = ax.figure
    box = ax.get_position()
    width_in, height_in = fig.get_size_inches()
    bottom_in = box.y1 * height_in - KEY_FIRST_IN - KEY_BAR_IN[1] / 2
    bar = ax.inset_axes(
        diagram._inch_box(ax, box.x1 * width_in + KEY_LEFT_PT / 72, bottom_in,
                          *KEY_BAR_IN),
        label=f"{ax.get_label()}|scale",
    )  # fmt: skip
    colorbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=bar, orientation="horizontal"
    )
    colorbar.outline.set_linewidth(0.5)
    colorbar.set_ticks(list(ticks), labels=list(names))
    bar.minorticks_off()
    bar.tick_params(labelsize=SMALL_SIZE, length=1.5, width=0.5, pad=1)
    if title is not None:
        bar.text(1.0, 0.5, title, transform=bar.transAxes
                 + ScaledTranslation(3 / 72, 0, fig.dpi_scale_trans),
                 ha="left", va="center", fontsize=SMALL_SIZE)  # fmt: skip
    if not_used:
        _swatch(_key_axes(ax), 0.0, KEY_FIRST_IN + 2.2 * KEY_LINE_IN, "not used",
                facecolor="white", hatch=NOT_USED_HATCH, edgecolor=NOT_USED_COLOR)  # fmt: skip


def _draw_posterior(
    ax: Axes, behavior: diagram.Behavior, posterior: Posterior, zero: float,
    window: tuple[float, float], label: str,
) -> None:  # fmt: skip
    """The decoded position (each window's maximum, ``bone_r``) under the
    animal's position as magenta points, with the two track keys
    (``rate_covariate_diagram``'s position row)."""
    diagram._draw_position(ax, behavior, zero, window, label)
    inside = (posterior.time >= window[0]) & (posterior.time <= window[1])
    window_s = pooling_window_s(ax, window, posterior.time[inside])
    time, peak = diagram.max_in_windows(
        posterior.time[inside], posterior.probability[inside], window_s
    )
    cmap = plt.get_cmap(POSTERIOR_CMAP).copy()
    cmap.set_bad("white")
    step = np.median(np.diff(time)) if time.size > 1 else window_s
    centers = posterior.position
    half = (centers[1] - centers[0]) / 2 if centers.size > 1 else 0.5
    ax.imshow(
        np.asarray(peak, dtype=float).T, aspect="auto", origin="lower",
        extent=[time[0] - zero, time[-1] + step - zero, centers[0] - half,
                centers[-1] + half],
        cmap=cmap, vmin=0.0, vmax=POSTERIOR_VMAX, interpolation="nearest",
        rasterized=True, zorder=1, gid="posterior",
    )  # fmt: skip
    ax.set_ylim(0.0, float(behavior.arms["end_cm"].max()))


def _draw_outcome(
    ax: Axes, rows: pd.DataFrame, events: pd.DataFrame, arms: pd.DataFrame,
    zero: float, top: float,
) -> np.ndarray:  # fmt: skip
    """Each event's column of cells (its shares, one cell per arm at the
    arm's place on the track's axis) at its start, spread by
    :func:`spread_columns` where columns would overlap, its kind's mark above
    it; returns the columns' centers (s from ``zero``)."""
    times = events["start_s"].to_numpy() - zero
    centers = spread_columns(times, COLUMN_PITCH_S)
    cmap = plt.get_cmap(SHARE_CMAP)
    share = rows.set_index([cs.UNIT, cs.ARM])[cs.RESPONSE]
    mark_lo, mark_hi = (top * f for f in KIND_MARK)
    for event, center in zip(events.itertuples(index=False), centers, strict=True):
        event_id = getattr(event, cs.UNIT)
        left = center - CELL_S / 2
        for arm in arms.itertuples():
            value = float(share.loc[(event_id, arm.arm)])
            ax.add_patch(
                Rectangle((left, arm.start_cm), CELL_S, arm.end_cm - arm.start_cm,
                          facecolor=cmap(value), edgecolor=CELL_EDGE,
                          lw=CELL_EDGE_PT, gid=f"outcome|{event_id}|{arm.arm}")
            )  # fmt: skip
        kind = getattr(event, cs.KIND)
        ax.add_patch(
            Rectangle((left, top + mark_lo), CELL_S, mark_hi - mark_lo,
                      facecolor=COLORS[kind], edgecolor="none",
                      gid=f"outcome|kind|{event_id}")
        )  # fmt: skip
    _bare(ax, top * OUTCOME_TOP)
    _bar_key(ax, cmap, Normalize(0.0, 1.0), [0, 1], ["0", "1"], title="share")
    return centers


def _strip_style(strip: str, cells: pd.DataFrame, top_uncertainty: float):
    """Each cell's face color, and the strip's key."""
    if strip == "role":
        faces = cells["value"].map(ROLE_COLORS)
        return faces, lambda ax: _swatch_key(
            ax,
            [(ROLE_NAMES[r], {"facecolor": c}) for r, c in ROLE_COLORS.items()],
            columns=2,
        )
    if strip in ("reward", "left_patch"):
        states = REWARD_STATES if strip == "reward" else LEFT_PATCH_STATES
        colors = {value: face for value, _, face in states}
        faces = cells["value"].astype(float).map(colors)
        return faces, lambda ax: _swatch_key(
            ax, [(name, {"facecolor": face}) for _, name, face in states]
        )
    norm, ticks, names = {
        "familiarity": (Normalize(0, 10), [0, 10], ["0", "10"]),
        "since_visit": (LogNorm(1, 200), [1, 10, 100], ["1", "10", "100"]),
        "value": (Normalize(0, 1), [0, 1], ["0", "1"]),
        "uncertainty": (
            Normalize(0, top_uncertainty),
            [0, top_uncertainty],
            ["0", f"{top_uncertainty:g}"],
        ),
    }[strip]
    faces = cells["value"].astype(float).map(lambda v: GRAYS(norm(v)))
    return faces, lambda ax: _bar_key(
        ax, GRAYS, norm, ticks, names, not_used=strip in OTHER_ARMS_ONLY
    )


def _draw_strip(
    ax: Axes, strip: str, rows: pd.DataFrame, visits: pd.DataFrame,
    arms: pd.DataFrame, zero: float, top: float, top_uncertainty: float,
) -> None:  # fmt: skip
    """One arm-by-visit strip: a block per (visit with events, arm), the
    visit's span wide, at the arm's place on the track's axis."""
    cells = strip_cells(rows, strip)
    faces, draw_key = _strip_style(strip, cells, top_uncertainty)
    span = visits.set_index(vr.UNIT)
    place = arms.set_index("arm")
    for cell, face in zip(cells.itertuples(index=False), faces, strict=True):
        visit, arm = getattr(cell, vr.UNIT), getattr(cell, cs.ARM)
        start = float(span.loc[visit, "start_s"]) - zero
        style = (
            {"facecolor": face, "edgecolor": CELL_EDGE}
            if cell.used
            else {"facecolor": "white", "hatch": NOT_USED_HATCH,
                  "edgecolor": NOT_USED_COLOR}
        )  # fmt: skip
        ax.add_patch(
            Rectangle((start, place.loc[arm, "start_cm"]),
                      float(span.loc[visit, "duration_s"]),
                      place.loc[arm, "end_cm"] - place.loc[arm, "start_cm"],
                      lw=CELL_EDGE_PT, gid=f"{strip}|{visit}|{arm}", **style)
        )  # fmt: skip
    _bare(ax, top)
    draw_key(ax)


def _shade_visits(axes: Mapping[str, Axes], visits: pd.DataFrame, zero: float) -> None:
    """One light column per visit from the well-visit row's top to the last
    strip's bottom, behind every row (their backgrounds left out)."""
    top, bottom = axes["visits"], axes[STRIPS[-1]]
    fig = bottom.figure
    transform = blended_transform_factory(bottom.transData, fig.transFigure)
    y0, y1 = bottom.get_position().y0, top.get_position().y1
    for name, ax in axes.items():
        if name != "posterior":
            ax.patch.set_visible(False)
    for visit in visits.itertuples():
        fig.add_artist(
            Rectangle((visit.start_s - zero, y0), visit.duration_s, y1 - y0,
                      transform=transform, facecolor=diagram.VISIT_SHADE,
                      edgecolor="none", zorder=-1,
                      gid=f"shade|{int(getattr(visit, vr.UNIT))}")
        )  # fmt: skip


def draw_content_stretch(
    axes: Mapping[str, Axes],
    stretch: diagram.Stretch,
    rows: pd.DataFrame,
    behavior: diagram.Behavior,
    posterior: Posterior,
) -> None:
    """The panel: every row of :data:`TRACKS` over the stretch, on one real
    time axis in seconds from its first poke-in.

    Parameters
    ----------
    axes : Mapping[str, Axes]
        Each row's axes, by name (:func:`figure_axes`).
    stretch : rate_covariate_diagram.Stretch
        The stretch (its visits, and the rate series' bins for the visits'
        wells).
    rows : pd.DataFrame
        The content rows (``content_series.content_rows``, both kinds) of
        the events of the stretch's visits.
    behavior : rate_covariate_diagram.Behavior
        The animal's position and the track over the stretch's
        :func:`time_window <continuum_swr_replay.visualization.rate_covariate_diagram.time_window>`
        (its pokes, pumps and decode are not read).
    posterior : Posterior
        The decoded position over the same window.

    Raises
    ------
    ValueError
        If an event lacks a row for an arm of the track, a share is not
        finite, an event's visit is not one of the stretch's, or the events
        of a visit differ in an arm covariate.
    """
    visits = stretch.visits
    arms = behavior.arms
    _check_rows(rows, arms["arm"])
    zero = float(visits["start_s"].iloc[0])
    window = diagram.time_window(stretch)
    top = float(arms["end_cm"].max())
    labels = {name: label for name, label, _ in TRACKS}
    events = event_times(rows, visits)

    _draw_posterior(axes["posterior"], behavior, posterior, zero, window,
                    labels["posterior"])  # fmt: skip
    diagram._draw_visit_boxes(axes["visits"], stretch.rows, visits, zero,
                              labels["visits"])  # fmt: skip
    starts = pd.DataFrame(
        {
            vr.RESPONSE: (events[cs.KIND] == "SWR").astype(float),
            diagram.NO_SWR_COUNT: (events[cs.KIND] != "SWR").astype(float),
        }
    )
    diagram._draw_events(axes["events"], events["start_s"].to_numpy() - zero, starts)
    _draw_outcome(axes["outcome"], rows, events, arms, zero, top)
    _arm_key(axes["outcome"], behavior, top * OUTCOME_TOP, labels["outcome"])
    top_uncertainty = diagram._round_top(
        float(np.nanmax(strip_cells(rows, "uncertainty")["value"]))
    )
    for strip in STRIPS:
        _draw_strip(axes[strip], strip, rows, visits, arms, zero, top, top_uncertainty)
        _arm_key(axes[strip], behavior, top, labels[strip])

    lo, hi = window
    for ax in axes.values():
        ax.set_xlim(lo - zero, hi - zero)
    _shade_visits(axes, visits, zero)
    bottom = axes[STRIPS[-1]]
    bottom.spines["bottom"].set_visible(True)
    bottom.spines["bottom"].set_linewidth(0.5)
    bottom.tick_params(axis="x", bottom=True, labelbottom=True, labelsize=SMALL_SIZE,
                       width=0.5, length=2)  # fmt: skip
    bottom.set_xticks(np.arange(0.0, hi - zero, 10.0))
    bottom.set_xlabel("Time from the first visit's poke-in (s)", fontsize=SMALL_SIZE)


def figure_axes(
    fig: Figure, top_in: float, left_in: float, width_in: float, gap_in: float = 0.03
) -> dict[str, Axes]:
    """One axes per row of :data:`TRACKS`, top to bottom from ``top_in`` (in)
    below the figure's top, ``left_in`` (in) from its left and ``width_in``
    wide, ``gap_in`` between rows; each labeled ``a|<row>``."""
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
