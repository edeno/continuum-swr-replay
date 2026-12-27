"""What Figures 5 and 6 and the supplement S5 draw from the stored summaries
of a content series run (``docs/content_series.md``) that the rate panels
(``rate_series_panels``) do not (Figure 5 drew most of them until the lead
regrouped the figures by subject, 2026-12-04; the content series panels of
the content figure of that day are Figure 5's since the lead split it in two, the same day): the observed shares of an event's content by
class of arm, and the content-weighted rates, each from the run's ``rates``
stage (``read_content_series.py rates`` and ``summarize``).

Nothing is computed here: every line is a row of a stored table, a thin line
per animal over its cells with a value (the animal's table) and the mean
over the animals that have one (the summary over the animals) at every cell
where at least one does, as Figure 4a, b draws the observed rates: no
threshold, so the lines run to the arrival and the leaving point (the lead,
2026-12-02). Lines of
different classes of arm do not share an axes (lightness alone did not tell
them apart): a line is in its kind's color; only the stacked bands of the
classes (:func:`draw_stacked_rates`) take the tints of :data:`CLASS_TINTS`,
parted by white lines and named in order.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D

from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models.content import (
    comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.content import (
    plain_shares as ps,
)
from continuum_swr_replay.analysis.replay_models.content.design import (
    RECENCY_DRAWN_END,
    visits_since_last_visit,
)
from continuum_swr_replay.analysis.replay_models.content.models import (
    FIRST_VISIT_KEYS,
    FIRST_VISIT_MODEL,
)
from continuum_swr_replay.analysis.replay_models.content.plain_shares import (
    ARM_CLASSES,
)
from continuum_swr_replay.analysis.replay_models.series_form import FIRST_SECOND
from continuum_swr_replay.analysis.replay_models.series_readings import (
    REWARD_AT_EVENT_TIMES,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    BY_ANIMAL,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    SINCE_PATCH_SWITCH,
)
from continuum_swr_replay.data_loaders.constants import ALL_ARMS
from continuum_swr_replay.visualization.palettes import (
    ARM_CLASS_COLORS,
    REFERENCE_COLOR,
    readable_text_color,
)
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.series_figure_standards import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    CLOCK_LABELS,
    DIFFERENCE_KEY,
    HELDOUT_TITLES,
    HELDOUT_YLABEL,
    JOINT,
    KIND_STEP,
    KINDS,
    MEAN_LW,
    MEAN_OFFSET,
    PATCH_COUNT_CELLS,
    VALUE_YLABELS,
    VISIT_AXES,
    animal_fits,
    check_finite,
    draw_band,
    draw_both_kinds,
    draw_difference_curve,
    draw_term_gains,
    draw_value_cell,
    has_difference,
    linear_axis,
    not_in_run,
    observed_axis,
    over_animals,
    patch_count_axis,
    planned_animals,
    ratio_axis,
    set_title,
    share_left_y_axis,
    state_key_handles,
    visit_time_axis,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    STATE_STYLES as REWARD_STYLES,
)

__all__ = [
    "PLACE_CURVES",
    "CLOCK",
    "CURRENT_PLACE",
    "PLACE",
    "CURVE_ODDS",
    "LEAVING_ODDS",
    "MODEL_CLOCKS",
    "ODDS_LABEL",
    "REWARD_CURVES",
    "REWARD_ODDS_LABEL",
    "draw_place_curve",
    "model_title",
    "draw_model_difference",
    "draw_reward_curve",
    "name_time_once",
    "leaves_cue",
    "center_label",
    "center_ylabel",
    "CLASS_NAMES",
    "LEFT_PATCH_NAME",
    "OTHER_ARMS_NAME",
    "in_sentence",
    "on_two_lines",
    "at_middle",
    "CLASS_TINTS",
    "CONTENT_RATES",
    "OBSERVED_SHARES",
    "RECENCY_SHARES",
    "STATE_STYLES",
    "NOT_VISITED_RECENTLY",
    "EVEN_SHARE",
    "FITTED_SHARES",
    "FITTED_RECENCY",
    "draw_fitted_recency_shares",
    "MODEL_LW",
    "draw_content_rates",
    "draw_fitted_shares",
    "draw_even_share",
    "draw_kinds_over_cells",
    "stored_terms",
    "draw_recency_shares",
    "drawn_recency_curve",
    "in_visits_since",
    "draw_reward_pair",
    "flat_first",
    "pair_title",
    "draw_stacked_rates",
    "label_points",
    "draw_observed_shares",
    "events_in_fits",
    "tint",
]

#: The ``rates`` stage's tables (each animal's, and over the animals:
#: :func:`over_animals`).
OBSERVED_SHARES, CONTENT_RATES = "observed_shares", "content_weighted_rates"
RECENCY_SHARES = "observed_recency_shares"

#: How much of the kind's color each class keeps (the rest white): the
#: current arm the full color.
CLASS_TINTS = {
    "current": 1.0,
    "near_trunk": 0.8,
    "near_well": 0.45,
    "far_well": 0.3,
    "far_trunk": 0.15,
    "remote": 0.45,
}

#: The share per arm of content spread evenly over the nine arms.
EVEN_SHARE = 1 / len(ALL_ARMS)


def draw_even_share(ax: Axes, label: bool = False, level: float = EVEN_SHARE) -> None:
    """The dashed line at ``level`` (by default :data:`EVEN_SHARE`, the share
    per arm; a class's share is its arms over nine: ``plain_shares
    .mean_class_arms``) (``gid`` ``"even share"``), and with ``label`` its
    name, "even", 3 pt right of the axes' right edge, centered on the line."""
    ax.axhline(level, color=REFERENCE_COLOR, ls="--", lw=0.6, gid="even share")
    if label:
        ax.annotate(
            "even", (1.0, level), xycoords=ax.get_yaxis_transform(),
            xytext=(3, 0), textcoords="offset points", ha="left", va="center",
            fontsize=SMALL_SIZE, color=REFERENCE_COLOR, gid="even share|label",
        )  # fmt: skip


#: The reward states drawn and their line styles, as Figure 4a, b: rewarded
#: (a rewarded visit from its pump onset on) solid, unrewarded dashed.
STATE_STYLES = {**REWARD_STYLES, "all": "-"}


def draw_stacked_rates(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    kind: str,
    axis: str,
    state: str,
    classes: Sequence[str],
) -> pd.DataFrame:
    """One kind's content-weighted rates of ``classes`` stacked (they add up
    to the kind's event rate): the means over the animals, at the cells where
    every class has one, each in its tint, from the first class at the
    bottom, the bands parted by white lines (adjacent tints differ by 0.08 or
    more in gray). No animal's line is drawn.

    Returns
    -------
    pd.DataFrame
        The stacked means, by point (rows) and class (columns).

    Raises
    ------
    ValueError
        If no cell has a mean of every class.

    Notes
    -----
    The areas carry ``gid`` ``"<kind>|<class>|<state>|stacked"``.
    """
    summary = tables[over_animals(CONTENT_RATES)]
    rows = summary[
        (summary["kind"] == kind)
        & (summary["axis"] == axis)
        & (summary["grouping"] == "classes")
        & (summary["state"] == state)
        & np.isfinite(summary["point"].to_numpy(dtype=float))
    ]
    means = rows.pivot(index="point", columns="content", values="estimate")
    means = means[list(classes)].dropna()
    if means.empty:
        raise ValueError(f"No cell has a mean rate of every class ({kind}, {state}).")
    areas = ax.stackplot(
        means.index,
        means.to_numpy().T,
        colors=[tint(KINDS[kind], CLASS_TINTS[c]) for c in classes],
        edgecolor="white",
        lw=0.5,
    )
    for area, klass in zip(areas, classes, strict=True):
        area.set_gid(f"{kind}|{klass}|{state}|stacked")
    return means


def tint(color: str, amount: float) -> str:
    """``color`` mixed with white, keeping ``amount`` (0 to 1) of it."""
    rgb = np.asarray(to_rgb(color))
    return to_hex(amount * rgb + (1 - amount))


def events_in_fits(units: pd.DataFrame, model: str) -> dict[str, int]:
    """Each kind's number of events in the animal fits of ``model``: the
    ``n_events`` of the run's ``units`` table summed over the animals."""
    rows = units[(units["model"] == model) & (units["fit_by"] == BY_ANIMAL)]
    return {
        kind: int(rows.loc[rows["kind"] == kind, "n_events"].sum()) for kind in KINDS
    }


def _rows(table: pd.DataFrame, where: Mapping[str, object]) -> pd.DataFrame:
    """The rows of ``table`` with ``where``'s values."""
    keep = np.ones(len(table), dtype=bool)
    for column, value in where.items():
        keep &= (table[column] == value).to_numpy()
    return table[keep]


def _drawn(
    animals: pd.DataFrame, summary: pd.DataFrame, value: str, mean: str, name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The summary's rows with a mean (``mean`` finite: at least one animal
    has a value; the point not NaN: the open cells are not drawn) and each
    animal's rows where it has a value, at those cells (no threshold: the
    lines run to the arrival and the leaving point, the lead, 2026-12-02)."""
    over = summary[
        np.isfinite(summary[mean].to_numpy(dtype=float))
        & np.isfinite(summary["point"].to_numpy(dtype=float))
    ].sort_values("point")
    drawn = animals[
        animals["cell"].isin(over["cell"])
        & np.isfinite(animals[value].to_numpy(dtype=float))
    ]
    check_finite(drawn, [value], name)
    return over, drawn


def flat_first(frame: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray]:
    """The x and y of a line over ``frame``'s cells (sorted by point): each
    cell at its middle, but a first cell that starts at the clock's zero
    drawn flat over its whole span (``plain_shares.merge_first_cells``' merged
    cell), so that the line reaches the arrival or the leaving point."""
    x = frame["point"].to_numpy(dtype=float)
    y = frame[column].to_numpy(dtype=float)
    if len(frame) and frame["cell_start_s"].iloc[0] == 0:
        x = np.r_[0.0, frame["cell_end_s"].iloc[0], x[1:]]
        y = np.r_[y[0], y[0], y[1:]]
    return x, y


def _xy(frame: pd.DataFrame, column: str, flat: bool) -> tuple:
    """:func:`flat_first`'s line, or the cells' middles."""
    return flat_first(frame, column) if flat else (frame["point"], frame[column])


def _span(over: pd.DataFrame) -> tuple[float, float]:
    """The first drawn cell's start and the last one's end (s); a first cell
    that starts at 0 (not on a log axis) gives its point instead."""
    first = over.loc[over["cell_start_s"].idxmin()]
    start = first["cell_start_s"] if first["cell_start_s"] > 0 else first["point"]
    return float(start), float(over["cell_end_s"].max())


def label_points(
    ax: Axes,
    points: Sequence[tuple[float, float, str, str]],
    gap_pt: float = 2.0,
) -> list:
    """Name each point ``(x, y, name, color)`` (data coordinates) just right
    of it, in its color, the names moved up (in order of their points' y) so
    that none overlaps another. Call it after the axes' limits are set.

    Returns
    -------
    list of Text
        The names, ``gid`` ``"<name>|label"``.
    """
    to_inches = ax.transData + ax.figure.dpi_scale_trans.inverted()
    height = SMALL_SIZE * 1.25 / 72
    placed: list[tuple] = []
    for x, y, name, color in sorted(points, key=lambda p: p[1]):
        x_in, y_in = to_inches.transform((x, y))
        lines = name.count("\n") + 1
        if placed:
            y_in = max(y_in, placed[-1][1] + placed[-1][2] / 2 + lines * height / 2)
        placed.append((x_in, y_in, lines * height, name, color))
    texts = []
    for x_in, y_in, _, name, color in placed:
        x, y = to_inches.inverted().transform((x_in, y_in))
        texts.append(
            ax.annotate(
                name, (x, y), xytext=(gap_pt, 0), textcoords="offset points",
                va="center", ha="left", fontsize=SMALL_SIZE,
                color=readable_text_color(color), annotation_clip=False,
                gid=f"{name}|label",
            )
        )  # fmt: skip
    return texts


def draw_observed_shares(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    kind: str,
    axis: str,
    lines: Sequence[tuple[str, str]],
    tinted: bool = True,
    banded: Sequence[str] = (),
    table: str = OBSERVED_SHARES,
    value: str = "share",
    flat: bool = False,
) -> tuple[float, float]:
    """One kind's observed share of an event's content on classes of arm,
    by the cells of ``axis``: for each (class, state) of ``lines``, each
    animal's mean share thin (a gap where it has none) and the mean over the
    animals thick, in the class's tint of the kind's color and the state's
    style; for a state of
    ``banded``, the mean and, in place of the animals' lines, a light band
    of the stored 95 % interval over the animals (``<column>_low`` to
    ``_high``, where it is defined: two animals or more).

    Parameters
    ----------
    ax : Axes
    tables : Mapping[str, pd.DataFrame]
        Holding :data:`OBSERVED_SHARES` (``plain_shares.observed_shares``)
        and its summary over the animals (``summarize_observed_shares``).
    kind : str
    axis : str
        ``"arrival"``, ``"leaving"`` or ``"length"``.
    lines : sequence of (str, str)
        The classes (``plain_shares.ARM_CLASSES``) and states
        (``plain_shares.STATES``) drawn.
    tinted : bool, optional
        Each class in its tint (:data:`CLASS_TINTS`); else the kind's color
        (one class to an axes).
    banded : sequence of str, optional
        The states drawn as a mean and a band, not each animal.
    table : str, optional
        The shares' table (:data:`OBSERVED_SHARES` by default; one of the
        same form in other cells, as ``observed_shares_by_second``) and its
        summary over the animals.
    value : str, optional
        The columns' stem: ``"share"``, the class's summed share (by
        default), or ``"share_per_arm"``, its share per arm of the class
        (``plain_shares.observed_shares``; against :data:`EVEN_SHARE`).
    flat : bool, optional
        The first cell, when it starts at the clock's zero, drawn flat over
        its span (:func:`flat_first`; a table of merged first cells).

    Raises
    ------
    ValueError
        If a line has no cell with a mean, or a drawn animal's share is not
        finite.

    Returns
    -------
    low, high : float
        The drawn cells' span (s): the first one's start, the last one's end.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<class>|<state>|<animal>"`` and
    ``"<kind>|<class>|<state>|mean"``, a band ``"<kind>|<class>|<state>|band"``.
    """
    animals, summary = tables[table], tables[over_animals(table)]
    spans = []
    for klass, state in lines:
        column = f"{value}_{klass}"
        where = {"kind": kind, "axis": axis, "state": state}
        over, drawn = _drawn(
            _rows(animals, where), _rows(summary, where), column, column, kind
        )
        if over.empty:
            raise ValueError(f"No cell has a mean {klass} share ({kind}, {state}).")
        spans.append(_span(over))
        color = tint(KINDS[kind], CLASS_TINTS[klass] if tinted else 1.0)
        style = STATE_STYLES[state]
        if state in banded:
            low = over[f"{column}_low"].to_numpy(dtype=float)
            high = over[f"{column}_high"].to_numpy(dtype=float)
            draw_band(
                ax, over["point"], low, high, color, f"{kind}|{klass}|{state}|band",
                where=np.isfinite(low) & np.isfinite(high),
            )  # fmt: skip
            drawn = drawn.iloc[:0]
        for animal, rows in drawn.groupby("animal"):
            # on the drawn cells: a cell where the animal has no share is a
            # gap in its line, not joined over
            rows = over[["cell", "point", "cell_start_s", "cell_end_s"]].merge(
                rows[["cell", column]], on="cell", how="left"
            )
            ax.plot(
                *_xy(rows, column, flat), ls=style, color=color, lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA, gid=f"{kind}|{klass}|{state}|{animal}",
            )  # fmt: skip
        ax.plot(
            *_xy(over, column, flat), ls=style, color=color, lw=MEAN_LW,
            gid=f"{kind}|{klass}|{state}|mean",
        )  # fmt: skip
    return min(s[0] for s in spans), max(s[1] for s in spans)


#: The ``read`` stage's fitted shares (``read_content_series
#: .fitted_share_tables``): the model's predicted share in the observed
#: shares' cells, each animal's and over the animals.
FITTED_SHARES = "fitted_shares"
#: The fitted line's width: thin, near the animals' lines', so that the
#: data (color, thick) reads first; its color and style are the caller's.
MODEL_LW = 0.7


def draw_fitted_shares(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    kind: str,
    axis: str,
    lines: Sequence[tuple[str, str]],
    *,
    table: str,
    value: str,
    color: str,
    styles: Mapping[str, object],
    flat: bool = False,
) -> None:
    """The model's fitted share over the animals of each (class, state) of
    ``lines`` (the summary over the animals of ``table``, the fitted shares
    made in the observed shares' cells), at the cells with a point and a
    mean, a thin line in ``color`` and the state's style (``styles``), on
    top of the data; ``flat`` as :func:`draw_observed_shares`'.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<class>|<state>|model"``.
    """
    summary = tables[over_animals(table)]
    for klass, state in lines:
        column = f"{value}_{klass}"
        over = _rows(summary, {"kind": kind, "axis": axis, "state": state})
        over = over[
            np.isfinite(over[column].to_numpy(dtype=float))
            & np.isfinite(over["point"].to_numpy(dtype=float))
        ].sort_values("point")
        ax.plot(
            *_xy(over, column, flat), color=color, ls=styles[state], lw=MODEL_LW,
            zorder=5, gid=f"{kind}|{klass}|{state}|model",
        )  # fmt: skip


def draw_content_rates(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    kind: str,
    axis: str,
    grouping: str,
    lines: Sequence[tuple[str, str]],
    animals_drawn: bool = True,
    tinted: bool = True,
) -> tuple[float, float]:
    """One kind's content-weighted rates (events' summed share per at-risk
    second) by the cells of ``axis``: for each (content, state) of
    ``lines``, each animal's rate thin (when ``animals_drawn``) and the mean
    over the animals thick, in the content's tint and the state's style.

    Parameters
    ----------
    ax : Axes
    tables : Mapping[str, pd.DataFrame]
        Holding :data:`CONTENT_RATES` (``content_weighted_rates``) and its
        summary over the animals (``summarize_content_weighted_rates``).
    kind, axis : str
    grouping : str
        ``"two_way"`` or ``"classes"``.
    lines : sequence of (str, str)
        The contents and states drawn.
    animals_drawn : bool, optional
    tinted : bool, optional
        Each content in its tint (:data:`CLASS_TINTS`); else the kind's color.

    Raises
    ------
    ValueError
        If a line has no cell with a mean, or a drawn animal's rate is not
        finite.

    Returns
    -------
    low, high : float
        The drawn cells' span (s): the first one's start, the last one's end.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<content>|<state>|<animal>"`` and
    ``"<kind>|<content>|<state>|mean"``.
    """
    animals, summary = tables[CONTENT_RATES], tables[over_animals(CONTENT_RATES)]
    spans = []
    for content, state in lines:
        where = {
            "kind": kind,
            "axis": axis,
            "grouping": grouping,
            "content": content,
            "state": state,
        }
        over, drawn = _drawn(
            _rows(animals, where), _rows(summary, where), "rate", "estimate", kind
        )
        if over.empty:
            raise ValueError(f"No cell has a mean {content} rate ({kind}, {state}).")
        spans.append(_span(over))
        color = tint(KINDS[kind], CLASS_TINTS[content] if tinted else 1.0)
        style = STATE_STYLES[state]
        if animals_drawn:
            for animal, rows in drawn.groupby("animal"):
                rows = rows.sort_values("point")
                ax.plot(
                    rows["point"], rows["rate"], ls=style, color=color, lw=ANIMAL_LW,
                    alpha=ANIMAL_ALPHA, gid=f"{kind}|{content}|{state}|{animal}",
                )  # fmt: skip
        ax.plot(
            over["point"], over["estimate"], ls=style, color=color, lw=MEAN_LW,
            gid=f"{kind}|{content}|{state}|mean",
        )  # fmt: skip
    return min(s[0] for s in spans), max(s[1] for s in spans)


def draw_recency_shares(
    ax: Axes, tables: Mapping[str, pd.DataFrame], kind: str
) -> tuple[float, float]:
    """One kind's observed share on a visited well arm of another patch, per
    arm, by the visits since its last visit (``plain_shares.observed_recency_shares``,
    its cells drawn at :func:`in_visits_since`): each animal's mean thin and
    the mean over the animals thick, in the kind's color, each animal over
    its cells with a value and the mean over the cells where at least one
    animal has one.

    Returns
    -------
    low, high : float
        The drawn cells' span (visits since): the first one's start, the last
        one's end (its point, for the last, open cell).

    Raises
    ------
    ValueError
        If no cell has a mean, or a drawn animal's share is not finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<animal>"`` and ``"<kind>|mean"``.
    """
    animals = in_visits_since(tables[RECENCY_SHARES])
    summary = in_visits_since(tables[over_animals(RECENCY_SHARES)])
    over = summary[
        (summary["kind"] == kind)
        & np.isfinite(summary["share"])
        & np.isfinite(summary["point"])
    ]
    if over.empty:
        raise ValueError(f"No cell has a mean share by recency ({kind}).")
    over = over.sort_values("point")
    drawn = animals[
        (animals["kind"] == kind)
        & animals["cell"].isin(over["cell"])
        & np.isfinite(animals["share"].to_numpy(dtype=float))
    ]
    check_finite(drawn, ["share"], RECENCY_SHARES)
    color = KINDS[kind]
    for animal, rows in drawn.groupby("animal"):
        rows = rows.sort_values("point")
        ax.plot(
            rows["point"], rows["share"], color=color, lw=ANIMAL_LW,
            alpha=ANIMAL_ALPHA, gid=f"{kind}|{animal}",
        )  # fmt: skip
    ax.plot(over["point"], over["share"], color=color, lw=MEAN_LW, gid=f"{kind}|mean")
    last = over.iloc[-1]
    end = last["cell_end"] if np.isfinite(last["cell_end"]) else last["point"]
    return float(over["cell_start"].iloc[0]), float(end)


#: The model's fitted share on a well arm of another patch in the recency
#: cells (the ``read`` stage's, ``read_content_series.fitted_share_tables``).
FITTED_RECENCY = "fitted_recency_shares"


def draw_fitted_recency_shares(
    ax: Axes, tables: Mapping[str, pd.DataFrame], kind: str, color: str
) -> None:
    """One kind's fitted share on a visited well arm of another patch, per
    arm, over the animals (:data:`FITTED_RECENCY`, the model's predicted share made in the
    observed recency cells), at the cells with a point and a mean, a thin
    line in ``color`` on top of the data (as :func:`draw_fitted_shares`),
    by the visits since the arm's last visit (:func:`in_visits_since`).

    Notes
    -----
    The line carries ``gid`` ``"<kind>|model"``.
    """
    summary = in_visits_since(tables[over_animals(FITTED_RECENCY)])
    over = summary[
        (summary["kind"] == kind)
        & np.isfinite(summary["share"].to_numpy(dtype=float))
        & np.isfinite(summary["point"].to_numpy(dtype=float))
    ].sort_values("point")
    ax.plot(
        over["point"], over["share"], color=color, lw=MODEL_LW, zorder=5,
        gid=f"{kind}|model",
    )  # fmt: skip


#: The group comparison of the overlapping terms (decision C12: the recency
#: curve and the patch-switch curve together; the uncertainty slope, the
#: group's third term before, left the joint model on 2026-12-03): its label
#: and its comparison (``content.comparison``).
NOT_VISITED_RECENTLY = csc.NOT_VISITED_RECENTLY_ENTRY

#: The question of each comparison of the content series, by its name.
_QUESTIONS = {c.name: c.question for c in csc.COMPARISONS}


def stored_terms(
    summary: pd.DataFrame,
    entries: Sequence[tuple[str, Sequence[tuple[str, bool]]]],
) -> tuple[tuple[str, tuple[tuple[str, bool], ...]], ...]:
    """``entries`` as ``draw_term_gains`` reads them: each label with those of
    its comparisons (each with whether its dots are open) that ``summary``
    holds with the question the series declares for it now
    (``content.comparison.COMPARISONS``). A run made before a
    comparison existed (a variant of the joint model) or before its terms
    changed (the group of the arms not visited recently held the
    uncertainty slope until 2026-12-03) has none of it: an entry left with
    no comparison is drawn empty, with its label.

    Raises
    ------
    ValueError
        If an entry names a comparison the series does not have.
    """
    unknown = [c for _, readings in entries for c, _ in readings if c not in _QUESTIONS]
    if unknown:
        raise ValueError(f"Comparisons the content series does not have: {unknown}")
    stored = set(zip(summary["comparison"], summary["question"], strict=True))
    return tuple(
        (
            label,
            tuple(
                (c, hollow) for c, hollow in readings if (c, _QUESTIONS[c]) in stored
            ),
        )
        for label, readings in entries
    )


def draw_kinds_over_cells(
    ax: Axes,
    animals: pd.DataFrame,
    summary: pd.DataFrame,
    value: str,
    mean: str,
    name: str,
) -> None:
    """Each kind's stored value by cell, the two kinds overlaid in their
    colors: the interval of the mean over the animals (:func:`draw_band`,
    the figures' one band), a thin line per animal over the drawn cells (a
    gap where it has no value) and the mean over the animals thick, at the
    cells with a finite point and mean (the open cell is not drawn).

    Parameters
    ----------
    ax : Axes
    animals, summary : pd.DataFrame
        A table of one row per animal, kind and cell (``value``), and its
        summary over the animals (``mean``, its interval ``<mean>_low`` and
        ``<mean>_high``), both with ``kind``, ``cell`` and ``point``.
    value, mean : str
    name : str
        The table's name, for errors.

    Raises
    ------
    ValueError
        If a kind has no cell with a mean, or a cell with a mean has no
        finite interval.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<animal>"`` and ``"<kind>|mean"``,
    the interval ``"<kind>|band"``.
    """
    for kind, color in KINDS.items():
        over = summary[
            (summary["kind"] == kind)
            & np.isfinite(summary["point"].to_numpy(dtype=float))
            & np.isfinite(summary[mean].to_numpy(dtype=float))
        ].sort_values("point")
        if over.empty:
            raise ValueError(f"No cell of {name} has a mean ({kind}).")
        check_finite(over, [f"{mean}_low", f"{mean}_high"], name)
        draw_band(
            ax, over["point"], over[f"{mean}_low"], over[f"{mean}_high"], color,
            f"{kind}|band",
        )  # fmt: skip
        for animal, rows in animals[animals["kind"] == kind].groupby("animal"):
            rows = over[["cell", "point"]].merge(
                rows[["cell", value]], on="cell", how="left"
            )
            ax.plot(
                rows["point"], rows[value], color=color, lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA, gid=f"{kind}|{animal}",
            )  # fmt: skip
        ax.plot(over["point"], over[mean], color=color, lw=MEAN_LW, gid=f"{kind}|mean")


#: How far (pt) above its cells' tops a reward pair's title sits: above
#: their titles (:func:`draw_reward_pair`).
PAIR_TITLE_PT = 16


def draw_reward_pair(
    pair: Sequence[Axes],
    tables: Mapping[str, pd.DataFrame],
    klass: str,
    title: str,
    stem: str,
    *,
    table: str,
    value: str,
    styles: Sequence[str],
    axis: tuple[float, float],
    cell_title: str = "{kind} events",
    even: float = EVEN_SHARE,
    flat: bool = False,
    title_color: str | None = None,
) -> None:
    """One class's pair of cells (No SWR, SWR) of the observed shares by
    reward state (S5o's reward data, Figure 5c's until 2026-12-04): in each
    cell the kind's share ``value`` of ``table`` on ``klass`` by the time
    since arrival, the states ``styles`` overlaid (``draw_observed_shares``), the even share dashed, the linear time axis
    to ``axis`` (end, tick step), the kind as the cell's title
    (``cell_title``, formatted with the kind) and the
    class's ``title`` in bold over the pair (:func:`pair_title`, ``gid``
    ``"<stem>|pair title"``, in ``title_color`` when given). The even share dashed at ``even``; ``flat`` as
    :func:`draw_observed_shares`'. The y axis is the caller's
    (``series_figure_standards.observed_axis``)."""
    for ax, kind in zip(pair, KINDS, strict=True):
        draw_observed_shares(
            ax, tables, kind, "arrival", [(klass, state) for state in styles],
            tinted=False, table=table, value=value, flat=flat,
        )  # fmt: skip
        draw_even_share(ax, level=even)
        linear_axis(ax, *axis, CLOCK_LABELS["arrival"])
        set_title(ax, cell_title.format(kind=kind))
    pair[1].set_xlabel("")
    pair_title(pair, title, f"{stem}|pair title", PAIR_TITLE_PT, color=title_color)


def pair_title(
    cells: Sequence[Axes],
    title: str,
    gid: str,
    above_pt: float,
    bold: bool = True,
    color: str | None = None,
) -> None:
    """A title centered over ``cells`` (side by side), ``above_pt`` above
    their tops (above their own titles), on the first cell so that the title
    is part of the panel (the letter sits above it); in ``color`` when one is
    given (a class's color of ``palettes.ARM_CLASS_COLORS``)."""
    fig = cells[0].figure
    left, right = cells[0].get_position(), cells[-1].get_position()
    above = mtransforms.ScaledTranslation(0, above_pt / 72, fig.dpi_scale_trans)
    cells[0].text(
        (left.x0 + right.x1) / 2, left.y1, title,
        transform=fig.transFigure + above, ha="center", va="bottom",
        fontsize=SMALL_SIZE, fontweight="bold" if bold else "normal", gid=gid,
        clip_on=False, **({} if color is None else {"color": color}),
    )  # fmt: skip


# --- The model's curves of the current arm (Figure 5 b and d's before the
# lead's move to the supplement, 2026-12-03) ----------------------------------

#: A place's curve over the visit (the place's level plus the clock's curve,
#: ``content.summaries.place_clock_curves``) and its clock column; the reward
#: effect's curve. Each is a curve by place (its column :data:`PLACE`); the
#: panels draw the current arm's (:data:`CURRENT_PLACE`).
PLACE_CURVES, CLOCK = "place_clock_curves", "axis"
REWARD_CURVES = "reward_effect_curves"
#: The places' column of a curve table, and the current arm's place
#: (``content_cohort.PLACES``).
PLACE, CURRENT_PLACE = "place", "current"
#: The curves' odds axis (limits and ticks) and its labels. A place's odds
#: are against the same arm when it lies in another patch: the model gives
#: each arm its own level (``arm:session``), so a place's level compares the
#: arm in that place with the arm as a well (or trunk) of another patch (the
#: reference place, ``content_cohort.REFERENCE_PLACE``).
CURVE_ODDS = (0.25, 4, [0.25, 0.5, 1, 2, 4])
ODDS_LABEL = "Odds ratio vs the same\narm, other patch"
REWARD_ODDS_LABEL = "Odds ratio\n(rewarded vs not)"
#: The odds axis of the current arm's curve by the time until leaving:
#: wider than :data:`CURVE_ODDS`, since the odds reach about 11 (No SWR)
#: and 15 (SWR) at the poke-out (draft 5).
LEAVING_ODDS = (0.25, 16, [0.25, 1, 4, 16])
#: The model's clock column of each visit clock.
MODEL_CLOCKS = {"arrival": content_cohort.ARRIVAL, "leaving": content_cohort.LEAVING}


def draw_place_curve(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    clock: str = "arrival",
    odds: tuple = CURVE_ODDS,
    place: str = CURRENT_PLACE,
) -> None:
    """The model's odds that content is on the arm in ``place`` (a place of
    :data:`PLACE_CURVES`, by default the arm of the current well) against the
    same arm in another patch by a visit clock (``clock``, of
    :data:`MODEL_CLOCKS`; :data:`PLACE_CURVES` on ``place``, the model with
    every term, animal fits), both kinds overlaid, a thin line per animal,
    the mean and its simultaneous band (``draw_both_kinds``), on a log axis
    (``odds``: limits and ticks) with the line at 1, a mean that leaves it
    marked at its edge, titled with the place's name (:func:`model_title`);
    without the table (a run made before it was stored), the axes and the
    title with a note. By the time until leaving the other clock's curve is
    at its mean over the unit's rows of the place
    (``content.summaries.place_clock_curves``)."""
    if PLACE_CURVES in tables:
        draw_both_kinds(
            ax, tables, PLACE_CURVES, "point",
            **{CLOCK: MODEL_CLOCKS[clock], PLACE: place},
        )  # fmt: skip
    else:
        not_in_run(ax)
    visit_time_axis(ax, clock)
    ratio_axis(ax, *odds, ODDS_LABEL)
    set_title(ax, model_title(place))


def model_title(place: str, what: str = "Model") -> str:
    """A model cell's title: ``what`` (the model, or one of its effects),
    then the place's name (:data:`CLASS_NAMES`), on two lines of about equal
    width (:func:`at_middle`), so that the title stays within the cell and
    clears the top tick label of its y axis."""
    return at_middle(f"{what}: {in_sentence(CLASS_NAMES[place])}")


def draw_reward_curve(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """The model's reward effect on the arm of the current well by the time
    since arrival (:data:`REWARD_CURVES` on :data:`CURRENT_PLACE`), the two
    kinds overlaid as :func:`draw_place_curve` draws them, on the same odds
    axis."""
    draw_both_kinds(
        ax, tables, REWARD_CURVES, "time_since_arrival_s", **{PLACE: CURRENT_PLACE}
    )
    visit_time_axis(ax, "arrival")
    ratio_axis(ax, *CURVE_ODDS, REWARD_ODDS_LABEL)
    # "Reward": the cell is too narrow for "Reward, model:" and the name
    set_title(ax, model_title(CURRENT_PLACE, "Reward"))


def draw_model_difference(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    name: str,
    point: str,
    clock: str | None = "arrival",
    odds: tuple = CURVE_ODDS,
    **where: object,
) -> None:
    """The curve of SWR over No SWR of the curve table ``name``, beside the
    curve (``series_figure_standards.draw_difference_curve``: each animal's
    curve, the mean over the animals and its simultaneous band; the lead,
    2026-12-03) on the curve's odds axis, the dashed line at 1, no y label
    of its own. A run whose summaries lack the difference (summarized before
    ``curve_over_animals`` made it) or the table has the cell's axes and
    title with a note. ``clock`` is the cell's visit clock (None: the caller
    sets the x axis), ``odds`` the curve's axis."""
    if name in tables and has_difference(tables, name):
        draw_difference_curve(ax, tables, name, point, **where)
    else:
        not_in_run(ax)
    if clock is not None:
        visit_time_axis(ax, clock)
    ratio_axis(ax, *odds, "")
    ax.tick_params(labelleft=False)
    set_title(ax, "Ratio,\nSWR to No SWR")


def name_time_once(first: Axes, second: Axes) -> None:
    """The time axis of two neighboring cells named once, centered under
    both (on ``first``)."""
    second.set_xlabel("")
    center_label(first, first, second)


def center_label(ax: Axes, left_cell: Axes, right_cell: Axes) -> None:
    """``ax``'s x label centered under the cells from ``left_cell`` to
    ``right_cell`` (its height left to matplotlib, under the tick labels)."""
    left, right = left_cell.get_position(), right_cell.get_position()
    box = ax.get_position()
    ax.xaxis.label.set_x(((left.x0 + right.x1) / 2 - box.x0) / box.width)


def center_ylabel(ax: Axes, top_cell: Axes, bottom_cell: Axes) -> None:
    """``ax``'s y label centered beside the cells from ``top_cell`` down to
    ``bottom_cell`` (its distance left to matplotlib, beside the tick
    labels)."""
    top, bottom = top_cell.get_position(), bottom_cell.get_position()
    box = ax.get_position()
    ax.yaxis.label.set_y(((top.y1 + bottom.y0) / 2 - box.y0) / box.height)


#: How far (pt) below the axis the reversed axis' "leaves" cue sits: under
#: the tick labels.
LEAVES_BELOW_PT = 14


def leaves_cue(ax: Axes) -> None:
    """The reversed time-until-leaving axis' cue, "leaves", under ``ax``'s
    right end: the poke-out is at the right."""
    ax.annotate(
        "leaves \u2192", (1.0, 0.0), xycoords="axes fraction",
        xytext=(0, -LEAVES_BELOW_PT), textcoords="offset points",
        ha="right", va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
        gid="leaves",
    )  # fmt: skip


# --- The content series' panels of Figure 5 and of the supplement S5 (Figure
# 5's until the lead regrouped the figures by subject, 2026-12-04, then Figure
# 4's until the lead split it the same day) ------------------------------------

#: The kinds' keys in the cells' names.
KIND_KEYS = {"No SWR": "no_swr", "SWR": "swr"}
#: The visit clocks, in each pair's order: the time since arrival, then the
#: time until leaving.
CLOCKS = ("arrival", "leaving")
#: The cells of the stacked shares (:func:`draw_where`, S5r; a pair of
#: clocks per kind), Figure 5b and 5c (the
#: classes, a pair of clocks per class), S5o (reward, the data, a pair of
#: kinds per class) and S5u (the model's summaries).
STACK_CELLS = tuple(
    f"stack_{key}_{clock}" for key in KIND_KEYS.values() for clock in CLOCKS
)
#: The stems of the cells of Figure 5b, 5c and S5o: the classes they draw
#: (:data:`SHARE_CLASSES`).
SHARE_STEMS = ("current", "near_well", "far_well")
CLASS_CELLS = tuple(f"class_{stem}_{clock}" for stem in SHARE_STEMS for clock in CLOCKS)
REWARD_SHARE_CELLS = tuple(
    f"share_{kind}_{stem}" for stem in SHARE_STEMS for kind in ("no_swr", "swr")
)
#: S5u's cells, the levels of the three places of the current patch, each
#: against the same arm in another patch (one y axis): the current well's
#: arm, the other well's arm and the trunk arm (the lead, 2026-12-13, in
#: place of the previous well's arm, which the models by place have no level
#: of). Figure 5c's first cell and 5d's first two until 2026-12-19.
PLACE_CELLS = ("place_current_typical", "place_near_well_typical", "place_near_trunk")
#: S5v's one cell, the reward effect on the current well's arm (the lead,
#: 2026-12-04: reward its own letter; Figure 5g until 2026-12-19).
REWARD_MODEL_CELL = "reward_level"


def pairs(cells: tuple) -> tuple:
    """``cells`` two by two."""
    return tuple(cells[k : k + 2] for k in range(0, len(cells), 2))


#: S5o's shares: the time since arrival in cells of 1 s (the rates
#: stage's ``observed_shares_by_second``).
BY_SECOND = "observed_shares_by_second"

#: Each class's name (``plain_shares.ARM_CLASSES``, the model's places), the
#: one definition of a place's words in Figures 5 and 6 and S5 (the lead,
#: 2026-12-13: one name per place): the stacked shares' legend, S5b's labels and every
#: title that names a place, read from here (on two lines in a narrow cell,
#: :func:`on_two_lines`; inside a sentence, :func:`in_sentence`). Content is on
#: arms, the track segments to the wells.
CLASS_NAMES = {
    "current": "Arm of the current well",
    "near_well": "Other well's arm, this patch",
    "near_trunk": "Trunk arm, this patch",
    "far_well": "Well arms, other patches",
    "far_trunk": "Trunk arms, other patches",
}
#: The well arms of the patch just left (``content_cohort.LEFT_PATCH``, where
#: the patch-switch curves act), named as the places are: Figure 5a's (Figure 5f until 2026-12-19) and
#: S5d's titles.
LEFT_PATCH_NAME = "Well arms, patch just left"
#: Every arm but the current well's (``content_weighted_rates.REMOTE``: the
#: four other places together): S5j's titles.
OTHER_ARMS_NAME = "Every other arm"


def on_two_lines(name: str) -> str:
    """A place's name on two lines, for the title of a narrow cell: broken
    after its first comma, or, without one, at its middle
    (:func:`at_middle`)."""
    if ", " in name:
        return name.replace(", ", ",\n", 1)
    return at_middle(name)


def on_one_line(label: str) -> str:
    """A label written on two lines (a clock's, a count's) on one line, for a
    label under a row of cells."""
    return label.replace("\n", " ")


def at_middle(text: str) -> str:
    """``text`` on two lines, broken at the space nearest its middle (the
    first of two as near), so that neither line is much wider than half."""
    spaces = [i for i, c in enumerate(text) if c == " "]
    at = min(spaces, key=lambda i: abs(i - len(text) / 2))
    return f"{text[:at]}\n{text[at + 1 :]}"


def in_sentence(name: str) -> str:
    """A place's name inside a sentence: its first letter in lower case."""
    return name[:1].lower() + name[1:]


SHARE_CLASSES = {klass: on_two_lines(CLASS_NAMES[klass]) for klass in SHARE_STEMS}
"""The classes of Figure 5b, 5c and S5o, in order, and their titles, the same in every
panel (``plain_shares.arm_classes``, the model's places): the arm that leads to
the current well; the arm of the other well of the current patch; the four
arms that lead to the wells of the other two patches, each named as in
:data:`CLASS_NAMES`, on two lines."""


#: The model's fitted shares S5o draws beside the data by the second (the
#: ``read`` stage's, ``read_content_series.fitted_share_tables``; the lead,
#: 2026-12-03), read when the run has them, and the fitted line's color.
#: (Figure 5b and 5c draw the data alone: the lead, 2026-12-04.)
FITTED_BY_SECOND = f"{FITTED_SHARES}_by_second"
MODEL_COLOR = "#555555"
#: How much of the kind's color Figure 5d's model line keeps (the rest black):
#: a darker shade of the kind, so that 5d's two kinds stay apart while the
#: model reads as model (thin).
MODEL_SHADE = 0.6


def model_shade(color: str) -> str:
    """The kind's ``color`` darkened for its model line (:data:`MODEL_SHADE`)."""
    return to_hex(tuple(MODEL_SHADE * c for c in to_rgb(color)))


#: S5n's fitted share of the recency data (a run read before it was made has
#: none: S5n draws the data alone).
FITTED_RECENCY_TABLES = (FITTED_RECENCY, over_animals(FITTED_RECENCY))


def has_fitted(tables: Mapping[str, pd.DataFrame], table: str) -> bool:
    """Whether the run's summaries hold the fitted shares ``table`` (S5o's
    :data:`FITTED_BY_SECOND`) and their summary over the animals."""
    return all(name in tables for name in (table, over_animals(table)))


#: The room above the highest mean drawn on an observed panel's axis, as a
#: share of it (``series_figure_standards.observed_axis``).
HEADROOM = 1.05

#: Each shares table's drawn range on each clock (s): the clocks' axes
#: (``series_figure_standards.VISIT_AXES``), and S5o's.
SHARE_RANGES = {
    OBSERVED_SHARES: {clock: VISIT_AXES[clock][0] for clock in CLOCKS},
    BY_SECOND: {"arrival": 8.0},
}
#: Each fitted table's observed table: its cells are merged as the data's.
_FITTED_OF = {FITTED_BY_SECOND: BY_SECOND}


def merged_share_tables(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """``tables`` with the shares over a clock read in merged first cells
    (``plain_shares.first_cell_ends``, ``merge_first_cells``: for each kind
    and state the cells nearest the clock's zero merged until they hold
    ``plain_shares.FIRST_CELL_SHARE`` of the events in the drawn range,
    :data:`SHARE_RANGES`; nothing is excluded), each animal's table and its
    summary over the animals (``plain_shares.summarize_observed_shares``, the
    stage's own summary), the fitted shares in the data's cells; and the
    ends of the merged cells (``"first_cell_ends"``, each table's). A shares
    table a figure does not read (a figure that reads no shares by the second) is
    left out, with its fitted shares."""
    out = dict(tables)
    ends = {}
    for name, ranges in SHARE_RANGES.items():
        if name not in tables:
            continue
        ends[name] = ps.drawn_first_cell_ends(tables[name], ranges).assign(table=name)
    fitted = [
        name
        for name, of in _FITTED_OF.items()
        if of in ends and has_fitted(tables, name)
    ]
    for name in (*ends, *fitted):
        merged = ps.merge_first_cells(tables[name], ends[_FITTED_OF.get(name, name)])
        out[name] = merged
        out[over_animals(name)] = ps.summarize_observed_shares(merged)
    out["first_cell_ends"] = pd.concat(ends.values(), ignore_index=True)
    return out


#: The share Figure 5b's and 5c's data cells draw: the class's summed share
#: (``plain_shares.observed_shares``' ``share_<class>``).
SHARE = "share"
#: The y label of a class's share.
SHARE_LABEL = "Share of content"
#: Figure 5b's and 5c's y axis: from 0 to this at least (the arms of wells in the other
#: patches hold about half of the content near arrival).
B_TOP = 0.75
FEW_EVENTS_COLOR = "#e8e8e8"
#: How far (pt) above its cells' tops a group title of the stacked shares
#: (:func:`draw_where`) and of Figure 5b, 5c and S5t sits.
GROUP_TITLE_PT = 3.0


def even_class_share(tables: Mapping[str, pd.DataFrame], klass: str) -> float:
    """The share of a class if content were spread evenly over the nine arms:
    its mean number of arms over the events that have it
    (``plain_shares.mean_class_arms``, every event of both kinds, on the
    arrival clock) over nine: 1/9 for one arm, 4/9 for the four well arms
    of the other patches."""
    table = tables[OBSERVED_SHARES]
    rows = table[(table["state"] == "all") & (table["axis"] == "arrival")]
    return ps.mean_class_arms(rows, klass) / len(ALL_ARMS)


def clock_cell(ax: Axes, clock: str, joined_left: bool) -> None:
    """A cell of a pair of clocks (the stacked shares, Figure 5b and 5c): the
    clock's linear axis (``series_figure_standards.visit_time_axis``) labeled
    on two lines; the time until leaving, joined to the time since arrival at
    its left, without a y axis of its own."""
    visit_time_axis(ax, clock)
    ax.set_xlabel(CLOCK_LABELS[clock])
    if joined_left:
        share_left_y_axis(ax, hide_spine=True)


def shade_few_events(ax: Axes, note: bool = False) -> None:
    """The first second after arrival shaded light gray (``gid`` ``"few
    events"``), with ``note`` the words "few events" beside it, at the top."""
    ax.axvspan(
        0, FIRST_SECOND[1], color=FEW_EVENTS_COLOR, lw=0, zorder=0, gid="few events"
    )
    if note:
        ax.text(
            FIRST_SECOND[1], 0.97, " few events", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=SMALL_SIZE, color=REFERENCE_COLOR,
            gid="few events|label",
        )  # fmt: skip


def draw_where(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """S5r, the stacked shares by class of arm: for each
    kind a pair of cells (the time since arrival, the time until leaving),
    the five classes of arm (the places) stacked to one
    (``plain_shares.stacked_class_shares``: the mean over the animals of each
    animal's mean share of content on the class over the cell's events, an
    event without the class counting 0; every event, merged first cells drawn
    flat), in :data:`palettes.ARM_CLASS_COLORS`, parted by white lines; no
    animal's line, no model; the kinds named over their pairs, the classes in
    one legend at the right, top band first."""
    stacked = ps.stacked_class_shares(tables[OBSERVED_SHARES])
    for kind, key in KIND_KEYS.items():
        cells = [axes[f"stack_{key}_{clock}"] for clock in CLOCKS]
        for ax, clock in zip(cells, CLOCKS, strict=True):
            rows = stacked[
                (stacked["kind"] == kind)
                & (stacked["state"] == "all")
                & (stacked["axis"] == clock)
                & np.isfinite(stacked["point"].to_numpy(dtype=float))
            ].sort_values("point")
            if rows.empty:
                raise ValueError(f"No cell of {kind} events on the {clock} clock.")
            x = flat_first(rows, f"share_{ARM_CLASSES[0]}")[0]
            areas = ax.stackplot(
                x,
                [flat_first(rows, f"share_{c}")[1] for c in ARM_CLASS_COLORS],
                colors=list(ARM_CLASS_COLORS.values()),
                edgecolor="white",
                lw=0.5,
            )
            for area, klass in zip(areas, ARM_CLASS_COLORS, strict=True):
                area.set_gid(f"{kind}|{klass}|{clock}|stacked")
            ax.set_ylim(0, 1)
            clock_cell(ax, clock, joined_left=clock == "leaving")
        pair_title(
            cells, f"{kind} events", f"{kind}|group title", GROUP_TITLE_PT, False
        )
        if kind != "No SWR":
            cells[0].tick_params(labelleft=False)
    axes[STACK_CELLS[0]].set_ylabel(SHARE_LABEL)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=ARM_CLASS_COLORS[c])
        for c in reversed(ARM_CLASS_COLORS)
    ]
    axes[STACK_CELLS[-1]].legend(
        handles, [CLASS_NAMES[c] for c in reversed(ARM_CLASS_COLORS)],
        loc="center left", bbox_to_anchor=(1.12, 0.5), frameon=False,
        fontsize=SMALL_SIZE, handlelength=1.0, handletextpad=0.5,
        labelspacing=0.35, borderaxespad=0.0,
    )  # fmt: skip


#: Figure 5b's and 5c's groups: the class, its cells' stem and its title (one line).
B_GROUPS = tuple((klass, klass, CLASS_NAMES[klass]) for klass in SHARE_STEMS)


def class_title(ax: Axes, klass: str) -> None:
    """A class's cell titled with the class's name on two lines
    (:data:`SHARE_CLASSES`) in its color (``palettes.ARM_CLASS_COLORS``)."""
    set_title(ax, SHARE_CLASSES[klass])
    ax.title.set_color(ARM_CLASS_COLORS[klass])


def draw_class_shares(
    cells: Sequence[Axes], tables: Mapping[str, pd.DataFrame], clock: str
) -> None:
    """Figure 5b and 5c, the data: for each class of :data:`B_GROUPS` a cell,
    the share of content on the class by a visit clock (``clock``: the time
    until leaving in b, the time since arrival in c; ``share_<class>``: the
    mean over the cell's events that have the class; the four well arms of
    the other patches together), a thin line per animal and the mean over the
    animals thick, both kinds overlaid in their colors (the data alone, no
    model: the lead, 2026-12-04); merged first cells drawn flat; the even
    share of the class dashed (:func:`even_class_share`); on the time since
    arrival the first second shaded, "few events" named once; each cell
    titled with its class in the class's color (:func:`class_title`); one y
    axis from 0 to at least :data:`B_TOP`, labeled once; the clock named
    once, on one line under the middle cell."""
    for g, (ax, (klass, _, _)) in enumerate(zip(cells, B_GROUPS, strict=True)):
        for kind in KINDS:
            draw_observed_shares(
                ax, tables, kind, clock, [(klass, "all")], tinted=False,
                value=SHARE, flat=True,
            )  # fmt: skip
        draw_even_share(ax, level=even_class_share(tables, klass))
        visit_time_axis(ax, clock)
        ax.set_xlabel("")
        if clock == "arrival":
            shade_few_events(ax, note=g == 0)
        class_title(ax, klass)
        if g:
            ax.tick_params(labelleft=False)
    observed_axis(list(cells), HEADROOM, at_least=B_TOP)
    cells[0].set_ylabel(SHARE_LABEL)
    cells[len(cells) // 2].set_xlabel(on_one_line(CLOCK_LABELS[clock]))


#: The ``rates`` stage's observed shares by the visits around a patch switch
#: (``plain_shares.observed_count_shares``; each animal's, and over the
#: animals: :func:`over_animals`).
COUNT_SHARES = "observed_count_shares"
#: S5t's cells (Figure 5e until 2026-12-19): for each class of :data:`B_GROUPS`, a pair, the visits
#: until a patch switch then the visits since (``PATCH_COUNT_CELLS``' order).
SWITCH_CELLS = tuple(
    f"switch_{stem}_{count}" for _, stem, _ in B_GROUPS for count in PATCH_COUNT_CELLS
)


def draw_count_shares(
    ax: Axes, tables: Mapping[str, pd.DataFrame], kind: str, count: str, klass: str
) -> None:
    """One kind's observed share of content on ``klass`` by a visit count
    (:data:`COUNT_SHARES`): each animal's mean thin over its values with a
    share and the mean over the animals that have one thick, in the kind's
    color; on the visits since a switch, the first visit in the new patch
    (0 visits since) a point on the mean (:data:`FIRST_VISIT_POINT_SIZE`), so
    that the step from the last visit before the switch stands out.

    Raises
    ------
    ValueError
        If no value of the count has a mean, or a drawn share is not finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<class>|<count>|<animal>"`` and
    ``"<kind>|<class>|<count>|mean"``, the point
    ``"<kind>|<class>|<count>|first visit"``.
    """
    column = f"{SHARE}_{klass}"
    where = {"kind": kind, "count": count}
    over = _rows(tables[over_animals(COUNT_SHARES)], where)
    over = over[np.isfinite(over[column].to_numpy(dtype=float))].sort_values("n")
    if over.empty:
        raise ValueError(f"No value of {count} has a mean {klass} share ({kind}).")
    animals = _rows(tables[COUNT_SHARES], where)
    drawn = animals[np.isfinite(animals[column].to_numpy(dtype=float))]
    check_finite(drawn, [column], "observed shares")
    color = KINDS[kind]
    for animal, rows in drawn.groupby("animal"):
        rows = rows.sort_values("n")
        ax.plot(
            rows["n"], rows[column], color=color, lw=ANIMAL_LW, alpha=ANIMAL_ALPHA,
            gid=f"{kind}|{klass}|{count}|{animal}",
        )  # fmt: skip
    ax.plot(
        over["n"], over[column], color=color, lw=MEAN_LW,
        gid=f"{kind}|{klass}|{count}|mean",
    )  # fmt: skip
    if count == SINCE_PATCH_SWITCH:
        first = over[over["n"] == 0]
        # unclipped: whole, though it sits on the y axis at 0 visits
        ax.plot(
            first["n"], first[column], ls="none", marker="o",
            ms=FIRST_VISIT_POINT_SIZE, mew=0, color=color, zorder=3,
            clip_on=False, gid=f"{kind}|{klass}|{count}|first visit",
        )  # fmt: skip


#: The size (pt) of S5t's point on each kind's mean at the first visit
#: in a new patch (the lead, 2026-12-13).
FIRST_VISIT_POINT_SIZE = 3.5


def draw_switch_shares(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """S5t (Figure 5e until 2026-12-19; the lead, 2026-12-13), the content series' companion of
    Figure 4c: for each class of :data:`B_GROUPS`, a pair of cells (the
    visits until a patch switch, counting down to its last visit, then the
    visits since, from the first visit in the new patch;
    ``series_figure_standards.PATCH_COUNT_CELLS``, 0 to 20 visits), the share
    of content on the class (``share_<class>``: each animal's mean over its
    events at the count; every event of a visit and every reward state
    together; ``plain_shares.observed_count_shares``), a thin line per animal
    and the mean over the animals thick, both kinds overlaid in their colors,
    the first visit in the new patch a point on each kind's mean
    (:func:`draw_count_shares`); the even share of the class dashed
    (:func:`even_class_share`), named "even" once, right of the first group's
    second cell; the group's title in the class's color, as Figure 5b's; one
    y axis of its own (the lead, 2026-12-13: not b's), labeled once, from 0
    to just above the mean lines (``series_figure_standards.observed_axis``),
    an animal's line above it cut at its edge."""
    every = []
    for g, (klass, stem, title) in enumerate(B_GROUPS):
        cells = [axes[f"switch_{stem}_{count}"] for count in PATCH_COUNT_CELLS]
        even = even_class_share(tables, klass)
        for c, (ax, count) in enumerate(zip(cells, PATCH_COUNT_CELLS, strict=True)):
            for kind in KINDS:
                draw_count_shares(ax, tables, kind, count, klass)
            draw_even_share(ax, label=g == 0 and c == 1, level=even)
            patch_count_axis(ax, count)
            if c:
                share_left_y_axis(ax, hide_spine=True)
        pair_title(
            cells, title, f"{stem}|switch title", GROUP_TITLE_PT, False,
            color=ARM_CLASS_COLORS[klass],
        )  # fmt: skip
        if g:
            cells[0].tick_params(labelleft=False)
        every += cells
    observed_axis(every, HEADROOM)
    every[0].set_ylabel(SHARE_LABEL)


def draw_class_counts(
    cells: Sequence[Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Figure 5a, the data: for each class of :data:`B_GROUPS` a cell, the
    share of content on the class by the visits since the last patch switch
    (0 to 20; ``series_figure_standards.patch_count_axis``), a thin line per
    animal and the mean over the animals thick, both kinds overlaid, the
    first visit in the new patch a point on each kind's mean
    (:func:`draw_count_shares`), the even share of the class dashed, each
    cell titled with its class in the class's color (:func:`class_title`);
    one y axis of its own, labeled once, from 0 to just above the mean lines
    (``series_figure_standards.observed_axis``); the count named once, on one
    line under the middle cell. The visits until the next switch are the
    supplement's (:func:`draw_switch_shares`)."""
    for g, (ax, (klass, _, _)) in enumerate(zip(cells, B_GROUPS, strict=True)):
        for kind in KINDS:
            draw_count_shares(ax, tables, kind, SINCE_PATCH_SWITCH, klass)
        draw_even_share(ax, level=even_class_share(tables, klass))
        patch_count_axis(ax, SINCE_PATCH_SWITCH)
        label = ax.get_xlabel()
        ax.set_xlabel("")
        class_title(ax, klass)
        if g:
            ax.tick_params(labelleft=False)
    observed_axis(list(cells), HEADROOM)
    cells[0].set_ylabel(SHARE_LABEL)
    cells[len(cells) // 2].set_xlabel(on_one_line(label))


#: Figure 5a's model cells (Figure 5f until 2026-12-19), one per place the first-visit step acts on
#: (``content.models.FIRST_VISIT_KEYS``: the four places of the effects and
#: the well arms of the patch just left), on one y axis.
FIRST_VISIT_CELLS = tuple(f"first_visit_{place}" for place in FIRST_VISIT_KEYS)
#: Each cell's title, the place in plain words: on the first visit after a
#: switch the current patch is the new one.
FIRST_VISIT_TITLES = {
    "current": on_two_lines(CLASS_NAMES["current"]),
    "near_well": "Other well's arm,\nnew patch",
    "near_trunk": "Trunk arm,\nnew patch",
    "far_trunk": on_two_lines(CLASS_NAMES["far_trunk"]),
    "left_patch": on_two_lines(LEFT_PATCH_NAME),
}
#: The first-visit step's title, over its cells: what the step is.
FIRST_VISIT_TITLE = "First visit in a new patch vs other visits"
#: The first-visit step's odds axis (limits and ticks): it holds every value drawn, the
#: animals' and the intervals' (the rebuild's run: 0.54 to 7.03).
FIRST_VISIT_ODDS = (0.4, 10, [0.5, 1, 2, 4, 8])
#: How far (pt) above its cells' tops the first-visit step's title sits: above the
#: cells' two-line titles.
FIRST_VISIT_TITLE_PT = 21


def draw_first_visit_places(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Figure 5a's model cells (Figure 5f until 2026-12-19; the lead, 2026-12-13), the content series' companion of
    Figure 4e: the step on the first visit after a patch switch against the
    other visits, on each place (``first_visit:<place>`` of the joint model
    with the steps in place of the patch-switch curves,
    ``content.models.FIRST_VISIT_MODEL``, animal fits, per raw unit), value
    cells (``series_figure_standards.draw_value_cell``: No SWR, SWR and their
    ratio) close on one odds axis (:data:`FIRST_VISIT_ODDS`) labeled once, each
    titled with its place (:data:`FIRST_VISIT_TITLES`) and the panel with the
    step (:data:`FIRST_VISIT_TITLE`)."""
    cells = [axes[name] for name in FIRST_VISIT_CELLS]
    for ax, (place, estimand) in zip(cells, FIRST_VISIT_KEYS.items(), strict=True):
        draw_value_cell(
            ax, tables, estimand, FIRST_VISIT_MODEL, FIRST_VISIT_ODDS, "content",
            FIRST_VISIT_TITLES[place],
        )  # fmt: skip
    for ax in cells[1:]:
        ax.set_ylabel("")
        share_left_y_axis(ax)
    pair_title(
        cells, FIRST_VISIT_TITLE, "first visit|title", FIRST_VISIT_TITLE_PT, False
    )


#: S5o's pairs of cells: the class of arm, its cells' stem and its title.
REWARD_PAIRS = tuple(
    (klass, stem, title)
    for (klass, title), stem in zip(SHARE_CLASSES.items(), SHARE_STEMS, strict=True)
)
#: S5o's time axis: its end (s) and tick step. Past 8 s an animal has a
#: few SWR events in a cell or none.
REWARD_AXIS = (8.0, 2.0)


def draw_reward_shares(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """S5o (Figure 5c until 2026-12-04): for each class of
    :data:`SHARE_CLASSES`, in Figure 5b's order, a
    pair of cells (No SWR, SWR) close together under the class's title
    (``content_series_panels.draw_reward_pair``; each cell named by its kind
    alone, a time tick every 4 s): the observed share of an event's content
    on the class (:data:`SHARE`, as Figure 5b; the class's even share dashed) by the
    time since arrival in cells of 1 s (:data:`BY_SECOND`; the unrewarded
    visits hold few events per 0.5 s cell; merged first cells drawn flat),
    rewarded solid and unrewarded dashed on the same axes, each animal thin
    (a gap where it has no share) and the mean thick, both states alike; the
    first second shaded as Figure 5b's; one y axis from 0 for the six cells that
    holds the means drawn within the time axis (an animal's line that leaves
    it is cut at its edge), labeled at the first cell only; the time axis named once,
    under the panel's middle, and the states named once, under the axis at
    the panel's right end, off the data."""
    cells = []
    fitted = has_fitted(tables, FITTED_BY_SECOND)
    for klass, stem, title in REWARD_PAIRS:
        pair = [axes[f"share_{key}_{stem}"] for key in ("no_swr", "swr")]
        draw_reward_pair(
            pair, tables, klass, title, stem, table=BY_SECOND, value=SHARE,
            styles=tuple(REWARD_STYLES), axis=(REWARD_AXIS[0], 4.0),
            cell_title="{kind}", even=even_class_share(tables, klass), flat=True,
            title_color=ARM_CLASS_COLORS[klass],
        )  # fmt: skip
        if fitted:
            for ax, kind in zip(pair, KINDS, strict=True):
                draw_fitted_shares(
                    ax, tables, kind, "arrival",
                    [(klass, state) for state in REWARD_STYLES],
                    table=FITTED_BY_SECOND, value=SHARE, color=MODEL_COLOR,
                    styles=REWARD_STYLES, flat=True,
                )  # fmt: skip
        for ax in pair:
            shade_few_events(ax)
        cells += pair
    # one scale for the cells, to just above their means within the time
    # axis; an animal's line that leaves it is cut at its edge
    observed_axis(cells, HEADROOM)
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
    cells[0].set_ylabel(SHARE_LABEL)
    # the time axis named once, under the first pair (the key under the others)
    for ax in cells:
        ax.set_xlabel("")
    cells[0].set_xlabel(CLOCK_LABELS["arrival"])
    center_label(cells[0], cells[0], cells[1])
    right = cells[-1].get_position()
    handles = state_key_handles()
    labels = ["Rewarded", "Unrewarded"]
    if fitted:
        handles.append(Line2D([], [], color=MODEL_COLOR, lw=MODEL_LW))
        labels.append("Model")
    fig = cells[0].figure
    below = mtransforms.ScaledTranslation(0, -KEY_BELOW_PT / 72, fig.dpi_scale_trans)
    cells[-1].legend(
        handles,
        labels,
        loc="upper right",
        bbox_to_anchor=(right.x1, right.y0),
        bbox_transform=fig.transFigure + below,
        ncol=len(handles),
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.6,
        handletextpad=0.4,
        columnspacing=1.0,
        borderaxespad=0.0,
    )


#: How far (pt) below S5o's axes its states' key and its time label sit:
#: under the tick labels.
KEY_BELOW_PT = 12


def draw_reward_model(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """S5v (Figure 5g until 2026-12-19), a panel of its own: the model's reward effect on the arm of
    the current well at the events' times (``rew_at_event_times:current``:
    ``rew:current`` and its curve, the odds of content on the current arm
    against a well arm of another patch, after the reward against no reward
    yet), a dot per animal, a value cell
    (``series_figure_standards.draw_value_cell``) on its own odds axis
    (:data:`CURVE_ODDS`), the contrast in its title (:data:`SUMMARY_TITLES`;
    the curve by the time since arrival is the supplement's, S5m)."""
    draw_value_cell(
        axes["reward_level"], tables, f"{REWARD_AT_EVENT_TIMES}:{CURRENT_PLACE}",
        JOINT, CURVE_ODDS, "content", SUMMARY_TITLES["reward_level"],
    )  # fmt: skip


def draw_places(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """S5u (Figure 5c's first cell and 5d's first two until 2026-12-19),
    value cells (``series_figure_standards.draw_value_cell``: No SWR, SWR and
    their ratio): the model's level of a place against the same arm in
    another patch, for the three places of the current patch
    (:data:`PLACE_CELLS`: the current well's arm and the other well's arm at
    a typical visit, ``content.summaries.PLACE_TYPICAL``, and the trunk arm,
    ``content.summaries.PLACE_LEVELS``), close on one odds axis
    (:data:`SUMMARY_ODDS`) labeled once, each titled with its contrast
    (:data:`SUMMARY_TITLES`). The current arm's curves over the visit are
    Figure 5b's and 5c's model cells."""
    for name in PLACE_CELLS:
        draw_value_cell(
            axes[name], tables, name, JOINT, SUMMARY_ODDS, "content",
            SUMMARY_TITLES[name],
        )  # fmt: skip
    for name in PLACE_CELLS[1:]:
        axes[name].set_ylabel("")
        share_left_y_axis(axes[name])


#: The recency's axis label (Figure 5d, S5n): the count is of well visits
#: (port experiences, ``visit_recency.visit_recency_and_never_visited_all_events``),
#: as the visits around a patch switch of Figure 5a and S5t
#: (``visit_covariates.visits_since_patch_entry``), so both say "visits"
#: (the lead, 2026-12-13). It is drawn as the visits since the arm's last
#: visit, the model's count less 1 (``content.design.visits_since_last_visit``,
#: :func:`in_visits_since`; the lead, 2026-12-13): 1 on the arm of the well
#: visited just before the current one.
RECENCY_LABEL = "Visits since the\narm's last visit"
#: S5n's x axis: its end (visits since) and tick step. The cells run to 100
#: of the model's count (``plain_shares.RECENCY_CELLS``); past 50 an animal
#: has fewer rows per cell and the lines are flat.
RECENCY_AXIS = (50.0, 10.0)
#: A recency table's columns of the model's count: a curve's grid point, and
#: an observed cell's point and edges.
RECENCY_COUNT_COLUMNS = ("point", "cell_start", "cell_end")


def in_visits_since(table: pd.DataFrame) -> pd.DataFrame:
    """A recency table (a curve's or the observed cells', each animal's or
    over the animals) with its columns of the model's count
    (:data:`RECENCY_COUNT_COLUMNS` it has) as the visits since the arm's last
    visit (``content.design.visits_since_last_visit``), as Figure 5d and S5n
    draw them."""
    return table.assign(
        **{
            column: visits_since_last_visit(table[column])
            for column in RECENCY_COUNT_COLUMNS
            if column in table
        }
    )


def draw_recency(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    axis: tuple = RECENCY_AXIS,
    title: str = "Visited well arm,\nthe data",
) -> None:
    """S5n's first cell and Figure 5d's data (Figure 4g until the lead made
    4g the model's curve, 2026-12-04): the observed share on a visited well
    arm of another patch, per arm, by the visits since its last visit
    (:func:`in_visits_since`; the ``rates`` stage's rows of the recency
    curve, the visited far wells' arms), both
    kinds overlaid, on a linear axis (``axis``: its end and tick step; S5n to
    50 visits, Figure 5d to 20 as its model cell), and the model's fitted
    share in the same cells, thin in a darker shade of each kind (the lead,
    2026-12-03), when ``tables`` hold it (S5n), under ``title``."""
    fitted = all(name in tables for name in FITTED_RECENCY_TABLES)
    for kind in KINDS:
        draw_recency_shares(ax, tables, kind)
        if fitted:
            draw_fitted_recency_shares(ax, tables, kind, model_shade(KINDS[kind]))
    linear_axis(ax, *axis, RECENCY_LABEL)
    observed_axis([ax], HEADROOM)
    ax.set_ylabel("Share of content\non the arm")
    set_title(ax, title)


#: The model's recency curve (``content.summaries.recency_curves``:
#: the recency term of ``joint``, one curve on every visited well arm, the
#: lead, 2026-12-27), summing to zero over the unit's visited rows: its odds
#: are against their mean.
RECENCY_CURVES = "recency_curves"
#: Its y label and title in Figure 5d, and the title of 5d's data cell
#: beside it (the same arms, :func:`draw_recency`).
RECENCY_MODEL_LABEL = "Odds ratio vs the\nvisited arms' mean"
RECENCY_MODEL_TITLE = "Model: visited\nwell arm"
RECENCY_DATA_TITLE = "Visited well arm,\nother patch"
#: Figure 5d's axes (the lead, 2026-12-04: "only show it out to 20 trials,
#: it's hard to see the effect"): the end in visits since the arm's last
#: visit (``content.design.RECENCY_DRAWN_END``, which the text's readings
#: share) and tick step, and the odds axis' limits and ticks. The mean curves
#: rise from about 0.5 to about 1.2 within the first 20 visits (draft 5) and
#: are flat after.
RECENCY_MODEL_AXIS = (RECENCY_DRAWN_END, 5.0)
RECENCY_MODEL_ODDS = (0.4, 2.5, [0.5, 1, 2])


def supported_curve(
    tables: Mapping[str, pd.DataFrame], name: str, point: str, model: str = JOINT
) -> dict[str, pd.DataFrame]:
    """``tables`` with the curve ``name`` and its summary over the animals cut
    to the points at which every animal fit of ``model`` has rows the curve
    acts on (the units' ``rows``): a model's curve is not drawn where it has
    no row, since its value there is an extrapolation. The recency grid's
    first point, the model's count 2 (1 visit since the arm's last visit),
    holds only the previous well's arm on the first visit after a patch
    switch (``content.design.RECENCY_GRID``), so an animal can have no row
    there.

    Raises
    ------
    KeyError
        If the curve's table has no ``rows`` column.
    """
    units = tables[name]
    drawn = units[(units["fit_by"] == BY_ANIMAL) & (units["model"] == model)]
    empty = drawn.loc[drawn["rows"] == 0, point].unique()
    summary = tables[over_animals(name)]
    return {
        **tables,
        name: units[~units[point].isin(empty)],
        over_animals(name): summary[~summary[point].isin(empty)],
    }


def drawn_recency_curve(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """``tables`` with the recency curve (:data:`RECENCY_CURVES`, each animal's
    and over the animals) cut to its supported points (:func:`supported_curve`)
    and on the visits since the arm's last visit (:func:`in_visits_since`), as
    Figure 5d and S5n's difference draw it."""
    cut = supported_curve(tables, RECENCY_CURVES, "point")
    return {
        **cut,
        **{
            name: in_visits_since(cut[name])
            for name in (RECENCY_CURVES, over_animals(RECENCY_CURVES))
        },
    }


def draw_recency_model(
    ax: Axes, tables: Mapping[str, pd.DataFrame], axis: tuple = RECENCY_MODEL_AXIS
) -> None:
    """Figure 5d (S5n's first cell until 2026-12-04): the model's recency
    curve (:data:`RECENCY_CURVES`, ``joint``, animal fits) by the visits
    since the arm's last visit (the model's count less 1,
    :func:`drawn_recency_curve`), on the visited well arms of the other
    patches, both kinds overlaid, each animal thin, the mean and its
    simultaneous band (``draw_both_kinds``), on a linear axis (``axis``, 0 to
    20 visits) and a log odds axis (:data:`RECENCY_MODEL_ODDS`; the mean
    curves lay within 0.5 to 1.3 in draft 5); the odds are against the
    curve's mean over the unit's visited far-well rows, where it sums to
    zero. The curve is drawn from the first point with rows in every animal
    fit (:func:`supported_curve`; the stored grid runs from 2 to 200 of the
    model's count, 1 to 199 visits since)."""
    # the x axis first: the lines drawn after keep it, and a mean that
    # leaves the odds axis is marked within it
    linear_axis(ax, *axis, RECENCY_LABEL)
    draw_both_kinds(ax, drawn_recency_curve(tables), RECENCY_CURVES, "point")
    ratio_axis(ax, *RECENCY_MODEL_ODDS, RECENCY_MODEL_LABEL)
    set_title(ax, RECENCY_MODEL_TITLE)


#: The model cells' titles of S5u and S5v, each the contrast in plain
#: words (the lead, 2026-12-04; two lines each, so that the titles clear the
#: labels of the row above within the page's height; the times and "at the
#: events' times" are the caption's), each place named as in every panel
#: (the lead, 2026-12-13: "Arm of the current well", "Other well's arm, this
#: patch"): the
#: current well's arm, the other well's arm of its patch and its trunk arm
#: against the reference arms (the well arms of the other patches,
#: ``content_cohort.REFERENCE_PLACE``); the
#: current arm against them over the time until leaving (the model's
#: curve, :func:`draw_clock_model`); the current arm
#: after the reward (``rew``: from a rewarded visit's pump onset on) against
#: no reward yet (an omission, or a rewarded visit before its pump onset).
SUMMARY_TITLES = {
    "place_current_typical": f"{CLASS_NAMES['current']}\nvs same arm, other patch",
    "place_near_well_typical": f"{CLASS_NAMES['near_well']}\nvs same arm, other patch",
    "place_near_trunk": f"{CLASS_NAMES['near_trunk']} vs\nsame arm, other patch",
    "reward_level": f"{CLASS_NAMES['current']}:\nreward vs no reward",
}
#: Figure 5b's and 5c's one odds axis (limits and ticks): the leaving curve's
#: (:data:`LEAVING_ODDS`: the odds reach about 11 and 15 at the poke-out),
#: which holds the levels of the other cells too.
SUMMARY_ODDS = LEAVING_ODDS


def draw_clock_model(ax: Axes, tables: Mapping[str, pd.DataFrame], clock: str) -> None:
    """Figure 5b's and 5c's model cell: the model's odds of content on the
    arm of the current well against the same arm in another patch by a visit
    clock (``clock``: the time until leaving, 3 s to 0, or the time since
    arrival, 0 to 8 s; :func:`draw_place_curve`, as S5l and S5k draw it: the
    current place's level plus the clock's curve,
    ``content.summaries.place_clock_curves``, at the unit's typical event
    and the other curves at their means over the unit's current-arm rows),
    both kinds overlaid, each animal thin, the mean and its simultaneous
    band, on one odds axis in both panels (:data:`SUMMARY_ODDS`), labeled
    with the value cells' quantity, the clock named on one line. The reported
    ``leaving_quarter_s_vs_2_s:current`` is the leaving curve at 0.25 s over
    its value at 2 s."""
    draw_place_curve(ax, tables, clock, SUMMARY_ODDS)
    ax.set_ylabel(VALUE_YLABELS["content"])
    ax.set_xlabel(on_one_line(CLOCK_LABELS[clock]))


#: S5p's entries, in their groups (:data:`HELDOUT_GROUP_ENDS`): declared once,
#: in the content family's analysis module
#: (``content.comparison.HELDOUT_ENTRIES``), which the behavior summary
#: reads too.
HELDOUT_ENTRIES = csc.HELDOUT_ENTRIES
#: The entries after which a group ends.
HELDOUT_GROUP_ENDS = (3, 7)


def heldout_terms(
    summary: pd.DataFrame, entries: Sequence[tuple[str, str]] = HELDOUT_ENTRIES
) -> tuple:
    """``entries`` (by default :data:`HELDOUT_ENTRIES`) as
    ``draw_term_gains`` reads them: each comparison filled, an entry the
    summary does not hold empty (``content_series_panels.stored_terms``)."""
    return stored_terms(summary, tuple((label, ((c, False),)) for label, c in entries))


def draw_heldout_entries(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    entries: Sequence[tuple[str, str]] = HELDOUT_ENTRIES,
    group_ends: Sequence[int] = HELDOUT_GROUP_ENDS,
    difference: bool = False,
    *,
    title: str = HELDOUT_TITLES["content"],
    ticks: Sequence[str] | None = None,
) -> None:
    """S5p (and Figure 5's held-out cells and 6g, a subset: ``entries``, with no groups):
    each entry's held-out gain, No SWR then SWR, a dot per animal and the
    mean over the animals with its interval
    (``series_figure_standards.draw_term_gains``, which refuses an animal unit
    without its value), in its groups, on the held-out axis every figure
    shares, under ``title`` (by default the content family's,
    ``HELDOUT_TITLES``), each entry's tick labeled with its label on two
    lines or, given ``ticks``, with ``ticks`` as they are; with
    ``difference`` (Figure 5h until 2026-12-19), a third column, SWR minus No SWR
    (``draw_term_gains``' ``difference``)."""
    gains, summary = (
        animal_fits(tables[HELDOUT_GAINS]),
        animal_fits(tables[HELDOUT_SUMMARY]),
    )
    draw_term_gains(
        ax, gains, summary, heldout_terms(summary, entries), planned_animals(gains),
        group_ends=group_ends, difference=difference,
    )  # fmt: skip
    if ticks is not None:
        ax.set_xticks(ax.get_xticks(), ticks)
    set_title(ax, title)


#: The three columns of a held-out entry's cell (:func:`draw_heldout_entry`):
#: No SWR, SWR and their difference, named in the figure's key
#: (:data:`DIFFERENCE_NOTE`).
ENTRY_COLUMNS = ("No\nSWR", "SWR", "Diff.")
DIFFERENCE_NOTE = f"Diff.: {DIFFERENCE_KEY}"


def draw_heldout_entry(
    ax: Axes, tables: Mapping[str, pd.DataFrame], entry: tuple[str, str]
) -> None:
    """One held-out entry in a cell of its own (Figure 5's bands): its gain
    for No SWR, for SWR and SWR minus No SWR, as :func:`draw_heldout_entries`
    draws an entry with its difference (a dot per animal, the mean over the
    animals and its interval, on the held-out axis every figure shares), the
    three columns named under the axis (:data:`ENTRY_COLUMNS`) in place of
    the entry's label, the quantity in the cell's title in place of a y
    label and no key in the cell (the figure names the difference once,
    :data:`DIFFERENCE_NOTE`)."""
    draw_heldout_entries(
        ax, tables, [entry], group_ends=(), difference=True, title=HELDOUT_YLABEL
    )
    ax.get_legend().remove()
    ax.set_xticks(
        [k * KIND_STEP + MEAN_OFFSET / 2 for k in range(len(ENTRY_COLUMNS))],
        ENTRY_COLUMNS,
    )
    ax.set_ylabel("")
