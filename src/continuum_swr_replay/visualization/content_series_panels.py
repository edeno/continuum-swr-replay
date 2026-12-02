"""What Figure 5 and its supplement draw from the stored summaries of a
content series run (``docs/content_series.md``) that Figure 4's panels
(``rate_series_panels``) do not: the observed shares of an event's content by
class of arm, and the content-weighted rates, each from the run's ``rates``
stage (``read_content_series.py rates`` and ``summarize``).

Nothing is computed here: every line is a row of a stored table, a thin line
per animal (the animal's table) and the mean over the animals (the summary
over the animals), drawn only at the cells where every animal has a value
(the summary's own rule), as Figure 4a, b draws the observed rates. Lines of
different classes of arm do not share an axes (lightness alone did not tell
them apart): a line is in its kind's color; only the stacked bands of the
classes (:func:`draw_stacked_rates`) take the tints of :data:`CLASS_TINTS`,
parted by white lines and named in order.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb

from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.visualization.palettes import readable_text_color
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.rate_series_panels import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    BY_ANIMAL,
    KINDS,
    MEAN_LW,
    check_finite,
    log_time_axis,
)

__all__ = [
    "CLASS_LABELS",
    "CLASS_TINTS",
    "CONTENT_RATES",
    "OBSERVED_SHARES",
    "RECENCY_SHARES",
    "STATE_STYLES",
    "HELDOUT_GAINS",
    "HELDOUT_SUMMARY",
    "NOT_VISITED_RECENTLY",
    "draw_counts",
    "draw_content_rates",
    "heldout_dir",
    "not_visited_recently",
    "read_heldout",
    "draw_recency_shares",
    "cell_time_axis",
    "draw_stacked_rates",
    "label_points",
    "shares_span",
    "two_line_groups",
    "draw_observed_shares",
    "events_in_fits",
    "over_animals",
    "summaries_record",
    "tint",
]

#: The ``rates`` stage's tables (each animal's, and over the animals:
#: :func:`over_animals`).
OBSERVED_SHARES, CONTENT_RATES = "observed_shares", "content_weighted_rates"
RECENCY_SHARES = "observed_recency_shares"

#: Each class of arm's name in a panel (``plain_shares.ARM_CLASSES``), and the
#: two-way split's (``content_weighted_rates.CURRENT``, ``REMOTE``).
CLASS_LABELS = {
    "current": "Current arm",
    "previous": "Previous arm",
    "other_leaf_current_patch": "Other well arm,\nsame patch",
    "trunk_current_patch": "Trunk, same patch",
    "leaf_other_patches": "Well arms,\nother patches",
    "trunk_other_patches": "Trunks,\nother patches",
    "remote": "Remote arms",
}

#: How much of the kind's color each class keeps (the rest white): the
#: current arm the full color.
CLASS_TINTS = {
    "current": 1.0,
    "trunk_current_patch": 0.8,
    "previous": 0.6,
    "other_leaf_current_patch": 0.45,
    "leaf_other_patches": 0.3,
    "trunk_other_patches": 0.15,
    "remote": 0.45,
}

#: The reward states drawn and their line styles, as Figure 4a, b: rewarded
#: (a rewarded visit from its pump onset on) solid, unrewarded dashed.
STATE_STYLES = {"rewarded": "-", "unrewarded": "--", "all": "-"}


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


def over_animals(name: str) -> str:
    """The summary over the animals of a ``rates`` stage table."""
    return f"{name}__over_animals__{BY_ANIMAL}"


def summaries_record(folder: Path, names: Sequence[str]) -> dict:
    """Each summary table's sha256 (``<folder>/summaries/<name>.parquet``),
    and the commit its summary step ran at where it has a provenance sidecar
    (None where it has none: tables made outside a run's stages)."""
    out = {}
    for name in names:
        path = Path(folder) / "summaries" / f"{name}.parquet"
        sidecar = fit_provenance_path(path)
        out[name] = {
            "sha256": sha256_file(path),
            "git_hash": json.loads(sidecar.read_text())["git_hash"]
            if sidecar.exists()
            else None,
        }
    return out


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
    """The summary's rows with a mean (``mean`` finite; the point not NaN:
    the open cells are not drawn) and the animals' rows at those cells,
    checked finite."""
    over = summary[
        np.isfinite(summary[mean].to_numpy(dtype=float))
        & np.isfinite(summary["point"].to_numpy(dtype=float))
    ].sort_values("point")
    drawn = animals[animals["cell"].isin(over["cell"])]
    check_finite(drawn, [value], name)
    return over, drawn


def _span(over: pd.DataFrame) -> tuple[float, float]:
    """The first drawn cell's start and the last one's end (s); a first cell
    that starts at 0 (not on a log axis) gives its point instead."""
    first = over.loc[over["cell_start_s"].idxmin()]
    start = first["cell_start_s"] if first["cell_start_s"] > 0 else first["point"]
    return float(start), float(over["cell_end_s"].max())


def shares_span(
    tables: Mapping[str, pd.DataFrame], kind: str, axis: str, klass: str = "current"
) -> tuple[float, float]:
    """The span (s) of the cells where every animal has an observed share of
    ``klass`` over every event (:func:`draw_observed_shares`' cells: at least
    ``plain_shares.MIN_EVENTS`` events with the class in each animal), the
    first one's start to the last one's end.

    Raises
    ------
    ValueError
        If no cell has a mean.
    """
    column = f"share_{klass}"
    where = {"kind": kind, "axis": axis, "state": "all"}
    over = _rows(tables[over_animals(OBSERVED_SHARES)], where)
    over = over[
        np.isfinite(over[column].to_numpy(dtype=float))
        & np.isfinite(over["point"].to_numpy(dtype=float))
    ]
    if over.empty:
        raise ValueError(f"No cell has a mean {klass} share ({kind}, {axis}).")
    return _span(over)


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
) -> tuple[float, float]:
    """One kind's observed share of an event's content on classes of arm,
    by the cells of ``axis``: for each (class, state) of ``lines``, each
    animal's mean share thin and the mean over the animals thick, in the
    class's tint of the kind's color and the state's style.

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
    ``"<kind>|<class>|<state>|mean"``.
    """
    animals, summary = tables[OBSERVED_SHARES], tables[over_animals(OBSERVED_SHARES)]
    spans = []
    for klass, state in lines:
        column = f"share_{klass}"
        where = {"kind": kind, "axis": axis, "state": state}
        over, drawn = _drawn(
            _rows(animals, where), _rows(summary, where), column, column, kind
        )
        if over.empty:
            raise ValueError(f"No cell has a mean {klass} share ({kind}, {state}).")
        spans.append(_span(over))
        color = tint(KINDS[kind], CLASS_TINTS[klass] if tinted else 1.0)
        style = STATE_STYLES[state]
        for animal, rows in drawn.groupby("animal"):
            rows = rows.sort_values("point")
            ax.plot(
                rows["point"], rows[column], ls=style, color=color, lw=ANIMAL_LW,
                alpha=ANIMAL_ALPHA, gid=f"{kind}|{klass}|{state}|{animal}",
            )  # fmt: skip
        ax.plot(
            over["point"], over[column], ls=style, color=color, lw=MEAN_LW,
            gid=f"{kind}|{klass}|{state}|mean",
        )  # fmt: skip
    return min(s[0] for s in spans), max(s[1] for s in spans)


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


#: The groups of a coefficient panel (``rate_series_panels.VALUE_GROUPS``)
#: on two lines, unrotated.
GROUP_LABELS = ("No\nSWR", "SWR", "SWR ÷\nNo SWR")


def two_line_groups(ax: Axes) -> None:
    """The group labels of a ``draw_values`` panel unrotated, on two lines
    (:data:`GROUP_LABELS`), so that they cost less height."""
    ax.set_xticks(
        ax.get_xticks(), GROUP_LABELS, rotation=0, ha="center", fontsize=SMALL_SIZE
    )


#: The ticks a time axis may have (s): 1, 2 and 5 in each decade; an axis
#: set from its cells keeps those within its limits.
TIME_TICKS = tuple(m * 10.0**e for e in range(-2, 3) for m in (1, 2, 5))


#: The most ticks of a time axis set from its cells.
MAX_TIME_TICKS = 4


def _mantissa(t: float) -> int:
    return int(round(t / 10.0 ** np.floor(np.log10(t))))


def cell_time_axis(
    ax: Axes, span: tuple[float, float], label: str, invert: bool = False
) -> None:
    """A log time axis over the drawn cells' ``span`` (s), its ticks those
    of :data:`TIME_TICKS` within it; beyond :data:`MAX_TIME_TICKS` of them,
    only the decades (and the fives, where fewer than two decades fit)."""
    low, high = span
    ticks = [t for t in TIME_TICKS if low <= t <= high]
    if len(ticks) > MAX_TIME_TICKS:
        decades = [t for t in ticks if _mantissa(t) == 1]
        ticks = (
            decades
            if len(decades) >= 2
            else [t for t in ticks if _mantissa(t) in (1, 5)]
        )
    log_time_axis(ax, low, high, ticks, label)
    if invert:
        ax.invert_xaxis()


def draw_recency_shares(
    ax: Axes, tables: Mapping[str, pd.DataFrame], kind: str
) -> tuple[float, float]:
    """One kind's observed share on a visited other well arm, per arm, by the
    trials since its last visit (``plain_shares.observed_recency_shares``):
    each animal's mean thin and the mean over the animals thick, in the
    kind's color, at the cells where every animal has a value.

    Returns
    -------
    low, high : float
        The drawn cells' span (trials): the first one's start, the last
        one's end (its point, for the last, open cell).

    Raises
    ------
    ValueError
        If no cell has a mean, or a drawn animal's share is not finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<animal>"`` and ``"<kind>|mean"``.
    """
    animals = tables[RECENCY_SHARES]
    summary = tables[over_animals(RECENCY_SHARES)]
    over = summary[(summary["kind"] == kind) & np.isfinite(summary["share"])]
    if over.empty:
        raise ValueError(f"No cell has a mean share by recency ({kind}).")
    over = over.sort_values("point")
    drawn = animals[(animals["kind"] == kind) & animals["cell"].isin(over["cell"])]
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


def draw_counts(
    strip: Axes, summary: pd.DataFrame, count: str, label: str, **where: object
) -> None:
    """Each kind's number of events (or rows) in each cell, summed over the
    animals (the summary's ``count`` column), as a step line in the kind's
    color on a log y axis: what a share line rests on, and why it ends where
    a cell has too few in some animal. ``where`` selects the summary's rows
    (``axis``, ``state``); cells with no point (the open cells) are left out.

    The lines carry ``gid`` ``"<kind>|counts"``.
    """
    for kind, color in KINDS.items():
        rows = summary[summary["kind"] == kind]
        for column, value in where.items():
            rows = rows[rows[column] == value]
        rows = rows[np.isfinite(rows["point"].to_numpy(dtype=float))]
        rows = rows[rows[count] > 0].sort_values("point")
        strip.step(
            rows["point"], rows[count], where="mid", color=color, lw=ANIMAL_LW * 1.6,
            gid=f"{kind}|counts",
        )  # fmt: skip
    strip.set_yscale("log")
    strip.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=100.0))
    strip.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
    strip.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    strip.set_ylabel(label, fontsize=SMALL_SIZE)
    strip.tick_params(axis="both", labelsize=SMALL_SIZE)
    strip.tick_params(axis="x", labelbottom=False)


#: The tables of the held-out gains (:func:`read_heldout`).
HELDOUT_GAINS, HELDOUT_SUMMARY = "heldout_gains", "heldout_gain_summary"


def heldout_dir(run_dir: Path) -> Path:
    """The run's one held-out settings folder (``heldout/<settings>``).

    Raises
    ------
    FileNotFoundError
        If the run has no held-out stage, or more than one setting.
    """
    folders = sorted(p for p in (Path(run_dir) / "heldout").glob("*") if p.is_dir())
    if len(folders) != 1:
        raise FileNotFoundError(
            f"The run {Path(run_dir).name!r} has {len(folders)} held-out settings "
            f"({[p.name for p in folders]}); the figure reads one."
        )
    return folders[0]


def read_heldout(run_dir: Path) -> dict[str, pd.DataFrame]:
    """The run's held-out gains and their summary (:func:`heldout_dir`), as
    stored; a partial stage is read, and its figures say so."""
    folder = heldout_dir(run_dir) / "summary"
    return {
        HELDOUT_GAINS: pd.read_parquet(folder / "gains.parquet"),
        HELDOUT_SUMMARY: pd.read_parquet(folder / "gain_summary.parquet"),
    }


#: The group comparison of the three overlapping terms (the recency curve,
#: the uncertainty slope and the patch switch together; decision C12): its
#: label, and the part of its name it is found by (``joint`` against it
#: without the three), when the summary has it.
NOT_VISITED_RECENTLY = ("Arms not visited recently", "not visited recently")


def not_visited_recently(summary: pd.DataFrame) -> str | None:
    """The comparison of :data:`NOT_VISITED_RECENTLY` in ``summary``, or None
    when the summary has none (the draft run)."""
    part = NOT_VISITED_RECENTLY[1]
    found = sorted(
        c for c in summary["comparison"].unique() if part in c and c.startswith("joint")
    )
    return found[0] if found else None
