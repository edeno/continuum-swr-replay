"""What Figure 5 and its supplement draw from the stored summaries of a
content series run (``docs/content_series.md``) that Figure 4's panels
(``rate_series_panels``) do not: the observed shares of an event's content by
class of arm, and the content-weighted rates, each from the run's ``rates``
stage (``read_content_series.py rates`` and ``summarize``).

Nothing is computed here: every line is a row of a stored table, a thin line
per animal (the animal's table) and the mean over the animals (the summary
over the animals), drawn only at the cells where every animal has a value
(the summary's own rule), as Figure 4a, b draws the observed rates. A class
of arm is drawn in a tint of its kind's color (:data:`CLASS_TINTS`), the kind
being named by its axes' title.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.visualization.rate_series_panels import (
    ANIMAL_ALPHA,
    ANIMAL_LW,
    BY_ANIMAL,
    KINDS,
    MEAN_LW,
    check_finite,
)

__all__ = [
    "CLASS_LABELS",
    "CLASS_TINTS",
    "CONTENT_RATES",
    "OBSERVED_SHARES",
    "STATE_STYLES",
    "KEY_COLOR",
    "draw_class_key",
    "draw_content_rates",
    "draw_stacked_rates",
    "draw_observed_shares",
    "events_in_fits",
    "over_animals",
    "summaries_record",
    "tint",
]

#: The ``rates`` stage's tables (each animal's, and over the animals:
#: :func:`over_animals`).
OBSERVED_SHARES, CONTENT_RATES = "observed_shares", "content_weighted_rates"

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


#: The neutral color whose tints name the classes in the key
#: (:func:`draw_class_key`), as the kinds' tints are drawn.
KEY_COLOR = "#333333"

#: The class key's strip: its top below the figure's top (in).
KEY_TOP_IN = 0.2


def draw_class_key(
    fig: Figure, classes: Sequence[str], ncol: int | None = None
) -> None:
    """The classes of arm, in their tints of :data:`KEY_COLOR`, in a strip of
    ``ncol`` columns (by default one row) under the kinds' strip
    (``rate_series_panels.draw_kind_legend``), so that a class drawn in a
    kind's tint reads as that class."""
    handles = [
        Line2D([], [], color=tint(KEY_COLOR, CLASS_TINTS[c]), lw=1.5) for c in classes
    ]
    fig.legend(
        handles, [CLASS_LABELS[c].replace("\n", " ") for c in classes],
        frameon=False, loc="upper center", ncol=ncol or len(classes), handlelength=1.2,
        columnspacing=1.5, bbox_to_anchor=(0.5, 1 - KEY_TOP_IN / fig.get_figheight()),
    )  # fmt: skip


def draw_stacked_rates(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    kind: str,
    axis: str,
    state: str,
    classes: Sequence[str],
) -> None:
    """One kind's content-weighted rates of ``classes`` stacked (they add up
    to the kind's event rate): the means over the animals, at the cells where
    every class has one, each in its tint, from the first class at the
    bottom. No animal's line is drawn.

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
        lw=0,
    )
    for area, klass in zip(areas, classes, strict=True):
        area.set_gid(f"{kind}|{klass}|{state}|stacked")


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


def draw_observed_shares(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    kind: str,
    axis: str,
    lines: Sequence[tuple[str, str]],
) -> None:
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

    Raises
    ------
    ValueError
        If a line has no cell with a mean, or a drawn animal's share is not
        finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<class>|<state>|<animal>"`` and
    ``"<kind>|<class>|<state>|mean"``.
    """
    animals, summary = tables[OBSERVED_SHARES], tables[over_animals(OBSERVED_SHARES)]
    for klass, state in lines:
        column = f"share_{klass}"
        where = {"kind": kind, "axis": axis, "state": state}
        over, drawn = _drawn(
            _rows(animals, where), _rows(summary, where), column, column, kind
        )
        if over.empty:
            raise ValueError(f"No cell has a mean {klass} share ({kind}, {state}).")
        color = tint(KINDS[kind], CLASS_TINTS[klass])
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


def draw_content_rates(
    ax: Axes,
    tables: Mapping[str, pd.DataFrame],
    kind: str,
    axis: str,
    grouping: str,
    lines: Sequence[tuple[str, str]],
    animals_drawn: bool = True,
) -> None:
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

    Raises
    ------
    ValueError
        If a line has no cell with a mean, or a drawn animal's rate is not
        finite.

    Notes
    -----
    The lines carry ``gid`` ``"<kind>|<content>|<state>|<animal>"`` and
    ``"<kind>|<content>|<state>|mean"``.
    """
    animals, summary = tables[CONTENT_RATES], tables[over_animals(CONTENT_RATES)]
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
        color = tint(KINDS[kind], CLASS_TINTS[content])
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
