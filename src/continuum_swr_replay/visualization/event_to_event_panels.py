"""The drawings of Figure 6, from one event to the next
(``scripts/figures/generate_figure06.py``), around the four pairings of
kinds: the earlier event's kind (the columns of b, c and e, and f's groups:
after SWR, after No SWR) and the later event's kind (b's rows, the colors of
b, e and f). Color always names the kind of the event whose rate or content
is drawn; c's odds, of the next event's kind, are near black. Panel a, the
example visit, is ``example_visits``'s. The figure has a row per question:

- when (the rate series):

  - b, the rate after a past event (:func:`draw_after_grid`): a 2 x 2 grid of
    ``rate_series_panels.draw_pairing``, one y axis and one time axis named
    once;
  - c, the kind of the next event (:func:`draw_next_kind_pair`): the kind
    model's odds, one cell per past kind
    (``rate_series_panels.draw_next_kind``);
  - d, the rate models' held-out gains of the event-to-event terms
    (:func:`draw_rate_heldout`);

- what (the content series):

  - e, what successive events represent (:func:`draw_overlap_pair`, from the
    content run's ``rates`` stage): the overlap with the previous event of
    each kind, less chance, one cell per past kind;
  - f, the model's odds ratio for the arms the previous event represented
    (:func:`draw_previous_pairings`, ``joint:prev``), the four pairings on
    one axis;
  - g, the content model's held-out gains of f's two terms
    (:func:`draw_content_heldout`).

Each drawing takes the figure's tables (a mapping by table name) and the axes
the script's layout made. :data:`PREVIOUS_EVENT` and :data:`SUCCESSIVE` name the
tables the drawings read; the script reads them by the same names.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
from matplotlib.axes import Axes

from continuum_swr_replay.analysis.replay_models.content import (
    models as content_models,
)
from continuum_swr_replay.analysis.replay_models.content.comparison import (
    FIGURE6_HELDOUT_ENTRIES,
)
from continuum_swr_replay.analysis.replay_models.rate.comparison import (
    FIGURE6_HELDOUT_TERMS,
)
from continuum_swr_replay.visualization.content_series_panels import (
    center_label,
    center_ylabel,
    draw_heldout_entries,
    draw_kinds_over_cells,
    name_time_once,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.rate_series_panels import (
    HISTORY_XLABEL,
    KIND_ORDER,
    draw_heldout,
    draw_next_kind,
    draw_pairing,
    mark_next_kind_direction,
    pairing,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    HELDOUT_TITLES,
    KINDS,
    VALUE_YLABELS,
    draw_value_mark,
    linear_axis,
    over_animals,
    ratio_axis,
    set_title,
    share_left_y_axis,
)

PREVIOUS_EVENT = "joint:prev"
"""The alternative full model with the previous event's columns (d)."""

#: Panel d's table (the content run's ``rates`` stage).
SUCCESSIVE = "successive_overlap"


def after_title(past: str) -> str:
    """A column's title: the past event's kind (b, c and e), short, to fit
    c's narrow cells."""
    return f"After {past}"


#: Panel b's y label, written once beside its two rows.
AFTER_YLABEL = "Rate ratio (vs no past event)"


def draw_after_grid(
    cells: Mapping[tuple[str, str], Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel b: the rate after a past event, one cell per pairing
    (``rate_series_panels.draw_pairing``), keyed by (the drawn kind, the
    past kind): the rows the drawn kind, SWR above No SWR, the columns the
    past kind (``rate_series_panels.KIND_ORDER``), each column titled by its
    past kind; one y axis labeled once beside the two rows, the time named
    once under the bottom row, on one line."""
    for kind in KIND_ORDER:
        for past in KIND_ORDER:
            draw_pairing(cells[kind, past], tables, kind, past)
    top, bottom = KIND_ORDER
    first, second = KIND_ORDER
    for past in KIND_ORDER:
        set_title(cells[top, past], after_title(past))
        cells[top, past].tick_params(labelbottom=False)
        cells[top, past].set_xlabel("")
    for kind in KIND_ORDER:
        share_left_y_axis(cells[kind, second])
    cells[bottom, first].set_ylabel("")
    cells[top, first].set_ylabel(AFTER_YLABEL)
    center_ylabel(cells[top, first], cells[top, first], cells[bottom, first])
    cells[bottom, first].set_xlabel(HISTORY_XLABEL.replace("\n", " "))
    cells[bottom, second].set_xlabel("")
    center_label(cells[bottom, first], cells[bottom, first], cells[bottom, second])


def draw_next_kind_pair(
    cells: Sequence[Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel c: the kind model's odds that the next event is a SWR event,
    after a SWR event and after a No SWR event (``KIND_ORDER``, b's
    columns), against no past event (``rate_series_panels.draw_next_kind``),
    two close cells on one odds axis labeled once, the time named once, the
    odds' reading noted in the right cell
    (``rate_series_panels.mark_next_kind_direction``)."""
    for ax, past in zip(cells, KIND_ORDER, strict=True):
        draw_next_kind(ax, tables, past)
        set_title(ax, after_title(past))
    share_left_y_axis(cells[1])
    mark_next_kind_direction(cells[1])
    name_time_once(*cells)


#: Panel e's y label: the overlap above chance, the reference line at 0
#: named "chance" (the lead, 2026-12-04).
SUCCESSIVE_LABEL = "Overlap with the\nprevious event,\nabove chance"

#: Panel e's x axis: its end (s), tick step and label. Past 2 s each animal has
#: 15 to 45 pairs in a cell.
SUCCESSIVE_AXIS = (2.0, 0.5)
SUCCESSIVE_XLABEL = "Time from the previous event's end (s)"


def draw_overlap_pair(
    cells: Sequence[Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel e: the overlap of an event's content with the previous event in
    its visit of the column's kind (``KIND_ORDER``, b's columns), less
    chance, by the time from that event's end to this event's start
    (``content.checks.successive_overlap``, its ``past_kind``), both drawn
    kinds in each cell, a thin line per animal and the mean
    (``content_series_panels.draw_kinds_over_cells``); one y axis, as wide
    as every animal's line in either cell, labeled once; the dashed line at
    0 named "chance" right of the right cell's end, where no line runs; the
    time named once."""
    animals, summary = tables[SUCCESSIVE], tables[over_animals(SUCCESSIVE)]
    for ax, past in zip(cells, KIND_ORDER, strict=True):
        draw_kinds_over_cells(
            ax, animals[animals["past_kind"] == past],
            summary[summary["past_kind"] == past], "difference", "difference",
            SUCCESSIVE,
        )  # fmt: skip
        ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.6)
        linear_axis(ax, *SUCCESSIVE_AXIS, SUCCESSIVE_XLABEL)
        set_title(ax, after_title(past))
    # one axis holding every line of both cells (their own limits)
    limits = [ax.get_ylim() for ax in cells]
    for ax in cells:
        ax.set_ylim(min(low for low, _ in limits), max(high for _, high in limits))
    cells[0].set_ylabel(SUCCESSIVE_LABEL)
    share_left_y_axis(cells[1])
    cells[1].annotate(
        "chance", (1.0, 0.0), xycoords=cells[1].get_yaxis_transform(),
        xytext=(2, 0), textcoords="offset points", ha="left", va="center",
        color=REFERENCE_COLOR, fontsize=SMALL_SIZE, annotation_clip=False,
    )  # fmt: skip
    name_time_once(*cells)


#: Panel f's odds axis: its limits and ticks.
PREVIOUS_ODDS = (0.4, 2.5, [0.5, 1, 2])
#: Panel f's title: the term is per arm, the share of the previous event's
#: content on it, which is often spread over several arms (the lead,
#: 2026-12-17).
PREVIOUS_TITLE = "Arms the previous event represented"
#: Panel f's x positions: a past kind's group starts every
#: ``PAIRING_GROUP_STEP``, its drawn kinds ``PAIRING_KIND_STEP`` apart; and
#: how far (pt) under the axis each group is named, under its tick labels.
PAIRING_GROUP_STEP, PAIRING_KIND_STEP = 2.7, 1.15
PAIRING_GROUP_BELOW_PT = 26.0


def draw_previous_pairings(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel f: the model's odds ratio for an arm that held all of the
    previous event's content against an arm that held none of it
    (``joint:prev``, per raw unit), for the four pairings on one odds axis:
    grouped by the previous event's kind (``KIND_ORDER``, b's columns, named
    under the tick labels, "after SWR", "after No SWR"), within a group the event's kind, SWR then No
    SWR, in its color (b's rows); the same kind's term
    (``content.models.PREV_SELF``) or the other kind's (``PREV_OTHER``). A
    dot per animal and the mean over the animals with its 95 % interval
    (``series_figure_standards.draw_value_mark``, gid the pairing,
    ``rate_series_panels.pairing``); each tick labeled with the event's
    kind and "same" or "other".

    Raises
    ------
    ValueError
        As ``series_figure_standards.draw_values``.
    """
    ticks, labels = [], []
    for g, past in enumerate(KIND_ORDER):
        start = g * PAIRING_GROUP_STEP
        for i, kind in enumerate(KIND_ORDER):
            same = kind == past
            x = start + i * PAIRING_KIND_STEP
            draw_value_mark(
                ax, x, tables,
                content_models.PREV_SELF if same else content_models.PREV_OTHER,
                "per_raw_unit", PREVIOUS_EVENT, kind, KINDS[kind], pairing(kind, past),
            )  # fmt: skip
            ticks.append(x)
            labels.append(f"{kind}\n({'same' if same else 'other'})")
        ax.annotate(
            f"after {past}",
            (start + PAIRING_KIND_STEP * (len(KIND_ORDER) - 1) / 2, 0),
            xycoords=ax.get_xaxis_transform(), xytext=(0, -PAIRING_GROUP_BELOW_PT),
            textcoords="offset points", ha="center", va="top", gid="past kind",
        )  # fmt: skip
    ax.set_xticks(ticks, labels, fontsize=SMALL_SIZE)
    ax.set_xlim(-0.6, PAIRING_GROUP_STEP + PAIRING_KIND_STEP + 0.7)
    ratio_axis(ax, *PREVIOUS_ODDS, VALUE_YLABELS["content"])
    set_title(ax, PREVIOUS_TITLE)


#: Panels d's and g's titles: each family's held-out title
#: (``series_figure_standards.HELDOUT_TITLES``), on two lines to fit the
#: narrow cells.
HELDOUT_CELL_TITLES = {
    family: title.replace(" of ", " of\n", 1)
    for family, title in HELDOUT_TITLES.items()
}
#: Panel d's tick labels of the rate terms (``rate.comparison
#: .FIGURE6_HELDOUT_TERMS``, by their names in S4p, which the summaries keep),
#: short to fit the narrow cell and parallel to g's ("Same kind", "Other
#: kind"); the caption names the terms.
RATE_HELDOUT_TICKS = {
    "Clustering, same kind": "Same\nkind",
    "Other kind's events": "Other\nkind",
}


def draw_rate_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel d: the rate models' held-out gains of ``FIGURE6_HELDOUT_TERMS``
    (``rate_series_panels.draw_heldout``), the clustering of a kind and the
    other kind's events, labeled :data:`RATE_HELDOUT_TICKS`, on the
    held-out axis every figure shares, under :data:`HELDOUT_CELL_TITLES`.

    Raises
    ------
    KeyError
        If a term of ``FIGURE6_HELDOUT_TERMS`` has no short label.
    """
    draw_heldout(ax, tables, FIGURE6_HELDOUT_TERMS)
    ax.set_xticks(
        ax.get_xticks(),
        [RATE_HELDOUT_TICKS[label] for label, _ in FIGURE6_HELDOUT_TERMS],
    )
    set_title(ax, HELDOUT_CELL_TITLES["rate"])


def draw_content_heldout(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel g: the content model's held-out gains of
    ``FIGURE6_HELDOUT_ENTRIES`` (``content_series_panels
    .draw_heldout_entries``), the arms the previous event of the same kind
    and of the other kind represented (f's two terms, each against
    ``joint:prev`` without it), "Same kind" and "Other kind", on the
    held-out axis every figure shares, under :data:`HELDOUT_CELL_TITLES`."""
    draw_heldout_entries(ax, tables, FIGURE6_HELDOUT_ENTRIES, ())
    set_title(ax, HELDOUT_CELL_TITLES["content"])
