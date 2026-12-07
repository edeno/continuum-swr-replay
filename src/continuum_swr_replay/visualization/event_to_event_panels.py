"""The drawings of Figure 6, from one event to the next
(``scripts/figures/generate_figure06.py``): panel c, what successive events
represent (:func:`draw_successive`, from the content run's ``rates`` stage);
panel d, the model's odds ratio for the previous event's arm
(:func:`draw_previous_event`, ``joint:prev``); and panel e, the held-out
gains of the rate and the content models' event-to-event terms side by side
(:func:`draw_heldout_pair`). Panels a and b are
``rate_series_panels.draw_after_pair`` and ``draw_next_kind``.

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
    draw_heldout_entries,
    draw_kinds_over_cells,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR
from continuum_swr_replay.visualization.publication_style import SMALL_SIZE
from continuum_swr_replay.visualization.rate_series_panels import draw_heldout
from continuum_swr_replay.visualization.series_figure_standards import (
    draw_value_cell,
    linear_axis,
    over_animals,
    set_title,
    share_left_y_axis,
)

PREVIOUS_EVENT = "joint:prev"
"""The alternative full model with the previous event's columns (d)."""

#: Panel c's table (the content run's ``rates`` stage).
SUCCESSIVE = "successive_overlap"


def draw_previous_event(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel d: the model's odds ratio for an arm that held all of the
    visit's previous event's content, against an arm that held none of it,
    for the previous event of the same kind (left) and of the other kind
    (right) (``joint:prev``); one y axis, labeled once."""
    for name, estimand, title in (
        (
            "previous_same",
            content_models.PREV_SELF,
            "Arm of the previous\nevent, same kind",
        ),
        (
            "previous_other",
            content_models.PREV_OTHER,
            "Arm of the previous\nevent, other kind",
        ),
    ):
        draw_value_cell(
            axes[name], tables, estimand, PREVIOUS_EVENT, PREVIOUS_ODDS, "content",
            title,
        )  # fmt: skip
    share_left_y_axis(axes["previous_other"])  # one y axis, labeled once


#: Panel d's odds axis: its limits and ticks.
PREVIOUS_ODDS = (0.4, 2.5, [0.5, 1, 2])
#: Panel c's y label: the overlap above chance, the reference line at 0
#: named "chance" (the lead, 2026-12-04).
SUCCESSIVE_LABEL = "Overlap with the previous\nevent, above chance"

#: Panel c's x axis: its end (s) and tick step. Past 2 s each animal has 15 to
#: 45 pairs in a cell.
SUCCESSIVE_AXIS = (2.0, 0.5)


def draw_successive(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: the overlap of an event's content with the previous event of
    its kind in the visit, less chance (the overlap of pairs of events of
    different visits of the session at the same well), by the time from the
    previous event's end to this event's start
    (``content.checks.successive_overlap``), the two kinds overlaid, a
    thin line per animal and the mean, the dashed line at 0, named
    "chance" right of the axes' end, where no line runs."""
    animals, summary = tables[SUCCESSIVE], tables[over_animals(SUCCESSIVE)]
    draw_kinds_over_cells(ax, animals, summary, "difference", "difference", SUCCESSIVE)
    ax.axhline(0, color=REFERENCE_COLOR, ls="--", lw=0.6)
    ax.annotate(
        "chance", (1.0, 0.0), xycoords=ax.get_yaxis_transform(), xytext=(2, 0),
        textcoords="offset points", ha="left", va="center", color=REFERENCE_COLOR,
        fontsize=SMALL_SIZE, annotation_clip=False,
    )  # fmt: skip
    linear_axis(ax, *SUCCESSIVE_AXIS, "Time from the previous\nevent's end (s)")
    ax.set_ylabel(SUCCESSIVE_LABEL)
    set_title(ax, "Successive events\nof a kind")


#: Panel e's two cells' titles: each family's held-out title
#: (``series_figure_standards.HELDOUT_TITLES``) under the family's name, since one
#: panel holds both families and the standard titles alone do not say which.
FAMILY_TITLES = {
    "rate": "Rate of events:\nprediction of held-out visits",
    "content": "Content:\nprediction of held-out events",
}


def draw_heldout_pair(
    cells: Sequence[Axes],
    rate: Mapping[str, pd.DataFrame],
    content: Mapping[str, pd.DataFrame],
) -> None:
    """Panel e: the rate models' held-out gains of
    ``FIGURE6_HELDOUT_TERMS`` (``rate_series_panels.draw_heldout``) and the
    content model's of ``FIGURE6_HELDOUT_ENTRIES``
    (``content_series_panels.draw_heldout_entries``), two close cells on the
    held-out axis every figure shares, labeled once, each cell under its
    family's name and held-out title (:data:`FAMILY_TITLES`)."""
    rate_cell, content_cell = cells
    draw_heldout(rate_cell, rate, FIGURE6_HELDOUT_TERMS)
    draw_heldout_entries(content_cell, content, FIGURE6_HELDOUT_ENTRIES, ())
    share_left_y_axis(content_cell)
    for cell, family in zip(cells, FAMILY_TITLES, strict=True):
        set_title(cell, FAMILY_TITLES[family])
