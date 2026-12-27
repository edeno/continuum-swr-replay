#!/usr/bin/env python
"""Generate Supplementary Figure S5, the supplement to Figure 5 (the content
models), on four pages: panel a, what the content models' outcome and
covariates are over a stretch of one session, fills the first
(``supp_figure05``) with panel r under it; panels b to j, read from the stored summaries of the
content series run Figure 5 reads, are the second (``supp_figure05_page2``),
because panel a leaves no room for them within the page height; the
model's curves by the visit clocks, k to m, moved from Figure 5 by the
lead (2026-12-03, "lets move the time course plots to supplemental"), are
a third page (``supp_figure05_page3``) with the recency curve, n, because
the second is full, and the recency maps, s, beside n; the panels that
left Figure 5 when it became one panel for each effect (the lead,
2026-12-19), t to v, are a fourth (``supp_figure05_page4``). Nothing is
fitted here.

    a — on one real time axis, a stretch of 5 to 7 consecutive well visits
        in which every visit holds a content event, chosen by stated
        criteria (``covariate_stretch.read_content_stretch``,
        ``content_covariate_diagram.choose_content_stretch``: among them,
        every far-well arm has an earlier visit at the first visit, so that
        the history strips vary;
        searched first in Figure S4a's animal, then the other animals; the
        criteria, any relaxed, the number of candidates and the best eight
        are in the provenance),
        from top to bottom: the decoded position (the epoch's acausal
        posterior summed over the Local and the two non-local states, as
        Figure 2a draws it, ``bone_r``, each 2 ms column reduced to its
        maximum in windows of one pixel of the saved page,
        ``pooling_window_s``, so that no brief event falls between pixels),
        with the animal's position on it as magenta points (the decode
        frame's ``linear_position``), the linearized track strip at its left
        and the 2D track with the wells numbered; the well visits (gray boxes
        with the well's number, shaded down through the rows); the event
        starts of each kind; each event's share of content on each of the
        nine arms (``arm_fraction``, the content series' response), a column
        of nine cells at the arms' places on the posterior's axis, at the
        event's start, with its kind's mark above it, columns too close to
        stand side by side spread sideways in time order by the least shift;
        and the arm covariates the content models read, one arm-by-visit
        strip each: the arm's place (the five places named and colored as
        in Figure 5), and, on the far-well arms, where the model reads them
        since the models by place (the other leaf arms hatched, not used),
        the reward on its last visit, how many of its last ten earlier visits
        exist and the visits since its last visit (the model's count less 1,
        as Figure 5d; on the far-well arms visited before); then its well's
        value and uncertainty, and whether it is an arm of the patch just
        left. Every cell is a value of the content series' own
        rows for this session (``content_cohort.content_rows``, called on
        the inputs the runner's cohort stage reads, read-only).

Every title of the second and third pages that names a place names it as
Figure 5 does, read from one definition (``content_series_panels.CLASS_NAMES``,
``LEFT_PATCH_NAME`` for the well arms of the patch just left and
``OTHER_ARMS_NAME`` for every arm but the current well's; the lead,
2026-12-13).

The second page is drawn as Figure 5 is (``generate_figure05.py``): No SWR
and SWR events in their colors, named above the panels with their numbers of
events in the fits of the model with every term (``joint``, animal fits), a
model's reading as an odds ratio on a log axis with the simultaneous 95 %
band over the animals (a curve) or the 95 % interval over the animals (a
coefficient), a thin line or a dot per animal.

    b — the content-weighted rates of the five classes of arm, the content
        model's places (``plain_shares.ARM_CLASSES``: the arm of the current
        well, the trunk arm and the other well's arm of its patch, the well
        arms and the trunk arms of the other patches), stacked, on rewarded
        visits from the
        pump onset, by the time since arrival, No SWR and SWR: the means over
        the animals (``content_weighted_rates__over_animals__animal``, the
        ``rates`` stage), which add up to Figure 4b's rewarded rate; no
        animal's line is drawn (five classes). The bands are parted by white
        lines and named right of the SWR cell in the stack's order, the
        lowest name for the lowest band (the names are moved apart, so they
        need not sit at their bands' heights).
    c — the reward on each of the ten earlier visits to an arm
        (``lag_curves``) and whether an earlier visit to an arm exists, k
        visits back, on the well arms of the other patches
        (``familiarity_curves``).
    d — on the current arm over the session (``drift_curves``, to visit 180
        as Figure 4i), after a patch switch, on the arms of the patch just
        left (``count_effect_curves_visits_since_patch_entry``), and after a
        rule change, on the current arm
        (``count_effect_curves_trials_since_block_change``): each a curve by
        place, the place drawn here (the models by place, the lead,
        2026-12-11).
    e — the other well's arm of the current patch over the visit (the
        lead, 2026-12-13, in place of the previous well's arm against another
        well arm, a place the models by place have not had since
        2026-12-11; the other well's arm is the previous well's when the
        animal stays in its patch): the model's odds that content is on it
        against the same arm in another patch by the time since arrival
        (``place_clock_curves`` of the place ``near_well``: its level plus
        the arrival clock's curve, ``joint``, animal fits), 0 to 8 s, as k
        draws the current well's arm: the two kinds overlaid, a thin line per
        animal, the mean and its simultaneous band, on a log axis with the
        dashed line at 1, a mean that leaves it marked at its edge (a run
        without the table has the cell's axes, title and a note). Its level
        is u's; the data on the place over the visit are Figure 5b's and
        5c's and, by reward, o's.
    f — calibration: each animal's observed share against the predicted
        share, in cells of the predicted share, from the run's checks summary
        (``checks/summary/calibration.parquet``, ``assess_content_series.py
        checks_summary``; ``joint``, animal fits, every row), a thin line per
        animal, the line of equality dashed, both axes linear from 0 to 1
        (the lead, 2026-12-02). No summary over the animals.

    g — the model's clocks on the current arm (``clock_curves`` of the
        current place, ``joint``;
        Figure 5e of the second draft): the time since arrival (left) and
        until leaving (right), at the stored curves' points joined, on the
        linear clocks (0 to 10 s; 5 s to 0: the stored leaving curve ends at
        2.8 s), as Figure 5 draws its curves; a band that leaves the axis is
        cut by it, a mean curve that leaves it is marked at its edge.
    h — the observed share on the current arm by the event's length
        (``observed_shares`` on the length axis; Figure 5f of the second
        draft), model free, in cells of 25 ms to 0.4 s on a linear axis
        (``plain_shares.LENGTH_CELLS``; past 0.4 s an animal has a few events
        of a kind or none per cell): the content models have no length term.
    i — the held-out gain of every term (the full split Figure 5's held-out
        cells do not show; ``content_supplement_panels.SPLIT_TERMS``): the base steps
        against their parents (open) and each question alone, against its
        parent (open; ``reading`` "alone"), and with every other term in the
        model (filled; "adjusted"), the recency curve and the patch-switch
        curves one question, the arms not visited recently (decision C12);
        the uncertainty alone (open) and, since it left the joint model (the
        lead, 2026-12-03), the variants of the joint model against it
        (filled; ``content.models.VARIANTS``): ``joint:unc`` (the uncertainty
        slope on every leaf arm) beside its alone reading,
        ``joint:unc-visited`` (on the visited well arms of the other
        patches) after it, ``joint:value-smooth`` (the value as a smooth)
        and ``joint:evidence`` (the log evidence count) at the end; the
        previous event against ``joint`` (filled); a comparison the summary
        does not hold with the series' question is not drawn, an entry left
        with none empty with its label (``content_series_panels.stored_terms``: a run
        made before 2026-12-03 has no variant, and its group held the
        uncertainty slope); No SWR then SWR, a
        dot per animal and the mean over the animals with its interval
        (``gains.parquet``, ``gain_summary.parquet`` of the run's held-out
        stage; ``series_figure_standards.draw_term_gains``); the symmetric log
        axis linear within 0.001 nats per event of zero.
    j — the rate of content about the current well's arm and about every
        other arm (``content_weighted_rates``' ``remote``; the events' summed
        share on the class per at-risk second; Figure 5a of the seventh
        draft), each kind, rewarded solid and unrewarded dashed, four cells
        close on one log y axis from 0.005 (a cell whose rate is 0 not
        drawn): on a linear axis reward's doubling of the low SWR current-arm
        cells does not show.
    k — the model's odds that content is on the arm of the current well
        against a well arm of another patch by the time since arrival
        (``place_clock_curves`` of the current place: its level plus the
        arrival clock's curve, ``joint``, animal fits; each animal, the mean and its
        simultaneous band; a run without that table has the cell's axes,
        title and a note), then that curve of SWR over No SWR (the stored
        difference curve, ``kind`` "SWR minus No SWR" of
        ``series_readings.curve_over_animals``: each animal's SWR curve less
        its No SWR curve, the mean over the animals and its simultaneous
        band; a run summarized before it existed has the cell's axes, title
        and a note). Figure 5b's first two cells until the lead moved them
        here (2026-12-03; the curves themselves, without the difference, are
        Figure 5c's and 5b's model cells since 2026-12-19); g's arrival cell is the clock's curve alone, without the
        level.
    l — as k by the time until leaving, 3 s to 0 (the poke-out at the
        right): the place's level plus the leaving clock's curve, the arrival
        clock's curve at its mean over the unit's current-arm rows (it sums
        to zero there; ``place_clock_curves``), on a wider odds axis
        (0.25 to 16: the odds reach about 11 and 15 at the poke-out); g's
        leaving cell is that clock's curve alone.
    m — the model's reward effect on the arm of the current well by the
        time since arrival (``reward_effect_curves`` of the current place:
        ``rew:current`` plus the curve), the two kinds overlaid, then that curve of SWR over No SWR,
        as k. Figure 5d's first two cells until the same move.
    n — under k: the data of Figure 5d's model curve (Figure 4g until the
        lead made 4g the model's recency curve, 2026-12-04): the observed
        share of an event's content on one well arm of another patch whose
        well was visited before (decision C11; the rows the recency curve
        acts on), by the visits since that well's last
        visit (the model's count less 1, as Figure 5d,
        ``content.design.visits_since_last_visit``), in cells of 5
        (``plain_shares.observed_recency_shares``),
        both kinds overlaid, a thin line per animal and the mean thick, with
        the model's fitted share thin in a darker shade of each kind
        (``fitted_recency_shares``) when the run has it; then the model's
        recency curve of SWR over No SWR (``recency_curves``, the recency
        term of ``joint`` on the visited well arms of the other patches,
        animal fits; the stored difference, each animal's line, the mean and
        its simultaneous band), on its own odds axis: the curve sums to zero
        over the unit's visited far-well rows, so its odds are against their
        mean. Both on a linear axis to 50 visits (the reading's grid: 1 to
        199 visits since).
    q — value (the lead, 2026-12-04: value is of interest even where
        nothing is found): the odds that content is on an arm whose well has
        value 1 against one whose well has value 0 (``value_arm``, per raw
        unit, animal fits), two close value cells on one odds axis labeled
        once (``series_figure_standards.draw_value_cell``: No SWR, SWR and their
        ratio, a dot per animal, the mean and its 95 % interval): value
        alone on the base model (``Q-value``) and with every other term
        (``joint``). The rows the behavior summary reads for its
        ``content_series_value_*`` values (``reported/behavior/
        content_series.py``). Its own row at the third page's foot, the only
        page with room; the rate models' value is S4d.
    r — under a, on the first page (the only page with room; the lead,
        2026-12-18, "might want to move stacked into supplemental"): the
        stacked shares by class of arm that Figure 5a drew until then
        (``content_series_panels.draw_where``): for each kind a pair of
        cells, the time since arrival (0 to 8 s) and the time until leaving
        (3 s to 0, no y axis of its own), the five places stacked to one
        (``plain_shares.stacked_class_shares``: the mean over the animals of
        each animal's mean share of content on the place over the cell's
        events, an event without the place counting 0; every event), the
        ``rates`` stage's observed shares read in merged first cells as
        Figure 5b's and 5c's (``content_series_panels.merged_share_tables``) and drawn
        flat, in the places' colors (``palettes.ARM_CLASS_COLORS``), parted
        by white lines, the kinds named over their pairs and the places in
        one key at the right; no animal's line, no model. The text's
        observed shares (``reported/behavior/content_series.py``,
        ``observed_share_values``) are read from these shares. Panel a keeps
        its place from the page's top; the page is lower than 20 cm.
    s — beside n on the third page, in the room n's row left empty (the
        lead, 2026-12-18: the recency effect is hard to illustrate in Figure
        5's strip of maps, "or put it in supplemental"; Figure 5d draws the
        same block since 2026-12-19): the stored content maps'
        page of the visits since each other well was last visited
        (``recent_visits`` of the frame by history, each epoch weighted the
        same, ``drawn_means.npz``), read through
        ``map_outputs.read_content_maps`` by its columns' titles as Figure 5
        reads its columns (``--content-maps-dir``), never computed here, and
        drawn as one strip with its key (``content_map_panels.draw_map_strip``
        given ``RECENCY_BLOCK``): its five columns (1, 2 or 3, 4 to 7, 8 to
        15, 16 or more visits since), No SWR over SWR named in the kinds'
        colors, the frame's key and the color bar at the left. Each leaf arm
        of another well is drawn over the events at which that arm's own
        well was last visited the column's number of visits ago
        (``map_values.RecencyPage``), so the arms of one map come from
        different events; the trunk arms and the current well's arm have no
        such count and are gray, as is an arm with no event. The page stores
        no animal mark: the magenta dot is the frame's current well
        (``map_frame.FRAME_NODES["well_current"]``), as on the lab's page.

The fourth page holds what Figure 5 drew until the lead made it one panel
for each effect (2026-12-19), drawn by the same functions:

    t — after a patch switch, the data (Figure 5e until then; Figure 5a
        keeps the visits since the switch): for three classes of arm a pair
        of cells, the visits until the next patch switch (20 to 0) and the
        visits since the last one (0 to 20), the observed share on the class
        at each count (``plain_shares.observed_count_shares``), a thin line
        per animal and the mean, the first visit after a switch a point on
        each kind's mean, the even share dashed and named once
        (``content_series_panels.draw_switch_shares``).
    u — the levels of the three places of the current patch (Figure 5c's
        first cell and 5d's first two until then): the odds of content on
        the arm of the current well, on the other well's arm and on the
        trunk arm of this patch, each against the same arm in another patch
        (``place_current``, ``place_near_well``, ``place_near_trunk`` of
        ``joint``, animal fits), value cells close on one odds axis
        (``content_series_panels.draw_places``).
    v — reward (Figure 5g until then): the reward effect on the current
        arm's odds at the events' times (``rew_at_event_times:current``), a
        value cell on its own odds axis
        (``content_series_panels.draw_reward_model``).
        Lettered after r, at n's height
        (``series_figure_standards.letter_panels``' ``beside``).

The figure saves beside itself what it read
(``supp_figure05.provenance.json``, ``figure_utilities.figure_record``).

Usage
-----
    python scripts/figures/generate_supp_figure05.py
    python scripts/figures/generate_supp_figure05.py --rates-dir <folder with summaries/>
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

import continuum_swr_replay.visualization.figure_utilities as figure_utilities
from continuum_swr_replay.analysis.replay_models.content.map_outputs import (
    StoredMaps,
    drawn_values_file,
    read_content_maps,
)
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    check_complete,
    heldout_paths,
    read_heldout,
    read_summaries,
    series_run,
    summary_paths,
)
from continuum_swr_replay.paths import (
    CONTENT_MAPS_DIR,
    processed_data_dir,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.runs.io import rel
from continuum_swr_replay.visualization import (
    content_covariate_diagram as ccd,
)
from continuum_swr_replay.visualization import (
    rate_covariate_diagram as diagram,
)
from continuum_swr_replay.visualization.content_map_panels import (
    KEY_CM,
    RECENCY_BLOCK,
    draw_map_strip,
    strip_size_cm,
)
from continuum_swr_replay.visualization.content_series_panels import (
    BY_SECOND,
    CONTENT_RATES,
    COUNT_SHARES,
    FITTED_BY_SECOND,
    FITTED_RECENCY_TABLES,
    OBSERVED_SHARES,
    PLACE_CELLS,
    PLACE_CURVES,
    RECENCY_CURVES,
    RECENCY_SHARES,
    REWARD_CURVES,
    REWARD_MODEL_CELL,
    REWARD_SHARE_CELLS,
    STACK_CELLS,
    SWITCH_CELLS,
    draw_heldout_entries,
    draw_places,
    draw_reward_model,
    draw_reward_shares,
    draw_switch_shares,
    draw_where,
    events_in_fits,
    merged_share_tables,
    pairs,
)
from continuum_swr_replay.visualization.content_supplement_panels import (
    CALIBRATION,
    CURRENT_CELLS,
    LEAVING_CELLS,
    PATCH_SWITCH,
    RECENCY_CELLS,
    REWARD_CELLS,
    RULE_CHANGE,
    VALUE_ALONE,
    VALUE_CELLS,
    draw_calibration,
    draw_curves,
    draw_history,
    draw_moved,
    draw_near_well,
    draw_slow,
    draw_split,
    draw_stacked,
    draw_value,
    draw_weighted_rates,
)
from continuum_swr_replay.visualization.covariate_stretch import (
    read_content_diagram,
)
from continuum_swr_replay.visualization.figure_utilities import (
    figure_record,
    save_checked,
    save_figure,
)
from continuum_swr_replay.visualization.panel_layout import (
    fit_full_width,
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (
    check_full_width,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.series_figure_standards import (
    JOINT,
    ROW_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    draw_kind_legend,
    grid_figure,
    letter_panels,
    over_animals,
    values_over_animals,
)

#: The figure's size and panel a's place (in): its width, the room above the
#: rows, the left edge of the rows (their labels left of it), their width
#: (the keys right of it) and the room below them (the time axis and the
#: note).
WIDTH = 6.5
TOP_IN, LEFT_IN, ROWS_WIDTH_IN, BOTTOM_IN = 0.2, 1.3, 4.2, 0.8
GAP_IN = 0.03
#: The bottom of panel a's rows, from the figure's top (in).
A_ROWS_END_IN = (
    TOP_IN + sum(h for _, _, h in ccd.TRACKS) + GAP_IN * (len(ccd.TRACKS) - 1)
)
#: Panel r under a (``content_series_panels.draw_where``), in inches: its
#: cells' top below a's rows (room for a's time axis and its label, r's kind
#: titles and its letter), their height, the room under them (the clocks'
#: two-line labels), their left edge (room for the y label), the width of a
#: cell since arrival and of one until leaving (8 s and 3 s), the gap within a pair and between the kinds' pairs. The classes'
#: legend stands right of the last cell, inside a's drawn width.
R_TOP_GAP_IN, R_AXES_HEIGHT_IN, R_BOTTOM_IN = 0.62, 0.72, 0.45
R_LEFT_IN, R_ARRIVAL_IN, R_LEAVING_IN = 0.75, 0.9, 0.62
R_PAIR_GAP_IN, R_KIND_GAP_IN = 0.14, 0.3
HEIGHT = A_ROWS_END_IN + R_TOP_GAP_IN + R_AXES_HEIGHT_IN + R_BOTTOM_IN


def stacked_axes(fig: Figure) -> dict[str, Axes]:
    """Panel r's cells (``content_series_panels.STACK_CELLS``: a pair of
    clocks per kind), placed in inches under panel a's rows; each labeled
    ``r|<cell>``."""
    width, height = fig.get_size_inches()
    top = A_ROWS_END_IN + R_TOP_GAP_IN
    axes: dict[str, Axes] = {}
    x = R_LEFT_IN
    for k, (arrival, leaving) in enumerate(pairs(STACK_CELLS)):
        if k:
            x += R_KIND_GAP_IN
        for name, w in ((arrival, R_ARRIVAL_IN), (leaving, R_LEAVING_IN)):
            axes[name] = fig.add_axes(
                (
                    x / width,
                    (height - top - R_AXES_HEIGHT_IN) / height,
                    w / width,
                    R_AXES_HEIGHT_IN / height,
                ),
                label=f"r|{name}",
            )
            x += w + (R_PAIR_GAP_IN if name == arrival else 0.0)
    return axes


def generate_figure(
    stretch: diagram.Stretch,
    rows: pd.DataFrame,
    behavior: diagram.Behavior,
    posterior: ccd.Posterior,
    tables: Mapping[str, pd.DataFrame],
) -> Figure:
    """Draw panel a and, under it, panel r (the stacked shares of
    ``tables``, :func:`read_summary_inputs`' tables read in merged first
    cells, ``content_series_panels.merged_share_tables``), place their
    letters and check their placement. Panel a keeps its place from the
    figure's top.

    Raises
    ------
    ValueError
        If a text runs into another (``check_placement``), the rows cannot
        be drawn (``content_covariate_diagram.draw_content_stretch``), or the
        shares lack a kind's cells (``content_series_panels.draw_where``).
    """
    fig = plt.figure(figsize=(WIDTH, HEIGHT), layout="none")
    axes = diagram.figure_axes(
        fig, TOP_IN, LEFT_IN, ROWS_WIDTH_IN, GAP_IN, tracks=ccd.TRACKS
    )
    ccd.draw_content_stretch(axes, stretch, rows, behavior, posterior)
    stacked = stacked_axes(fig)
    draw_where(stacked, merged_share_tables(tables))
    panels = {"a": list(axes.values()), "r": list(stacked.values())}
    fit_full_width(fig)
    place_letters(fig, panels, ["a", "r"], ["ar"])
    check_placement(fig, panels)
    return fig


# --- The second page: panels b to j ------------------------------------------


HELDOUT_ENTRIES_CELL = "heldout_entries"
#: q, value (the lead, 2026-12-04), its own row after p, two value cells at
#: the left (the row's widths in inches).
CURVES_LAYOUT = (
    (*CURRENT_CELLS, *LEAVING_CELLS, *REWARD_CELLS),
    (*RECENCY_CELLS, None, None, None, None),
    REWARD_SHARE_CELLS,
    (HELDOUT_ENTRIES_CELL,),
    (*VALUE_CELLS, None),
)
CURVES_JOINED = (
    CURRENT_CELLS,
    LEAVING_CELLS,
    REWARD_CELLS,
    RECENCY_CELLS,
    REWARD_SHARE_CELLS,
    tuple(VALUE_CELLS),
)
#: q's row: its two value cells close (in), the rest of the row empty.
VALUE_INNER_GAP = 0.15
VALUE_ROW_WIDTHS = (
    VALUE_CELL_WIDTH_IN,
    VALUE_CELL_WIDTH_IN,
    ROW_WIDTH_IN - 2 * VALUE_CELL_WIDTH_IN - 2 * VALUE_INNER_GAP,
)
#: The gaps (in) after the third page's rows: after n, room for o's class
#: titles over its kind titles; after o, its key and time label and p's
#: title. And the gaps of o's cells (shares of a cell's width): within a
#: pair, room between one cell's last tick label and the next's first;
#: between the pairs, as Figure 5c had them.
CURVES_ROW_GAPS = {1: 0.9, 2: 0.75, 3: 0.85}
#: q's axes height (in): lower than the other rows', so that the page stays
#: within the journal's height.
VALUE_AXES_HEIGHT = 0.62
REWARD_PAIR_INNER_GAP, REWARD_PAIRS_GAP = 0.22, 0.6
#: The gap (in) between the third page's rows: room for k's x label above
#: n's letter and titles.
CURVES_ROW_GAP = 0.8
#: The gap between n's two cells (a share of a cell's width): room for the
#: difference cell's own y axis and label (a share beside an odds ratio).
RECENCY_PAIR_GAP = 1.0

SUMMARY_LAYOUT = (
    # b, its classes named in a narrower block to its right (the empty cell),
    # then c's two cells
    ("rates_no_swr", "rates_swr", None, "reward_history", "familiarity"),
    ("drift", "patch_switch", "rule_change", "near_well_curve"),
    (
        "calibration_no_swr",
        "calibration_swr",
        "clock_arrival",
        "clock_leaving",
        "length",
    ),
    ("heldout_split",),
    (
        "weighted_no_swr_current",
        "weighted_no_swr_remote",
        "weighted_swr_current",
        "weighted_swr_remote",
    ),
)
"""The second page's rows, each its cells left to right, lettered from b in
reading order, the cells of :data:`SUMMARY_JOINED` one panel."""

SUMMARY_JOINED = (
    ("rates_no_swr", "rates_swr"),
    ("reward_history", "familiarity"),
    ("drift", "patch_switch", "rule_change"),
    ("calibration_no_swr", "calibration_swr"),
    ("clock_arrival", "clock_leaving"),
    (
        "weighted_no_swr_current",
        "weighted_no_swr_remote",
        "weighted_swr_current",
        "weighted_swr_remote",
    ),
)
"""The cells that make one lettered panel."""

CLOSE = (
    ("rates_no_swr", "rates_swr"),
    ("calibration_no_swr", "calibration_swr"),
    SUMMARY_JOINED[-1],
)
"""The panels whose cells share one y axis, labeled once: they sit close
(``series_figure_standards.JOINED_GAP``); a panel whose cells have their own y
axes (the history, the slow changes, the clocks) keeps the row's gap."""

TABLES = (
    "units",
    "values",
    values_over_animals(JOINT),
    values_over_animals(VALUE_ALONE),
    *(
        name
        for curve in (
            "lag_curves",
            "familiarity_curves",
            "drift_curves",
            PATCH_SWITCH,
            RULE_CHANGE,
            "clock_curves",
            REWARD_CURVES,
            RECENCY_CURVES,
        )
        for name in (curve, over_animals(curve))
    ),
)
"""The summary tables of the run the second page reads."""


RATE_TABLES = (
    CONTENT_RATES,
    over_animals(CONTENT_RATES),
    OBSERVED_SHARES,
    over_animals(OBSERVED_SHARES),
    BY_SECOND,
    over_animals(BY_SECOND),
    RECENCY_SHARES,
    over_animals(RECENCY_SHARES),
    COUNT_SHARES,
    over_animals(COUNT_SHARES),
)
"""The ``rates`` stage's tables panels b, h, j, n, o and t read
(``--rates-dir``)."""

#: Panel o's fitted shares by the second, read when the run has them.
FITTED_BY_SECOND_TABLES = (FITTED_BY_SECOND, over_animals(FITTED_BY_SECOND))


#: The first row's cells' relative widths: b's two cells, the block of its
#: class names, c's two cells.
FIRST_ROW_WIDTHS = (1.0, 1.0, 0.95, 1.0, 1.0)
#: The room (in) i's slanted labels take below its axis: added to the gap
#: after i's row (their slant: ``content_supplement_panels.SPLIT_LABEL_ROTATION``).
SPLIT_LABELS_IN = 0.5
#: The summary rows' axes height (in).
SUMMARY_AXES_HEIGHT = 0.72
#: The gap (in) between the summary rows, and what the rows of b and of e
#: add for their clocks' two-line x labels (``series_figure_standards.CLOCK_LABELS``).
SUMMARY_ROW_GAP = 0.6
CLOCK_LABEL_IN = 0.12


def read_summary_inputs(
    run_dir: Path, rates_dir: Path | None, heldout: Path
) -> dict[str, pd.DataFrame]:
    """The second page's tables: :data:`TABLES` of the run ``run_dir``
    (``series_run_reader.series_run``), the places' curves
    (``content_series_panels.PLACE_CURVES``, panels e, k and l) when the run
    has them,
    :data:`RATE_TABLES` from ``rates_dir`` (None: the run), the checks
    summary's calibration (refused when partial) and the held-out gains and
    their summary of the stage ``heldout``
    (``series_run_reader.read_heldout``)."""
    optional = (
        PLACE_CURVES,
        over_animals(PLACE_CURVES),
        *FITTED_BY_SECOND_TABLES,
        *FITTED_RECENCY_TABLES,
    )
    tables = read_summaries(run_dir, TABLES, optional) | read_summaries(
        rates_dir or run_dir, RATE_TABLES
    )
    calibration = pd.read_parquet(
        Path(run_dir) / "checks" / "summary" / f"{CALIBRATION}.parquet"
    )
    check_complete(calibration, CALIBRATION)
    return tables | {CALIBRATION: calibration} | read_heldout(heldout)


#: Panel s, the recency maps (``content_map_panels.RECENCY_BLOCK``), in n's
#: row right of n's cells, which leave it empty: the maps' top this far (in)
#: below n's cells' top, the last map's right edge at the row's right edge,
#: the key this far (in) left of the maps.
S_MAPS_DROP_IN, S_KEY_GAP_IN = 0.15, 0.45


def recency_columns(
    maps: StoredMaps,
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """The stored maps panel s draws, by (page, stored title)
    (``content_map_panels.RECENCY_BLOCK``), read by name."""
    return {
        (RECENCY_BLOCK.page, stored): maps.column(RECENCY_BLOCK.page, stored)
        for stored, _ in RECENCY_BLOCK.columns
    }


def draw_recency_maps(
    fig: Figure,
    axes: Mapping[str, Axes],
    columns: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
) -> list[Axes]:
    """Panel s beside n (``content_map_panels.draw_map_strip`` of
    ``RECENCY_BLOCK``): the maps' top :data:`S_MAPS_DROP_IN` below n's
    cells' top, the last map's right edge at the right edge of the page's
    first row, the key :data:`S_KEY_GAP_IN` left of the first map; its
    axes."""
    width, height = fig.get_size_inches()
    top_in = (1 - axes[RECENCY_CELLS[0]].get_position().y1) * height
    right_in = axes[REWARD_CELLS[-1]].get_position().x1 * width
    strip_w = strip_size_cm((RECENCY_BLOCK,))[0] / 2.54
    return draw_map_strip(
        fig,
        columns,
        top_in=top_in + S_MAPS_DROP_IN,
        right_in=right_in,
        key_left_in=right_in - strip_w - S_KEY_GAP_IN - KEY_CM / 2.54,
        blocks=(RECENCY_BLOCK,),
    )


def generate_curves_figure(
    tables: Mapping[str, pd.DataFrame],
    recency: Mapping[tuple[str, str], tuple[np.ndarray, np.ndarray]],
) -> Figure:
    """Draw the third page (panels k to q, :data:`CURVES_LAYOUT`) from
    :func:`read_summary_inputs`'s tables (o's shares read in merged first
    cells, ``content_series_panels.merged_share_tables``) and panel s, the
    stored recency maps (:func:`recency_columns`) beside n, the kinds named
    above, its letters placed from k (s after q, at n's height) and its
    placement checked."""
    reward_pairs = pairs(REWARD_SHARE_CELLS)
    fig, axes = grid_figure(
        CURVES_LAYOUT,
        above=KEY_ROOM,
        axes_height=SUMMARY_AXES_HEIGHT,
        row_gap=CURVES_ROW_GAP,
        row_gaps=CURVES_ROW_GAPS,
        column_gaps={0: WIDE_GAP},
        joined=CURVES_JOINED,
        cell_widths={4: VALUE_ROW_WIDTHS},
        row_heights={4: VALUE_AXES_HEIGHT},
        pair_gaps={
            tuple(VALUE_CELLS): VALUE_INNER_GAP,
            (list(VALUE_CELLS)[-1], None): VALUE_INNER_GAP,
            RECENCY_CELLS: RECENCY_PAIR_GAP,
            **dict.fromkeys(reward_pairs, REWARD_PAIR_INNER_GAP),
            **{
                (left[-1], right[0]): REWARD_PAIRS_GAP
                for left, right in zip(reward_pairs[:-1], reward_pairs[1:], strict=True)
            },
        },
    )
    draw_curves(axes, tables)
    draw_reward_shares(axes, merged_share_tables(tables))
    draw_heldout_entries(axes[HELDOUT_ENTRIES_CELL], tables)
    draw_value(axes, tables)
    recency_maps = draw_recency_maps(fig, axes, recency)
    fit_full_width(fig)
    letter_panels(
        fig,
        axes,
        CURVES_LAYOUT,
        joined=CURVES_JOINED,
        start="k",
        beside=[("s", RECENCY_CELLS[0], recency_maps)],
    )
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    return fig


# --- The fourth page: panels t to v, Figure 5's until 2026-12-19 -------------

MOVED_LAYOUT = (SWITCH_CELLS, (*PLACE_CELLS, REWARD_MODEL_CELL, None))
"""The fourth page's rows: t, the shares around a patch switch (a pair of
visit counts per class); u, the three places' levels, then v, reward (value
cells), the row's rest empty."""
MOVED_JOINED = (SWITCH_CELLS, PLACE_CELLS)
#: The fourth page's spacing: its axes height (in); the gap (in) after t,
#: its two-line count labels and u's two-line titles; in t, the gap between
#: the classes and between a pair's two cells (shares of a cell's width, as
#: Figure 5e had them); in the value cells' row (in), the gap between u's
#: cells (one y axis) and from u to v (v's own y axis and label).
MOVED_AXES_HEIGHT, MOVED_ROW_GAP = 0.72, 0.95
SWITCH_CLASS_GAP, SWITCH_PAIR_GAP = 0.4, 0.22
PLACE_INNER_GAP, PLACE_REWARD_GAP = 0.14, 0.75
MOVED_VALUE_WIDTHS = (
    *(VALUE_CELL_WIDTH_IN,) * 4,
    ROW_WIDTH_IN - 4 * VALUE_CELL_WIDTH_IN - 3 * PLACE_INNER_GAP - PLACE_REWARD_GAP,
)


def generate_moved_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the fourth page (panels t to v, :data:`MOVED_LAYOUT`), the panels
    that were Figure 5's until the lead gave Figure 5 one panel for each
    effect (2026-12-19), from :func:`read_summary_inputs`'s tables: t, the
    shares around a patch switch (``content_series_panels.draw_switch_shares``,
    Figure 5e; Figure 5a keeps the visits since the switch); u, the levels
    of the three places of the current patch (``draw_places``, Figure 5c's
    first cell and 5d's first two); v, the reward effect on the current
    well's arm (``draw_reward_model``, Figure 5g); the kinds named above, its
    letters placed from t and its placement checked."""
    fig, axes = grid_figure(
        MOVED_LAYOUT,
        above=KEY_ROOM,
        axes_height=MOVED_AXES_HEIGHT,
        row_gaps={0: MOVED_ROW_GAP},
        column_gaps={0: SWITCH_CLASS_GAP},
        cell_widths={1: MOVED_VALUE_WIDTHS},
        pair_gaps={
            **dict.fromkeys(pairs(SWITCH_CELLS), SWITCH_PAIR_GAP),
            **dict.fromkeys(
                zip(PLACE_CELLS[:-1], PLACE_CELLS[1:], strict=True), PLACE_INNER_GAP
            ),
            (PLACE_CELLS[-1], REWARD_MODEL_CELL): PLACE_REWARD_GAP,
            (REWARD_MODEL_CELL, None): PLACE_INNER_GAP,
        },
        joined=(*pairs(SWITCH_CELLS), PLACE_CELLS),
    )
    draw_switch_shares(axes, tables)
    draw_places(axes, tables)
    draw_reward_model(axes, tables)
    fit_full_width(fig)
    letter_panels(fig, axes, MOVED_LAYOUT, joined=MOVED_JOINED, start="t")
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    return fig


SUMMARY_DRAW = (
    draw_stacked,
    draw_history,
    draw_slow,
    draw_calibration,
    draw_moved,
    draw_near_well,
    draw_split,
    draw_weighted_rates,
)
"""The drawings of the second page's panels."""


def generate_summary_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the second page (panels b to l) from
    :func:`read_summary_inputs`'s tables, the kinds and the classes named
    above the panels, its letters placed from b and its placement checked.

    Raises
    ------
    ValueError
        If a text runs into another or a panel into another
        (``check_placement``), or a table lacks a line a panel draws.
    """
    fig, axes = grid_figure(
        SUMMARY_LAYOUT,
        above=KEY_ROOM,
        axes_height=SUMMARY_AXES_HEIGHT,
        row_gap=SUMMARY_ROW_GAP,
        column_gaps={2: WIDE_GAP},
        row_gaps={
            0: SUMMARY_ROW_GAP + CLOCK_LABEL_IN,
            1: SUMMARY_ROW_GAP + CLOCK_LABEL_IN,
            3: SUMMARY_ROW_GAP + SPLIT_LABELS_IN,
        },
        cell_widths={0: FIRST_ROW_WIDTHS},
        joined=CLOSE,
    )
    for draw in SUMMARY_DRAW:
        draw(axes, tables)
    fit_full_width(fig)
    letter_panels(fig, axes, SUMMARY_LAYOUT, joined=SUMMARY_JOINED, start="b")
    draw_kind_legend(fig, events_in_fits(tables["units"], JOINT))
    return fig


#: The gap between the cells of the row of f, g and h (a share of a cell's
#: width): room for each cell's y labels.
WIDE_GAP = 1.0

#: The room (in) above the rows.
KEY_ROOM = 0.0


def main(argv: Sequence[str] | None = None) -> None:
    figure_utilities.set_figure_defaults(context="paper")
    set_publication_style()
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="The content series run of panels b to j "
        "(default: pinned_runs.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold the rates stage's tables "
        "(default: the run's own).",
    )
    parser.add_argument(
        "--content-maps-dir",
        type=Path,
        default=None,
        help="The content maps of panel s "
        "(default: content_maps/ under the data root; "
        "scripts/replay_models/content/draw_content_maps.py).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure05")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    content_run, heldout = series_run("content", args.run_dir)
    rates_dir = args.rates_dir or content_run
    summary_tables = read_summary_inputs(content_run, rates_dir, heldout)
    summary = generate_summary_figure(summary_tables)
    check_full_width(summary)
    maps_dir = args.content_maps_dir or processed_data_dir() / CONTENT_MAPS_DIR
    maps = read_content_maps(maps_dir, table_path("event_table", replay_content_dir()))
    curves = generate_curves_figure(summary_tables, recency_columns(maps))
    check_full_width(curves)
    moved = generate_moved_figure(summary_tables)
    check_full_width(moved)

    stretch, rows, behavior, posterior, diagram_inputs, diagram_details = (
        read_content_diagram()
    )
    page3_tables = tuple(
        name
        for curve in (
            PLACE_CURVES,
            REWARD_CURVES,
            RECENCY_CURVES,
            FITTED_BY_SECOND,
            FITTED_RECENCY_TABLES[0],
        )
        for name in (curve, over_animals(curve))
        if name in summary_tables
    )
    # the commit is read before the figure's own files are overwritten
    record = figure_record(
        "supp_figure05",
        __file__,
        [
            *diagram_inputs,
            *summary_paths(content_run, TABLES),
            *summary_paths(rates_dir, RATE_TABLES),
            content_run / "checks" / "summary" / f"{CALIBRATION}.parquet",
            *heldout_paths(heldout, ["gains", "gain_summary"]),
            *summary_paths(content_run, [n for n in page3_tables if n not in TABLES]),
            maps_dir,
            maps_dir / drawn_values_file("history", "epochs"),
        ],
        details={
            **diagram_details,
            "content_series_run": content_run.name,
            "rates": rel(rates_dir),
            "heldout": {"run": heldout.parents[1].name, "settings": heldout.name},
            "page3": {"tables": list(page3_tables)},
            "content_maps": rel(maps_dir),
        },
    )
    fig = generate_figure(stretch, rows, behavior, posterior, summary_tables)
    save_checked(fig, "supp_figure05", args.output_dir, record)
    save_figure(summary, "supp_figure05_page2", base_dir=args.output_dir)
    save_figure(curves, "supp_figure05_page3", base_dir=args.output_dir)
    save_figure(moved, "supp_figure05_page4", base_dir=args.output_dir)
    plt.close(fig)
    plt.close(summary)
    plt.close(curves)
    plt.close(moved)


if __name__ == "__main__":
    main()
