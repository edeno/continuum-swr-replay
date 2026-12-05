#!/usr/bin/env python
"""Generate Supplementary Figure S5, the supplement to Figure 5 (the content
models), on two pages: panel a, what the content models' outcome and
covariates are over a stretch of one session, fills the first
(``supp_figure05``); panels b to j, read from the stored summaries of the
content series run Figure 5 reads, are the second (``supp_figure05_page2``; the held-out gains, once its panel g, are Figure 5i since the lead's decision),
because panel a leaves no room for them within the page height; the
model's curves by the visit clocks, k to m, moved from Figure 5 by the
lead (2026-12-03, "lets move the time course plots to supplemental"), are
a third page (``supp_figure05_page3``) with the recency curve, n, because
the second is full. A draft: the
run is a draft run and none of its values is reported. Nothing is fitted
here.

    a — on one real time axis, a stretch of 5 to 7 consecutive well visits
        in which every visit holds a content event, chosen by stated
        criteria (``_covariate_stretch.read_content_stretch``,
        ``content_covariate_diagram.choose_content_stretch``: among them, the
        arms' histories are filled, so that the history strips vary;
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
        strip each: the arm's role, the reward on its last visit, how many of
        its last ten earlier visits exist, the trials since its last visit,
        its well's value and uncertainty, and whether it is an arm of the
        patch just left. Every cell is a value of the content series' own
        rows for this session (``content_series.content_rows``, called on
        the inputs the runner's cohort stage reads, read-only).

The second page is drawn as Figure 5 is (``generate_figure05.py``): No SWR
and SWR events in their colors, named above the panels with their numbers of
events in the fits of the model with every term (``joint``, animal fits), a
model's reading as an odds ratio on a log axis with the simultaneous 95 %
band over the animals (a curve) or the 95 % interval over the animals (a
coefficient), a thin line or a dot per animal.

    b — the content-weighted rates of the six classes of arm
        (``plain_shares.ARM_CLASSES``), stacked, on rewarded visits from the
        pump onset, by the time since arrival, No SWR and SWR: the means over
        the animals (``content_weighted_rates__over_animals__animal``, the
        ``rates`` stage), which add up to Figure 4b's rewarded rate; no
        animal's line is drawn (six classes). The bands are parted by white
        lines and named right of the SWR cell in the stack's order, the
        lowest name for the lowest band (the names are moved apart, so they
        need not sit at their bands' heights).
    c — the reward on each of the ten earlier visits to an arm
        (``lag_curves``) and whether an earlier visit to an arm exists, k
        visits back, on the other leaf arms (``familiarity_curves``).
    d — over the session (``drift_curves``, to visit 180 as Figure 4i), after
        a patch switch, on the arms of the patch just left
        (``count_effect_curves_visits_since_patch_entry``), and after a rule
        change, on the current arm
        (``count_effect_curves_trials_since_block_change``).
    e — the previous well's arm over the visit, the data (Figure 5c until
        the lead moved it here, 2026-12-03, drawn as it was there): the
        share on the arm of the previous well against the share per arm on
        another well arm (the other leaf arms), over the events with a
        previous well, by the time since arrival in cells of 1 s
        (``plain_shares.previous_arm_ratio``; the mean over the animals of
        the log ratio, back as a ratio), 0 to 8 s, the two kinds overlaid, a
        thin line per animal and the mean, on a log axis with the dashed
        line at 1; the axis holds every drawn value down to
        :data:`RATIO_FLOOR`, a value below it a triangle at the axis' edge.
    f — calibration: each animal's observed share against the predicted
        share, in cells of the predicted share, from the run's checks summary
        (``checks/summary/calibration.parquet``, ``assess_content_series.py
        checks_summary``; ``joint``, animal fits, every row), a thin line per
        animal, the line of equality dashed, both axes linear from 0 to 1
        (the lead, 2026-12-02). No summary over the animals.

    g — the model's clocks on the current arm (``clock_curves``, ``joint``;
        Figure 5e of the second draft): the time since arrival (left) and
        until leaving (right), at the stored curves' points joined, on the
        linear clocks (0 to 10 s; 5 s to 0: the stored leaving curve ends at
        2.8 s), as Figure 4 draws its curves; a band that leaves the axis is
        cut by it, a mean curve that leaves it is marked at its edge.
    h — the observed share on the current arm by the event's length
        (``observed_shares`` on the length axis; Figure 5f of the second
        draft), model free, in cells of 25 ms to 0.4 s on a linear axis
        (``plain_shares.LENGTH_CELLS``; past 0.4 s an animal has a few events
        of a kind or none per cell): the length-adjusted model's length terms
        have no stored reading.
    i — the held-out gain of every term (the full split Figure 5i does not
        show): the base steps against their parents (open) and each
        question alone, against its parent (open; ``reading`` "alone"), and
        with every other term in the model (filled; "adjusted"), the
        recency curve and the patch switch each apart and their group after
        them (decision C12); the uncertainty alone (open) and, since it left
        the joint model (the lead, 2026-12-03), the variants of the joint
        model against it (filled; ``content_series.VARIANTS``): ``joint:unc``
        (the uncertainty slope on every leaf arm) beside its alone reading,
        ``joint:unc-visited`` (on the visited other well arms) after it,
        ``joint:value-smooth`` (the value as a smooth) and ``joint:evidence``
        (the log evidence count) at the end; the previous event and the
        length against ``joint`` (filled); a comparison the summary does not
        hold with the series' question is not drawn, an entry left with none
        empty with its label (``content_series_panels.stored_terms``: a run
        made before 2026-12-03 has no variant, and its group held the
        uncertainty slope); No SWR then SWR, a
        dot per animal and the mean over the animals with its interval
        (``gains.parquet``, ``gain_summary.parquet`` of the run's held-out
        stage; ``rate_series_panels.draw_term_gains``); the symmetric log
        axis linear within 0.001 nats per event of zero.
    j — the rate of content about the current arm and the remote arms
        (``content_weighted_rates``: the events' summed share on the class
        per at-risk second; Figure 5a of the seventh draft), each kind,
        rewarded solid and unrewarded dashed, four cells close on one log y
        axis from 0.005 (a cell whose rate is 0 not drawn): on a linear axis
        reward's doubling of the low SWR current-arm cells does not show.
    k — the model's odds that content is on the arm of the current well
        against another well arm by the time since arrival
        (``current_arm_clock_curves``: the role's level plus the arrival
        clock's curve, ``joint``, animal fits; each animal, the mean and its
        simultaneous band; a run without that table has the cell's axes,
        title and a note), then that curve of SWR over No SWR (the stored
        difference curve, ``kind`` "SWR minus No SWR" of
        ``series_readings.curve_over_animals``: each animal's SWR curve less
        its No SWR curve, the mean over the animals and its simultaneous
        band; a run summarized before it existed has the cell's axes, title
        and a note). Figure 5b's first two cells until the lead moved them
        here; g's arrival cell is the clock's curve alone, without the
        level.
    l — as k by the time until leaving, 3 s to 0 (the poke-out at the
        right): the role's level plus the leaving clock's curve, the arrival
        clock's curve at its mean over the unit's current-arm rows (it sums
        to zero there; ``current_arm_clock_curves``), on a wider odds axis
        (0.25 to 16: the odds reach about 11 and 15 at the poke-out); g's
        leaving cell is that clock's curve alone.
    m — the model's reward effect on the arm of the current well by the
        time since arrival (``reward_effect_curves``: ``rew:cur`` plus the
        curve), the two kinds overlaid, then that curve of SWR over No SWR,
        as k. Figure 5d's first two cells until the same move.
    n — under k: the data of Figure 5d's model curve (Figure 4g until the
        lead made 4g the model's recency curve, 2026-12-04): the observed
        share of an event's content on one other leaf arm whose well was
        visited before (decision C11), by the trials since that well's last
        visit, in cells of 5 trials (``plain_shares.observed_recency_shares``),
        both kinds overlaid, a thin line per animal and the mean thick, with
        the model's fitted share thin in a darker shade of each kind
        (``fitted_recency_shares``) when the run has it; then the model's
        recency curve of SWR over No SWR (``recency_curves``, the term
        ``s(log_trials_since_last_visit):oth_visited=1``, ``joint``, animal
        fits; the stored difference, each animal's line, the mean and its
        simultaneous band), on its own odds axis: the curve sums to zero over
        the unit's visited other-leaf rows, so its odds are against their
        mean. Both on a linear axis to 50 trials (the reading's grid: 2 to
        200 trials).
    q — value (the lead, 2026-12-04: value is of interest even where
        nothing is found): the odds that content is on an arm whose well has
        value 1 against one whose well has value 0 (``value_arm``, per raw
        unit, animal fits), two close value cells on one odds axis labeled
        once (``rate_series_panels.draw_value_cell``: No SWR, SWR and their
        ratio, a dot per animal, the mean and its 95 % interval): value
        alone on the base model (``Q-value``) and with every other term
        (``joint``). The rows the behavior summary reads for its
        ``content_series_value_*`` values (``reported/behavior/
        content_series.py``). Its own row at the third page's foot, the only
        page with room; the rate models' value is S4d.

The figure saves beside itself what it read
(``supp_figure05.provenance.json``).

Usage
-----
    python scripts/figures/generate_supp_figure05.py
    python scripts/figures/generate_supp_figure05.py --rates-dir <folder with summaries/>
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import continuum_swr_replay.visualization.figure_utilities as figure_utilities  # noqa: E402
from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
)
from continuum_swr_replay.analysis.replay_models.content.plain_shares import (  # noqa: E402
    LENGTH_CELLS,
)
from continuum_swr_replay.runs.io import sha256_file, write_json  # noqa: E402
from continuum_swr_replay.runs.provenance import (  # noqa: E402
    described_commit,
    produced_by,
)
from continuum_swr_replay.visualization import (  # noqa: E402
    content_covariate_diagram as ccd,
)
from continuum_swr_replay.visualization import (  # noqa: E402
    rate_covariate_diagram as diagram,
)
from continuum_swr_replay.visualization.content_series_panels import (  # noqa: E402
    BY_SECOND,
    CLASS_LABELS,
    CLOCK,
    CONTENT_RATES,
    CURRENT_ARM_CURVES,
    FITTED_BY_SECOND,
    FITTED_RECENCY_TABLES,
    HELDOUT_GAINS,
    HELDOUT_SUMMARY,
    LEAVING_ODDS,
    NOT_VISITED_RECENTLY,
    OBSERVED_SHARES,
    RECENCY_CURVES,
    RECENCY_SHARES,
    REWARD_CURVES,
    REWARD_SHARE_CELLS,
    draw_content_rates,
    draw_current_curve,
    draw_heldout_entries,
    draw_kinds_over_cells,
    draw_model_difference,
    draw_observed_shares,
    draw_recency,
    draw_reward_curve,
    draw_reward_shares,
    draw_stacked_rates,
    label_points,
    leaves_cue,
    merged_share_tables,
    name_time_once,
    over_animals,
    pair_title,
    pairs,
    read_heldout,
    stored_terms,
    supported_curve,
)
from continuum_swr_replay.visualization.figure_utilities import (  # noqa: E402
    save_figure,
)
from continuum_swr_replay.visualization.palettes import REFERENCE_COLOR  # noqa: E402
from continuum_swr_replay.visualization.panel_layout import (  # noqa: E402
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    SMALL_SIZE,
    check_journal_limits,
    check_placement,
    set_publication_style,
)
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402
    ANIMAL_ALPHA,
    ANIMAL_LW,
    BY_ANIMAL,
    CLOCK_LABELS,
    JOINT,
    KINDS,
    MEAN_LW,
    ROW_WIDTH_IN,
    SUMMARIES,
    VALUE_CELL_WIDTH_IN,
    check_complete,
    check_finite,
    draw_both_kinds,
    draw_kind_legend,
    draw_term_gains,
    draw_value_cell,
    grid_figure,
    letter_panels,
    linear_axis,
    observed_axis,
    ratio_axis,
    read_summaries,
    set_title,
    summaries_record,
    values_over_animals,
    visit_time_axis,
)
from continuum_swr_replay.visualization.rate_series_panels import (  # noqa: E402
    over_animals as curve_over_animals,
)
from scripts.figures._covariate_stretch import (  # noqa: E402
    read_content_stretch,
    read_stretch,
)

figure_utilities.set_figure_defaults(context="paper")
set_publication_style()

#: The figure's size and panel a's place (in): its width, the room above the
#: rows, the left edge of the rows (their labels left of it), their width
#: (the keys right of it) and the room below them (the time axis and the
#: note).
WIDTH = 6.5
TOP_IN, LEFT_IN, ROWS_WIDTH_IN, BOTTOM_IN = 0.2, 1.3, 4.2, 0.8
GAP_IN = 0.03
HEIGHT = (
    TOP_IN
    + sum(h for _, _, h in ccd.TRACKS)
    + GAP_IN * (len(ccd.TRACKS) - 1)
    + BOTTOM_IN
)

#: The tolerance (s) within which an event's start from the rows (its
#: visit's first poke-in plus its time since arrival) must equal the
#: event-arm table's ``event_start_s``.
START_TOLERANCE_S = 1e-3


def _session_key(stretch: diagram.Stretch) -> tuple[str, str, str]:
    first = stretch.visits.iloc[0]
    return tuple(str(first[k]) for k in diagram.SESSION_KEY)  # type: ignore[return-value]


class ContentRows:
    """Each session's content series rows, made from the inputs the runner's
    cohort stage reads (``scripts/replay_models/content/fit_content_series.py``):
    the event-arm table (``paths.table_path("event_arm_table")``), the rate
    series' visit covariates of the session (the rate tables' ``visits``)
    and the cached port experiences (``_rate_series_run.load_tables``); then
    ``content_series.content_rows``. ``len`` is read against the session's
    own median duration (the runner's is the cohort's); the figure does not
    draw it. Nothing is fitted or written."""

    def __init__(self) -> None:
        from continuum_swr_replay.analysis.event_definition.analyzed_time import (
            read_swr_table,
        )
        from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
        from scripts.replay_models.rate import _rate_series_run as rs

        self.rate = rs.load_tables()
        self.table_file = paths.table_path("event_arm_table")
        table = read_swr_table(self.table_file)
        for column in SESSION_COLUMNS:
            table[column] = table[column].astype(str)
        self.tables = dict(tuple(table.groupby(list(SESSION_COLUMNS), sort=True)))

    def __call__(self, key: tuple[str, str, str]) -> pd.DataFrame | None:
        """The session's rows (every kind), None for a session with no event
        in the event-arm table."""
        if key not in self.tables:
            return None
        experiences = self.rate.session(key)[2]
        visits = self.rate.visits(key)
        return cs.content_rows(self.tables[key], {key: experiences}, visits).rows

    def record(self, stretch: diagram.Stretch, rows: pd.DataFrame) -> dict:
        """What the stretch's rows were read from, after checking each
        event's start against the event-arm table.

        Raises
        ------
        ValueError
            If an event's start from its visit's first poke-in and its time
            since arrival is not the event-arm table's ``event_start_s``.
        """
        events = ccd.event_times(rows, stretch.visits)
        table = self.tables[_session_key(stretch)]
        recorded = table.groupby(cs.UNIT)["event_start_s"].first()
        gap = np.abs(
            events["start_s"].to_numpy() - recorded.loc[events[cs.UNIT]].to_numpy()
        )
        if (gap > START_TOLERANCE_S).any():
            raise ValueError(
                "an event's start from its visit and time since arrival is not "
                f"the event-arm table's (largest gap {gap.max():.4f} s)"
            )
        spread = ccd.event_summary(rows).set_index(cs.UNIT)["spread"]
        return {
            "event_arm_table": {
                "path": self.table_file.name,
                "sha256": sha256_file(self.table_file),
            },
            "rate_tables": {
                name: {"path": path.name, "sha256": sha256_file(path)}
                for name, path in self.rate.inputs.items()
            },
            "source": self.rate.source,
            "events": {
                kind: [int(e) for e in events.loc[events[cs.KIND] == kind, cs.UNIT]]
                for kind in ("SWR", "No SWR")
            },
            "spread_events": [int(e) for e in spread.index[spread.to_numpy()]],
            "n_rows": len(rows),
        }


def read_decode(
    stretch: diagram.Stretch,
) -> tuple[diagram.Behavior, ccd.Posterior, dict]:
    """The animal's position, the track and the decoded position over the
    stretch's time window, and a record of what was read.

    The position (``linear_position``) and the session's head in the room
    are the epoch's decode frame's; the track its decode environment's; the
    posterior the decode's ``results.nc`` (``acausal_posterior``, summed over
    the states with a position, ``example_event_panels.summed_posterior``, as
    Figure 2a). No database is read.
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

    animal, date, epoch = _session_key(stretch)
    identifier = format_epoch_identifier(f"{animal}{date}_.nwb", epoch, "HPC")
    files = decode_paths(identifier, paths.processed_data_dir())
    lo, hi = diagram.time_window(stretch)
    frame = read_dot_with_swr_source(files.data_over_time)
    environment = pd.read_pickle(files.environment)
    behavior = diagram.Behavior(
        position=frame.loc[lo:hi, ["linear_position", "head_speed"]],
        pokes=pd.DataFrame(columns=["start_time", "end_time", "well"]),
        pumps=pd.DataFrame(columns=["start_time", "well"]),
        track_graph=environment.track_graph,
        edge_order=environment.edge_order,
        edge_spacing=environment.edge_spacing,
        head_position=frame[["head_position_x", "head_position_y"]],
        decode=pd.DataFrame(),
    )
    results = open_results(files.results)
    window = results.sel(time=slice(lo, hi))
    posterior = ccd.Posterior(
        time=window.time.to_numpy(),
        position=np.asarray(environment.place_bin_centers_).ravel(),
        probability=summed_posterior(window, environment),
    )
    results.close()
    record = {
        "window_s": [lo, hi],
        **{
            name: {"path": path.name, "sha256": sha256_file(path)}
            for name, path in (
                ("decode_frame", files.data_over_time),
                ("decode_environment", files.environment),
            )
        },
        "decode_results": {"path": files.results.name},
        "posterior": "acausal_posterior summed over Local, Non-Local Continuous "
        "and Non-Local Fragmented",
    }
    return behavior, posterior, record


def generate_figure(
    stretch: diagram.Stretch,
    rows: pd.DataFrame,
    behavior: diagram.Behavior,
    posterior: ccd.Posterior,
) -> Figure:
    """Draw panel a, place its letter and check its placement.

    Raises
    ------
    ValueError
        If a text runs into another (``check_placement``), or the rows cannot
        be drawn (``content_covariate_diagram.draw_content_stretch``).
    """
    fig = plt.figure(figsize=(WIDTH, HEIGHT), layout="none")
    axes = ccd.figure_axes(fig, TOP_IN, LEFT_IN, ROWS_WIDTH_IN, GAP_IN)
    ccd.draw_content_stretch(axes, stretch, rows, behavior, posterior)
    panels = {"a": list(axes.values())}
    fig.draw_without_rendering()
    place_letters(fig, panels, ["a"], ["a"])
    check_placement(fig, panels)
    return fig


# --- The second page: panels b to j ------------------------------------------

PATCH_SWITCH = "count_effect_curves_visits_since_patch_entry"
RULE_CHANGE = "count_effect_curves_trials_since_block_change"

#: The third page's panels k, l and m: the model's curves of the current arm
#: by the time since arrival and by the time until leaving, and of the
#: reward effect, each with its curve of SWR over No SWR (Figure 5b's and
#: d's first cells before the lead's move, 2026-12-03).
CURRENT_CELLS = ("current_curve", "current_difference")
LEAVING_CELLS = ("leaving_curve", "leaving_difference")
REWARD_CELLS = ("reward_curve", "reward_difference")
#: Panel n, below k: the observed recency share with the model's fitted
#: share (Figure 4g until the lead made 4g the model's recency curve,
#: 2026-12-04), and the model curve's SWR over No SWR (too wide to sit with
#: the curve in Figure 5d's cell).
RECENCY_CELLS = ("recency_data", "recency_difference")
#: Appended after n when the lead regrouped the figures by subject
#: (2026-12-04): o, reward, the data, by class of arm (Figure 5c before;
#: ``content_series_panels.draw_reward_shares``), and p, the held-out gains
#: (Figure 5h before; ``draw_heldout_entries``), across the page's width.
#: Panel q's cells and the model each reads: value alone on the base model
#: (``Q-value``) and with every other term (``joint``), as the behavior
#: summary's ``content_series_value_*`` values.
VALUE_ALONE = "Q-value"
VALUE_CELLS = {"value_alone": VALUE_ALONE, "value_joint": JOINT}
VALUE_TITLES = {"value_alone": "Value alone", "value_joint": "With all terms"}
VALUE_PANEL_TITLE = "Arm of a well of value 1 vs value 0"
#: Panel q's odds axis: its limits and ticks (each animal's ratio of SWR to
#: No SWR reaches about 5 with every other term, draft 5).
VALUE_ODDS = (0.25, 8, [0.25, 0.5, 1, 2, 4, 8])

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
#: Panel n's x axis (trials: the end, as Figure 5d's, and the tick step,
#: wider for the narrow cells).
RECENCY_AXIS = (50.0, 25.0)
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
    ("drift", "patch_switch", "rule_change", "previous_ratio"),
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
(``rate_series_panels.JOINED_GAP``); a panel whose cells have their own y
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
        for name in (curve, curve_over_animals(curve))
    ),
)
"""The summary tables of the run the second page reads."""

#: Panel e's table (the rates stage's) and the room above its highest
#: drawn value, as a share of it (as in Figure 5).
PREVIOUS_RATIO, RATIO_HEADROOM = "previous_arm_ratio", 1.05

RATE_TABLES = (
    CONTENT_RATES,
    over_animals(CONTENT_RATES),
    OBSERVED_SHARES,
    over_animals(OBSERVED_SHARES),
    PREVIOUS_RATIO,
    over_animals(PREVIOUS_RATIO),
    BY_SECOND,
    over_animals(BY_SECOND),
    RECENCY_SHARES,
    over_animals(RECENCY_SHARES),
)
"""The ``rates`` stage's tables panels b, e, h, j, n and o read
(``--rates-dir``)."""

#: Panel o's fitted shares by the second, read when the run has them.
FITTED_BY_SECOND_TABLES = (FITTED_BY_SECOND, over_animals(FITTED_BY_SECOND))

#: Panel h's linear length axis (s): its end (the last closed cell's,
#: ``plain_shares.LENGTH_CELLS``) and tick step.
LENGTH_AXIS = (LENGTH_CELLS[0], 0.1)
#: Panel g's odds ratio axis (limits and ticks).
CLOCK_RATIO = (0.4, 4, [0.5, 1, 2, 4])

#: Panel b's classes, in the order stacked from the bottom.
STACKED_CLASSES = (
    "current",
    "trunk_current_patch",
    "previous",
    "other_leaf_current_patch",
    "leaf_other_patches",
    "trunk_other_patches",
)

#: The table of panel g.
CALIBRATION = "calibration"

#: The last visit number panel d shows, as Figure 4i (the curves run to 300).
DRIFT_LAST_VISIT = 180
#: Panel f's linear axes (share): end and tick step.
CALIBRATION_AXIS = (1.0, 0.5)
#: The first row's cells' relative widths: b's two cells, the block of its
#: class names, c's two cells.
FIRST_ROW_WIDTHS = (1.0, 1.0, 0.95, 1.0, 1.0)
#: The room (in) h's slanted labels take below its axis: added to the gap
#: after h's row; their slant (deg).
SPLIT_LABELS_IN = 0.5
SPLIT_LABEL_ROTATION = 40
#: The summary rows' axes height (in).
SUMMARY_AXES_HEIGHT = 0.72
#: The gap (in) between the summary rows, and what the rows of b and of e
#: add for their clocks' two-line x labels (``rate_series_panels.CLOCK_LABELS``).
SUMMARY_ROW_GAP = 0.6
CLOCK_LABEL_IN = 0.12


def read_summary_inputs(
    run_dir: Path | None = None, rates_dir: Path | None = None
) -> dict[str, pd.DataFrame]:
    """The second page's tables: :data:`TABLES` of the run ``run_dir`` (by
    default ``paths.CONTENT_SERIES_RUN``), the current arm's curves
    (``content_series_panels.CURRENT_ARM_CURVES``) when the run has them,
    :data:`RATE_TABLES` from
    ``rates_dir`` (by default the run), the checks summary's calibration
    (refused when partial) and the held-out gains and their summary
    (``content_series_panels.read_heldout``)."""
    if run_dir is None:
        run_dir = paths.content_series_root() / paths.CONTENT_SERIES_RUN
    current = (CURRENT_ARM_CURVES, curve_over_animals(CURRENT_ARM_CURVES))
    optional = [
        name
        for names in (current, FITTED_BY_SECOND_TABLES, FITTED_RECENCY_TABLES)
        if all((Path(run_dir) / SUMMARIES / f"{n}.parquet").is_file() for n in names)
        for name in names
    ]
    tables = read_summaries(run_dir, (*TABLES, *optional)) | read_summaries(
        rates_dir or run_dir, RATE_TABLES
    )
    calibration = pd.read_parquet(
        Path(run_dir) / "checks" / "summary" / f"{CALIBRATION}.parquet"
    )
    check_complete(calibration, CALIBRATION)
    return tables | {CALIBRATION: calibration} | read_heldout(run_dir)


def draw_stacked(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel b: each kind's stacked class rates on rewarded visits, one y
    axis from 0, each band of the SWR cell named at its last point, in the
    order of the stack, in the empty cell to its right (in the text's color:
    the names are both kinds' bands)."""
    cells = [axes["rates_no_swr"], axes["rates_swr"]]
    for ax, kind in zip(cells, KINDS, strict=True):
        means = draw_stacked_rates(
            ax, tables, kind, "arrival", "rewarded", STACKED_CLASSES
        )
        visit_time_axis(ax, "arrival")
        set_title(ax, f"{kind}, rewarded")
    top = 1.08 * max(ax.get_ylim()[1] for ax in cells)
    for ax in cells:
        ax.set_ylim(0, top)
    last = means.iloc[-1]
    middles = last.cumsum() - last / 2
    label_points(
        cells[1],
        [
            (means.index[-1], middles[c], CLASS_LABELS[c].replace("\n", " "),
             plt.rcParams["text.color"])
            for c in STACKED_CLASSES
        ],
    )  # fmt: skip
    cells[0].set_ylabel("Events per second")
    cells[1].tick_params(labelleft=False)
    cells[1].set_xlabel("")  # the clock named once, under the first cell


def draw_history(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel c: the reward history and the familiarity curves."""
    for name, table, title, low, high, ticks, label in (
        ("reward_history", "lag_curves", "Reward on earlier visits",
         0.8, 1.3, [0.8, 0.9, 1, 1.1, 1.2], "Odds ratio\n(rewarded vs not)"),
        ("familiarity", "familiarity_curves", "Earlier visit exists\n(other well arms)",
         0.4, 1.6, [0.5, 0.75, 1, 1.5], "Odds ratio\n(visited vs not)"),
    ):  # fmt: skip
        ax = axes[name]
        draw_both_kinds(ax, tables, table, "lag")
        ax.set_xticks([1, 4, 7, 10])
        ax.set_xlabel("Visits back")
        ratio_axis(ax, low, high, ticks, label)
        set_title(ax, title)


def draw_slow(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel d: the drift, the stay after a patch switch, and after a rule
    change."""
    ax = axes["drift"]
    draw_both_kinds(ax, tables, "drift_curves", "point")
    ax.set_xlim(0, DRIFT_LAST_VISIT)
    ax.set_xticks([0, 60, 120, 180])
    ax.set_xlabel("Visit number")
    ratio_axis(ax, 0.5, 2.5, [0.5, 1, 2], "Odds ratio")
    set_title(ax, "Current arm,\nover the session")
    ax = axes["patch_switch"]
    draw_both_kinds(ax, tables, PATCH_SWITCH, "visits_since_patch_entry")
    ax.set_xlabel("Visits since a patch switch")
    ratio_axis(ax, 0.5, 2, [0.5, 1, 2], "")
    set_title(ax, "Arms of the\npatch just left")
    ax = axes["rule_change"]
    draw_both_kinds(ax, tables, RULE_CHANGE, "trials_since_block_change")
    ax.set_xlabel("Trials since a rule change")
    ratio_axis(ax, 0.5, 2, [0.5, 1, 2], "")
    set_title(ax, "Current arm,\nafter a rule change")


def draw_calibration(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel f: each animal's observed against predicted share, by kind."""
    table = tables[CALIBRATION]
    rows = table[
        (table["model"] == JOINT)
        & (table["fit_by"] == BY_ANIMAL)
        & (table["rows"] == "all")
        & (table["why_no_value"] == "")
    ]
    high, step = CALIBRATION_AXIS
    for name, kind in (("calibration_no_swr", "No SWR"), ("calibration_swr", "SWR")):
        ax = axes[name]
        mine = rows[rows["kind"] == kind]
        check_finite(mine, ["observed", "predicted"], CALIBRATION)
        if mine.empty:
            raise ValueError(f"The calibration has no {kind} row of {JOINT}.")
        for animal, cells in mine.groupby("animal"):
            cells = cells.sort_values("predicted")
            ax.plot(
                cells["predicted"], cells["observed"], color=KINDS[kind],
                lw=ANIMAL_LW, alpha=ANIMAL_ALPHA, marker="o", ms=1.5, mew=0,
                gid=f"{kind}|{animal}",
            )  # fmt: skip
        ax.plot([0, high], [0, high], color=REFERENCE_COLOR, lw=0.6, ls="--")
        # linear, both axes alike (the identity line stays the diagonal)
        linear_axis(ax, high, step, "Predicted share")
        ax.set_ylim(0, high)
        ax.set_yticks(ax.get_xticks())
        set_title(ax, f"{kind} events")
    axes["calibration_no_swr"].set_ylabel("Observed share")
    axes["calibration_swr"].tick_params(labelleft=False)  # one y axis


def draw_clocks(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel g: the current arm's arrival and leaving curves (Figure 5e of
    the second draft), over the range the stored curves give (as Figure 4's
    curves; y limits fixed, a mean curve off the axis marked at its edge)."""
    for name, clock, axis in (
        ("clock_arrival", cs.ARRIVAL, "arrival"),
        ("clock_leaving", cs.LEAVING, "leaving"),
    ):
        ax = axes[name]
        draw_both_kinds(ax, tables, "clock_curves", "point", axis=clock)
        visit_time_axis(ax, axis)
        ratio_axis(ax, *CLOCK_RATIO, "Odds ratio,\ncurrent arm")
        set_title(ax, "Current arm, model")
    axes["clock_leaving"].set_ylabel("")


#: The room above panel h's highest mean, as a share of it.
LENGTH_HEADROOM = 1.05


def draw_length(ax: Axes, tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel h: the observed share on the current arm by the event's length,
    each kind, model-free (Figure 5f of the second draft)."""
    for kind in KINDS:
        draw_observed_shares(ax, tables, kind, "length", [("current", "all")])
    linear_axis(ax, *LENGTH_AXIS, "Event length (s)")
    observed_axis([ax], LENGTH_HEADROOM)
    ax.set_ylabel("Share on the\ncurrent arm")


#: Panel j's states, its log y axis' lower limit (events per second; a cell
#: whose rate is 0 is not drawn on it) and the room above its highest line
#: (a factor), for the key. On a linear axis the SWR current-arm cells (about
#: 0.1 per second) leave reward's doubling a hairline gap; on the log axis
#: equal ratios are equal heights.
RATE_STATES = ("rewarded", "unrewarded")
RATE_FLOOR, RATE_HEADROOM = 0.005, 3.0


def draw_weighted_rates(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel j (Figure 5a of the seventh draft): four cells close together,
    each kind's rate of content about the current arm and about the remote
    arms (``content_weighted_rates``: the events' summed share on the class
    per at-risk second), rewarded and unrewarded, by the time since arrival,
    on one log y axis from :data:`RATE_FLOOR`, labeled once; the states
    named in the first cell."""
    cells = []
    for kind, stem in zip(KINDS, ("no_swr", "swr"), strict=True):
        for content, name in (("current", "current arm"), ("remote", "remote arms")):
            ax = axes[f"weighted_{stem}_{content}"]
            draw_content_rates(
                ax, tables, kind, "arrival", "two_way",
                [(content, state) for state in RATE_STATES], tinted=False,
            )  # fmt: skip
            set_title(ax, f"{kind}, {name}")
            cells.append(ax)
    for ax in cells:
        visit_time_axis(ax, "arrival")
        ax.set_yscale("log", nonpositive="mask")  # a zero rate not drawn
        ax.yaxis.set_major_locator(mticker.FixedLocator([0.01, 0.1, 1]))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
    # from the floor to the means (a factor above them: room for the key)
    observed_axis(cells, RATE_HEADROOM, low=RATE_FLOOR)
    for ax in cells[1:]:
        ax.tick_params(labelleft=False)
        ax.set_xlabel("")
    cells[0].set_ylabel("Rate of content\nabout the arm class\n(events per second)")
    handles = [
        Line2D([], [], color=REFERENCE_COLOR, ls=style, lw=MEAN_LW)
        for style in ("-", "--")
    ]
    cells[0].legend(
        handles,
        ["Rewarded", "Unrewarded"],
        loc="upper left",
        frameon=False,
        fontsize=SMALL_SIZE,
        handlelength=1.6,
        borderaxespad=0.2,
    )


def draw_moved(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panels g and h."""
    draw_clocks(axes, tables)
    draw_length(axes["length"], tables)


#: Panel i's terms: each label and its comparisons, each with whether its
#: dots are open: open, the term alone against its parent (the gain
#: summary's ``reading`` "step", "group" for the reward level and curve, C4
#: against C2, or "alone"); filled, the term with every other term of the
#: model (``reading`` "adjusted", or "group" against ``joint``; a variant of
#: the joint model against it). The recency curve and the patch switch are
#: each here apart, their group after them (decision C12: Figure 5i shows
#: the group). The uncertainty is not in the joint model (the lead,
#: 2026-12-03): its filled readings are the variants ``joint:unc`` and
#: ``joint:unc-visited`` against ``joint``; the two other variants
#: (``joint:value-smooth``, ``joint:evidence``) are at the end. A comparison
#: the summary does not hold is left out (:func:`split_terms`).
#: The uncertainty's entries' labels.
UNCERTAINTY = "Uncertainty"
UNCERTAINTY_VISITED = "Uncertainty, visited arms"
SPLIT_TERMS = (
    ("Arm role", (("C1 against C0", True),)),
    ("Since arrival", (("C2 against C1", True),)),
    ("Reward on this visit", (("C4 against C2", True),)),
    ("Until leaving", (("C5 against C4", True),)),
    ("Familiarity", (("C6 against C5", True),)),
    *(
        (
            label,
            (
                (f"{q} against {parent}", True),
                (f"joint against joint without {q}", False),
            ),
        )
        for label, q, parent in (
            ("Reward history", "Q-history", "C6"),
            ("Value", "Q-value", "C6"),
            ("Recency", "Q-recency", "C6"),
            ("Drift", "Q-drift", "C6"),
        )
    ),
    (
        UNCERTAINTY,
        (("Q-uncertainty against Q-drift", True), ("joint:unc against joint", False)),
    ),
    (UNCERTAINTY_VISITED, (("joint:unc-visited against joint", False),)),
    *(
        (
            label,
            (
                (f"{q} against {parent}", True),
                (f"joint against joint without {q}", False),
            ),
        )
        for label, q, parent in (
            ("Patch switch", "Q-patch-switch", "C6"),
            ("Rule change", "Q-rule-change", "C6"),
        )
    ),
    ("Arms not visited recently", ((NOT_VISITED_RECENTLY[1], False),)),
    ("Previous event", (("joint:prev against joint", False),)),
    ("Event length", (("joint:len against joint", False),)),
    ("Value as a smooth", (("joint:value-smooth against joint", False),)),
    ("Evidence count", (("joint:evidence against joint", False),)),
)


def split_terms(summary: pd.DataFrame) -> tuple:
    """:data:`SPLIT_TERMS` with the comparisons ``summary`` holds
    (``content_series_panels.stored_terms``): an entry with none is drawn
    empty, with its label."""
    return stored_terms(summary, SPLIT_TERMS)


def draw_split(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel i: every question term's held-out gain alone (open) and with
    every other term (filled), No SWR then SWR, a dot per animal and the
    mean over the animals with its interval, the two readings named in a
    key above the axes."""
    ax = axes["heldout_split"]
    gains, summary = tables[HELDOUT_GAINS], tables[HELDOUT_SUMMARY]
    gains = gains[gains["fit_by"] == BY_ANIMAL]
    summary = summary[summary["fit_by"] == BY_ANIMAL]
    (planned,) = gains["animals_planned"].unique()
    draw_term_gains(
        ax, gains, summary, split_terms(summary), planned.split(","),
    )  # fmt: skip
    # eighteen entries: each label on one line, slanted, so that none runs
    # into the next
    ax.set_xticklabels(
        [label for label, _ in SPLIT_TERMS], rotation=SPLIT_LABEL_ROTATION,
        ha="right", rotation_mode="anchor",
    )  # fmt: skip
    handles = [
        Line2D([], [], ls="none", marker="o", ms=3, mfc="none", mec=REFERENCE_COLOR),
        Line2D([], [], ls="none", marker="o", ms=3, mfc=REFERENCE_COLOR, mew=0),
    ]
    ax.legend(
        handles, ["Alone (against its parent)", "With every other term"],
        loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False,
        fontsize=SMALL_SIZE, ncol=2, handletextpad=0.2, columnspacing=1.0,
        borderaxespad=0.1,
    )  # fmt: skip
    # the run's mark "partial" is for its day units, which are not drawn; an
    # animal unit without its value is refused by draw_term_gains
    ax.set_title(
        "Prediction of held-out events, each term", fontsize=SMALL_SIZE,
        pad=3, loc="left",
    )  # fmt: skip


#: Panel e's y axis floor: a value below it is marked at the axis' edge.
RATIO_FLOOR = 0.05
#: Panel e's x axis: its end (s) and tick step.
RATIO_AXIS = (8.0, 2.0)


def draw_previous_ratio(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel e (Figure 5c until the lead moved it here, 2026-12-03; drawn as
    it was there): the share on the arm of the previous well against the share
    per arm on another well arm, by the time since arrival, the two kinds
    overlaid, a thin line per animal and the mean, on a log axis with the
    dashed line at 1 (``plain_shares.previous_arm_ratio``); the y axis holds
    every drawn value down to :data:`RATIO_FLOOR`, a value below it marked
    by a triangle at the axis' edge in the kind's color."""
    ax = axes["previous_ratio"]
    animals, summary = tables[PREVIOUS_RATIO], tables[over_animals(PREVIOUS_RATIO)]
    draw_kinds_over_cells(ax, animals, summary, "ratio", "ratio", PREVIOUS_RATIO)
    end = RATIO_AXIS[0]
    values = [
        y
        for line in ax.lines
        for x, y in zip(line.get_xdata(), line.get_ydata(), strict=True)
        if np.isfinite(y) and x <= end and y > 0
    ]
    ax.set_yscale("log", nonpositive="mask")
    ax.set_ylim(RATIO_FLOOR, RATIO_HEADROOM * max(values))
    for line in list(ax.lines):
        x = np.asarray(line.get_xdata(), dtype=float)
        y = np.asarray(line.get_ydata(), dtype=float)
        low = np.isfinite(y) & (y < RATIO_FLOOR) & (x <= end)
        if low.any():
            ax.plot(
                x[low], np.full(low.sum(), RATIO_FLOOR), marker="v", ls="none",
                ms=3, color=line.get_color(), clip_on=False,
                gid=f"{line.get_gid()}|below the floor",
            )  # fmt: skip
    ax.axhline(1, color=REFERENCE_COLOR, ls="--", lw=0.6)
    ax.yaxis.set_major_locator(mticker.FixedLocator([0.1, 0.3, 1, 3]))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    linear_axis(ax, *RATIO_AXIS, CLOCK_LABELS["arrival"])
    ax.set_ylabel("Share relative to\nanother well arm")
    set_title(ax, "Arm of the previous well,\nover the visit")


def draw_curves(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panels k, l and m: each curve, then its curve of SWR over No SWR, the
    two cells close on one odds axis, the y label once at the curve and the
    time named once under the two; l on the reversed time until leaving, its
    time named under the curve and the "leaves" cue under the difference."""
    draw_current_curve(axes["current_curve"], tables)
    draw_model_difference(
        axes["current_difference"], tables, CURRENT_ARM_CURVES, "point",
        **{CLOCK: cs.ARRIVAL},
    )  # fmt: skip
    draw_current_curve(axes["leaving_curve"], tables, "leaving", LEAVING_ODDS)
    draw_model_difference(
        axes["leaving_difference"], tables, CURRENT_ARM_CURVES, "point",
        "leaving", LEAVING_ODDS, **{CLOCK: cs.LEAVING},
    )  # fmt: skip
    draw_reward_curve(axes["reward_curve"], tables)
    draw_model_difference(
        axes["reward_difference"], tables, REWARD_CURVES, "time_since_arrival_s"
    )
    draw_recency_panel(axes, tables)
    for curve, difference in (CURRENT_CELLS, REWARD_CELLS):
        name_time_once(axes[curve], axes[difference])
    # l: the time named under its curve, the reversed axis' cue under its
    # difference (the poke-out at the right), so the two do not meet
    curve, difference = (axes[name] for name in LEAVING_CELLS)
    difference.set_xlabel("")
    leaves_cue(difference)


def draw_recency_panel(
    axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]
) -> None:
    """Panel n: the observed share on a visited other well arm by the trials
    since its well's last visit, with the model's fitted share
    (``content_series_panels.draw_recency``, Figure 4g until 2026-12-04), on
    a linear axis to 50 trials; then the model's recency curve of SWR over No
    SWR (the stored difference of :data:`RECENCY_CURVES`), on its own odds
    axis (the curve's odds are against its mean over the unit's visited
    other-leaf rows, where it sums to zero), drawn from 3 trials, the first
    point with rows (``content_series_panels.supported_curve``), the model's
    curve itself being Figure 5d."""
    data, difference = (axes[name] for name in RECENCY_CELLS)
    draw_recency(data, tables, RECENCY_AXIS)
    linear_axis(difference, *RECENCY_AXIS, "Trials since the\narm's last visit")
    draw_model_difference(
        difference,
        supported_curve(tables, RECENCY_CURVES, "point"),
        RECENCY_CURVES,
        "point",
        None,
    )
    difference.tick_params(labelleft=True)
    difference.set_ylabel("Odds ratio")
    set_title(difference, "Model ratio,\nSWR to No SWR")


#: How far (pt) above q's cells' titles its panel title sits.
VALUE_TITLE_PT = 14


def draw_value(axes: Mapping[str, Axes], tables: Mapping[str, pd.DataFrame]) -> None:
    """Panel q: ``value_arm`` per raw unit, value alone (``Q-value``) then
    with every other term (``joint``), each a value cell
    (``rate_series_panels.draw_value_cell``) on :data:`VALUE_ODDS`, the two
    on one y axis labeled once, the contrast over both."""
    cells = [axes[name] for name in VALUE_CELLS]
    for ax, (name, model) in zip(cells, VALUE_CELLS.items(), strict=True):
        draw_value_cell(
            ax, tables, "value_arm", model, VALUE_ODDS, "content", VALUE_TITLES[name]
        )
    cells[1].set_ylabel("")
    cells[1].tick_params(labelleft=False)
    pair_title(cells, VALUE_PANEL_TITLE, "value|panel title", VALUE_TITLE_PT, False)


def generate_curves_figure(tables: Mapping[str, pd.DataFrame]) -> Figure:
    """Draw the third page (panels k to p, :data:`CURVES_LAYOUT`) from
    :func:`read_summary_inputs`'s tables (o's shares read in merged first
    cells, ``content_series_panels.merged_share_tables``), the kinds named
    above, its letters placed from k and its placement checked."""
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
    letter_panels(fig, axes, CURVES_LAYOUT, joined=CURVES_JOINED, start="k")
    draw_kind_legend(fig)
    return fig


SUMMARY_DRAW = (
    draw_stacked,
    draw_history,
    draw_slow,
    draw_calibration,
    draw_moved,
    draw_previous_ratio,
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
    letter_panels(fig, axes, SUMMARY_LAYOUT, joined=SUMMARY_JOINED, start="b")
    draw_kind_legend(fig)
    return fig


#: The gap between the cells of the row of f, g and h (a share of a cell's
#: width): room for each cell's y labels.
WIDE_GAP = 1.0

#: The room (in) above the rows.
KEY_ROOM = 0.0


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="The content series run of panels b to j "
        "(default: paths.CONTENT_SERIES_RUN).",
    )
    parser.add_argument(
        "--rates-dir",
        type=Path,
        default=None,
        help="A folder whose summaries/ hold the rates stage's tables "
        "(default: the run's own).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure05")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    content_run = args.run_dir or paths.content_series_root() / paths.CONTENT_SERIES_RUN
    rates_dir = args.rates_dir or content_run
    summary_tables = read_summary_inputs(content_run, rates_dir)
    summary = generate_summary_figure(summary_tables)
    check_journal_limits(summary)
    curves = generate_curves_figure(summary_tables)
    check_journal_limits(curves)

    run_dir = paths.rate_series_root() / paths.RATE_SERIES_RUN
    near, _ = read_stretch(run_dir)
    content = ContentRows()
    stretch, rows, cohorts, choice = read_content_stretch(
        run_dir, _session_key(near)[0], content
    )
    rows_record = content.record(stretch, rows)
    behavior, posterior, decode_record = read_decode(stretch)
    # the commit is read before the figure's own files are overwritten
    commit = described_commit()
    fig = generate_figure(stretch, rows, behavior, posterior)
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure05", base_dir=args.output_dir)
    save_figure(summary, "supp_figure05_page2", base_dir=args.output_dir)
    save_figure(curves, "supp_figure05_page3", base_dir=args.output_dir)
    record = {
        "produced_by": produced_by(__file__),
        "git_commit": commit,
        "rate_series_run": paths.RATE_SERIES_RUN,
        "stretch": {
            **{k: v for k, v in stretch.record().items() if k != "criteria"},
            **choice,
            "searched_first": f"Figure S4a's animal, {_session_key(near)[0]}",
        },
        "rate_series_cohorts": {
            path.name: {"sha256": sha256_file(path)} for path in cohorts
        },
        "content_rows": rows_record,
        "decode": decode_record,
        "page2": {
            "content_series_run": content_run.name,
            "tables": summaries_record(content_run, TABLES),
            "rates": {
                "folder": str(rates_dir) if args.rates_dir else content_run.name,
                "tables": summaries_record(rates_dir, RATE_TABLES),
            },
            "calibration": sha256_file(
                content_run / "checks" / "summary" / f"{CALIBRATION}.parquet"
            ),
        },
        "page3": {
            "content_series_run": content_run.name,
            "tables": summaries_record(
                content_run,
                tuple(
                    name
                    for curve in (
                        CURRENT_ARM_CURVES,
                        REWARD_CURVES,
                        RECENCY_CURVES,
                        FITTED_BY_SECOND,
                        FITTED_RECENCY_TABLES[0],
                    )
                    for name in (curve, curve_over_animals(curve))
                    if name in summary_tables
                ),
            ),
        },
    }
    write_json(
        args.output_dir / "supp_figure05.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)
    plt.close(summary)
    plt.close(curves)


if __name__ == "__main__":
    main()
