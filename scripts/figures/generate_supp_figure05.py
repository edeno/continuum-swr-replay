#!/usr/bin/env python
"""Generate Supplementary Figure S5, the supplement to Figure 5 (the content
models): today its panel a, what the content models' outcome and covariates
are, over a stretch of one session. Nothing is fitted here.

    a — on one real time axis, the stretch of Figure S4a (the same function
        and criteria, ``rate_covariate_diagram.choose_stretch`` on the rate
        series run's cohort rows, ``_covariate_stretch.read_stretch``),
        from top to bottom: the decoded position (the epoch's acausal
        posterior summed over the Local and the two non-local states, as
        Figure 2a draws it, ``bone_r``, each 2 ms column reduced to its
        maximum in 100 ms windows, about 2.7 px of the
        450 dpi render, so that a brief event is not lost between pixels), with the animal's position on it as
        magenta points (the decode frame's ``linear_position``), the
        linearized track strip at its left and the 2D track with the wells
        numbered; the well visits (gray boxes with the well's number, shaded
        down through the rows); the event starts of each kind; each event's
        share of content on each of the nine arms (``arm_fraction``, the
        content series' response), a column of nine cells at the arms'
        places on the posterior's axis, columns too close to stand side by
        side spread sideways in order and tied to their starts by hairlines;
        and the arm covariates the content models read, one arm-by-visit
        strip each: the arm's role, the reward on its last visit, how many of
        its last ten earlier visits exist, the trials since its last visit,
        its well's value and uncertainty, and whether it is an arm of the
        patch just left. Every cell is a value of the content series' own
        rows for this session (``content_series.content_rows``, called as the
        runner's cohort stage calls it, read-only).

The figure saves beside itself what it read
(``supp_figure05.provenance.json``).

Usage
-----
    python scripts/figures/generate_supp_figure05.py
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import continuum_swr_replay.visualization.figure_utilities as figure_utilities  # noqa: E402
from continuum_swr_replay import paths  # noqa: E402
from continuum_swr_replay.analysis.replay_models.content import (  # noqa: E402
    content_series as cs,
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
from continuum_swr_replay.visualization.figure_utilities import (  # noqa: E402
    save_figure,
)
from continuum_swr_replay.visualization.panel_layout import (  # noqa: E402
    place_letters,
)
from continuum_swr_replay.visualization.publication_style import (  # noqa: E402
    check_journal_limits,
    check_placement,
    set_publication_style,
)
from scripts.figures._covariate_stretch import read_stretch  # noqa: E402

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


def read_rows(stretch: diagram.Stretch) -> tuple[pd.DataFrame, dict]:
    """The content series' rows of the stretch's events, and a record of
    what was read.

    The session's rows are made from the inputs the runner's cohort stage
    reads (``scripts/replay_models/content/fit_content_series.py``): the
    event-arm table (``paths.table_path("event_arm_table")``), the rate
    series' visit covariates of the session (``visit_covariates`` of its
    in-visit bins with no event counted, as the runner's ``session_visits``)
    and the cached port experiences (``_rate_series_run.load_tables``); then
    ``content_series.content_rows``, and the rows of the stretch's visits
    kept. ``len`` is read against the session's own median duration (the
    runner's is the cohort's); the figure does not draw it.

    Raises
    ------
    ValueError
        If an event's start from the rows is not the event-arm table's.
    """
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        read_swr_table,
    )
    from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
    from continuum_swr_replay.analysis.replay_models.visit_covariates import (
        visit_covariates,
    )
    from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS
    from scripts.replay_models.rate import _rate_series_run as rs

    rate = rs.load_tables()
    key = _session_key(stretch)
    table_file = paths.table_path("event_arm_table")
    table = read_swr_table(table_file)
    session = np.logical_and.reduce(
        [table[c].astype(str) == v for c, v in zip(SESSION_COLUMNS, key, strict=True)]
    )
    table = table[session].reset_index(drop=True)
    stops, events, experiences, excluded = rate.session(key)
    bins = vr.cohort_rows(
        stops, events.iloc[:0], experiences, kind="SWR", excluded_intervals=excluded
    ).rows
    visits = visit_covariates(bins, experiences, rate.qvals)
    cohort = cs.content_rows(table, {key: experiences}, visits)
    rows = cohort.rows
    rows = rows[rows[cs.VISIT].isin(stretch.visits[vr.UNIT])]
    rows = rows.reset_index(drop=True)
    events = ccd.event_times(rows, stretch.visits)
    recorded = table.groupby(cs.UNIT)["event_start_s"].first()
    gap = np.abs(
        events["start_s"].to_numpy() - recorded.loc[events[cs.UNIT]].to_numpy()
    )
    if (gap > START_TOLERANCE_S).any():
        raise ValueError(
            "an event's start from its visit and time since arrival is not the "
            f"event-arm table's (largest gap {gap.max():.4f} s)"
        )
    record = {
        "event_arm_table": {
            "path": table_file.name,
            "sha256": sha256_file(table_file),
        },
        "rate_tables": {
            name: {"path": path.name, "sha256": sha256_file(path)}
            for name, path in rate.inputs.items()
        },
        "source": rate.source,
        "events": {
            kind: [int(e) for e in events.loc[events[cs.KIND] == kind, cs.UNIT]]
            for kind in ("SWR", "No SWR")
        },
        "n_rows": len(rows),
    }
    return rows, record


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
    frame = pd.read_pickle(files.data_over_time)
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("paper/figures/supp_figure05")
    )
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    stretch, cohorts = read_stretch(paths.rate_series_root() / paths.RATE_SERIES_RUN)
    rows, rows_record = read_rows(stretch)
    behavior, posterior, decode_record = read_decode(stretch)
    fig = generate_figure(stretch, rows, behavior, posterior)
    check_journal_limits(fig)
    logging.info(f"Saving to {args.output_dir}...")
    save_figure(fig, "supp_figure05", base_dir=args.output_dir)
    record = {
        "produced_by": produced_by(__file__),
        "git_commit": described_commit(),
        "rate_series_run": paths.RATE_SERIES_RUN,
        "stretch": stretch.record(),
        "rate_series_cohorts": {
            path.name: {"sha256": sha256_file(path)} for path in cohorts
        },
        "content_rows": rows_record,
        "decode": decode_record,
    }
    write_json(
        args.output_dir / "supp_figure05.provenance.json",
        record,
        indent=2,
        final_newline=True,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
