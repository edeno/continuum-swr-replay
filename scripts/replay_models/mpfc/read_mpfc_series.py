#!/usr/bin/env python
"""Read the stored fits of an mPFC series run: the per-cell readings and the
readings over cells, days and animals, without a new fit.

Commands (each runs the pieces of one stage, as ``fit_mpfc_series.py``;
the stages are in ``analysis/replay_models/mpfc/stages.py``):

- ``plain``: per recording day, after its cohort piece, the observed
  responses with nothing fitted (``stages.plain_tables``,
  ``plain/<piece>/<table>.parquet``): ``windows`` (one matched control
  window per event of every set, clear of every event, its kernel window and
  the dropped events, drawn with the run's seed; or why an event has none),
  ``window_counts``, ``rates`` (each unit's rate at each lag on the event
  side and the control side) and ``differences`` (event less control, and
  the log ratio, with bands from the counts). No theta-phase modulation.

- ``read``: per recording day and model, from the stored fit (read with its
  day's stored cohort: ``io.load_day_fit`` builds its design again with the
  stored transforms and checks the names and bases), every reading
  of ``io.reading_tables`` (``readings/<piece>/<table>.parquet``):
  ``cells`` (each cell's status and reason, spikes, search, silent epochs,
  edf), ``penalties`` (each cell's log penalty of each block, how it was
  set, ``at_boundary``, ``in_null_space``, the choice), ``design`` (each term's columns, the
  terms left out), and those the model has of ``kernel_curves``,
  ``kernel_difference_curves``, ``own_history_curves``, ``clock_curves``,
  ``simple_values`` and ``peak_times``; every table with ``why_no_value``. A
  fit piece that is not ``ok`` is refused.
- ``summarize``: the whole run (``summaries/``): every reading table of every
  piece in one table, the readings over cells, days and animals with each
  model beside its variants (``io.summary_tables``; among them
  ``penalty_states__by_day`` and ``__over_animals``: per curve, the cells
  whose curve is flat and the quartiles of their log penalties), the cells'
  counts by model, day and status (``cell_counts``) and, for a simulated
  response, the readings joined to their planted truth
  (``truth__cells``: each cell's estimate, bands and truth;
  ``truth__population``: each day's mean, SD and share of responding cells
  with the truth over the day's cells; ``truth__responses``: each cell's
  response class and peak with whether it truly responds and its true peak;
  ``io.cell_truth``, ``population_truth``, ``response_truth``);
  ``errors.json``. It reads every planned ``read`` piece and refuses when one
  is not ok, unless ``--allow-partial``. With this script's own option
  ``--min-rate-hz <Hz>`` (default: none, every unit), every summary table is
  over the units whose firing rate over their day's rows (the cohort file's
  counts per second of rows, ``io.day_cell_rates``) is at or
  above it, and ``units_below_rate`` counts per day the units left out; the
  setting and those counts are in each table's provenance. Such a summary
  goes to ``summaries__min_rate_<value>hz/`` with its own piece status;
  ``summaries/`` is never replaced by it. When the ``plain`` stage ran, the
  summary also holds ``plain_window_counts`` and ``plain_curves__by_day``,
  ``__over_animals`` and ``__spread_over_days``
  (``io.plain_summary_tables``).

Usage::

    python scripts/replay_models/mpfc/read_mpfc_series.py read --run-dir <run>
    python scripts/replay_models/mpfc/read_mpfc_series.py summarize --run-dir <run>
    python scripts/replay_models/mpfc/read_mpfc_series.py plain --run-dir <run>
    python scripts/replay_models/mpfc/read_mpfc_series.py --min-rate-hz 0.5 \\
        summarize --run-dir <run>
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from continuum_swr_replay.analysis.replay_models import (
    series_runner as rs,
)

# isort: off
# every family registered, in the order rate, content, mpfc (FAMILIES keeps
# the order of registration, which series_runner.read_plan's message lists)
from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models.mpfc import (
    stages as stages,
)
# isort: on

STAGES = ("plain", "read", "summarize")


def main(argv: Sequence[str] | None = None) -> None:
    """The stage command (``series_runner.stage_main``), with this script's
    own option ``--min-rate-hz`` (the ``summarize`` stage's firing-rate
    setting, default none) taken off the command line first; a call for help
    prints it before the stage command's help, which does not know it. With
    the setting, the summary is a piece of its own: its status is under the
    setting's tag (``stages.rate_tag``) and its tables go to
    ``summaries__<tag>/``, so the default summary is neither replaced nor
    counted as done by it."""
    own = argparse.ArgumentParser(
        add_help=False,
        usage="%(prog)s [--min-rate-hz HZ] <the stage command, below>",
    )
    own.add_argument(
        "--min-rate-hz",
        type=float,
        default=None,
        help="summarize: only the units whose firing rate over their day's rows "
        "is at or above this (Hz), in a folder of its own; default: every unit",
    )
    known, rest = own.parse_known_args(sys.argv[1:] if argv is None else list(argv))
    if {"-h", "--help"} & set(rest):
        own.print_help()
        print()
    work = {
        "plain": stages.plain_piece,
        "read": stages.read_piece,
        "summarize": stages.summarize_piece,
    }
    description = __doc__.splitlines()[0]
    if known.min_rate_hz is None:
        rs.stage_main(rest, stages.FAMILY, STAGES, work, description=description)
        return
    args = rs.command_parser(description, STAGES).parse_args(rest)
    if args.stage != "summarize":
        raise SystemExit(
            f"--min-rate-hz is a setting of summarize, not of {args.stage}"
        )
    tag = stages.rate_tag(known.min_rate_hz)
    rs.start_stage(args, stages.FAMILY)
    counts = rs.run_stage(
        args.run_dir,
        "summarize",
        lambda plan, piece: stages.summarize_piece(
            plan, piece, args.run_dir, args, tag=tag
        ),
        only=args.piece,
        overwrite=args.overwrite,
        overwrite_before=args.overwrite_before,
        tag=tag,
    )
    rs.exit_on_failure(counts)


if __name__ == "__main__":
    main()
