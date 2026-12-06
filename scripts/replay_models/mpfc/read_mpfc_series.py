#!/usr/bin/env python
"""Read the stored fits of an mPFC series run: the per-cell readings and the
readings over cells, days and animals, without a new fit.

Commands (each runs the pieces of one stage, as ``fit_mpfc_series.py``;
the stages are in ``analysis/replay_models/mpfc/mpfc_series_stages.py``):

- ``read``: per recording day and model, from the stored fit, every reading
  of ``mpfc_series_io.reading_tables`` (``readings/<piece>/<table>.parquet``):
  ``cells`` (each cell's status and reason, spikes, search, silent epochs,
  edf), ``penalties`` (each cell's log penalty of each block, how it was
  set, ``at_boundary``, ``in_null_space``, the choice), ``design`` (each term's columns, the
  terms left out), and those the model has of ``kernel_curves``,
  ``kernel_difference_curves``, ``own_history_curves``, ``clock_curves``,
  ``simple_values`` and ``peak_times``; every table with ``why_no_value``. A
  fit piece that is not ``ok`` is refused.
- ``summarize``: the whole run (``summaries/``): every reading table of every
  piece in one table, the readings over cells, days and animals with each
  model beside its variants (``mpfc_series_io.summary_tables``; among them
  ``penalty_states__by_day`` and ``__over_animals``: per curve, the cells
  whose curve is flat and the quartiles of their log penalties), the cells'
  counts by model, day and status (``cell_counts``) and, for a simulated
  response, the readings joined to their planted truth
  (``truth__cells``: each cell's estimate, bands and truth;
  ``truth__population``: each day's mean, SD and share of responding cells
  with the truth over the day's cells; ``truth__responses``: each cell's
  response class and peak with whether it truly responds and its true peak;
  ``mpfc_series_io.cell_truth``, ``population_truth``, ``response_truth``);
  ``errors.json``. It reads every planned ``read`` piece and refuses when one
  is not ok, unless ``--allow-partial``.

Usage::

    python scripts/replay_models/mpfc/read_mpfc_series.py read --run-dir <run>
    python scripts/replay_models/mpfc/read_mpfc_series.py summarize --run-dir <run>
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from continuum_swr_replay.analysis.replay_models import (  # noqa: E402
    series_runner as rs,
)

# isort: off
# every family registered, in the order rate, content, mpfc (FAMILIES keeps
# the order of registration, which series_runner.read_plan's message lists)
from continuum_swr_replay.analysis.replay_models import families  # noqa: E402, F401
from continuum_swr_replay.analysis.replay_models.mpfc import (  # noqa: E402
    mpfc_series_stages as stages,
)
# isort: on

STAGES = ("read", "summarize")


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        stages.FAMILY,
        STAGES,
        {"read": stages.read_piece, "summarize": stages.summarize_piece},
        description=__doc__.splitlines()[0],
    )


if __name__ == "__main__":
    main()
