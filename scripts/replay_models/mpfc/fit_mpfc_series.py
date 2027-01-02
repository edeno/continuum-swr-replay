#!/usr/bin/env python
"""Fit the models of the mPFC series, and store the fits.

The series is ``models.MODELS`` and its variants on the other bases
(``models.VARIANTS``): one Poisson model per medial-prefrontal cell per
recording day. The run folder, the plan, the pieces' claims and status, the
response switch, the code state, the manifest and the launcher are the shared
series runner's (``analysis/replay_models/series_runner.py``; the
family ``mpfc`` of ``analysis/replay_models/mpfc/family.py``,
where this script's stages are); this script makes the days and the fits,
and ``read_mpfc_series.py`` the readings.

Commands:

- ``plan``: write the run's ``run.json``: the response, the recording days
  (the epoch register's analyzed epochs of the NWB files with curated
  cortical sorting, ``pfc_sorted_nwb_file_names``, the database read only;
  the days' epochs the register leaves out are listed by reason in
  ``not_analyzed``), the models (default every model of ``MODELS`` and
  ``VARIANTS``, with their terms), the cells (``--cells-per-day N``: N cells
  of each day spread over their firing rates, chosen at the cohort stage with
  ``--cells-seed``; ``--cells <nwb>:<id>,<id>``: the ids given; default every
  cell), the smoothness choice and search (``--choice``: each cell's own,
  the default, or pooled over the day's cells; ``--search``: interleaved,
  the default, or nested; ``--finish``: the exact search after the
  interleaved one, whose answer alone is the default),
  the input tables' hashes, the session cache's and decode frames'
  record, and the code. The run folder is
  ``<data root>/replay_content/models_mpfc_series/<run id>__response-<...>``.
- ``cohort``: per recording day, the day's rows, cells, counts and event sets
  (``rows.day_rows`` on the real inputs, ``family.real_day_rows``),
  with each cell's real spikes on the rows and on the lead-in bins (the bins
  within 150 ms before each stretch of rows that the own history reads),
  restricted to the plan's cells (``io.choose_cells`` or
  ``given_cells``, recorded). With ``simulated:<scenario>:<seed>`` each cell's
  counts are drawn on the real rows and lead-in bins
  (``simulation.draw_response``) and the planted truth of every
  planned model's readings is stored beside
  (``truth/<animal>__<date>.parquet``, ``.cells.parquet``,
  ``.population.parquet``; ``truth_table`` over the rows the fit keeps).
  Stored without pickles as ``cohorts/<animal>__<date>.cohort.json``
  (``family.save_cohort``; a cohort of another format or of the store of
  pickles is refused by every stage that reads it): the header with
  ``format`` (``family.COHORT_FORMAT``), the record (``counts``, ``"real"`` or
  ``"drawn"``, ``cell_choice``, ``read``, the units read, and, for a drawn
  response, ``nuisance`` and ``n_at_max_count``) and each part's sha256;
  the day's tables (``cells``, ``rows``, ``lead_in``, ``dropped_windows``)
  and each event set as parquet beside it (with the matched-count sets drawn
  with the plan's ``seed``, ``rows.with_matched_sets``), the counts on the
  rows and the lead-in bins in ``arrays.nc``, and ``rec``'s centers in the
  header.
- ``fit``: per day and model, ``fit.fit_day`` over the day's cells,
  the search started from the parent model's stored fit of the same day when
  the plan fits the parent, with the plan's choice and search (a variant's
  parent is in its own chain: ``Q-kinds on B0`` after ``B0``). The piece
  depends on the parent's fit piece (``family.depends_on``): the shared
  worker loop waits while another worker runs the parent, and fails the
  piece, naming the parent, when the parent is not ``ok``. Stored without
  pickles as ``fits/<animal>__<date>__<model>.fit.json`` (``io.save_day_fit``:
  the header, ``units.parquet``, ``arrays.nc`` and ``search.json``; the
  design is not stored, a reader builds it again on the day's cohort with
  the stored transforms and checks it); the provenance records the parent,
  the search's start and the device's memory limit (``device_bytes_limit``,
  ``responses.device_limit``; None on a CPU).
- ``manifest``, ``clear-claims``: as the shared runner's.

The real response is refused unless ``--allow-real-response`` is given too,
and on a dirty tree.

Usage (from the repository root, with the data root set)::

    python scripts/replay_models/mpfc/fit_mpfc_series.py plan --run-id try1 \\
        --response simulated:nothing:1 --days chimi20200223_.nwb \\
        --cells-per-day 8 --models B0 B1 "Q-kinds on B0"
    python scripts/replay_models/mpfc/fit_mpfc_series.py cohort --run-dir <run>
    python scripts/replay_models/mpfc/fit_mpfc_series.py fit --run-dir <run>
"""

from __future__ import annotations

from collections.abc import Sequence

from continuum_swr_replay.analysis.replay_models import (
    series_runner as rs,
)

# isort: off
# every family registered, in the order rate, content, mpfc (FAMILIES keeps
# the order of registration, which series_runner.read_plan's message lists)
from continuum_swr_replay.analysis.replay_models import families  # noqa: F401
from continuum_swr_replay.analysis.replay_models.mpfc import (
    family as mpfc,
)
# isort: on

#: The stages this script runs.
STAGES = ("cohort", "fit")


def main(argv: Sequence[str] | None = None) -> None:
    rs.stage_main(
        argv,
        mpfc.FAMILY,
        STAGES,
        {"cohort": mpfc.cohort_piece, "fit": mpfc.fit_piece},
        description=__doc__.splitlines()[0],
        make_plan=mpfc.make_plan,
    )


if __name__ == "__main__":
    main()
