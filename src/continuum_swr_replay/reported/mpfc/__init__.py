"""The mpfc summary: how mPFC units respond to SWR and No SWR events.

Every value is read from an output an analysis already wrote; nothing is
refitted here. The values are read from the stored tables of the mPFC model
series' run (``pinned_runs.MPFC_SERIES_RUN``) and its cross-validation
(``pinned_runs.MPFC_SERIES_HELDOUT``), as Figure 7 draws them, by :mod:`.series`
(questions 4.1 to 4.4). :mod:`.inputs` holds the files read and :mod:`.common`
the tags table. :func:`summarize`, here, reads the inputs and calls
:mod:`.series`.
"""

from __future__ import annotations

from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.reported.mpfc.common import TAGS
from continuum_swr_replay.reported.mpfc.inputs import MpfcInputs, default_inputs
from continuum_swr_replay.reported.mpfc.series import read_series_run, series_values
from continuum_swr_replay.reported.values import Summary
from continuum_swr_replay.runs.io import file_record

__all__ = ["TAGS", "default_inputs", "summarize"]


def summarize(inputs: MpfcInputs, produced_by: str) -> Summary:
    """The mpfc summary from ``inputs``."""
    summary = Summary(name="mpfc", produced_by=produced_by)
    series_run = read_series_run(inputs.series_run, inputs.series_heldout)
    summary.add(*series_values(series_run))
    summary.inputs += [file_record(p, repository_root()) for p in series_run.paths]
    return summary
