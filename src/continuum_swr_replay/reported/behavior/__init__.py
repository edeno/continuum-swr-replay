"""The behavior summary: how the events relate to the task, SWR against no-SWR.

Every value is read from an output a fit already wrote; nothing is refitted
here. This package names and describes the values; the statistics are those
the series' runs stored. A value read from a fit made on other tables than the
current ones is pending (:func:`~.inputs.fit_staleness`).

The rate values are read from the stored summaries of the rate series run
(``pinned_runs.RATE_SERIES_RUN``) and of its held-out stage
(``pinned_runs.RATE_SERIES_HELDOUT``), by :mod:`.rate`. The run must fit the epoch
register's analyzed epochs, no more and no fewer.

The content series values are read from the stored summaries of the content
series run (``pinned_runs.CONTENT_SERIES_RUN``) and of its held-out stage
(``pinned_runs.CONTENT_SERIES_HELDOUT``), by :mod:`.content_series`, under the same
rule.

The observed rate of content by place is read from the observed tables of both
runs together, by :mod:`.content_rates`.

The older behavior model families (the content ladders and contrasts, the
choice suite, stay/leave, the ripple-power model and the stop statistics) and
their values were retired on 2026-12-05
(``docs/history/2026-12-retired-model-families.md``).

:mod:`.inputs` holds the files read and the staleness rule, and :mod:`.common`
the tags table and what the two series' builders share. :func:`summarize`,
here, reads the inputs and calls each part.
"""

from __future__ import annotations

from pathlib import Path

from continuum_swr_replay.data_loaders.epoch_register import require_analyzed_epochs
from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.behavior.content_rates import content_rate_values
from continuum_swr_replay.reported.behavior.content_series import (
    content_series_values,
    read_content_run,
)
from continuum_swr_replay.reported.behavior.inputs import (
    BehaviorInputs,
    default_inputs,
)
from continuum_swr_replay.reported.behavior.rate import (
    rate_values,
    read_rate_run,
    run_epoch_ids,
)
from continuum_swr_replay.reported.values import Summary
from continuum_swr_replay.runs.io import file_record, rel

__all__ = ["TAGS", "default_inputs", "summarize"]


def summarize(inputs: BehaviorInputs, produced_by: str) -> Summary:
    """The behavior summary from ``inputs``."""
    summary = Summary(name="behavior", produced_by=produced_by)

    def record(*paths: Path) -> None:
        summary.inputs.extend(file_record(p, repository_root()) for p in paths)

    rate_run = read_rate_run(inputs.rate_run, inputs.rate_heldout)
    require_analyzed_epochs(
        run_epoch_ids(rate_run.plan),
        f"the rate series run {rel(inputs.rate_run)}",
    )
    summary.add(*rate_values(rate_run))
    record(*rate_run.paths)

    content_run = read_content_run(inputs.content_run, inputs.content_heldout)
    require_analyzed_epochs(
        run_epoch_ids(content_run.plan),
        f"the content series run {rel(inputs.content_run)}",
    )
    summary.add(*content_series_values(content_run))
    record(*content_run.paths)
    summary.add(*content_rate_values(rate_run, content_run))
    return summary
