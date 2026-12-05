"""The behavior summary: how the events relate to the task, SWR against non-SWR.

Every value is read from an output a fit already wrote; nothing is refitted
here. This package names and describes the values. The statistics are computed
in ``analysis.behavior`` (``coefficient_statistics``, ``stop_statistics``,
``content_statistics`` and ``learning``); here only the size of an input is counted and a statistic an
input already holds is copied. A value read from a fit made on other tables
than the current ones is pending (:func:`~.inputs.fit_staleness`). The inputs
(:class:`~.inputs.BehaviorInputs`), with their runs in
``scripts/workflows/run_refits.py``:

- the content ``is_swr``-contrast ladders' audited aggregates
  (``models_swr_contrast/swr_contrast_content_audited*.pkl``,
  ``content.swr_contrast.*`` and ``content.breadth_contrast.*``);
- the three-estimator comparison (``content_estimator_comparison/``,
  ``content.estimator_comparison``);
- the leaf-only arm ladder (``models_leaf_M0-M0a-M1-M2-M3-M4-Mv-Mu-Mvu/``,
  ``content.arm_ladder.leaf_arms``);
- the event-source suite's choice block
  (``event_source_comparison/non_local_HPC_comparison_fits.pkl``,
  ``behavior.event_source_suite.non_local``);
- the stay/leave fits (``stage6_is_stay_*.pkl``, ``behavior.stay_leave.*``);
- the SWR-power model (``models_per_event_swr_power/swr_power_model.pkl``,
  ``coupling.ripple_power``);
- the within-arm horse race (``uncertainty_content/horserace_summary.csv``,
  ``content.uncertainty``);
- the canonical event and stop tables, for event lengths and cohort sizes.

Each aggregate is computed with the rule the producing script or its audit
states, named in the value's description. The content-ladder, leaf-ladder and
choice coefficients aggregated for this summary are read through the shipped
per-term identifiability gate
(:func:`~continuum_swr_replay.analysis.replay_models.contrast_aggregation.gate_term_sessions`).
"Animals positive" counts the animals whose own median is above zero.

The rate values are read from the stored summaries of the rate series run
(``paths.RATE_SERIES_RUN``) and of its held-out stage
(``paths.RATE_SERIES_HELDOUT``), by :mod:`.rate`; the old rate models, retired
on 2026-11-29, give none. The run must fit the epoch register's analyzed
epochs, no more and no fewer.

The content series values are read from the stored summaries of the content
series run (``paths.CONTENT_SERIES_RUN``), by :mod:`.content_series`, under
the same rule.

The values are made by subject, as ``analysis.behavior`` is divided:
:mod:`.stops` (how long the animal stays immobile, by outcome), :mod:`.content` (the content contrasts, the estimator comparison,
the leaf ladder, the horse race and the trunk shares), :mod:`.choice` (the
choice block and the stay/leave fits), :mod:`.coupling` (the SWR-power
model), :mod:`.rate` (the rate series) and :mod:`.content_series` (the
content series). :mod:`.inputs` holds the files read and the staleness rule, and
:mod:`.common` the tags table and the per-term gate's pending note.
:func:`summarize`, here, reads the inputs and calls each part.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.event_definition.analyzed_time import read_swr_table
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_event_cohort,
)
from continuum_swr_replay.analysis.replay_models.content import content_statistics
from continuum_swr_replay.analysis.replay_models.content.estimator_comparison import (
    COEFFICIENTS_BASENAME,
)
from continuum_swr_replay.data_loaders.epoch_register import require_analyzed_epochs
from continuum_swr_replay.paths import ROOT_DIR
from continuum_swr_replay.reported.behavior.choice import (
    STAY_STRATA,
    choice_values,
    stay_leave_values,
)
from continuum_swr_replay.reported.behavior.common import TAGS
from continuum_swr_replay.reported.behavior.content import (
    CONTENT_SPECS,
    LEAF_RUNGS,
    breadth_derived_values,
    content_contrast_values,
    current_arm_paired_values,
    estimator_values,
    horserace_values,
    leaf_values,
    trunk_values,
)
from continuum_swr_replay.reported.behavior.content_series import (
    content_series_values,
    read_content_run,
)
from continuum_swr_replay.reported.behavior.coupling import power_values
from continuum_swr_replay.reported.behavior.inputs import (
    BehaviorInputs,
    default_inputs,
    fit_staleness,
)
from continuum_swr_replay.reported.behavior.rate import (
    rate_values,
    read_rate_run,
    run_epoch_ids,
)
from continuum_swr_replay.reported.behavior.stops import stop_table_values
from continuum_swr_replay.reported.values import (
    Summary,
    file_record,
    pend,
    rel,
)

__all__ = ["TAGS", "default_inputs", "summarize"]


def summarize(inputs: BehaviorInputs, produced_by: str) -> Summary:
    """The behavior summary from ``inputs``."""
    summary = Summary(name="behavior", produced_by=produced_by)

    def record(*paths: Path) -> None:
        summary.inputs.extend(file_record(p, ROOT_DIR) for p in paths)

    audited, sources = {}, {}
    for suffix in sorted({spec[0] for spec in CONTENT_SPECS.values()}):
        path = inputs.content_contrast_dir / f"swr_contrast_content_audited{suffix}.pkl"
        audited[suffix] = pd.read_pickle(path)
        sources[suffix] = f"{rel(path)} (audited aggregate)"
        record(path)
    content_stale = fit_staleness(
        *(
            inputs.content_contrast_dir / f"swr_contrast_content_audited{suffix}.pkl"
            for suffix in audited
        )
    )
    content = content_contrast_values(audited, sources)
    summary.add(*pend(content, content_stale))
    events = read_swr_table(
        inputs.event_table, columns=["animal", "is_swr", "n_nonlocal_bins"]
    )
    summary.add(
        *pend(
            breadth_derived_values(
                {v.key: v for v in content},
                events,
                f"{sources['_dm']}, {sources['_dm_len']} and {rel(inputs.event_table)}",
            ),
            content_stale,
        )
    )
    record(inputs.event_table)

    summary.add(
        *pend(
            estimator_values(
                pd.read_csv(inputs.estimator_summary),
                pd.read_csv(inputs.estimator_bootstrap),
                f"{rel(inputs.estimator_summary.parent)} (content.estimator_comparison)",
            ),
            fit_staleness(
                inputs.estimator_summary.with_name(f"{COEFFICIENTS_BASENAME}.parquet")
            ),
        )
    )
    record(inputs.estimator_summary, inputs.estimator_bootstrap)

    leaf_fits = [inputs.leaf_dir / f"{n}.pkl" for n in LEAF_RUNGS]
    summary.add(
        *pend(
            leaf_values(
                inputs.leaf_dir,
                f"{rel(inputs.leaf_dir)} (content.arm_ladder.leaf_arms)",
            ),
            fit_staleness(*leaf_fits),
        )
    )
    record(*leaf_fits)

    summary.add(
        *pend(
            horserace_values(
                pd.read_csv(inputs.horserace_summary),
                f"{rel(inputs.horserace_summary)} (content.uncertainty)",
            ),
            fit_staleness(inputs.horserace_summary),
        )
    )
    record(inputs.horserace_summary)

    summary.add(
        *pend(
            choice_values(
                pd.read_pickle(inputs.choice_fits),
                f"{rel(inputs.choice_fits)} (behavior.event_source_suite.non_local)",
            ),
            fit_staleness(inputs.choice_fits),
        )
    )
    record(inputs.choice_fits)

    bundles = {}
    stay_leave_fits = []
    for stratum, sfx in STAY_STRATA.items():
        logistic = inputs.stay_leave_dir / f"stage6_is_stay_logistic{sfx}.pkl"
        pooled = inputs.stay_leave_dir / f"stage6_is_stay_pooled_gee{sfx}.pkl"
        stay_leave_fits += [logistic, pooled]
        bundles[stratum] = (pd.read_pickle(logistic), pd.read_pickle(pooled))
        record(logistic, pooled)
    stops = read_swr_table(inputs.stop_table)
    summary.add(
        *pend(
            stay_leave_values(
                bundles,
                stops,
                f"{rel(inputs.stay_leave_dir)}/stage6_is_stay_*.pkl (behavior.stay_leave.at_well*) and {rel(inputs.stop_table)}",
            ),
            fit_staleness(*stay_leave_fits),
        )
    )
    record(inputs.stop_table)
    summary.add(*stop_table_values(stops, rel(inputs.stop_table)))
    arm, _ = select_event_cohort(
        read_swr_table(
            inputs.event_arm_table,
            columns=[
                *content_statistics.TRUNK_COLUMNS,
                content_statistics.TRUNK_RESPONSE,
                "occupancy_state",
            ],
        ),
        cohort="at_well",
    )
    summary.add(*trunk_values(arm, f"{rel(inputs.event_arm_table)} (at-well events)"))
    record(inputs.event_arm_table)
    split_fits = inputs.content_contrast_dir / "swr_contrast_content_arm.pkl"
    summary.add(
        *pend(
            current_arm_paired_values(
                pd.read_pickle(split_fits), f"{rel(split_fits)} (per-session fits)"
            ),
            fit_staleness(split_fits),
        )
    )
    record(split_fits)

    summary.add(
        *pend(
            power_values(
                pd.read_pickle(inputs.swr_power),
                f"{rel(inputs.swr_power)} (coupling.ripple_power)",
            ),
            fit_staleness(inputs.swr_power),
        )
    )
    record(inputs.swr_power)

    rate_run = read_rate_run(inputs.rate_run, inputs.rate_heldout)
    require_analyzed_epochs(
        run_epoch_ids(rate_run.plan),
        f"the rate series run {rel(inputs.rate_run)}",
    )
    summary.add(*rate_values(rate_run))
    record(*rate_run.paths)

    content_run = read_content_run(inputs.content_run)
    require_analyzed_epochs(
        run_epoch_ids(content_run.plan),
        f"the content series run {rel(inputs.content_run)}",
    )
    summary.add(*content_series_values(content_run))
    record(*content_run.paths)
    return summary
