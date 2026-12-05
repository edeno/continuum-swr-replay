"""The files the behavior summary reads, and whether the fits among them are
current: :func:`fit_staleness` reads a fit's provenance sidecar.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from continuum_swr_replay.analysis.replay_models.content.estimator_comparison import (
    BOOTSTRAP_BASENAME,
    SUMMARY_BASENAME,
)
from continuum_swr_replay.analysis.replay_models.content.fit_outputs import (
    belief_chain_output_subdir,
)
from continuum_swr_replay.analysis.replay_models.content.uncertainty_content import (
    HORSERACE_SUMMARY,
)
from continuum_swr_replay.paths import (
    CONTENT_ESTIMATOR_COMPARISON_DIR,
    CONTENT_SERIES_RUN,
    EVENT_SOURCE_COMPARISON_DIR,
    RATE_SERIES_HELDOUT,
    RATE_SERIES_RUN,
    UNCERTAINTY_CONTENT_DIR,
    content_series_root,
    event_source_comparison_fits_name,
    model_dir,
    rate_series_root,
    replay_content_dir,
    table_path,
)
from continuum_swr_replay.reported.values import (
    rel,
)
from continuum_swr_replay.runs.fit_provenance import (
    check_fit_provenance,
    fit_provenance_path,
    recorded_input_paths,
)


@dataclass(frozen=True)
class BehaviorInputs:
    """The files the behavior summary reads."""

    content_contrast_dir: Path
    estimator_summary: Path
    estimator_bootstrap: Path
    leaf_dir: Path
    choice_fits: Path
    stay_leave_dir: Path
    swr_power: Path
    event_table: Path
    stop_table: Path
    event_arm_table: Path
    horserace_summary: Path
    rate_run: Path
    rate_heldout: Path
    content_run: Path


def default_inputs() -> BehaviorInputs:
    rc = replay_content_dir()
    estimators = rc / CONTENT_ESTIMATOR_COMPARISON_DIR
    return BehaviorInputs(
        content_contrast_dir=rc / "models_swr_contrast",
        estimator_summary=estimators / f"{SUMMARY_BASENAME}.csv",
        estimator_bootstrap=estimators / f"{BOOTSTRAP_BASENAME}.csv",
        leaf_dir=rc / belief_chain_output_subdir(),
        choice_fits=rc
        / EVENT_SOURCE_COMPARISON_DIR
        / event_source_comparison_fits_name("non_local", "HPC"),
        stay_leave_dir=rc,
        swr_power=model_dir("per_event_swr_power") / "swr_power_model.pkl",
        event_table=table_path("event_table", rc),
        stop_table=table_path("stop_table", rc),
        event_arm_table=table_path("event_arm_table", rc),
        horserace_summary=rc / UNCERTAINTY_CONTENT_DIR / HORSERACE_SUMMARY,
        rate_run=rate_series_root() / RATE_SERIES_RUN,
        rate_heldout=rate_series_root()
        / RATE_SERIES_HELDOUT[0]
        / "heldout"
        / RATE_SERIES_HELDOUT[1],
        content_run=content_series_root() / CONTENT_SERIES_RUN,
    )


def fit_staleness(*artifacts: Path) -> str | None:
    """Why the values read from fitted ``artifacts`` are pending, or None.

    A fit's provenance sidecar records the SHA-256 of each table and upstream
    fit it read. A fit with no sidecar, one that records no input, or one that
    records other inputs than the current ones, cannot be tied to the current
    data.
    """
    notes = []
    for artifact in artifacts:
        sidecar = fit_provenance_path(artifact)
        if not sidecar.exists():
            notes.append(
                f"{rel(artifact)} has no provenance record; refit before citing"
            )
            continue
        inputs = recorded_input_paths(artifact)
        if not inputs:
            notes.append(
                f"{rel(artifact)} records no input it was fit on; refit before citing"
            )
            continue
        stale = check_fit_provenance(artifact, inputs)
        if stale:
            notes.append(
                f"{rel(artifact)} was fit on other inputs than the current ones "
                f"({', '.join(stale)}); refit before citing"
            )
    return "; ".join(notes) or None
