"""The rate series' collinearity gate script: its set of covariates and outputs."""

from __future__ import annotations

from continuum_swr_replay.analysis.replay_models.rate.visit_covariate_gate import (
    DAY,
    OUTCOME,
    PAST_OUTCOME_COLUMNS,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_covariates import (
    VISIT_COVARIATES,
    check_in_visit_timing,
)
from scripts.replay_models.rate import check_visit_covariate_collinearity as mod


def test_the_gate_reads_every_covariate_of_the_series_once():
    names = [*mod.LINEAR, *mod.CURVES]
    assert len(names) == len(set(names))
    assert set(VISIT_COVARIATES) <= set(names)
    assert {OUTCOME, mod.OUTCOME_X_VALUE, DAY, *PAST_OUTCOME_COLUMNS} <= set(names)
    assert set(mod.CURVES) == {
        "visit_index",
        "trials_since_block_change",
        "visits_since_patch_entry",
    }


def test_the_series_covariates_pass_the_in_visit_timing_check():
    check_in_visit_timing([c for c in mod.LINEAR if c in VISIT_COVARIATES])
    check_in_visit_timing(list(mod.CURVES))


def test_outputs_are_under_the_model_checks_folder(processed_data_root):
    full, smoke = mod.output_paths(smoke=False), mod.output_paths(smoke=True)
    for name in ("terms", "pairs"):
        assert full[name].parent.parts[-2:] == ("models_convention", "checks")
        assert full[name].name == f"visit_covariate_gate_{name}.parquet"
        assert smoke[name].name == f"visit_covariate_gate_{name}_smoke.parquet"
