"""The rate series' collinearity gate script: its outputs (its set of covariates
and its path from the stops to the visits are tested with ``visit_covariate_gate``)."""

from __future__ import annotations

from scripts.replay_models.rate import check_visit_covariate_collinearity as mod


def test_outputs_are_under_the_model_checks_folder(processed_data_root):
    full, smoke = mod.output_paths(smoke=False), mod.output_paths(smoke=True)
    for name in ("terms", "pairs"):
        assert full[name].parent.parts[-2:] == ("models_convention", "checks")
        assert full[name].name == f"visit_covariate_gate_{name}.parquet"
        assert smoke[name].name == f"visit_covariate_gate_{name}_smoke.parquet"
