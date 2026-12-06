"""The rate series' collinearity gate script: its set of covariates, its
outputs, and its path from the stops to the visits on a hand-built session."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.visit_covariate_gate import (
    DAY,
    check_in_visit_timing,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    VALUE,
    VISIT_COVARIATES,
)
from scripts.replay_models.rate import check_visit_covariate_collinearity as mod
from tests.support._visit_design_session import (
    EXCLUDED,
    SESSION,
    hand_port_experiences,
    hand_stop_table,
)


def test_the_gate_reads_every_covariate_of_the_series_once():
    for product in mod.PRODUCTS.values():
        names = [*mod.LINEAR, product, *mod.CURVES]
        assert len(names) == len(set(names))
        assert set(VISIT_COVARIATES) <= set(names)
    assert {mod.OUTCOME, DAY, *rate_models.PAST_OUTCOME_COLUMNS} <= set(mod.LINEAR)
    assert set(mod.CURVES) == {
        "visit_index",
        "trials_since_block_change",
        "visits_since_patch_entry",
    }
    assert mod.PRODUCTS["model"] == rate_models.REW_X_VALUE


def test_the_series_covariates_pass_the_in_visit_timing_check():
    check_in_visit_timing([c for c in mod.LINEAR if c in VISIT_COVARIATES])
    check_in_visit_timing(list(mod.CURVES))


def test_outputs_are_under_the_model_checks_folder(processed_data_root):
    full, smoke = mod.output_paths(smoke=False), mod.output_paths(smoke=True)
    for name in ("terms", "pairs"):
        assert full[name].parent.parts[-2:] == ("models_convention", "checks")
        assert full[name].name == f"visit_covariate_gate_{name}.parquet"
        assert smoke[name].name == f"visit_covariate_gate_{name}_smoke.parquet"


def _qvals() -> pd.DataFrame:
    """The hand-built session's stops in two trials: the stops of visit 0
    (well 1) in trial 0, those of visit 1 (well 2) in trial 1."""
    return pd.DataFrame(
        {
            "stop_id": [100, 101, 102, 104],
            "trial_number_by_epoch": [0, 0, 0, 1],
            "chosen_arm": [1, 1, 1, 2],
            "trial_reward": [0, 0, 0, 1],
            VALUE: [0.4, 0.4, 0.4, 0.7],
            "reward_belief_variance_chosen_arm_preoutcome": [0.05] * 3 + [0.03],
            "trials_since_block_change": [0, 0, 0, 1],
        }
    )


def test_session_visits_on_a_hand_built_session():
    """From the stops to one row per visit, with the model's outcome columns
    at the visit's first bin and the products of the outcome and the value."""
    stops = hand_stop_table().astype(dict.fromkeys(SESSION, str))
    visits, counts = mod.session_visits(
        stops, _qvals(), EXCLUDED, experiences_of=lambda key: hand_port_experiences()
    )
    assert visits["well_visit_id"].tolist() == [0, 1]
    np.testing.assert_array_equal(visits[mod.OUTCOME], [0.0, 1.0])
    np.testing.assert_array_equal(
        visits[rate_models.PAST_OUTCOME_COLUMNS[0]], [0.0, -0.5]
    )
    np.testing.assert_array_equal(visits[rate_models.TRIAL], [0.0, 1.0])
    np.testing.assert_allclose(visits[VALUE], [0.4, 0.7])
    assert counts[0]["n_visits"] == 2
    out = mod.add_products(visits)
    np.testing.assert_allclose(out[mod.OUTCOME_X_VALUE], [0.0, 0.7])
    np.testing.assert_allclose(out[mod.OUTCOME_X_VALUE_CENTERED], [0.0, 0.15])
    np.testing.assert_array_equal(out[DAY], [1, 1])


def test_each_session_counts_its_excluded_intervals():
    """A session absent from the excluded-time table has no excluded time (the
    table has no row for a session without artifacts); each session's counts
    say how many intervals it took, so the sessions with none are counted."""
    stops = hand_stop_table().astype(dict.fromkeys(SESSION, str))
    for excluded, expected in ((EXCLUDED, 1), (EXCLUDED.iloc[:0], 0)):
        _, counts = mod.session_visits(
            stops,
            _qvals(),
            excluded,
            experiences_of=lambda key: hand_port_experiences(),
        )
        assert counts[0]["n_excluded_intervals"] == expected


def test_an_excluded_session_that_matches_no_stop_session_is_refused():
    """An excluded-time key that is no session of the stop table (here a date
    of another dtype) would leave its session with no excluded time: refused."""
    stops = hand_stop_table().astype(dict.fromkeys(SESSION, str))
    excluded = EXCLUDED.assign(session_date=int(SESSION["session_date"]))
    with pytest.raises(ValueError, match="no session of the stop table"):
        mod.session_visits(
            stops,
            _qvals(),
            excluded,
            experiences_of=lambda key: hand_port_experiences(),
        )
