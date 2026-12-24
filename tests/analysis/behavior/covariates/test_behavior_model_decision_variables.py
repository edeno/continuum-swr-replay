"""The behavioral model's decision variables on six trials worked out by hand.

Row ``t`` holds the beliefs before the outcome of trial ``t``. Two sessions, one
on each of two days (wells are the model's leaves 1 to 6, two in each patch):

====  =====  ====  ======  ===========================================
row   day    leaf  reward  beliefs that are not Beta(1, 1)
====  =====  ====  ======  ===========================================
0     1      1     1       none
1     1      2     1       leaf 1: Beta(2, 1)
2     1      5     0       leaves 1 and 2: Beta(2, 1)
3     1      5     1       leaf 1: Beta(1.5, 1) (it decayed), leaf 2:
                           Beta(2, 1), leaf 5: Beta(1, 2)
4     2      4     0       none
5     2      3     1       leaf 4: Beta(1, 2)
====  =====  ====  ======  ===========================================

Beta(1, 1) has mean 1/2 and variance 1/12, Beta(2, 1) mean 2/3 and Beta(1, 2)
mean 1/3, both with variance 1/18, and Beta(1.5, 1) mean 3/5.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.behavior.covariates._spatial_bandit_rl import (
    make_full_beta_bernoulli_dv_df,
)
from continuum_swr_replay.analysis.behavior.covariates.qvals_table import (
    prepare_model_values,
)
from continuum_swr_replay.data_loaders.constants import port_columns

NAN = np.nan
LEAVES = [1, 2, 5, 5, 4, 3]
REWARDS = [1, 1, 0, 1, 0, 1]
BELIEFS: list[dict[int, tuple[float, float]]] = [
    {},
    {1: (2, 1)},
    {1: (2, 1), 2: (2, 1)},
    {1: (1.5, 1), 2: (2, 1), 5: (1, 2)},
    {},
    {4: (1, 2)},
]
#: The model's decision value of each patch, chosen freely.
PATCH_VALUES = [(0, 1, 2), (3, 1, 2), (1, 5, 2), (4, 1, 3), (9, 1, 1), (2, 6, 1)]

#: Belief variance of the chosen leaf, before the trial's outcome.
CHOSEN_VARIANCE = [1 / 12, 1 / 12, 1 / 12, 1 / 18, 1 / 12, 1 / 12]
#: Belief mean of the chosen leaf, before the trial's outcome.
CHOSEN_MEAN = [1 / 2, 1 / 2, 1 / 2, 1 / 3, 1 / 2, 1 / 2]
#: Belief mean of the other leaf of the patch the trial starts in, which is the
#: patch of the session's previous choice: leaves 2, 1, 6 and 3.
STAY = [NAN, 1 / 2, 2 / 3, 1 / 2, NAN, 1 / 2]
#: The better of the other two patches' mean belief. On row 3 it is patch 1's.
SWITCH = [NAN, 1 / 2, 1 / 2, (3 / 5 + 2 / 3) / 2, NAN, 1 / 2]
#: Best other patch value minus the starting patch's: 2 - 3, 5 - 1, 4 - 3, 2 - 6.
RELATIVE_DECISION_VALUE = [NAN, -1, 4, 1, NAN, -4]
#: The change of the belief means to the session's next trial. From row 2 to 3
#: leaf 5 falls by 1/6 and leaf 1, in another patch, by 1/15.
UPDATE_ALL = [1 / 6, 1 / 6, 1 / 6 + 1 / 15, NAN, 1 / 6, NAN]
UPDATE_CHOSEN = [1 / 6, 1 / 6, 1 / 6, NAN, 1 / 6, NAN]
UPDATE_OTHER_PATCHES = [0, 0, 1 / 15, NAN, 0, NAN]
UPDATE_SIGNED = [1 / 6, 1 / 6, -1 / 6 - 1 / 15, NAN, -1 / 6, NAN]


def _model_table(session_numbers: tuple[int, int]) -> pd.DataFrame:
    """The six trials in the model's own columns; ``session_numbers`` are the
    two sessions' ``daysessionnum``."""
    rows = []
    for row, (leaf, reward, beliefs) in enumerate(
        zip(LEAVES, REWARDS, BELIEFS, strict=True)
    ):
        session = int(row >= 4)
        trial: dict[str, object] = {
            "nwb_file_name": f"rat2020010{session + 1}_.nwb",
            "epoch": 2,
            "trial_number_by_epoch": row - 4 * session,
            "daynum": session + 1,
            "daysessionnum": session_numbers[session],
            "leaf": leaf,
            "stemchoice": (leaf + 1) // 2,
            "stem": (leaf + 1) // 2,
            "leafchoice": 2 - leaf % 2,
            "reward": reward,
        }
        for i in range(1, 7):
            a, b = beliefs.get(i, (1, 1))
            trial[f"betadist_α{i}"], trial[f"betadist_β{i}"] = float(a), float(b)
            trial[f"betadist_var{i}"] = a * b / ((a + b) ** 2 * (a + b + 1))
            trial[f"Q{i}"] = a / (a + b)
        trial["prev_global_variance"] = sum(
            trial[f"betadist_var{i}"] for i in range(1, 7)
        )
        for stem, value in enumerate(PATCH_VALUES[row], start=1):
            for suffix in ("", "_nobias", "_pre_update_post_bias"):
                trial[f"Qstem{stem}{suffix}"] = float(value)
        rows.append(trial)
    return pd.DataFrame(rows)


def test_the_decision_variables_are_the_hand_computed_values():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=pd.errors.PerformanceWarning)
        out = make_full_beta_bernoulli_dv_df(_model_table((1, 2)))

    expected = {
        "chosen_leaf_var_preoutcome_sess": CHOSEN_VARIANCE,
        "stay_sibling_mu_preoutcome_sess": STAY,
        "best_other_patch_mean_mu_preoutcome_sess": SWITCH,
        "switch_advantage_mu_preoutcome_sess": np.subtract(SWITCH, STAY),
        "switch_advantage_preoutcome_sess_Qstem": RELATIVE_DECISION_VALUE,
        "global_mu_update_abs_postoutcome_sess": UPDATE_ALL,
        "chosen_leaf_mu_update_abs_postoutcome_sess": UPDATE_CHOSEN,
        "chosen_patch_mu_update_abs_postoutcome_sess": UPDATE_CHOSEN,
        "unchosen_patches_mu_update_abs_postoutcome_sess": UPDATE_OTHER_PATCHES,
        "global_mu_update_signed_postoutcome_sess": UPDATE_SIGNED,
    }
    for column, values in expected.items():
        np.testing.assert_allclose(out[column], values, atol=1e-12, err_msg=column)


# The second pair starts the numbers again on the second day.
@pytest.mark.parametrize("session_numbers", [(1, 2), (1, 1)])
def test_the_prepared_covariates_are_the_hand_computed_values(session_numbers):
    """The canonical columns, whether or not the session number repeats: the
    first trial of a day has no previous trial, the last no next one."""
    vals, model_cols = prepare_model_values(_model_table(session_numbers))

    chosen_mean = np.array(CHOSEN_MEAN)
    expected = {
        "chosen_arm": np.array(LEAVES) - 1,
        "reward_belief_mean_chosen_arm_preoutcome": chosen_mean,
        "reward_belief_variance_chosen_arm_preoutcome": CHOSEN_VARIANCE,
        "rpe_postoutcome": REWARDS - chosen_mean,
        "rpe_postoutcome_abs": np.abs(REWARDS - chosen_mean),
        "stay_value_preoutcome": STAY,
        "switch_value_preoutcome": SWITCH,
        "relative_value_switch_minus_stay_preoutcome": np.subtract(SWITCH, STAY),
        "relative_decision_value_switch_minus_stay_preoutcome": RELATIVE_DECISION_VALUE,
        "reward_belief_mean_update_l1_all_ports_postoutcome": UPDATE_ALL,
        "reward_belief_mean_update_chosen_arm_postoutcome_abs": UPDATE_CHOSEN,
        "reward_belief_mean_update_l1_alternative_patches_postoutcome": (
            UPDATE_OTHER_PATCHES
        ),
        "reward_belief_mean_update_sum_all_ports_postoutcome": UPDATE_SIGNED,
    }
    assert set(expected) <= set(model_cols)
    for column, values in expected.items():
        np.testing.assert_allclose(vals[column], values, atol=1e-12, err_msg=column)
    # leaves 1 to 6 are ports 0 to 5
    np.testing.assert_allclose(
        vals.loc[3, port_columns("reward_belief_mean")].to_numpy(dtype=float),
        [3 / 5, 2 / 3, 1 / 2, 1 / 2, 1 / 3, 1 / 2],
    )
