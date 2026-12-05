"""Tests for the model-free behavioral-uncertainty covariates.

Hand-computed truth on tiny synthetic per-session stop frames; checks the
omission streak, the no-leakage rolling switch rate, the win-stay/lose-shift
truth table, the leaky-Q pre-update margin recurrence, and that the helper does
not mutate its input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.behavior.covariates import (
    CANONICAL_SWITCH_WINDOW,
    add_uncertainty_covariates,
    canonical_port_value_history,
    canonical_trial_switch_history,
)


def _frame(rows: list[dict]) -> pd.DataFrame:
    base = {"animal": "a", "session_date": 1, "epoch": "02_r1"}
    out = []
    for i, r in enumerate(rows):
        rec = {**base, "stop_idx": i}
        rec.update(r)
        out.append(rec)
    df = pd.DataFrame(out)
    # default the columns the helper reads if a test omits them
    for col in (
        "is_stay",
        "is_rewarded_outcome",
        "completed_trial_reward",
        "occupancy_well_arm",
    ):
        if col not in df:
            df[col] = 0.0
    if "completed_trial_id" not in df:
        df["completed_trial_id"] = pd.array(range(len(df)), dtype="Int64")
    else:
        df["completed_trial_id"] = pd.array(df["completed_trial_id"], dtype="Int64")
    if "completed_trial_arm" not in df:
        df["completed_trial_arm"] = df["occupancy_well_arm"]
    has_completed = df["completed_trial_id"].notna()
    if "patch_switch_fraction_last5_completed_trips" not in df:
        df["patch_switch_fraction_last5_completed_trips"] = np.where(
            has_completed, 0.0, np.nan
        )
    if "leaky_q_value_diff" not in df:
        df["leaky_q_value_diff"] = np.where(has_completed, 0.0, np.nan)
    for j in range(1, 11):
        if f"known_reward_outcome_lag_{j}" not in df:
            df[f"known_reward_outcome_lag_{j}"] = np.nan
    # Real stop-table frames carry an explicit regenerated completed-trial ID.
    # Most tests do not exercise switch history, so use a valid neutral default.
    if "prev_arm" not in df:
        df["prev_arm"] = np.arange(len(df), dtype=float)
    if "did_last_completed_trip_switch_patch" not in df:
        df["did_last_completed_trip_switch_patch"] = 0.0
    return df


def test_omission_streak():
    df = _frame(
        [
            {
                "known_reward_outcome_lag_1": 0.0,
                "known_reward_outcome_lag_2": 0.0,
                "known_reward_outcome_lag_3": 1.0,
            },  # 2
            {
                "known_reward_outcome_lag_1": 1.0,
                "known_reward_outcome_lag_2": 0.0,
                "known_reward_outcome_lag_3": 0.0,
            },  # 0
            {
                "known_reward_outcome_lag_1": 0.0,
                "known_reward_outcome_lag_2": np.nan,
                "known_reward_outcome_lag_3": np.nan,
            },  # 1
            {
                "known_reward_outcome_lag_1": 0.0,
                "known_reward_outcome_lag_2": 0.0,
                "known_reward_outcome_lag_3": 0.0,
            },  # 3
        ]
    )
    out = add_uncertainty_covariates(df)
    assert list(out["omission_streak"]) == [2, 0, 1, 3]


def test_omission_streak_requires_exact_contiguous_binary_lag_schema():
    missing = _frame([{}]).drop(columns=["known_reward_outcome_lag_4"])
    with pytest.raises(KeyError, match="exact contiguous"):
        add_uncertainty_covariates(missing)

    unexpected = _frame([{}]).assign(known_reward_outcome_lag_11=0.0)
    with pytest.raises(KeyError, match="unexpected"):
        add_uncertainty_covariates(unexpected)

    nonbinary = _frame([{"known_reward_outcome_lag_4": 2.0}])
    with pytest.raises(ValueError, match="binary"):
        add_uncertainty_covariates(nonbinary)


def test_omission_streak_schema_does_not_depend_on_dataframe_column_order():
    frame = _frame(
        [{"known_reward_outcome_lag_1": 0.0, "known_reward_outcome_lag_2": 1.0}]
    )
    reordered = frame[list(reversed(frame.columns))]

    out = add_uncertainty_covariates(reordered)

    assert out["omission_streak"].iloc[0] == 1.0


def test_recent_switch_rate_no_leakage():
    # The completed trip's switch status is already past context at each stop.
    df = _frame(
        [
            {
                "did_last_completed_trip_switch_patch": 0.0,
                "patch_switch_fraction_last5_completed_trips": 0.0,
                "is_stay": 1.0,
            },
            {
                "did_last_completed_trip_switch_patch": 1.0,
                "patch_switch_fraction_last5_completed_trips": 0.5,
                "is_stay": 0.0,
            },
            {
                "did_last_completed_trip_switch_patch": 1.0,
                "patch_switch_fraction_last5_completed_trips": 2 / 3,
                "is_stay": 0.0,
            },
            {
                "did_last_completed_trip_switch_patch": 0.0,
                "patch_switch_fraction_last5_completed_trips": 0.5,
                "is_stay": 1.0,
            },
        ]
    )
    out = add_uncertainty_covariates(df, switch_window=5).sort_values("stop_idx")
    rates = out["patch_switch_fraction_last5_completed_trips"].to_numpy()
    assert rates[0] == pytest.approx(0.0)
    assert rates[1] == pytest.approx(0.5)
    assert rates[2] == pytest.approx(2 / 3)
    assert rates[3] == pytest.approx(0.5)


def test_recent_switch_rate_is_computed_once_per_completed_visit():
    """Repeated bouts cannot expose or over-count a visit's future choice."""
    df = _frame(
        [
            # Six rows shaped like real stop-table bouts: ``prev_arm`` and
            # ``is_after_switch`` stay fixed until another trip completes.
            # ``is_stay`` is the eventual *outbound* choice and is future
            # information throughout each two-bout visit.
            {
                "completed_trial_id": 0,
                "prev_arm": 3.0,
                "did_last_completed_trip_switch_patch": 0.0,
                "patch_switch_fraction_last5_completed_trips": 0.0,
                "is_stay": 0.0,
            },
            {
                "completed_trial_id": 0,
                "prev_arm": 3.0,
                "did_last_completed_trip_switch_patch": 0.0,
                "patch_switch_fraction_last5_completed_trips": 0.0,
                "is_stay": 0.0,
            },
            {
                "completed_trial_id": 1,
                "prev_arm": 2.0,
                "did_last_completed_trip_switch_patch": 1.0,
                "patch_switch_fraction_last5_completed_trips": 0.5,
                "is_stay": 1.0,
            },
            {
                "completed_trial_id": 1,
                "prev_arm": 2.0,
                "did_last_completed_trip_switch_patch": 1.0,
                "patch_switch_fraction_last5_completed_trips": 0.5,
                "is_stay": 1.0,
            },
            {
                "completed_trial_id": 2,
                "prev_arm": 0.0,
                "did_last_completed_trip_switch_patch": 0.0,
                "patch_switch_fraction_last5_completed_trips": 1 / 3,
                "is_stay": 0.0,
            },
            {
                "completed_trial_id": 2,
                "prev_arm": 0.0,
                "did_last_completed_trip_switch_patch": 0.0,
                "patch_switch_fraction_last5_completed_trips": 1 / 3,
                "is_stay": 0.0,
            },
        ]
    )

    out = add_uncertainty_covariates(df, switch_window=5)

    np.testing.assert_allclose(
        out["patch_switch_fraction_last5_completed_trips"].to_numpy(),
        np.array([0.0, 0.0, 0.5, 0.5, 1 / 3, 1 / 3]),
        equal_nan=True,
    )


def test_recent_switch_rate_ignores_eventual_choice_within_visit():
    """Changing a not-yet-completed choice cannot change same-visit history."""
    df = _frame(
        [
            {
                "completed_trial_id": 0,
                "prev_arm": 3.0,
                "did_last_completed_trip_switch_patch": 0.0,
                "is_stay": 0.0,
            },
            {
                "completed_trial_id": 0,
                "prev_arm": 3.0,
                "did_last_completed_trip_switch_patch": 0.0,
                "is_stay": 0.0,
            },
            {
                "completed_trial_id": 1,
                "prev_arm": 2.0,
                "did_last_completed_trip_switch_patch": 1.0,
                "is_stay": 1.0,
            },
            {
                "completed_trial_id": 1,
                "prev_arm": 2.0,
                "did_last_completed_trip_switch_patch": 1.0,
                "is_stay": 1.0,
            },
        ]
    )
    changed_future = df.copy()
    changed_future.loc[changed_future["prev_arm"] == 3.0, "is_stay"] = 1.0

    original = add_uncertainty_covariates(df)[
        "patch_switch_fraction_last5_completed_trips"
    ]
    changed = add_uncertainty_covariates(changed_future)[
        "patch_switch_fraction_last5_completed_trips"
    ]

    np.testing.assert_allclose(original, changed, equal_nan=True)


def test_recent_switch_rate_leaves_only_true_carry_in_rows_unknown():
    df = _frame(
        [
            {
                "completed_trial_id": pd.NA,
                "completed_trial_arm": np.nan,
                "is_rewarded_outcome": np.nan,
                "completed_trial_reward": np.nan,
                "did_last_completed_trip_switch_patch": np.nan,
            },
            {
                "completed_trial_id": 0,
                "completed_trial_arm": 2.0,
                "is_rewarded_outcome": 1.0,
                "completed_trial_reward": 1.0,
                "did_last_completed_trip_switch_patch": 1.0,
                "patch_switch_fraction_last5_completed_trips": 1.0,
            },
            {
                "completed_trial_id": 0,
                "completed_trial_arm": 2.0,
                "is_rewarded_outcome": 1.0,
                "completed_trial_reward": 1.0,
                "did_last_completed_trip_switch_patch": 1.0,
                "patch_switch_fraction_last5_completed_trips": 1.0,
            },
        ]
    )

    rates = add_uncertainty_covariates(df)[
        "patch_switch_fraction_last5_completed_trips"
    ].to_numpy()

    np.testing.assert_allclose(rates, [np.nan, 1.0, 1.0], equal_nan=True)


@pytest.mark.parametrize(
    ("column", "replacement"),
    [
        ("completed_trial_arm", 2.0),
        ("is_rewarded_outcome", 0.0),
        ("did_last_completed_trip_switch_patch", 1.0),
        ("patch_switch_fraction_last5_completed_trips", 1.0),
        ("leaky_q_value_diff", 1.0),
    ],
)
def test_completed_trial_context_must_be_constant_within_id(column, replacement):
    rows = [
        {
            "completed_trial_id": 0,
            "completed_trial_arm": 1.0,
            "is_rewarded_outcome": 1.0,
            "did_last_completed_trip_switch_patch": 0.0,
        },
        {
            "completed_trial_id": 0,
            "completed_trial_arm": 1.0,
            "is_rewarded_outcome": 1.0,
            "did_last_completed_trip_switch_patch": 0.0,
        },
    ]
    rows[1][column] = replacement

    with pytest.raises(ValueError, match=column):
        add_uncertainty_covariates(_frame(rows))


def test_completed_trial_outcome_can_transition_once_from_unknown_to_known():
    frame = _frame(
        [
            {"completed_trial_id": 0, "is_rewarded_outcome": np.nan},
            {"completed_trial_id": 0, "is_rewarded_outcome": 1.0},
        ]
    )

    out = add_uncertainty_covariates(frame)

    assert len(out) == 2


def test_completed_trial_outcome_availability_cannot_regress():
    frame = _frame(
        [
            {"completed_trial_id": 0, "is_rewarded_outcome": 1.0},
            {"completed_trial_id": 0, "is_rewarded_outcome": np.nan},
        ]
    )
    with pytest.raises(ValueError, match="is_rewarded_outcome"):
        add_uncertainty_covariates(frame)


def test_completed_trial_id_gaps_are_valid_but_order_must_be_nondecreasing():
    gap = _frame(
        [
            {
                "completed_trial_id": 0,
                "patch_switch_fraction_last5_completed_trips": 0.0,
            },
            {
                "completed_trial_id": 2,
                "patch_switch_fraction_last5_completed_trips": 2 / 3,
            },
        ]
    )
    out = add_uncertainty_covariates(gap)
    np.testing.assert_allclose(
        out["patch_switch_fraction_last5_completed_trips"], [0.0, 2 / 3]
    )

    reversed_ids = _frame(
        [
            {"completed_trial_id": 1},
            {"completed_trial_id": 0},
        ]
    )
    with pytest.raises(ValueError, match="nondecreasing"):
        add_uncertainty_covariates(reversed_ids)


def test_carry_in_rows_must_precede_observed_completed_trial_ids():
    df = _frame(
        [
            {"completed_trial_id": 0},
            {"completed_trial_id": pd.NA},
        ]
    )
    with pytest.raises(ValueError, match="carry-in"):
        add_uncertainty_covariates(df)


def test_completed_trial_ids_must_be_nonnegative():
    with pytest.raises(ValueError, match="nonnegative"):
        add_uncertainty_covariates(_frame([{"completed_trial_id": -1}]))


@pytest.mark.parametrize(
    "column", ["patch_switch_fraction_last5_completed_trips", "leaky_q_value_diff"]
)
@pytest.mark.parametrize("bad_value", [-0.1, 1.1, np.nan, np.inf])
def test_canonical_history_covariates_must_be_finite_probabilities(column, bad_value):
    df = _frame([{column: bad_value}])
    with pytest.raises(ValueError, match=column):
        add_uncertainty_covariates(df)


def test_wsls_deviation_truth_table():
    df = _frame(
        [
            {"completed_trial_reward": 1.0, "is_stay": 1.0},  # win-stay   -> 0
            {"completed_trial_reward": 0.0, "is_stay": 0.0},  # lose-shift -> 0
            {"completed_trial_reward": 1.0, "is_stay": 0.0},  # win-shift  -> 1
            {"completed_trial_reward": 0.0, "is_stay": 1.0},  # lose-stay  -> 1
        ]
    )
    out = add_uncertainty_covariates(df)
    assert list(out["wsls_deviation"]) == [0.0, 0.0, 1.0, 1.0]


def test_wsls_deviation_survives_the_bout_start_outcome_gate():
    """The covariate must be defined where win-stay/lose-shift means something.

    An at-well bout begins at arrival, before the trip's outcome exists, so
    the gated ``is_rewarded_outcome`` is missing on every at-well stop.
    Reading the realized outcome instead keeps the covariate
    defined; reading the gated flags would make it NaN throughout.
    """
    df = _frame(
        [
            {"completed_trial_reward": 1.0, "is_stay": 1.0},
            {"completed_trial_reward": 0.0, "is_stay": 1.0},
        ]
    )
    # Exactly the state of a regenerated at-well stop: outcome not yet known
    # at the frozen context time.
    df["is_rewarded_outcome"] = np.nan

    out = add_uncertainty_covariates(df)

    assert out["wsls_deviation"].notna().all()
    assert list(out["wsls_deviation"]) == [0.0, 1.0]


def test_wsls_deviation_no_prior_is_nan():
    # No completed trip yet (e.g. first stop of a session) -> NaN, not 1.0,
    # so the row drops at fit time instead of counting as a deviation.
    df = _frame(
        [
            {
                "completed_trial_id": pd.NA,
                "completed_trial_arm": np.nan,
                "completed_trial_reward": np.nan,
                "is_rewarded_outcome": np.nan,
                "did_last_completed_trip_switch_patch": np.nan,
                "is_stay": 1.0,
            },
            {
                "completed_trial_id": 0,
                "completed_trial_arm": 2.0,
                "is_rewarded_outcome": 1.0,
                "completed_trial_reward": 1.0,
                "did_last_completed_trip_switch_patch": 0.0,
                "is_stay": 1.0,
            },  # win-stay -> 0
        ]
    )
    out = add_uncertainty_covariates(df).sort_values("stop_idx")
    vals = out["wsls_deviation"].to_numpy()
    assert np.isnan(vals[0])
    assert vals[1] == 0.0


def test_missing_final_completed_reward_is_rejected():
    df = _frame(
        [
            {
                "completed_trial_id": 0,
                "completed_trial_arm": 1.0,
                "completed_trial_reward": 1.0,
                "is_stay": 1.0,
            },
            {
                "completed_trial_id": 1,
                "completed_trial_arm": 2.0,
                "completed_trial_reward": np.nan,
                "is_rewarded_outcome": np.nan,
                "is_stay": 0.0,
            },
        ]
    )

    with pytest.raises(ValueError, match="completed_trial_reward must be finite"):
        add_uncertainty_covariates(df)


@pytest.mark.parametrize(
    "column,bad",
    [
        ("completed_trial_reward", 2.0),
        ("completed_trial_reward", -1.0),
        ("is_stay", 2.0),
        ("is_stay", 0.5),
    ],
)
def test_wsls_consumed_columns_must_be_binary(column, bad):
    df = _frame([{column: bad}])
    with pytest.raises(ValueError, match=column):
        add_uncertainty_covariates(df)


def test_add_uncertainty_preserves_canonical_leaky_q_margin():
    df = _frame(
        [
            {
                "completed_trial_id": 0,
                "completed_trial_arm": 0.0,
                "is_rewarded_outcome": 1.0,
                "leaky_q_value_diff": 0.0,
            },
            {
                "completed_trial_id": 1,
                "completed_trial_arm": 0.0,
                "is_rewarded_outcome": 1.0,
                "leaky_q_value_diff": 0.15,
            },
            {
                "completed_trial_id": 2,
                "completed_trial_arm": 1.0,
                "is_rewarded_outcome": 0.0,
                "leaky_q_value_diff": 0.255,
            },
        ]
    )
    out = add_uncertainty_covariates(df).sort_values("stop_idx")
    np.testing.assert_allclose(out["leaky_q_value_diff"], [0.0, 0.15, 0.255])


def test_leaky_q_value_diff_recurrence():
    experiences = pd.DataFrame(
        {
            "experience_id": [0, 1, 2],
            "movement_trial_number": pd.array([pd.NA, 1, 2], dtype="Int64"),
            "is_initial_experience": [True, False, False],
            "is_boundary_derived": [False, False, False],
            "outcome_observed": [True, True, True],
            "port": [0, 0, 1],
            "patch": [1, 1, 1],
            "arrival_time": [0.0, 2.0, 4.0],
            "departure_time": [1.5, 3.5, 5.5],
            "reward_on_time": [1.0, 3.0, np.nan],
            "outcome_known_time": [1.0, 3.0, 5.0],
            "is_reward": [1, 1, 0],
        }
    )
    # alpha=.3: Q0 .5→.65→.755, with every margin evaluated pre-update.
    np.testing.assert_allclose(
        canonical_port_value_history(experiences), [0.0, 0.15, 0.255]
    )


def test_switch_rate_window_truncates_at_the_canonical_length():
    """Pin ``CANONICAL_SWITCH_WINDOW`` itself, not just the rolling mean.

    With ``min_periods=1`` a three-trial sequence gives the same answer
    for every window >= 3, so it cannot distinguish 5 from 4 or 10.
    Seven switch outcomes can: the trailing mean is 3/5 only at width 5
    (4/6 at 6, 2/4 at 4).
    """
    switch_rate = canonical_trial_switch_history(
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]),
    )
    assert CANONICAL_SWITCH_WINDOW == 5
    assert switch_rate[-1] == pytest.approx(3 / 5)


def test_canonical_leaky_q_is_broadcast_once_per_explicit_completed_trial():
    df = _frame(
        [
            {
                "completed_trial_id": 0,
                "completed_trial_arm": 0.0,
                "occupancy_well_arm": np.nan,
                "is_rewarded_outcome": 1.0,
                "leaky_q_value_diff": 0.0,
            },
            {
                "completed_trial_id": 0,
                "completed_trial_arm": 0.0,
                "occupancy_well_arm": 4.0,
                "is_rewarded_outcome": 1.0,
                "leaky_q_value_diff": 0.0,
            },
            {
                "completed_trial_id": 1,
                "completed_trial_arm": 0.0,
                "occupancy_well_arm": 3.0,
                "is_rewarded_outcome": 1.0,
                "leaky_q_value_diff": 0.15,
            },
            {
                "completed_trial_id": 1,
                "completed_trial_arm": 0.0,
                "occupancy_well_arm": np.nan,
                "is_rewarded_outcome": 1.0,
                "leaky_q_value_diff": 0.15,
            },
            {
                "completed_trial_id": 2,
                "completed_trial_arm": 1.0,
                "occupancy_well_arm": 5.0,
                "is_rewarded_outcome": 0.0,
                "leaky_q_value_diff": 0.255,
            },
        ]
    )

    margins = add_uncertainty_covariates(df)["leaky_q_value_diff"].to_numpy()

    np.testing.assert_allclose(margins, [0.0, 0.0, 0.15, 0.15, 0.255])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"switch_window": 3}, "full trials table"),
        ({"q_alpha": 0.5}, "full trials table"),
    ],
)
def test_noncanonical_history_parameters_require_full_trials(kwargs, match):
    with pytest.raises(ValueError, match=match):
        add_uncertainty_covariates(_frame([{}]), **kwargs)


def test_missing_canonical_history_columns_requires_regeneration():
    df = _frame([{}]).drop(columns=["patch_switch_fraction_last5_completed_trips"])
    with pytest.raises(ValueError, match=r"stop_table \(regenerate it\) lacks"):
        add_uncertainty_covariates(df)


def test_empty_legacy_table_still_requires_canonical_schema():
    legacy = pd.DataFrame(columns=["animal", "session_date", "epoch", "stop_idx"])
    with pytest.raises(ValueError, match=r"stop_table \(regenerate it\) lacks"):
        add_uncertainty_covariates(legacy)


def test_no_mutation():
    df = _frame(
        [
            {"occupancy_well_arm": 0.0, "is_rewarded_outcome": 1.0, "is_stay": 1.0},
            {"occupancy_well_arm": 1.0, "is_rewarded_outcome": 0.0, "is_stay": 0.0},
        ]
    )
    before = df.copy(deep=True)
    out = add_uncertainty_covariates(df)
    pd.testing.assert_frame_equal(df, before)  # input unchanged
    assert out.index.equals(df.index)
    assert len(out) == len(df)
    for col in (
        "omission_streak",
        "patch_switch_fraction_last5_completed_trips",
        "wsls_deviation",
        "leaky_q_value_diff",
    ):
        assert col in out.columns


def test_visit_context_is_validated_per_session_not_pooled():
    """Each session's completed-trial sequence restarts independently.

    Two epochs of the same animal/session_date each number their completed trials
    from zero. Validating the pooled frame would see the second epoch's
    IDs step backward and reject an ordinary stop table, so the session
    grouping is load-bearing rather than incidental.
    """
    rows = [
        {
            "occupancy_well_arm": 0.0,
            "completed_trial_id": 0,
            "patch_switch_fraction_last5_completed_trips": 0.0,
        },
        {
            "occupancy_well_arm": 1.0,
            "completed_trial_id": 1,
            "patch_switch_fraction_last5_completed_trips": 0.5,
        },
    ]
    first = _frame(rows)
    second = _frame(rows)
    second["epoch"] = "04_r2"
    pooled = pd.concat([first, second], ignore_index=True)

    out = add_uncertainty_covariates(pooled)

    assert len(out) == len(pooled)
    # Both epochs keep their own history, unshifted by the other's.
    for epoch in ("02_r1", "04_r2"):
        got = out.loc[
            out["epoch"] == epoch, "patch_switch_fraction_last5_completed_trips"
        ].tolist()
        assert got == [0.0, 0.5], epoch
