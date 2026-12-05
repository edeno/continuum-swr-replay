"""The visit covariates of the rate series, on hand-made sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models.covariate_timing import (
    assert_predictor_timing,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    SERIES_COLUMNS,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    TRIAL,
    UNCERTAINTY,
    VALUE,
    VISIT_COVARIATES,
    attach_visit_covariates,
    check_in_visit_timing,
    missing_counts,
    scale_reference,
    visit_covariates,
    visits_since_patch_entry,
)

SESSION = {"animal": "rat", "session_date": "20200101", "epoch": "02_r1"}
#: Wells of the eight visits: patch 1, 1, 1, then 2, 2, 2, then 3, 3.
PORTS = (0, 1, 0, 2, 3, 2, 4, 5)


def _experiences(ports=PORTS) -> pd.DataFrame:
    """Valid port experiences: visit k from 10 k to 10 k + 5 s, rewarded on
    even k (pump 1 s after arrival)."""
    n = len(ports)
    arrival = 10.0 * np.arange(n)
    rewarded = np.arange(n) % 2 == 0
    return pd.DataFrame(
        {
            "experience_id": np.arange(n),
            "movement_trial_number": pd.array([pd.NA, *range(1, n)], dtype="Int64"),
            "is_initial_experience": np.arange(n) == 0,
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": list(ports),
            "patch": [{0: 1, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3}[p] for p in ports],
            "arrival_time": arrival,
            "departure_time": arrival + 5.0,
            "reward_on_time": np.where(rewarded, arrival + 1.0, np.nan),
            "outcome_known_time": arrival + 1.0,
            "is_reward": rewarded,
        }
    )


def _bins(visits=(0, 1, 2, 3, 4, 5, 7)) -> pd.DataFrame:
    """Two in-visit bins per visit (stop id 100 k), and one bin outside every
    visit; visit 3 also has a second stop (id 301); visit 6 has no bin."""
    rows = []
    for k in visits:
        for j in range(2):
            rows.append(
                {"stop_id": 100 * k, "well_visit_id": k, "bin_start_s": 10 * k + j}
            )
    rows.append({"stop_id": 301, "well_visit_id": 3, "bin_start_s": 33.0})
    rows.append({"stop_id": 999, "well_visit_id": pd.NA, "bin_start_s": 8.0})
    bins = pd.DataFrame(rows).assign(**SESSION)
    bins["well_visit_id"] = bins["well_visit_id"].astype("Int64")
    return bins


def _qvals() -> pd.DataFrame:
    """One qvals row per stop: stop 100 k is trial k at well PORTS[k]; visit 5
    (stop 500) has no row; stop 301 (in visit 3) maps to trial 4, at another
    well; the rule changes at trial 4."""
    rows = []
    for k, port in enumerate(PORTS):
        if k == 5:
            continue
        rows.append(
            {
                "stop_id": 100 * k,
                "trial_number_by_epoch": k,
                "chosen_arm": port,
                VALUE: 0.1 * k,
                UNCERTAINTY: 0.01 * k,
                SINCE_RULE_CHANGE: k if k < 4 else k - 4,
                "outcome_known_time": 10.0 * k + 1.0,
                "rpe_postoutcome": 0.5,
                "trial_reward": int(k % 2 == 0),
            }
        )
    trial4 = dict(rows[4])
    rows.append(trial4 | {"stop_id": 301})
    return pd.DataFrame(rows)


def test_visits_since_patch_entry_by_hand():
    patch = np.array([1, 1, 1, 2, 2, 2, 3, 3, 1])
    np.testing.assert_array_equal(
        visits_since_patch_entry(patch), [0, 1, 2, 0, 1, 2, 0, 1, 0]
    )


def test_one_row_per_analyzed_visit_and_none_dropped():
    out = visit_covariates(_bins(), _experiences(), _qvals())
    # Every visit with an in-visit bin, once; visit 6 has no bin.
    assert out["well_visit_id"].tolist() == [0, 1, 2, 3, 4, 5, 7]
    assert not out.duplicated(
        ["animal", "session_date", "epoch", "well_visit_id"]
    ).any()
    assert out.attrs["counts"]["n_visits"] == 7
    assert TRIAL not in out  # made by visit_rate.outcome_columns
    np.testing.assert_array_equal(
        out["analyzed_visits_to_session_end"], range(6, -1, -1)
    )
    # The count since the patch entry counts visit 6 too (no bin of its own).
    np.testing.assert_array_equal(out[SINCE_PATCH_SWITCH], [0, 1, 2, 0, 1, 2, 1])


def test_a_visit_without_a_qvals_row_is_kept_and_counted():
    out = visit_covariates(_bins(), _experiences(), _qvals()).set_index("well_visit_id")
    assert out.loc[5, [VALUE, UNCERTAINTY, SINCE_RULE_CHANGE]].isna().all()
    assert np.isnan(out.loc[5, AFTER_RULE_CHANGE])
    assert out.loc[5, "qvals_missing_reason"] == "no_qvals_stop_elsewhere"
    assert out.loc[5, SINCE_PATCH_SWITCH] == 2  # not from qvals
    counts = out.attrs["counts"]
    assert counts["qvals_missing_by_reason"] == {"no_qvals_stop_elsewhere": 1}
    assert counts["missing_by_covariate"][VALUE] == 1
    assert counts["missing_by_covariate"][SINCE_PATCH_SWITCH] == 0


def test_the_last_analyzed_visit_without_a_qvals_row_is_named():
    q = _qvals()
    q = q[q["stop_id"] != 700]
    out = visit_covariates(_bins(), _experiences(), q).set_index("well_visit_id")
    assert out.loc[7, "qvals_missing_reason"] == "session_final_visit"
    assert out.loc[7, "analyzed_visits_to_session_end"] == 0
    assert out.loc[5, "qvals_missing_reason"] == "no_qvals_stop_elsewhere"


def test_a_reward_that_disagrees_with_qvals_is_counted():
    q = _qvals()
    q.loc[q["stop_id"] == 200, "trial_reward"] = 0
    out = visit_covariates(_bins(), _experiences(), q)
    assert out.attrs["counts"]["n_reward_disagrees_with_qvals"] == 1
    assert (
        visit_covariates(_bins(), _experiences(), _qvals()).attrs["counts"][
            "n_reward_disagrees_with_qvals"
        ]
        == 0
    )


def test_the_trial_at_the_visited_well_is_read():
    """Visit 3's second stop maps to trial 4 (another well): trial 3 is read."""
    out = visit_covariates(_bins(), _experiences(), _qvals()).set_index("well_visit_id")
    assert out.loc[3, "trial_number_by_epoch"] == 3
    assert out.loc[3, VALUE] == pytest.approx(0.3)
    assert out.attrs["counts"]["n_visits_with_stops_of_two_trials"] == 1


def test_a_visit_whose_only_trial_is_at_another_well_is_missing():
    q = _qvals()
    q.loc[q["stop_id"] == 100, "chosen_arm"] = 5
    out = visit_covariates(_bins(), _experiences(), q).set_index("well_visit_id")
    assert np.isnan(out.loc[1, VALUE])
    assert out.loc[1, "qvals_missing_reason"] == "no_trial_at_the_well"


def test_two_trials_at_the_visited_well_are_missing():
    q = _qvals()
    q.loc[q["stop_id"] == 301, ["chosen_arm", "trial_number_by_epoch"]] = [2, 9]
    out = visit_covariates(_bins(), _experiences(), q).set_index("well_visit_id")
    assert np.isnan(out.loc[3, VALUE])
    assert out.loc[3, "qvals_missing_reason"] == "two_trials_at_the_well"


def test_trials_since_the_rule_change_and_the_first_block():
    out = visit_covariates(_bins(), _experiences(), _qvals())
    np.testing.assert_array_equal(out[SINCE_RULE_CHANGE], [0, 1, 2, 3, 0, np.nan, 3])
    # The first real change is at trial 4: the visits before it are 0.
    np.testing.assert_array_equal(out[AFTER_RULE_CHANGE], [0, 0, 0, 0, 1, np.nan, 1])


def test_the_first_block_counts_from_the_models_first_trial():
    """Where the model's trials start at 2, the first block's count starts
    there too: it equals the trial number, so it is before any change."""
    q = _qvals()
    q["trial_number_by_epoch"] += 2
    q.loc[q["trial_number_by_epoch"] < 6, SINCE_RULE_CHANGE] += 2
    out = visit_covariates(_bins(), _experiences(), q)
    np.testing.assert_array_equal(out[AFTER_RULE_CHANGE], [0, 0, 0, 0, 1, np.nan, 1])


def test_the_first_patch_switch_flag():
    out = visit_covariates(_bins(), _experiences(), _qvals())
    np.testing.assert_array_equal(out[AFTER_PATCH_SWITCH], [0, 0, 0, 1, 1, 1, 1])


def test_a_stop_id_twice_in_qvals_is_refused():
    q = pd.concat([_qvals(), _qvals().iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="stop_id"):
        visit_covariates(_bins(), _experiences(), q)


def test_a_trial_with_two_values_is_refused():
    """Two stops of visit 3 in trial 3 with different values."""
    bins = pd.concat(
        [_bins(), _bins().iloc[[6]].assign(stop_id=302)], ignore_index=True
    )
    q = _qvals()
    q = pd.concat(
        [q, q[q["stop_id"] == 300].assign(stop_id=302, **{VALUE: 0.99})],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="differ"):
        visit_covariates(bins, _experiences(), q)


def test_bins_of_two_sessions_are_refused():
    bins = _bins()
    bins.loc[0, "epoch"] = "04_r2"
    with pytest.raises(ValueError, match="one epoch at a time"):
        visit_covariates(bins, _experiences(), _qvals())


def test_attach_is_one_to_one_and_drops_no_bin():
    bins = _bins()
    covariates = visit_covariates(bins, _experiences(), _qvals())
    in_visit = bins[bins["well_visit_id"].notna()].reset_index(drop=True)
    out = attach_visit_covariates(in_visit, covariates)
    assert len(out) == len(in_visit)
    pd.testing.assert_frame_equal(out[in_visit.columns], in_visit)
    first = out.groupby("well_visit_id")[list(VISIT_COVARIATES)].nunique(dropna=False)
    assert (first <= 1).all().all()  # constant over the bins of a visit
    np.testing.assert_allclose(out.loc[out["well_visit_id"] == 3, VALUE], 0.3)


def test_attach_refuses_a_bin_without_its_visit_row():
    bins = _bins()
    covariates = visit_covariates(bins, _experiences(), _qvals())
    in_visit = bins[bins["well_visit_id"].notna()].reset_index(drop=True)
    with pytest.raises(ValueError, match="no covariate row"):
        attach_visit_covariates(in_visit, covariates[covariates["well_visit_id"] != 4])
    with pytest.raises(ValueError, match="in-visit"):
        attach_visit_covariates(bins, covariates)
    twice = pd.concat([covariates, covariates.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="one row per visit"):
        attach_visit_covariates(in_visit, twice)


def test_missing_counts_by_covariate_and_animal():
    a = visit_covariates(_bins(), _experiences(), _qvals())
    b = a.assign(animal="other")
    b[VALUE] = np.nan
    table = missing_counts(pd.concat([a, b], ignore_index=True))
    assert table.loc["rat", VALUE] == 1
    assert table.loc["other", VALUE] == 7
    assert table.loc["rat", "n_visits"] == 7
    assert table.loc["all", VALUE] == 8


def test_the_scale_reference_is_the_pooled_rule():
    visits = visit_covariates(_bins(), _experiences(), _qvals())
    reference = scale_reference(visits)
    for column in VISIT_COVARIATES:
        values = visits[column].dropna()
        assert reference[column]["mean"] == pytest.approx(values.mean())
        assert reference[column]["std"] == pytest.approx(values.std(ddof=0))
        assert reference[column]["support"] == "analyzed_well_visits"
        assert reference[column]["n_reference_rows"] == len(values)
    assert not any(c.endswith("_z") for c in visits)


def test_series_names_map_to_the_columns():
    assert SERIES_COLUMNS == {
        "value": VALUE,
        "uncert": UNCERTAINTY,
        "trial": TRIAL,
        "since_rule_change": SINCE_RULE_CHANGE,
        "since_patch_switch": SINCE_PATCH_SWITCH,
    }


def test_timing_accepts_the_covariates_and_the_outcome_product_in_a_visit():
    check_in_visit_timing(
        [*VISIT_COVARIATES, TRIAL, f"reward_this_visit:{VALUE}", "reward_this_visit"]
    )


def test_timing_refuses_a_post_outcome_column_on_a_bin_before_the_outcome():
    with pytest.raises(ValueError, match="post-outcome"):
        check_in_visit_timing(["rpe_postoutcome"])
    with pytest.raises(ValueError, match="post-outcome"):
        check_in_visit_timing(["reward_this_visit:rpe_postoutcome"])


def test_without_the_choice_gate_the_chosen_well_values_stay_refused():
    """Outside a visit the destination is not known yet: the default gate keeps
    refusing the values of the chosen well."""
    for column in (VALUE, UNCERTAINTY, SINCE_PATCH_SWITCH):
        with pytest.raises(ValueError, match="after the choice"):
            assert_predictor_timing([column])
    assert_predictor_timing([TRIAL, SINCE_RULE_CHANGE])
