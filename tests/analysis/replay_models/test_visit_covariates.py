"""The visit covariates of the rate series, on hand-made sessions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.covariate_timing import (
    assert_predictor_timing,
)
from continuum_swr_replay.analysis.replay_models.visit_covariates import (
    AFTER_PATCH_SWITCH,
    AFTER_RULE_CHANGE,
    BEFORE_PATCH_SWITCH,
    PORT_BELIEFS,
    PORT_VARIANCES,
    RELATIVE_VALUE,
    SERIES_COLUMNS,
    SINCE_PATCH_SWITCH,
    SINCE_RULE_CHANGE,
    SINCE_WELL_VISIT,
    TRIAL,
    UNCERTAINTY,
    UNTIL_PATCH_SWITCH,
    VALUE,
    VISIT_COVARIATES,
    VISITED_BEFORE,
    attach_port_beliefs,
    attach_visit_covariates,
    next_choice_relative_value,
    trials_since_previous_visit,
    visit_covariates,
    visits_since_patch_entry,
    visits_until_patch_switch,
)
from tests.support._content_series_tables import synthetic_sessions

SESSION = {"animal": "rat", "session_date": "20200101", "epoch": "02_r1"}
#: Wells of the eight visits: patch 1, 1, 1, then 2, 2, 2, then 3, 3.
PORTS = (0, 1, 0, 2, 3, 2, 4, 5)
#: Each well's belief mean at trial k is this plus 0.01 k.
BELIEFS = (0.2, 0.4, 0.9, 0.35, 0.8, 0.3)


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
                **{c: b + 0.01 * k for c, b in zip(PORT_BELIEFS, BELIEFS, strict=True)},
                **{c: 0.001 * (w + k) for w, c in enumerate(PORT_VARIANCES)},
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


def test_visits_until_patch_switch_by_hand():
    patch = np.array([1, 1, 1, 2, 2, 2, 3, 3, 1])
    np.testing.assert_array_equal(
        visits_until_patch_switch(patch), [2, 1, 0, 2, 1, 0, 1, 0, 0]
    )
    assert visits_until_patch_switch(np.array([])).size == 0


def test_the_trials_since_the_previous_visit_by_hand():
    """The visits to wells 0, 1, 0, 3, 1, 0: each visit's count from the visit
    to the same well before it, plus one; with none, the experiences so far
    plus one."""
    port = np.array([0, 1, 0, 3, 1, 0])
    trials, never = trials_since_previous_visit(np.array([0, 1, 2, 3, 4, 5, 5]), port)
    np.testing.assert_array_equal(never, [True, True, False, True, False, False, False])
    np.testing.assert_array_equal(trials, [2, 3, 3, 5, 4, 4, 4])


def test_the_same_well_twice_in_a_row_is_two_trials():
    trials, never = trials_since_previous_visit(np.arange(4), np.array([4, 4, 4, 1]))
    np.testing.assert_array_equal(never, [True, False, False, True])
    np.testing.assert_array_equal(trials, [2, 2, 2, 5])


def test_the_visits_count_every_port_experience_of_the_session():
    """The wells 0 1 0 2 3 2 4 5, visit 6 with no analyzed bin: well 5 is
    counted after it; each well's first visit has the flag 0."""
    out = visit_covariates(_bins(), _experiences(), _qvals()).set_index("well_visit_id")
    np.testing.assert_array_equal(out[VISITED_BEFORE], [0, 0, 1, 0, 0, 1, 0])
    np.testing.assert_array_equal(out.loc[[2, 5], SINCE_WELL_VISIT], [3, 3])
    # an earlier visit with no bin of its own counts: at well 4 again
    ports = (0, 1, 0, 2, 3, 2, 4, 4)
    out = visit_covariates(_bins(), _experiences(ports), _qvals()).set_index(
        "well_visit_id"
    )
    assert out.loc[7, VISITED_BEFORE] == 1 and out.loc[7, SINCE_WELL_VISIT] == 2


def test_the_relative_value_of_the_next_choice_by_hand():
    """At well 2 the other well is 3 (0.35); the other patches' means are 0.3
    and 0.55, so the best single well (4, 0.8) is not the value of leaving."""
    beliefs = np.tile(BELIEFS, (3, 1))
    got = next_choice_relative_value(beliefs, np.array([2, 5, 0]))
    # at well 5 the other well is 4 and patch 2's mean 0.625; at 0, well 1
    np.testing.assert_allclose(got, [0.55 - 0.35, 0.625 - 0.8, 0.625 - 0.4])
    own = beliefs.copy()
    own[0, 2] = np.nan  # the present well's belief is not read
    np.testing.assert_allclose(
        next_choice_relative_value(own, np.array([2, 5, 0])), got
    )
    for gone in (3, 0, 5):  # the other well, a well of each other patch
        some = beliefs[:1].copy()
        some[0, gone] = np.nan
        assert np.isnan(next_choice_relative_value(some, np.array([2]))).all()


def test_a_visits_relative_value_is_of_its_own_trial_and_missing_with_its_value():
    out = visit_covariates(_bins(), _experiences(), _qvals()).set_index("well_visit_id")
    # every belief rises by the same 0.01 per trial, so the difference stays
    np.testing.assert_allclose(
        out.loc[[0, 1, 2, 3, 4, 7], RELATIVE_VALUE],
        [0.225, 0.425, 0.225, 0.2, -0.35, -0.175],
    )
    np.testing.assert_array_equal(out[RELATIVE_VALUE].isna(), out[VALUE].isna())
    assert out.attrs["counts"]["missing_by_covariate"][RELATIVE_VALUE] == 1


def test_the_relative_value_is_the_content_series_on_the_same_visits():
    """One session through both paths: the events' leaf-arm beliefs in the
    event-arm table (``content.design.relative_value``) and the same beliefs as
    ``qvals_table``'s ports."""
    table, experiences, visits = synthetic_sessions(n_visits=60, seed=4, stay=0.7)
    ((key, ports),) = experiences.items()
    rows = cc.content_rows(
        table,
        experiences,
        visits,
        reference_log_duration=cc.reference_log_duration(table),
    ).rows
    content = pd.Series(content_design.relative_value(rows)).groupby(
        rows[cc.VISIT].astype(int)
    )
    assert (content.nunique() == 1).all() and len(content) > 40
    leaf = rows[rows[cc.LEAF] == 1].drop_duplicates([cc.VISIT, cc.ARM])
    beliefs = leaf.pivot(index=cc.VISIT, columns=cc.ARM, values=cc.VALUE_ARM)
    visit = beliefs.index.to_numpy(dtype=int)
    qvals = pd.DataFrame(beliefs.to_numpy(), columns=list(PORT_BELIEFS)).assign(
        **dict.fromkeys(PORT_VARIANCES, 0.01),
        stop_id=visit,
        trial_number_by_epoch=visit,
        chosen_arm=ports["port"].to_numpy()[visit],
        trial_reward=0,
        **{VALUE: 0.5, UNCERTAINTY: 0.05, SINCE_RULE_CHANGE: 0},
    )
    bins = pd.DataFrame({"stop_id": visit, "well_visit_id": visit}).assign(
        **dict(zip(("animal", "session_date", "epoch"), key, strict=True))
    )
    rate = visit_covariates(bins, ports, qvals).set_index("well_visit_id")
    assert rate[RELATIVE_VALUE].std() > 0.05
    np.testing.assert_allclose(
        rate[RELATIVE_VALUE], content.first().loc[visit], rtol=0, atol=1e-12
    )


def test_every_wells_belief_is_that_of_the_visits_trial():
    """Visit 3 has a stop in trial 4, at another well: its beliefs are trial
    3's. A visit with no trial has none; a row reads its own well's."""
    out = visit_covariates(_bins(), _experiences(), _qvals())
    by_visit = out.set_index("well_visit_id")
    np.testing.assert_allclose(
        by_visit.loc[3, list(PORT_BELIEFS)].astype(float), np.array(BELIEFS) + 0.03
    )
    beliefs = [*PORT_BELIEFS, *PORT_VARIANCES]
    assert by_visit.loc[5, beliefs].isna().all()
    rows = out.iloc[[3, 0, 3]]
    assert rows["well_visit_id"].tolist() == [3, 0, 3]
    mean, variance = attach_port_beliefs(rows, np.array([5, 1, 0]), out)
    np.testing.assert_allclose(mean, [BELIEFS[5] + 0.03, BELIEFS[1], BELIEFS[0] + 0.03])
    np.testing.assert_allclose(variance, [0.008, 0.001, 0.003])
    with pytest.raises(ValueError, match="no covariate row"):
        attach_port_beliefs(rows, np.array([5, 1, 0]), out[out["well_visit_id"] > 0])


def test_one_row_per_analyzed_visit_and_none_dropped():
    out = visit_covariates(_bins(), _experiences(), _qvals())
    # Every visit with an in-visit bin, once; visit 6 has no bin.
    assert out["well_visit_id"].tolist() == [0, 1, 2, 3, 4, 5, 7]
    assert not out.duplicated(
        ["animal", "session_date", "epoch", "well_visit_id"]
    ).any()
    assert out.attrs["counts"]["n_visits"] == 7
    assert TRIAL not in out  # made by series_form.outcome_columns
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


def test_the_visits_until_a_switch_count_every_visit_and_not_the_last_stay():
    """The wells 0 1 0 | 2 3 2 | 4 5, visit 6 with no analyzed bin: the last
    stay is ended by no switch, so its flag is 0."""
    out = visit_covariates(_bins(), _experiences(), _qvals())
    np.testing.assert_array_equal(out[UNTIL_PATCH_SWITCH], [2, 1, 0, 2, 1, 0, 0])
    np.testing.assert_array_equal(out[BEFORE_PATCH_SWITCH], [1, 1, 1, 1, 1, 1, 0])
    attached = attach_visit_covariates(
        _bins().query("well_visit_id.notna()").reset_index(drop=True), out
    )
    assert attached[BEFORE_PATCH_SWITCH].notna().all()


def test_a_session_in_one_patch_has_no_visit_before_a_switch():
    out = visit_covariates(_bins(), _experiences((0, 1) * 4), _qvals())
    assert (out[BEFORE_PATCH_SWITCH] == 0).all()
    assert (out[AFTER_PATCH_SWITCH] == 0).all()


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


def test_series_names_map_to_the_columns():
    assert SERIES_COLUMNS == {
        "value": VALUE,
        "uncert": UNCERTAINTY,
        "trial": TRIAL,
        "since_rule_change": SINCE_RULE_CHANGE,
        "since_patch_switch": SINCE_PATCH_SWITCH,
        "until_patch_switch": UNTIL_PATCH_SWITCH,
        "since_visit": SINCE_WELL_VISIT,
        "rel_value": RELATIVE_VALUE,
    }


def test_without_the_choice_gate_the_chosen_well_values_stay_refused():
    """Outside a visit the destination is not known yet: the default gate keeps
    refusing the values of the chosen well."""
    for column in (
        VALUE,
        UNCERTAINTY,
        SINCE_PATCH_SWITCH,
        SINCE_WELL_VISIT,
        VISITED_BEFORE,
        RELATIVE_VALUE,
    ):
        assert_predictor_timing([column], in_visit_bin=True)
        with pytest.raises(ValueError, match="after the choice"):
            assert_predictor_timing([column])
    assert_predictor_timing([TRIAL, SINCE_RULE_CHANGE])
