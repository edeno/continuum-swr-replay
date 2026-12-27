"""Contracts for the machine-readable scientific covariate catalog."""

from __future__ import annotations

import pytest

from continuum_swr_replay.analysis.behavior.covariates import (
    COVARIATE_DEFINITIONS,
    POST_CHOICE_COVARIATES,
    Availability,
    QueryClock,
    definition_for,
    definitions_frame,
)
from continuum_swr_replay.analysis.replay_models.covariate_timing import (
    FUTURE_REFERENCING,
    KNOWN_ATOMS,
    POST_OUTCOME,
)


def test_every_model_facing_timing_atom_has_a_scientific_definition() -> None:
    assert set(KNOWN_ATOMS) <= set(COVARIATE_DEFINITIONS)


@pytest.mark.parametrize("name", sorted(KNOWN_ATOMS))
def test_definition_availability_matches_timing_registry(name: str) -> None:
    expected = (
        Availability.POST_CHOICE
        if name in POST_CHOICE_COVARIATES
        else Availability.POST_OUTCOME
        if name in POST_OUTCOME
        else Availability.FUTURE_REFERENCING
        if name in FUTURE_REFERENCING
        else Availability.PRE_OUTCOME
    )
    assert definition_for(name).availability is expected


def test_timing_class_membership_is_pinned() -> None:
    """Golden pin on the leak-class membership, independent of ``definitions.py``.

    ``test_definition_availability_matches_timing_registry`` is circular (both
    sides derive from the same ``.availability`` field), so it cannot catch a
    covariate being *mis-marked*. This snapshot fails loudly if any covariate's
    Availability flips into or out of the enforcement-relevant classes, since a
    silent PRE<->POST<->FUTURE change alters model-fitting eligibility gating.
    Update the literals below only alongside a deliberate scientific decision.
    """
    assert POST_OUTCOME == frozenset(
        {
            "completed_trial_reward",
            "is_omitted_outcome",
            "is_rewarded_outcome",
            "outcome_known_time_s",
            "reward_belief_mean_chosen_arm_preoutcome",
            "reward_belief_mean_update_l1_all_ports_postoutcome",
            "reward_belief_mean_update_l1_alternative_patches_postoutcome",
            "reward_belief_variance_chosen_arm_preoutcome",
            "relative_value_next_choice_preoutcome",
            "reward_this_visit",
            "rpe_postoutcome",
            "task_reward_probability_chosen_arm",
            "trials_since_previous_visit_to_well",
            "visit_well",
            "visits_since_patch_entry",
            "well_visited_before",
        }
    )
    assert FUTURE_REFERENCING == frozenset(
        {
            "chosen_arm_fraction",
            "contains_path_to_next",
            "ends_at_next",
            "is_next_arm",
            "is_periswitch_post",
            "is_stay",
            "next_arm",
            "periswitch_index_trials",
            "stop_end_kind",
            "time_until_stretch_end_s",
            "time_until_visit_end_s",
            "visit_last_poke_out_s",
            "visits_until_patch_switch",
            "wsls_deviation",
        }
    )


def test_definitions_are_complete_human_readable_records() -> None:
    frame = definitions_frame()
    assert frame["name"].is_unique
    required_text = (
        "name",
        "description",
        "grain",
        "units",
        "support",
        "missingness",
        "producer",
    )
    for column in required_text:
        assert (
            frame[column]
            .map(lambda value: isinstance(value, str) and bool(value.strip()))
            .all()
        )


def test_representative_clocks_encode_the_scientific_estimands() -> None:
    assert definition_for("visit_recency_trials").query_clock is QueryClock.EVENT_START
    assert (
        definition_for("known_reward_outcome_lag_1").query_clock
        is QueryClock.STOP_START
    )
    assert definition_for("leaky_q_value_diff").query_clock is QueryClock.GOAL_ARRIVAL
    assert (
        definition_for("rpe_postoutcome").query_clock is QueryClock.OUTCOME_AVAILABILITY
    )
    assert definition_for("next_arm").query_clock is QueryClock.FUTURE_CHOICE
    for which in ("same", "other"):
        lags = definition_for(f"history_lags_{which}_kind_s")
        assert lags.query_clock is QueryClock.VISIT_BIN_FIRST_AT_RISK
        assert lags.availability is Availability.PRE_OUTCOME


def test_unknown_covariate_definition_fails_loudly() -> None:
    with pytest.raises(KeyError, match="no scientific covariate definition"):
        definition_for("unreviewed_future_predictor")
