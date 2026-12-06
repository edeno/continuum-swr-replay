"""Covariate-timing registry: leak detection with the right remedy per leak type."""

from __future__ import annotations

import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.covariate_timing import (
    ABSOLUTE_SESSION_CLOCKS,
    KNOWN_ATOMS,
    assert_predictor_timing,
    timing_of,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models


def test_rejects_derived_post_outcome():
    """A derived interaction whose source is post-outcome must be caught (the name does
    not contain the source scalar, so a string heuristic would miss it)."""
    with pytest.raises(ValueError, match="post-outcome"):
        assert_predictor_timing(
            ["reward_belief_mean_update_l1_all_ports_postoutcome_z_x_is_current_arm"]
        )
    # ...but only when the source really is post-outcome; relval is safe.
    assert_predictor_timing(
        ["relative_value_switch_minus_stay_preoutcome_z_x_is_current_arm"]
    )


def test_rejects_derived_future_referencing():
    for p in (
        "periswitch_index_trials_z_x_is_current_arm",
        "is_periswitch_post_x_is_current_arm",
    ):
        with pytest.raises(ValueError, match="future-referencing"):
            assert_predictor_timing([p])


def test_an_is_swr_product_names_its_operand():
    """A patsy product ``is_swr:<covariate>`` resolves to the covariate, so a
    post-outcome or future-referencing operand does not hide behind the is_swr
    factor."""
    assert timing_of("is_swr:rpe_postoutcome") == ["rpe_postoutcome"]
    with pytest.raises(ValueError, match="post-outcome"):
        assert_predictor_timing(["is_swr:rpe_postoutcome"])
    assert timing_of("is_swr:periswitch_index_trials") == ["periswitch_index_trials"]
    with pytest.raises(ValueError, match="future-referencing"):
        assert_predictor_timing(["is_swr:periswitch_index_trials"])


def test_post_outcome_fixable_by_retrospective_but_future_is_not():
    # POST_OUTCOME clears with retrospective gating...
    assert_predictor_timing(["rpe_postoutcome"], retrospective=True)  # no raise
    assert_predictor_timing(
        ["reward_belief_mean_update_l1_all_ports_postoutcome_z_x_is_current_arm"],
        retrospective=True,
    )
    # ...FUTURE_REFERENCING does NOT — a temporal gate can't fix it.
    with pytest.raises(ValueError, match="future-referencing"):
        assert_predictor_timing(["periswitch_index_trials"], retrospective=True)
    with pytest.raises(ValueError, match="future-referencing"):
        assert_predictor_timing(
            ["periswitch_index_trials_z_x_is_current_arm"], retrospective=True
        )
    # Only descriptive clears future-referencing.
    assert_predictor_timing(["periswitch_index_trials"], descriptive=True)  # no raise


@pytest.mark.parametrize(
    "predictor",
    [
        "rpe_postoutcome",
        "reward_belief_mean_update_l1_alternative_patches_postoutcome",
    ],
)
def test_post_outcome_names_require_the_retrospective_gate(predictor):
    with pytest.raises(ValueError, match="post-outcome"):
        assert_predictor_timing([predictor])
    assert_predictor_timing([predictor], retrospective=True)


def test_is_after_switch_is_safe():
    """Last-completed-trip switch status is past-only and never rejected."""
    assert_predictor_timing(["did_last_completed_trip_switch_patch"])  # no raise
    assert timing_of("did_last_completed_trip_switch_patch") == [
        "did_last_completed_trip_switch_patch"
    ]


@pytest.mark.parametrize("predictor", ["is_rewarded_outcome", "is_omitted_outcome"])
def test_completion_indexed_outcome_flags_still_require_a_gate(predictor):
    """Their finite values are meaningful only after outcome availability.

    ``add_trial_context`` now leaves these fields missing between arrival and
    reward onset/poke-out. They remain POST_OUTCOME because whenever they are
    finite they encode the current realized outcome, so callers must preserve
    the physical gate rather than treating them as ordinary predictors.
    """
    with pytest.raises(ValueError, match="post-outcome"):
        assert_predictor_timing([predictor])
    # The gated path is how a fit legitimately uses them.
    assert_predictor_timing([predictor], retrospective=True)


def test_unknown_timing_atom_fails_closed():
    with pytest.raises(ValueError, match="unclassified timing atom"):
        assert_predictor_timing(["plausible_but_unregistered_covariate"])


@pytest.mark.parametrize("predictor", ["is_stay", "wsls_deviation"])
def test_eventual_choice_covariates_are_future_referencing(predictor):
    with pytest.raises(ValueError, match="future-referencing"):
        assert_predictor_timing([predictor], retrospective=True)
    assert_predictor_timing([predictor], descriptive=True)


def test_descriptive_whitelists_both_leak_types():
    assert_predictor_timing(
        [
            "rpe_postoutcome",
            "periswitch_index_trials",
            "reward_belief_mean_update_l1_all_ports_postoutcome_z_x_is_current_arm",
        ],
        descriptive=True,
    )  # no raise


#: The columns the content series makes itself, from an event's roles and the
#: session's port experiences (``content_cohort.content_rows``): not covariates
#: of the catalog.
_CONTENT_SERIES_OWN_COLUMNS = frozenset(
    (
        content_cohort.ARM,
        content_cohort.ROLE,
        content_cohort.CUR,
        content_cohort.LEAF,
        content_cohort.REW_X_CUR,
        content_cohort.SINCE_VISIT,
        content_cohort.OTH_VISITED,
        content_cohort.RULE_CHANGE_APPLIES,
        content_cohort.PATCH_SWITCH_APPLIES,
        *content_cohort.ARM_REWARD_LAGS,
        *content_cohort.ARM_VISIT_LAGS,
    )
)


def _all_ladder_predictors():
    """Every column a model of the rate series (``rate.models.MODELS``) or of the
    content series (``content.models.MODELS``) reads, less the content series'
    own columns. (Until 2026-12-05 this enumerated the retired content, patch
    and choice ladders.)"""
    settings = rate_models.VisitRateSettings()
    preds: set[str] = set()
    for model in rate_models.MODELS:
        preds.update(rate_models.timing_atoms(rate_models.model_terms(model, settings)))
    for model in content_models.MODELS:
        preds.update(
            rate_models.timing_atoms(content_models.model_terms(model, settings))
        )
    return preds - _CONTENT_SERIES_OWN_COLUMNS


def test_every_ladder_predictor_resolvable():
    """Every predictor in every shipped ladder resolves via timing_of into KNOWN_ATOMS —
    a new interaction with no source map (or a stray covariate) fails here rather than
    passing silently as its own name."""
    unresolved = {}
    for p in _all_ladder_predictors():
        bad = [a for a in timing_of(p) if a not in KNOWN_ATOMS]
        if bad:
            unresolved[p] = bad
    assert not unresolved, f"predictors with atoms outside KNOWN_ATOMS: {unresolved}"


@pytest.mark.parametrize(
    ("predictor", "expected_atoms"),
    [
        (
            "log_n_nonlocal_bins_z_x_is_current_arm",
            ["n_nonlocal_bins", "is_current_arm"],
        ),
        ("log_n_nonlocal_bins_z_x_is_prev_arm", ["n_nonlocal_bins", "is_prev_arm"]),
        (
            "log_n_nonlocal_bins_z_x_is_current_patch",
            ["n_nonlocal_bins", "is_current_patch"],
        ),
        (
            "log_n_nonlocal_bins_z_x_is_prev_patch",
            ["n_nonlocal_bins", "is_prev_patch"],
        ),
    ],
)
def test_event_length_products_resolve_to_pre_outcome_atoms(predictor, expected_atoms):
    """The event-length control exposes both factors and neither leaks the outcome."""
    assert timing_of(predictor) == expected_atoms
    assert set(expected_atoms) <= KNOWN_ATOMS
    assert_predictor_timing([predictor])


def test_rejects_a_raw_absolute_session_clock():
    """An epoch clock reading is never a predictor, under any gate.

    Its scale is the arbitrary session origin, so as a regressor it fits
    recording drift rather than any elapsed-time effect. The derived elapsed
    times built from it are fine, and keep their source's availability.
    """
    for clock in ABSOLUTE_SESSION_CLOCKS:
        with pytest.raises(ValueError, match="absolute session clock"):
            assert_predictor_timing([clock], retrospective=True, descriptive=True)
        with pytest.raises(ValueError, match="absolute session clock"):
            assert_predictor_timing([f"is_swr:{clock}"], descriptive=True)

    assert ABSOLUTE_SESSION_CLOCKS == frozenset(
        {
            "last_well_arrival_time_s",
            "outcome_known_time_s",
            "visit_first_poke_in_s",
            "visit_last_poke_out_s",
        }
    )

    # A duration derived from those clocks is usable, gated only by the
    # availability of the clock it is measured from.
    assert timing_of("time_since_last_well_arrival_s") == ["last_well_arrival_time_s"]
    assert_predictor_timing(["time_since_last_well_arrival_s"])


def test_the_choice_gate_admits_post_choice_values_only():
    """``in_visit_bin=True`` (a bin inside the visit: the destination is known)
    admits the values of the chosen well and nothing post-outcome or
    future-referencing."""
    with pytest.raises(ValueError, match="after the choice"):
        assert_predictor_timing(["reward_belief_mean_chosen_arm_preoutcome"])
    assert_predictor_timing(
        [
            "reward_belief_mean_chosen_arm_preoutcome",
            "reward_belief_variance_chosen_arm_preoutcome",
            "task_reward_probability_chosen_arm",
        ],
        in_visit_bin=True,
    )
    with pytest.raises(ValueError, match="post-outcome"):
        assert_predictor_timing(["rpe_postoutcome"], in_visit_bin=True)
    with pytest.raises(ValueError, match="future-referencing"):
        assert_predictor_timing(["periswitch_index_trials"], in_visit_bin=True)


def test_the_bin_clock_outcome_passes_only_on_the_visit_bins():
    """``reward_this_visit`` (0 until the pump onset) is admitted on the bins of
    the visit rate series only; at any other grain (a stop, an event, a whole
    visit) the default gate refuses it, and the whole-visit outcome stays
    refused on the bins too."""
    with pytest.raises(ValueError, match="post-outcome"):
        assert_predictor_timing(["reward_this_visit"])
    with pytest.raises(ValueError, match="post-outcome"):
        assert_predictor_timing(
            ["reward_this_visit:reward_belief_mean_chosen_arm_preoutcome"]
        )
    assert_predictor_timing(
        [
            "reward_this_visit",
            "reward_this_visit:reward_belief_mean_chosen_arm_preoutcome",
        ],
        in_visit_bin=True,
    )
    for whole_visit in ("is_rewarded_outcome", "completed_trial_reward"):
        with pytest.raises(ValueError, match="post-outcome"):
            assert_predictor_timing([whole_visit], in_visit_bin=True)


# Moved from test_recency_novelty_model_specs.py (2026-12-05), whose ladders were retired.
def test_novelty_timing_is_past_only():
    assert timing_of("is_candidate_arm_never_visited") == [
        "is_candidate_arm_never_visited"
    ]
    assert timing_of("is_patch_never_visited") == ["is_patch_never_visited"]
    assert timing_of("swr_x_is_candidate_arm_never_visited") == [
        "is_candidate_arm_never_visited"
    ]
