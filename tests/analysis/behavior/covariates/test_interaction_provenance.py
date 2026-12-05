"""Interaction products: one declaration builds them and answers timing and qvals-gap.

``covariates.interactions.INTERACTION_FACTORS`` replaced the hand-kept copies
(at 436c4538): the products written out one by one in ``contrast_aggregation``,
the canonical table builders and the simulator, the product entries of
``covariate_timing.DERIVED_COVARIATE_SOURCES``, and the ``_x_`` name split in
``cohort_audit``. These tests pin that the declaration reproduces them:

* every covariate-timing verdict, for every column of the
  table-parity slice's tables and fit cohorts, every ladder predictor and every
  cataloged covariate, against ``data/interaction_provenance_answers.json`` --
  the answers the code gave at 436c4538. That includes the 13 table products no
  ladder fits (:data:`UNFITTED_PRODUCTS`), which the timing check still refuses.
  On 2026-11-29 the file lost the 30 entries of the old per-bin rate design's
  columns (``onset_lag*``, ``cross_lag*``, ``hist_rcos_*``, ``cross_hist_rcos_*``,
  ``tc``, ``time_since_outcome_known_s``), whose catalog rows were removed with
  that design; every other entry is the 436c4538 answer, so the 436c4538 in the
  name of :data:`ANSWERS_436C4538` now names the answers of the entries kept;
* the one intended difference: ``timing_of`` now lists every factor of a
  product, so eleven products whose old entry left out the arm or patch
  indicator gain it. The indicators are pre-outcome, so no verdict moves.

Until 2026-12-05 these tests also compared the products the retired content
contrast aggregation and the retired content simulator built with the old code,
and the qvals answers of the retired cohort audit
(``docs/history/2026-12-retired-model-families.md``).
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

from continuum_swr_replay.analysis.behavior.covariates.interactions import (
    INTERACTION_FACTORS,
    LEGACY_PRODUCT_NAMES,
    UNFITTED_PRODUCTS,
    factor_source,
)
from continuum_swr_replay.analysis.replay_models import covariate_timing as ct
from tests.analysis.replay_models.test_covariate_timing import _all_ladder_predictors

ANSWERS_436C4538 = (
    Path(__file__).parents[3]
    / "support"
    / "data"
    / "interaction_provenance_answers.json"
)

# Products whose old timing entry listed only the covariate factor; the
# declaration lists the indicator factor too.
INDICATOR_ADDED = {
    "is_periswitch_post_x_is_current_arm": "is_current_arm",
    "patch_switch_fraction_last5_completed_trips_z_x_is_current_arm": "is_current_arm",
    "patch_switch_fraction_last5_completed_trips_z_x_is_current_patch": (
        "is_current_patch"
    ),
    "periswitch_index_trials_z_x_is_current_arm": "is_current_arm",
    "periswitch_index_trials_z_x_is_current_patch": "is_current_patch",
    "periswitch_index_trials_z_x_is_periswitch_post_x_is_current_arm": (
        "is_current_arm"
    ),
    "relative_value_switch_minus_stay_preoutcome_z_x_is_current_arm": (
        "is_current_arm"
    ),
    "reward_belief_differential_entropy_leaf_mean_preoutcome_z_x_is_current_arm": (
        "is_current_arm"
    ),
    "reward_belief_mean_update_l1_all_ports_postoutcome_z_x_is_current_arm": (
        "is_current_arm"
    ),
    "rpe_postoutcome_z_x_is_current_arm": "is_current_arm",
    "trials_since_block_change_z_x_is_current_arm": "is_current_arm",
}


# --- Helpers --------------------------------------------------------------------


def _verdict(name: str, retrospective: bool, descriptive: bool) -> str:
    """The timing verdict as recorded in the answers file."""
    try:
        ct.assert_predictor_timing(
            [name], retrospective=retrospective, descriptive=descriptive
        )
    except ValueError as error:
        message = str(error)
        if "absolute session clock" in message:
            return "absolute_clock"
        if "unclassified timing atom" in message:
            unknown = sorted(set(ct.timing_of(name)) - ct.KNOWN_ATOMS)
            return f"unclassified:{','.join(unknown)}"
        if "future-referencing" in message:
            return "future_referencing"
        if "post-outcome" in message:
            return "post_outcome"
        raise
    return "ok"


# --- The declaration ------------------------------------------------------------


_ABBREVIATIONS = {"is_swr": "swr", "is_mua": "mua"}


def test_each_product_name_spells_its_declared_factors():
    for name, factors in INTERACTION_FACTORS.items():
        if name in LEGACY_PRODUCT_NAMES:
            assert factors[0] == "continuous_prob_mean", name
            continue
        spelled = "_x_".join(_ABBREVIATIONS.get(f, f) for f in factors)
        assert spelled == name


def test_every_fitted_product_is_declared():
    products = {p for p in _all_ladder_predictors() if "_x_" in p}
    assert products - set(INTERACTION_FACTORS) == set()
    assert products & UNFITTED_PRODUCTS == set()
    assert UNFITTED_PRODUCTS <= set(INTERACTION_FACTORS)


def test_every_factor_resolves_to_a_cataloged_covariate():
    for name, factors in INTERACTION_FACTORS.items():
        if name in UNFITTED_PRODUCTS:
            continue
        for factor in factors:
            assert factor in ct.SAFE_MODIFIERS or factor_source(factor) in (
                ct.KNOWN_ATOMS
            ), factor


# --- Timing and qvals answers ---------------------------------------------------


def test_timing_and_qvals_answers_match_436c4538():
    frozen = json.loads(ANSWERS_436C4538.read_text())
    assert set(INDICATOR_ADDED) <= set(frozen)
    # Every declared product -- the unfitted table products included -- has a
    # frozen answer, so none of them can change silently.
    assert set(INTERACTION_FACTORS) <= set(frozen)
    for name, old in frozen.items():
        new_atoms = ct.timing_of(name)
        if name in INDICATOR_ADDED:
            assert new_atoms == [*old["timing_of"], INDICATOR_ADDED[name]], name
            assert INDICATOR_ADDED[name] in ct.PRE_OUTCOME_SAFE
        else:
            assert new_atoms == old["timing_of"], name
        verdicts = [_verdict(name, r, d) for r, d in product([False, True], repeat=2)]
        assert verdicts == old["verdicts"], name
