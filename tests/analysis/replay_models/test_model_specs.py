"""Contracts for the shipped model specifications.

The reward-history basis features are continuous fractions, so no binary-term
list claims them; the structural-missingness indicator
``reward_history_incomplete`` is fit, never reported; and the content ladders
carry the event-length and within-stop-time controls.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.behavior import design_constants
from continuum_swr_replay.analysis.replay_models import model_specs as ms
from continuum_swr_replay.analysis.replay_models.contrast_aggregation import (
    BINARY_TERMS,
    aggregate_contrast,
    specs_from_ladder,
)


def test_binary_terms_no_longer_claim_the_reward_lag_dummy() -> None:
    assert not any("known_reward_outcome_lag" in t for t in BINARY_TERMS)
    # the basis features are continuous fractions -> standardized, not per-category
    for col in design_constants.REWARD_HISTORY_COLUMNS:
        assert col not in BINARY_TERMS
        assert f"is_swr:{col}" not in BINARY_TERMS


def test_aggregation_never_emits_a_row_for_the_missingness_indicator() -> None:
    """The indicator is a nuisance main effect: fit, never reported."""
    rng = np.random.default_rng(0)
    res = pd.DataFrame(
        {
            "model": ["S1_rew"] * 20,
            "population": ["nonSWR"] * 20,
            "animal": ["a"] * 10 + ["b"] * 10,
            f"coef_{design_constants.REWARD_HISTORY_INCOMPLETE}": rng.normal(
                0.5, 0.1, 20
            ),
            f"bse_{design_constants.REWARD_HISTORY_INCOMPLETE}": np.full(20, 0.05),
            f"pval_{design_constants.REWARD_HISTORY_INCOMPLETE}": np.full(20, 0.01),
            "coef_is_swr:reward_history_rcos_0": rng.normal(0.3, 0.1, 20),
            "bse_is_swr:reward_history_rcos_0": np.full(20, 0.05),
            "pval_is_swr:reward_history_rcos_0": np.full(20, 0.01),
        }
    )
    key_term = {"S1_rew": "is_swr:reward_history_rcos_0"}
    specs = specs_from_ladder({"S1_rew": ((), "split")}, key_term)
    assert all(
        term != design_constants.REWARD_HISTORY_INCOMPLETE for _, _, term in specs
    )
    agg = aggregate_contrast(res, specs, level="rate")
    assert design_constants.REWARD_HISTORY_INCOMPLETE not in set(agg["term"])
    assert set(agg["term"]) == {"is_swr:reward_history_rcos_0"}


# --- Content ladder: event-length and within-stop-time controls ---

_ARM_CONTROLS = (
    "log1p_time_since_stop_start_s_z_x_is_current_arm",
    "log_n_nonlocal_bins_z_x_is_current_arm",
    "log_n_nonlocal_bins_z_x_is_prev_arm",
)
_PATCH_CONTROLS = (
    "log1p_time_since_stop_start_s_z_x_is_current_patch",
    "log_n_nonlocal_bins_z_x_is_current_patch",
    "log_n_nonlocal_bins_z_x_is_prev_patch",
)


_NT_TWIN = re.compile(r"^CP?S\d+nt_")


def _rungs_built_on(ladder: dict, base: list[str]) -> dict[str, list[str]]:
    """Ladder rungs whose predictors extend ``base`` (the spatial-baseline rungs
    C0/C1 do not, and the ``nt`` twins are the deliberately uncontrolled ones)."""
    return {
        name: preds
        for name, (preds, _scope) in ladder.items()
        if set(base) <= set(preds) and not _NT_TWIN.match(name)
    }


def test_content_arm_rungs_carry_the_length_and_time_controls() -> None:
    rungs = _rungs_built_on(ms.SWR_CONTRAST_CONTENT_ARM_LADDER, ms.BASEc_NT)
    assert "CS1_current" in rungs and "CS5_armvalue" in rungs and "C2_base" in rungs
    for name, preds in rungs.items():
        for control in _ARM_CONTROLS:
            assert control in preds, f"{name} is missing {control}"
        assert len(preds) == len(set(preds)), f"{name} repeats a predictor"


def test_content_patch_rungs_carry_the_length_and_time_controls() -> None:
    rungs = _rungs_built_on(ms.SWR_CONTRAST_CONTENT_PATCH_LADDER, ms.BASEc_PATCH_NT)
    assert "CPS1_current" in rungs and "CP0_base" in rungs
    for name, preds in rungs.items():
        for control in _PATCH_CONTROLS:
            assert control in preds, f"{name} is missing {control}"
        assert len(preds) == len(set(preds)), f"{name} repeats a predictor"


def test_uncontrolled_twins_keep_the_base_without_the_controls() -> None:
    arm_nt = ms.SWR_CONTRAST_CONTENT_ARM_LADDER["CS1nt_current"][0]
    patch_nt = ms.SWR_CONTRAST_CONTENT_PATCH_LADDER["CPS1nt_current"][0]

    assert arm_nt == [*ms.BASEc_NT_SWR, "swr_x_is_current_arm"]
    assert patch_nt == [*ms.BASEc_PATCH_NT, "swr_x_is_current_patch"]
    for control in _ARM_CONTROLS:
        assert control not in arm_nt
    for control in _PATCH_CONTROLS:
        assert control not in patch_nt


def test_every_nt_twin_mirrors_its_controlled_rung() -> None:
    """Each ``nt`` twin swaps ``BASEc``/``BASEc_PATCH`` for the uncontrolled base
    and is otherwise term-for-term its controlled rung: same added terms, same
    scope, same key term, same leaf-only membership. That is what makes the pair
    a length-adjusted (direct) vs total SWR-effect contrast rather than two
    unrelated fits."""
    ladders = (
        (
            ms.SWR_CONTRAST_CONTENT_ARM_LADDER,
            ms.SWR_CONTRAST_CONTENT_ARM_KEY_TERM,
            ms.BASEc,
            ms.BASEc_NT,
            _ARM_CONTROLS,
        ),
        (
            ms.SWR_CONTRAST_CONTENT_PATCH_LADDER,
            ms.SWR_CONTRAST_CONTENT_PATCH_KEY_TERM,
            ms.BASEc_PATCH,
            ms.BASEc_PATCH_NT,
            _PATCH_CONTROLS,
        ),
    )
    seen = 0
    for ladder, key_term, base, base_nt, controls in ladders:
        for name, (preds, scope) in ladder.items():
            if not _NT_TWIN.match(name):
                continue
            seen += 1
            twin_of = name.replace("nt_", "_", 1)
            assert twin_of in ladder, f"{name} has no controlled rung {twin_of}"
            base_preds, base_scope = ladder[twin_of]
            assert preds == [*base_nt, *[p for p in base_preds if p not in base]]
            assert scope == base_scope
            assert key_term[name] == key_term[twin_of]
            assert (name in ms.LEAF_ONLY_CONTRAST_RUNGS) == (
                twin_of in ms.LEAF_ONLY_CONTRAST_RUNGS
            )
            for control in controls:
                assert control not in preds
    assert seen == 5


def test_base_minus_the_controls_is_the_uncontrolled_base() -> None:
    assert [p for p in ms.BASEc if p not in _ARM_CONTROLS] == ms.BASEc_NT
    assert ms.BASEc == [*ms.BASEc_NT, *_ARM_CONTROLS]
    assert [p for p in ms.BASEc_PATCH if p not in _PATCH_CONTROLS] == ms.BASEc_PATCH_NT
    assert ms.BASEc_PATCH == [*ms.BASEc_PATCH_NT, *_PATCH_CONTROLS]


def test_a_comparison_rung_pulls_in_the_parent_it_is_differenced_against() -> None:
    selected = ms.resolve_comparison_rungs(["CS5_armvalue"])
    names = [rung.name for rung in selected]
    assert names == ["C2_base_swr_leaf", "CS5_armvalue"]
    # The parent carries everything but the two value terms, so the rung's
    # delta_aic prices only those.
    parent, rung = selected
    assert set(rung.predictors) - set(parent.predictors) == {
        "reward_belief_mean_candidate_arm_preoutcome",
        "swr_x_reward_belief_mean_candidate_arm_preoutcome",
    }
    assert set(parent.predictors) <= set(rung.predictors)
    # A leaf-only rung must be differenced against a leaf-only parent: a
    # six-category likelihood and a nine-arm one are not comparable.
    assert all(rung.leaf_only for rung in selected)
    assert selected[-1].n_categories == 6


def test_an_unknown_comparison_rung_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown rung"):
        ms.resolve_comparison_rungs(["not_a_rung"])


def test_every_comparison_rung_names_a_parent_on_its_own_candidate_set() -> None:
    catalog = {rung.name: rung for rung in ms.CONTENT_ESTIMATOR_COMPARISON_RUNGS}
    for rung in ms.CONTENT_ESTIMATOR_COMPARISON_RUNGS:
        if rung.parent is None:
            continue
        assert catalog[rung.parent].leaf_only == rung.leaf_only
        assert set(catalog[rung.parent].predictors) <= set(rung.predictors)


# --- The immediate-switch flag is not a fitted predictor ----------------------

NAMING_SCHEME = (
    Path(__file__).resolve().parents[3]
    / "docs/design/2026-08-21-covariate-naming-scheme.md"
)


def test_the_naming_ledger_and_the_content_ladder_agree_the_switch_flag_is_not_a_predictor() -> (
    None
):
    """``did_last_completed_trip_switch_patch`` is often constant within a
    session's complete-case cohort, which makes a design rank-deficient. The
    rename ledger marks it as provenance, and no rung of the arm ladder fits it."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in NAMING_SCHEME.read_text().splitlines()
        if "| rename |" in line and "`did_last_completed_trip_switch_patch`" in line
    ]
    assert rows, "the rename ledger no longer records the switch flag"
    for _legacy, _action, _canonical, role, _notes in rows:
        assert role == "provenance", "the ledger still calls the flag a predictor"
    for spec in ms.MODEL_HIERARCHY.values():
        assert "did_last_completed_trip_switch_patch" not in spec.predictors, spec.name


def test_the_dedicated_post_switch_patch_model_is_kept() -> None:
    """The flag defines that analysis's cohort; it is not a nuisance coefficient."""
    assert ms.MODEL_PATCH_SWITCH, "the post-switch patch model was removed"
