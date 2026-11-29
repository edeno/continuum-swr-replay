"""Model definitions for replay content analysis.

Single source of truth for every model family, each a dict of
:class:`ModelSpec`:

- ``MODEL_HIERARCHY`` (+ ``_SWR`` / ``_MUA``) — arm-level nested
  hierarchy, conditional Poisson on per-arm timebin counts.
- ``MODEL_PATCH`` (+ ``_SWR`` / ``_MUA`` / ``_SWITCH``) — patch-level
  conditional Poisson (9 arms collapsed to 3 patches).
- ``MODEL_CHOICE`` — conditional logit on the animal's next-arm
  choice (different estimator again).

The ``is_swr``-contrast ladders (``SWR_CONTRAST_*``) are defined here too, and so
are the rungs the three content estimators are compared on
(``CONTENT_ESTIMATOR_COMPARISON_RUNGS``).

Defining constraint for the conditional-Poisson **arm and patch**
hierarchies: only arm-varying predictors are identifiable — event-level
constants (time since stop start, is_swr, etc.) cancel in the within-event
normalization and appear only as interactions with arm-varying predictors.
That rule does NOT apply to ``MODEL_CHOICE``; see its own section.

The design-decision narrative — why each rung carries the predictors it does,
which predictors are excluded and why, and the reversed reasoning and retracted
numbers that are part of the audit trail — lives in
``docs/design/model_history.md``. This module is the machine-readable catalog;
that document is the record of how it got this way. Per-rung reasoning that
sits next to a specific ``ModelSpec`` stays inline below.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from continuum_swr_replay.data_loaders.constants import N_LEAF_ARMS
from continuum_swr_replay.tables.columns import require_columns

# Shared with the covariate builders, which must not import this module: see
# ``design_constants`` for why the numbers live there and not here. Import them
# from ``design_constants``.
from ..behavior.design_constants import (
    ARM_FE_PREDICTORS,
    RECENCY_SPLINE_COLUMNS,
)
from ..event_tables.content_response import renormalize_fraction_over_candidates

__all__ = [
    "BELIEF_DEPENDENT_CONTENT_MODELS",
    "CONTENT_ESTIMATOR_COMPARISON_RUNGS",
    "ComparisonRung",
    "MODEL_CHOICE",
    "MODEL_HIERARCHY",
    "MODEL_HIERARCHY_MUA",
    "MODEL_HIERARCHY_SWR",
    "MODEL_PATCH",
    "MODEL_PATCH_MUA",
    "MODEL_PATCH_SWITCH",
    "MODEL_PATCH_SWR",
    "ModelSpec",
    "N_ARM_CATEGORIES",
    "SWR_CONTRAST_CONTENT_ARM_KEY_TERM",
    "SWR_CONTRAST_CONTENT_ARM_LADDER",
    "SWR_CONTRAST_CONTENT_BASEC",
    "SWR_CONTRAST_CONTENT_BASEC_NT",
    "SWR_CONTRAST_CONTENT_BASEC_PATCH",
    "SWR_CONTRAST_CONTENT_BASEC_PATCH_NT",
    "SWR_CONTRAST_CONTENT_PATCH_KEY_TERM",
    "SWR_CONTRAST_CONTENT_PATCH_LADDER",
    "default_content_model_names",
    "resolve_comparison_rungs",
]


@dataclass(frozen=True)
class ModelSpec:
    """Specification for one model in the hierarchy.

    Attributes
    ----------
    name : str
        Short identifier (e.g., "M0", "M1").
    predictors : tuple[str, ...]
        Column names to use as fixed-effect predictors. Immutable tuple
        for true frozen dataclass safety.
    description : str
        Human-readable description of what the model tests.
    parent : str | None
        Name of the parent model for nested comparison. None for M0.
    """

    name: str
    predictors: tuple[str, ...]
    description: str
    parent: str | None


# These rungs depend on the external contingency/qvals artifact. They must not
# enter the default base-ladder union because unmapped stops would then shrink
# otherwise qvals-independent M0-M6/P0-P4 fits. Explicit belief comparisons use
# their own matched cohort instead.
BELIEF_DEPENDENT_CONTENT_MODELS = frozenset({"Mv", "Mu", "Mvu", "Pv"})


def default_content_model_names(
    hierarchy: Mapping[str, ModelSpec],
) -> tuple[str, ...]:
    """Canonical qvals-independent model names for a default content fit."""
    return tuple(
        name for name in hierarchy if name not in BELIEF_DEPENDENT_CONTENT_MODELS
    )


# ── Primary arm-level hierarchy ──
#
# M0a (arm fixed effects) is the baseline below M1, and every rung from M1 on
# carries the 8 arm-FE dummies so the spatial / reward predictors are estimated
# above each arm's static occupancy. M5 adds the spatial × SWR interactions, M6
# the value × SWR ones. There is no reward-memory rung, and MUA event-type
# effects are assessed by splitting the cohort rather than by interaction terms.
# The last-rewarded family is REFUSED as unidentified — the pooled contrast
# rungs (C5_lastrew, CS3_lastrew, CS5b_valuevsprevgoal) did not rescue it
# either, and no coefficient from them is citable. Why (incl. the arm-FE
# convergence trade-off, the retired M5 rung and the refusal):
# ``docs/design/model_history.md`` § "Primary arm-level hierarchy".


_M1 = (*ARM_FE_PREDICTORS, "is_current_arm")
_M2 = (*_M1, "is_prev_arm")
# An unvisited leaf has ``reward_fraction_candidate_arm_last10_visits == 0``
# (encoded, not NaN) so its event is retained. M4 adds
# ``is_candidate_arm_never_visited`` alongside time-local recency,
# separating novelty from an observed zero reward rate while preserving nesting.
_M3 = (*_M2, "reward_fraction_candidate_arm_last10_visits")
_M4 = (*_M3, *RECENCY_SPLINE_COLUMNS, "is_candidate_arm_never_visited")
_M5 = (*_M4, "swr_x_is_current_arm", "swr_x_is_prev_arm")
_M6 = (
    *_M5,
    "swr_x_reward_fraction_candidate_arm_last10_visits",
    *(f"swr_x_{_c}" for _c in RECENCY_SPLINE_COLUMNS),
)
# Value block: candidate-arm task reward probability + candidate-arm
# beta-model reward-belief mean as conditional main effects on the M4
# spatial/recency base (covariate_dictionary.md D2/D3). The beta belief mean is the
# single value construct shared with the is_swr rate ladder's beta value covariates.
# Additive in *spec* — but because both value columns are NaN for stops absent
# from qvals, co-fitting Mv in the same
# run restricts the shared complete-case event set, so it is excluded from the default
# model list along with the other belief-dependent rungs (see
# BELIEF_DEPENDENT_CONTENT_MODELS). Request them explicitly on their own matched
# cohort: --models M4,Mv,Mu,Mvu (arm) or --models P3,Pv (patch).
_Mv = (
    *_M4,
    "task_reward_probability_candidate_arm",
    "reward_belief_mean_candidate_arm_preoutcome",
)

# Beta-belief exploration block: candidate-arm reward-belief variance added on
# the M4 spatial/recency base. Mvu pairs it with the candidate-arm belief mean,
# so value+uncertainty come from the same Beta posterior — a construct-coherent
# exploit-vs-explore contrast (one behavioral model). Variance is added after
# centered candidate-arm visit recency (M4) so its coefficient is the
# recency-independent effect (docs: Beta variance is +0.54 correlated with
# visit recency by construction, but the effect
# survives orthogonalization). See docs/behavior_models.md.
# Standardized as ``reward_belief_variance_candidate_arm_preoutcome_z``: raw
# Beta variance has SD ~0.02, ~5-6x smaller than the belief mean, which makes
# the per-session covariance singular; the _z form uses one
# pooled SD over the six reward-site arms (not structural-zero trunks).
_Mu = (*_M4, "reward_belief_variance_candidate_arm_preoutcome_z")
_Mvu = (
    *_M4,
    "reward_belief_mean_candidate_arm_preoutcome",
    "reward_belief_variance_candidate_arm_preoutcome_z",
)

MODEL_HIERARCHY: dict[str, ModelSpec] = {
    "M0": ModelSpec(
        name="M0",
        predictors=(),
        description="Null (uniform allocation across arms)",
        parent=None,
    ),
    "M0a": ModelSpec(
        name="M0a",
        predictors=ARM_FE_PREDICTORS,
        description="Per-arm geometry baseline (arm fixed effects)",
        parent="M0",
    ),
    "M1": ModelSpec(
        name="M1",
        predictors=_M1,
        description="+ current-arm bias",
        parent="M0a",
    ),
    "M2": ModelSpec(
        name="M2",
        predictors=_M2,
        description="+ previous-arm bias (spatial context)",
        parent="M1",
    ),
    "M3": ModelSpec(
        name="M3",
        predictors=_M3,
        description="+ recent reward rate",
        parent="M2",
    ),
    "M4": ModelSpec(
        name="M4",
        predictors=_M4,
        description=(
            "+ visit recency (centered across visited leaf arms within event) "
            "and never-visited novelty"
        ),
        parent="M3",
    ),
    "M5": ModelSpec(
        name="M5",
        predictors=_M5,
        description="+ SWR × spatial interactions",
        parent="M4",
    ),
    "M6": ModelSpec(
        name="M6",
        predictors=_M6,
        description="+ SWR × value/memory interactions",
        parent="M5",
    ),
    "Mv": ModelSpec(
        name="Mv",
        predictors=_Mv,
        description=(
            "+ candidate-arm task reward probability + beta reward-belief mean"
        ),
        parent="M4",
    ),
    "Mu": ModelSpec(
        name="Mu",
        predictors=_Mu,
        description="+ candidate-arm beta reward-belief variance (exploration)",
        parent="M4",
    ),
    "Mvu": ModelSpec(
        name="Mvu",
        predictors=_Mvu,
        description=(
            "+ candidate-arm beta reward-belief mean AND variance "
            "(construct-coherent exploit-vs-explore)"
        ),
        parent="Mu",
    ),
}


# ── Patch-level models ──
#
# Collapse 9 arms to 3 patches (sum arm_count_hard across arms within
# each patch). Eliminates trunk/leaf distinction and provides a cleaner
# test of the value/exploration question. The response is patch-level
# count; the conditional Poisson conditions on the event total as before
# but with 3 candidate patches instead of 9 arms.
#
# Predictors use ``_patch`` suffix to distinguish from the arm-level
# versions — e.g., ``is_current_patch`` (= is the animal in this
# patch?) and ``reward_fraction_candidate_arm_last10_visits_patch``
# (= mean recent reward fraction
# across the two reward-site arms in the patch). This mirrors the arm
# ladder's rate definition and avoids reintroducing a visit-frequency
# confound through an accumulated reward count.
#
# There is no patch reward-memory rung, for the reason the arm ladder has none
# (removed 2026-08-18, P3/P4 renumbered down into P2/P3). ``MODEL_PATCH_SWITCH``
# remains the dedicated previous-vs-current contrast. Numbers:
# ``docs/design/model_history.md`` § "Patch ladder: the retired patch
# reward-memory rung".

# ── Event-source-restricted hierarchies (ContFrag pipeline) ──
#
# When events are externally restricted to SWR or MUA windows, the
# corresponding flag is constant by construction (every SWR-event has
# is_swr == 1; every MUA-event has is_mua == 1) so that flag's
# interactions with arm-varying predictors collapse onto the main
# effects and are unidentifiable. The hierarchy therefore mirrors
# MODEL_HIERARCHY's M0–M4 and stops there.
#
# A cross-modality rung is deferred; see ``docs/design/model_history.md``
# § "Event-source-restricted hierarchies".

_M0_TO_M4 = {
    name: MODEL_HIERARCHY[name] for name in ("M0", "M0a", "M1", "M2", "M3", "M4")
}

MODEL_HIERARCHY_SWR: dict[str, ModelSpec] = dict(_M0_TO_M4)
MODEL_HIERARCHY_MUA: dict[str, ModelSpec] = dict(_M0_TO_M4)


MODEL_PATCH: dict[str, ModelSpec] = {
    "P0": ModelSpec(
        name="P0",
        predictors=(),
        description="Null (uniform across patches)",
        parent=None,
    ),
    "P1": ModelSpec(
        name="P1",
        predictors=("is_current_patch",),
        description="Current-patch bias",
        parent="P0",
    ),
    "P2": ModelSpec(
        name="P2",
        predictors=(
            "is_current_patch",
            "reward_fraction_candidate_arm_last10_visits_patch",
        ),
        description="+ patch aggregate of candidate-arm recent reward fraction",
        parent="P1",
    ),
    "P3": ModelSpec(
        name="P3",
        predictors=(
            "is_current_patch",
            "reward_fraction_candidate_arm_last10_visits_patch",
            "swr_x_is_current_patch",
        ),
        description="+ SWR × current-patch interaction",
        parent="P2",
    ),
    "Pv": ModelSpec(
        name="Pv",
        predictors=(
            "is_current_patch",
            "reward_fraction_candidate_arm_last10_visits_patch",
            "task_reward_probability_candidate_arm_patch",
            "reward_belief_mean_candidate_arm_preoutcome_patch",
        ),
        description="+ patch aggregates of task reward probability and "
        "pre-outcome reward-belief mean",
        parent="P2",
    ),
}


# ── Event-source-restricted patch hierarchies (ContFrag pipeline) ──
#
# Mirror MODEL_PATCH's P0–P2 but drop P3: under ContFrag event-source
# restriction is_swr is constant, so the swr_x_* interactions collapse
# onto the main effects and are unidentifiable — same reason the arm
# hierarchy SWR/MUA versions stop at M4.

_P0_TO_P2 = {name: MODEL_PATCH[name] for name in ("P0", "P1", "P2")}
MODEL_PATCH_SWR: dict[str, ModelSpec] = dict(_P0_TO_P2)
MODEL_PATCH_MUA: dict[str, ModelSpec] = dict(_P0_TO_P2)

# ── Post-switch patch model ──
#
# Fit ONLY on events where ``did_last_completed_trip_switch_patch == 1``. On switch trials
# current_patch ≠ prev_patch, so they are identifiable (correlation
# ≈ -0.5, VIF < 2). On stay trials these are collinear (r = 0.95,
# VIF > 20) and must not be combined.
#
# Pilot result on 7 j16 sessions: ``docs/design/model_history.md``
# § "Post-switch patch model".

MODEL_PATCH_SWITCH: dict[str, ModelSpec] = {
    "PS0": ModelSpec(
        name="PS0",
        predictors=(),
        description="Null (switch events only)",
        parent=None,
    ),
    "PS1": ModelSpec(
        name="PS1",
        predictors=("is_current_patch",),
        description="Current-patch bias (switch events only)",
        parent="PS0",
    ),
    "PS2": ModelSpec(
        name="PS2",
        predictors=("is_current_patch", "is_prev_patch"),
        description="+ previous-patch suppression",
        parent="PS1",
    ),
    "PS3": ModelSpec(
        name="PS3",
        predictors=(
            "is_current_patch",
            "is_prev_patch",
            "swr_x_is_current_patch",
            "swr_x_is_prev_patch",
        ),
        description="+ SWR × patch interactions (switch events only)",
        parent="PS2",
    ),
}


# ── Choice-prediction models ──
#
# A DIFFERENT estimator again: a conditional logit on the animal's
# next-arm choice (``choice_prediction.fit_choice_model``), used to
# ask whether replay content predicts behavior beyond a behavioral
# baseline.
#
# These three are not a single linear nested chain: ``C_full`` nests
# both ``C_behavior`` (+ ``replay_fraction``) and ``C_replay_only``
# (+ the behavioral block). ``parent`` encodes the primary test —
# ``C_full`` vs ``C_behavior``, i.e. does replay add predictive power
# beyond behavior — while ``C_replay_only`` is a standalone
# replay-only reference (``parent=None``).
#
# Two predictors are deliberately excluded from the behavioral block:
# ``is_same_patch`` (near-collinear with candidate-arm distance) and
# ``distance_to_candidate_arm_cm`` itself (quasi-separation). The trade-off —
# the replay coefficient is then not cleanly distance-controlled — and the
# principled alternative are in ``docs/design/model_history.md``
# § "Choice models: the two excluded behavioral predictors".
# Callers should still drop any column absent from the choice dataset
# before fitting.

_CHOICE_BEHAVIOR = (
    "visit_recency_trials",
    "is_candidate_arm_never_visited",
    "reward_fraction_candidate_arm_last10_visits",
    "reward_belief_mean_candidate_arm_preoutcome",
    "candidate_arm_distance_rank",  # ranked choice-set distance (identifiable; replaces the
    # quasi-separating raw candidate-arm distance as the geometric baseline,
    # dictionary §4)
)

MODEL_CHOICE: dict[str, ModelSpec] = {
    "C_replay_only": ModelSpec(
        name="C_replay_only",
        predictors=("replay_fraction",),
        description="Replay content only",
        parent=None,
    ),
    "C_behavior": ModelSpec(
        name="C_behavior",
        predictors=_CHOICE_BEHAVIOR,
        description="Behavioral baseline (recency, recent reward rate, learned Q)",
        parent=None,
    ),
    "C_full": ModelSpec(
        name="C_full",
        predictors=(*_CHOICE_BEHAVIOR, "replay_fraction"),
        description="Behavioral baseline + replay content",
        parent="C_behavior",
    ),
    "C_full_swr_split": ModelSpec(
        name="C_full_swr_split",
        predictors=(
            *_CHOICE_BEHAVIOR,
            "replay_fraction_swr",
            "replay_fraction_non_swr",
        ),
        description=("Behavioral baseline + SWR-overlap and non-SWR replay separately"),
        parent="C_behavior",
    ),
}


# ── SWR-contrast ladders ────────────────────────────────────────────────────
# Relocated from scripts/replay_models/content/fit_swr_contrast_content.py so this
# module is the single source of truth for every model family. The runner imports
# the SWR_CONTRAST_* exports below and keeps only its data-assembly/fit code.


# --- Content is_swr-contrast ladder (conditional Poisson over 9 arms / 3 patches) ---
# name -> (predictors, scope)  scope: "split" (per is_swr split) | "pooled" (contrast)
ARMFE = [f"is_candidate_arm_{a}" for a in range(8)]
# ``candidate_arm_distance_rank`` is deliberately absent: its rank-1 level is
# identical to ``is_current_arm``, so carrying it makes every C*/CS*
# ``is_current_arm`` non-comparable with ``M1``/``C1_current``. Numbers:
# ``docs/design/model_history.md`` § "Content is_swr-contrast base: why
# candidate_arm_distance_rank is absent".
BASEc_NT = [
    *ARMFE,
    "is_current_arm",
    "is_prev_arm",
    *RECENCY_SPLINE_COLUMNS,
    "is_candidate_arm_never_visited",
]
_TSC = "log1p_time_since_stop_start_s_z_x_is_current_arm"
# Event-length control: z(log n_nonlocal_bins) crossed with the current and
# previous arm indicators, on every rung built on ``BASEc``; the ``nt`` twins
# keep ``BASEc_NT`` as the uncontrolled sensitivity fit. Why:
# ``docs/design/model_history.md`` § "Content is_swr-contrast base: the
# event-length control".
_LENC = "log_n_nonlocal_bins_z_x_is_current_arm"
_LENP = "log_n_nonlocal_bins_z_x_is_prev_arm"
BASEc = [*BASEc_NT, _TSC, _LENC, _LENP]
# SWR-specific arm baselines, on every pooled rung: SWR and non-SWR events each
# get their own arm fixed effects, so the swr_x term of a rung compares the two
# kinds of event at the same arm rather than absorbing SWR's shift of content
# onto the trunk arms. Why: ``docs/design/model_history.md`` § "Content
# is_swr-contrast: SWR-specific arm baselines".
SWR_ARMFE = [f"swr_x_{c}" for c in ARMFE]
BASEc_SWR = [*BASEc, *SWR_ARMFE]
BASEc_NT_SWR = [*BASEc_NT, *SWR_ARMFE]
SWR_CONTRAST_CONTENT_ARM_LADDER: dict[str, tuple[list[str], str]] = {
    "C0_armfe": (ARMFE, "split"),
    "C1_current": ([*ARMFE, "is_current_arm"], "split"),
    "C2_base": (BASEc, "split"),
    "C3_armreward": ([*BASEc, "reward_fraction_candidate_arm_last10_visits"], "split"),
    "C4_armvalue": ([*BASEc, "reward_belief_mean_candidate_arm_preoutcome"], "split"),
    "C5_lastrew": ([*BASEc, "is_last_rewarded_noncurrent_arm"], "split"),
    "C6_rpe": ([*BASEc, "rpe_postoutcome_z_x_is_current_arm"], "split"),
    "C7_value": (
        [
            *BASEc,
            "relative_value_switch_minus_stay_preoutcome_z_x_is_current_arm",
        ],
        "split",
    ),
    "C8_uncert": (
        [
            *BASEc,
            "reward_belief_differential_entropy_leaf_mean_preoutcome_z_x_is_current_arm",
        ],
        "split",
    ),
    "C9_update": (
        [
            *BASEc,
            "reward_belief_mean_update_l1_all_ports_postoutcome_z_x_is_current_arm",
        ],
        "split",
    ),
    "C10_periswitch": (
        [
            *BASEc,
            "periswitch_index_trials_z_x_is_current_arm",
            "is_periswitch_post_x_is_current_arm",
            "periswitch_index_trials_z_x_is_periswitch_post_x_is_current_arm",
        ],
        "split",
    ),
    "C11_block": (
        [*BASEc, "trials_since_block_change_z_x_is_current_arm"],
        "split",
    ),
    "C12_switchrate": (
        [
            *BASEc,
            "patch_switch_fraction_last5_completed_trips_z_x_is_current_arm",
        ],
        "split",
    ),
    # Every ``swr_x_`` coefficient on a ``BASEc`` rung is the LENGTH-ADJUSTED
    # (DIRECT) SWR effect; the ``nt`` twin on ``BASEc_NT`` holds the TOTAL SWR
    # effect. Both are shipped and reported side by side; neither supersedes the
    # other. Estimand argument: ``docs/design/model_history.md``
    # § "Content is_swr-contrast: the direct/total estimand of every swr_x term".
    "CS1_current": ([*BASEc_SWR, "swr_x_is_current_arm"], "pooled"),
    "CS1nt_current": ([*BASEc_NT_SWR, "swr_x_is_current_arm"], "pooled"),
    "CS2_prev": ([*BASEc_SWR, "swr_x_is_prev_arm"], "pooled"),
    "CS3_lastrew": (
        [
            *BASEc_SWR,
            "is_last_rewarded_noncurrent_arm",
            "swr_x_is_last_rewarded_noncurrent_arm",
        ],
        "pooled",
    ),
    "CS4_armreward": (
        [
            *BASEc_SWR,
            "reward_fraction_candidate_arm_last10_visits",
            "swr_x_reward_fraction_candidate_arm_last10_visits",
        ],
        "pooled",
    ),
    "CS4nt_armreward": (
        [
            *BASEc_NT_SWR,
            "reward_fraction_candidate_arm_last10_visits",
            "swr_x_reward_fraction_candidate_arm_last10_visits",
        ],
        "pooled",
    ),
    "CS5_armvalue": (
        [
            *BASEc_SWR,
            "reward_belief_mean_candidate_arm_preoutcome",
            "swr_x_reward_belief_mean_candidate_arm_preoutcome",
        ],
        "pooled",
    ),
    "CS5nt_armvalue": (
        [
            *BASEc_NT_SWR,
            "reward_belief_mean_candidate_arm_preoutcome",
            "swr_x_reward_belief_mean_candidate_arm_preoutcome",
        ],
        "pooled",
    ),
    # Discriminant vs Gillespie et al. 2021 (Neuron): their previous-goal
    # enrichment (Fig 8) is the reduction the graded-value avoidance must survive.
    # CS5b adds the previous-goal analog (is_last_rewarded_elsewhere + its SWR
    # interaction) on top of CS5, so the
    # ``swr_x_reward_belief_mean_candidate_arm_preoutcome`` term is read as the
    # value effect net of previous-goal. The rung is REFUSED as unidentified
    # (most fitted sessions are flagged separated); it is kept so the refusal is
    # reproducible, not because its coefficient is citable. Fitted values are
    # reported values (question 3.6, paper/reported/behavior.json) — do not duplicate
    # them here.
    "CS5b_valuevsprevgoal": (
        [
            *BASEc_SWR,
            "reward_belief_mean_candidate_arm_preoutcome",
            "swr_x_reward_belief_mean_candidate_arm_preoutcome",
            "is_last_rewarded_noncurrent_arm",
            "swr_x_is_last_rewarded_noncurrent_arm",
        ],
        "pooled",
    ),
    # Per-arm beta belief UNCERTAINTY (exploration). BASEc carries no value term, so
    # these rungs are construct-clean (beta uncertainty on the spatial base).
    # C13 (split): independent uncertainty coefficient on the SWR-only
    # and non-SWR-only subsets. CS6 (pooled): main = non-SWR effect, swr_x_ = the
    # formal SWR-vs-non-SWR difference. Mirrors the C4/CS5 value pair.
    "C13_armuncert": (
        [*BASEc, "reward_belief_variance_candidate_arm_preoutcome_z"],
        "split",
    ),
    "CS6_armuncert": (
        [
            *BASEc_SWR,
            "reward_belief_variance_candidate_arm_preoutcome_z",
            "swr_x_reward_belief_variance_candidate_arm_preoutcome_z",
        ],
        "pooled",
    ),
    "CS6nt_armuncert": (
        [
            *BASEc_NT_SWR,
            "reward_belief_variance_candidate_arm_preoutcome_z",
            "swr_x_reward_belief_variance_candidate_arm_preoutcome_z",
        ],
        "pooled",
    ),
}
SWR_CONTRAST_CONTENT_ARM_KEY_TERM = {
    "C1_current": "is_current_arm",
    "C2_base": "is_current_arm",
    "C3_armreward": "reward_fraction_candidate_arm_last10_visits",
    "C4_armvalue": "reward_belief_mean_candidate_arm_preoutcome",
    "C5_lastrew": "is_last_rewarded_noncurrent_arm",
    "C6_rpe": "rpe_postoutcome_z_x_is_current_arm",
    "C7_value": "relative_value_switch_minus_stay_preoutcome_z_x_is_current_arm",
    "C8_uncert": "reward_belief_differential_entropy_leaf_mean_preoutcome_z_x_is_current_arm",
    "C9_update": "reward_belief_mean_update_l1_all_ports_postoutcome_z_x_is_current_arm",
    "C10_periswitch": "periswitch_index_trials_z_x_is_current_arm",
    "C11_block": "trials_since_block_change_z_x_is_current_arm",
    "C12_switchrate": "patch_switch_fraction_last5_completed_trips_z_x_is_current_arm",
    "CS1_current": "swr_x_is_current_arm",
    "CS1nt_current": "swr_x_is_current_arm",
    "CS2_prev": "swr_x_is_prev_arm",
    "CS3_lastrew": "swr_x_is_last_rewarded_noncurrent_arm",
    "CS4_armreward": "swr_x_reward_fraction_candidate_arm_last10_visits",
    "CS4nt_armreward": "swr_x_reward_fraction_candidate_arm_last10_visits",
    "CS5_armvalue": "swr_x_reward_belief_mean_candidate_arm_preoutcome",
    "CS5nt_armvalue": "swr_x_reward_belief_mean_candidate_arm_preoutcome",
    "CS5b_valuevsprevgoal": "swr_x_reward_belief_mean_candidate_arm_preoutcome",
    "C13_armuncert": "reward_belief_variance_candidate_arm_preoutcome_z",
    "CS6_armuncert": "swr_x_reward_belief_variance_candidate_arm_preoutcome_z",
    "CS6nt_armuncert": "swr_x_reward_belief_variance_candidate_arm_preoutcome_z",
}
BASEc_PATCH_NT = [
    "is_current_patch",
    "is_prev_patch",
    "visit_recency_trials_patch",
    "is_patch_never_visited",
]
# Patch analogs of the arm within-stop-time and event-length controls (see BASEc).
_TSC_PATCH = "log1p_time_since_stop_start_s_z_x_is_current_patch"
_LENC_PATCH = "log_n_nonlocal_bins_z_x_is_current_patch"
_LENP_PATCH = "log_n_nonlocal_bins_z_x_is_prev_patch"
BASEc_PATCH = [*BASEc_PATCH_NT, _TSC_PATCH, _LENC_PATCH, _LENP_PATCH]
# ``CP2_olddecay`` and ``CPS3_olddecay`` were retired 2026-08-18; see
# ``docs/design/model_history.md`` § "Content patch is_swr-contrast: the retired
# CP2/CPS3 rungs".
_LR_PATCH = "is_last_rewarded_noncurrent_patch"
SWR_CONTRAST_CONTENT_PATCH_LADDER: dict[str, tuple[list[str], str]] = {
    "CP0_base": (BASEc_PATCH, "split"),
    "CP1_lastrew": ([*BASEc_PATCH, _LR_PATCH], "split"),
    "CP3_newgrowth": (
        [*BASEc_PATCH, "periswitch_index_trials_z_x_is_current_patch"],
        "split",
    ),
    "CP4_switchrate": (
        [
            *BASEc_PATCH,
            "patch_switch_fraction_last5_completed_trips_z_x_is_current_patch",
        ],
        "split",
    ),
    # Time- and length-controlled current-patch contrast (both inherited from
    # BASEc_PATCH) + uncontrolled twin, mirroring the arm CS1/CS1nt pair.
    "CPS1_current": ([*BASEc_PATCH, "swr_x_is_current_patch"], "pooled"),
    "CPS1nt_current": ([*BASEc_PATCH_NT, "swr_x_is_current_patch"], "pooled"),
    "CPS2_lastrew": (
        [*BASEc_PATCH, _LR_PATCH, "swr_x_is_last_rewarded_noncurrent_patch"],
        "pooled",
    ),
}
SWR_CONTRAST_CONTENT_PATCH_KEY_TERM = {
    "CP0_base": "is_current_patch",
    "CP1_lastrew": _LR_PATCH,
    "CP3_newgrowth": "periswitch_index_trials_z_x_is_current_patch",
    "CP4_switchrate": "patch_switch_fraction_last5_completed_trips_z_x_is_current_patch",
    "CPS1_current": "swr_x_is_current_patch",
    "CPS1nt_current": "swr_x_is_current_patch",
    "CPS2_lastrew": "swr_x_is_last_rewarded_noncurrent_patch",
}
SWR_CONTRAST_CONTENT_BASEC = BASEc
SWR_CONTRAST_CONTENT_BASEC_NT = BASEc_NT
SWR_CONTRAST_CONTENT_BASEC_PATCH = BASEc_PATCH
SWR_CONTRAST_CONTENT_BASEC_PATCH_NT = BASEc_PATCH_NT

# ── Phase-4 causal-hygiene: descriptive-rung allowlists ──
#
# These rungs carry a POST_OUTCOME (RPE / value-update — embeds the current reward) or
# FUTURE_REFERENCING (``periswitch_index_trials`` / ``is_periswitch_post`` —
# signs toward the NEXT switch)
# covariate that CANNOT be a forward predictor. They are RETAINED
# under an explicit *descriptive* claim (a value/RPE *association*, or a *peri-switch
# alignment*), NOT gated. The runners call ``assert_predictor_timing(descriptive=True)``
# for exactly these names; a NEW rung that introduces a leaky covariate but is NOT listed
# here fails the timing assertion (it is not silently promoted to a predictive claim).
# See docs/models_table.md and analysis.replay_models.covariate_timing.
# Contrast rungs fitted over the six leaf arms only, not all nine.
#
# The trunk arms carry a structural zero for every leaf-derived belief covariate
# (candidate-arm reward-belief mean, task reward probability, and
# reward-belief variance), so including them adds rows that
# say nothing about those covariates while manufacturing collinearity between
# them. Their persisted z units are now defined over the six reward-site arms;
# the nine-arm design still retains trunk response rows, but structural zeros no
# longer determine the scale of value/uncertainty coefficients.
#
# Restricted to the standalone contrast rungs, which are fitted one rung at a
# time and so can switch candidate sets individually. The arm-ladder belief
# rungs (Mv/Mu/Mvu) are nested -- their parents are M4 and Mu -- and changing
# the candidate set changes the conditional likelihood, so a leaf-only Mv
# cannot be compared to a nine-arm M4 by ΔAIC. They are instead compared to
# leaf-only M0-M4 fitted in the same run: ``fit_replay_content_models.py
# --leaf-only --models M0,M0a,M1,M2,M3,M4,Mv,Mu,Mvu`` restricts the whole chain
# to the six leaves, so every rung in it shares one six-category likelihood.
LEAF_ONLY_CONTRAST_RUNGS = frozenset(
    {
        "C4_armvalue",
        "C13_armuncert",
        "CS5_armvalue",
        "CS5nt_armvalue",
        "CS5b_valuevsprevgoal",
        "CS6_armuncert",
        "CS6nt_armuncert",
    }
)
LEAF_ONLY_N_CATEGORIES = N_LEAF_ARMS
# Arm fixed effects for a leaf-only fit: five dummies for six leaves, arm 5 the
# reference. The nine-arm set (is_candidate_arm_0..7) is rank-deficient once the trunks are
# gone -- is_candidate_arm_6 and is_candidate_arm_7 are then identically zero -- so a leaf-only rung
# carrying it does not fit at all.
LEAF_ONLY_ARM_FE_PREDICTORS: tuple[str, ...] = tuple(
    f"is_candidate_arm_{i}" for i in range(5)
)


def leaf_only_predictors(predictors) -> list[str]:
    """Drop the arm fixed effects (and their SWR-specific twins) that are
    structurally zero on a leaf-only fit."""
    dropped = set(ARM_FE_PREDICTORS) - set(LEAF_ONLY_ARM_FE_PREDICTORS)
    dropped |= {f"swr_x_{p}" for p in dropped}
    return [p for p in predictors if p not in dropped]


def rung_predictors(spec: ModelSpec, leaf_only: bool) -> list[str]:
    """Predictors one rung is fitted with, under the run's candidate set.

    On a leaf-only fit the arm dummies for arms 5-7 are identically zero (arm 5
    becomes the reference and the two trunk dummies have no rows left), so the
    design is rank-deficient unless they are dropped.

    Parameters
    ----------
    spec : ModelSpec
        The rung's specification.
    leaf_only : bool
        Whether the fit conditions on the six leaf arms.

    Returns
    -------
    list[str]
        Column names for this rung's design matrix.
    """
    predictors = list(spec.predictors)
    return leaf_only_predictors(predictors) if leaf_only else predictors


def restrict_to_leaf_arms(long_df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the six leaf-arm candidate rows of every event.

    The trunk rows are dropped, not folded into the leaves: each retained row
    keeps the allocation it had over the nine candidates, so an event whose
    replay ran along a trunk contributes correspondingly less mass to the
    conditional likelihood.

    Parameters
    ----------
    long_df : pd.DataFrame
        Long-format event × candidate-arm frame carrying ``candidate_arm``.

    Returns
    -------
    pd.DataFrame
        The leaf-arm rows, with a fresh index.

    Raises
    ------
    ValueError
        If ``candidate_arm`` is absent.
    """
    require_columns(long_df, ["candidate_arm"], "the leaf-only fit's frame")
    leaves = long_df["candidate_arm"] < LEAF_ONLY_N_CATEGORIES
    return long_df.loc[leaves].reset_index(drop=True)


def leaf_only_cohort(
    long_df: pd.DataFrame,
    *,
    response_col: str,
    response: str,
    event_col: str = "event_id",
) -> tuple[pd.DataFrame, bool]:
    """Restrict a cohort to the leaf arms and put its response on that support.

    A fraction is a share of the event's whole nine-arm mass, and the
    conditional likelihood weights an event by the total it carries, so keeping
    the persisted fractions after dropping the trunk rows would weight an event
    by its leaf share. That share is not balanced across the comparisons these
    ladders exist for -- SWR events put a substantially larger part of their
    bins on the trunks than non-SWR events do -- so it is rescaled to unit mass
    over the six leaves. A count response is left alone: weighting an event by
    its number of decoded timebins is what the count response means.

    Parameters
    ----------
    long_df : pd.DataFrame
        Long-format event x candidate-arm cohort, all nine arms.
    response_col : str
        The resolved response column.
    response : str
        The ``--response`` value the column came from, one of
        :data:`~continuum_swr_replay.analysis.event_tables.content_response.RESPONSE_CHOICES`.
    event_col : str, optional
        Event grouping key.

    Returns
    -------
    pd.DataFrame
        The leaf-arm rows, with the response rescaled when it is a fraction.
    bool
        Whether the response was rescaled, for the fit rows and the provenance.
    """
    leaves = restrict_to_leaf_arms(long_df)
    if response != "fraction":
        return leaves, False
    return (
        renormalize_fraction_over_candidates(
            leaves, response_col=response_col, event_col=event_col
        ),
        True,
    )


DESCRIPTIVE_CONTENT_RUNGS = frozenset(
    {
        "C6_rpe",
        "C9_update",  # POST_OUTCOME: RPE / value-update association
        "C10_periswitch",  # FUTURE_REFERENCING: peri-switch alignment
        "CP3_newgrowth",
    }
)
# ── Content estimator comparison ──
#
# The rungs the three content estimators (conditional Poisson on counts, on
# fractions, and the Dirichlet-multinomial) are compared on, each with the parent
# its AIC is differenced against.

#: Candidate categories of a nine-arm content fit (six leaves and three trunks).
N_ARM_CATEGORIES = 9

#: Key term the estimator-agreement figure plots for each ``MODEL_HIERARCHY``
#: rung: the LAST predictor the rung adds to its parent. ``M2`` and ``M3`` add
#: exactly one (``is_prev_arm``, the arm reward fraction); ``M4`` adds four -- the
#: three recency-spline columns and ``is_candidate_arm_never_visited`` -- and the
#: novelty indicator is the interpretable one of those. Every added term is still
#: in the comparison's tables; this map only chooses figure panels. The contrast
#: rungs take theirs from :data:`SWR_CONTRAST_CONTENT_ARM_KEY_TERM`.
_HIERARCHY_KEY_TERMS = {
    "M2": "is_prev_arm",
    "M3": "reward_fraction_candidate_arm_last10_visits",
    "M4": "is_candidate_arm_never_visited",
}


@dataclass(frozen=True)
class ComparisonRung:
    """One model to fit with all three content estimators.

    Attributes
    ----------
    name : str
        Row label in every output.
    predictors : tuple of str
        Category-varying predictor columns, already reduced by
        :func:`leaf_only_predictors` where ``leaf_only`` is set.
    parent : str or None
        Rung whose ``aic_equalized`` this one is differenced against, per
        session and per estimator. ``None`` for a rung fit only as a parent.
    leaf_only : bool
        Fit over the six leaf arms only (trunks carry structural zeros for the
        belief covariates). The fraction response is renormalized to unit mass
        over the retained leaves; the counts keep their timebin weighting.
    key_term : str or None
        The coefficient the agreement figure plots for this rung.
    """

    name: str
    predictors: tuple[str, ...]
    parent: str | None = None
    leaf_only: bool = False
    key_term: str | None = None

    @property
    def n_categories(self) -> int:
        """Candidate categories per event under this rung's likelihood."""
        return LEAF_ONLY_N_CATEGORIES if self.leaf_only else N_ARM_CATEGORIES


def _hierarchy_comparison_rung(name: str, parent: str | None) -> ComparisonRung:
    """A ``MODEL_HIERARCHY`` rung as a comparison rung (never leaf-only)."""
    return ComparisonRung(
        name=name,
        predictors=tuple(MODEL_HIERARCHY[name].predictors),
        parent=parent,
        leaf_only=False,
        key_term=_HIERARCHY_KEY_TERMS.get(name),
    )


def _contrast_comparison_rung(
    name: str, parent: str | None, *, spec_name: str | None = None
) -> ComparisonRung:
    """An is_swr-contrast rung as a comparison rung, honoring leaf-only scope."""
    source = spec_name or name
    predictors, _scope = SWR_CONTRAST_CONTENT_ARM_LADDER[source]
    leaf_only = source in LEAF_ONLY_CONTRAST_RUNGS or name.endswith("_leaf")
    resolved = leaf_only_predictors(predictors) if leaf_only else list(predictors)
    return ComparisonRung(
        name=name,
        predictors=tuple(resolved),
        parent=parent,
        leaf_only=leaf_only,
        key_term=SWR_CONTRAST_CONTENT_ARM_KEY_TERM.get(source),
    )


# M2 and the three C2_base fits carry no ``delta_aic`` row of their own.
# ``C2_base_leaf`` is the six-leaf refit of the same base -- a leaf-only rung's
# AIC lives on a six-category likelihood and cannot be differenced against a
# nine-arm one. ``CS5_armvalue``'s parent, ``C2_base_swr_leaf``, is that refit
# plus the SWR-specific arm baselines the rung carries, so its ``delta_aic``
# prices only the two value terms.
CONTENT_ESTIMATOR_COMPARISON_RUNGS: tuple[ComparisonRung, ...] = (
    _hierarchy_comparison_rung("M2", None),
    _hierarchy_comparison_rung("M3", "M2"),
    _hierarchy_comparison_rung("M4", "M3"),
    _contrast_comparison_rung("C2_base", None),
    _contrast_comparison_rung("C2_base_leaf", None, spec_name="C2_base"),
    ComparisonRung(
        name="C2_base_swr_leaf",
        predictors=tuple(leaf_only_predictors(BASEc_SWR)),
        leaf_only=True,
    ),
    _contrast_comparison_rung("CS1_current", "C2_base"),
    _contrast_comparison_rung("CS4_armreward", "C2_base"),
    _contrast_comparison_rung("CS5_armvalue", "C2_base_swr_leaf"),
)


def resolve_comparison_rungs(
    names: Iterable[str] | None,
) -> tuple[ComparisonRung, ...]:
    """Select comparison rungs by name, pulling in every parent they need.

    Parameters
    ----------
    names : iterable of str, optional
        Rung names. ``None`` selects :data:`CONTENT_ESTIMATOR_COMPARISON_RUNGS`
        whole.

    Returns
    -------
    tuple of ComparisonRung
        In :data:`CONTENT_ESTIMATOR_COMPARISON_RUNGS` order, so a parent is
        always fit before the rung that differences against it.

    Raises
    ------
    ValueError
        If a name is not a comparison rung.
    """
    catalog = {rung.name: rung for rung in CONTENT_ESTIMATOR_COMPARISON_RUNGS}
    if names is None:
        return CONTENT_ESTIMATOR_COMPARISON_RUNGS
    names = list(names)
    unknown = [name for name in names if name not in catalog]
    if unknown:
        raise ValueError(f"unknown rung(s) {unknown}; available: {sorted(catalog)}")
    wanted = set(names)
    for name in list(wanted):
        parent = catalog[name].parent
        if parent is not None:
            wanted.add(parent)
    return tuple(
        rung for rung in CONTENT_ESTIMATOR_COMPARISON_RUNGS if rung.name in wanted
    )


# ── Arm fixed effects ──


def add_arm_fixed_effects(
    df: pd.DataFrame,
    arm_col: str = "candidate_arm",
) -> pd.DataFrame:
    """Add the arm fixed-effect dummy columns named by ``ARM_FE_PREDICTORS``.

    ``arm_fe_k`` is ``1`` where ``df[arm_col] == k`` and ``0`` otherwise.
    The dropped reference arm (the ninth) is absent from
    ``ARM_FE_PREDICTORS`` — including all nine dummies would be
    collinear with the conditional-Poisson per-event normalization.

    The columns are added in place and ``df`` is returned (matching
    the in-place contract of :func:`add_trial_context`). Existing
    ``arm_fe_*`` columns are overwritten.

    Parameters
    ----------
    df : pd.DataFrame
        Long-format event-arm frame. Must carry ``arm_col``.
    arm_col : str
        Integer arm-id column (``"candidate_arm"`` in the canonical event-arm
        table, ``"arm_id"`` in simulator output).

    Returns
    -------
    pd.DataFrame
        ``df`` with the dummy columns added.
    """
    require_columns(df, [arm_col], "add_arm_fixed_effects's frame")
    arm = df[arm_col].to_numpy()
    for k, col in enumerate(ARM_FE_PREDICTORS):
        df[col] = (arm == k).astype(np.int8)
    return df
