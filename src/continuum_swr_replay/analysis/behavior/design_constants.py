"""Design constants shared by the covariate builders and the model ladders.

Both sides of the pipeline need the same numbers: the builders that write the
persisted columns (how many reward lags, what the basis columns are called) and the ladders in :mod:`model_specs` that name those
columns in formulas. Keeping the constants here lets a builder read them
without importing the fitted specification, so the persisted table stays
independent of which rungs happen to be fit (enforced by
``tests/repository/test_import_layering.py``).

Constants only: no functions, and no imports from the rest of the package, so
this module can sit at the bottom of the import graph.
"""

from __future__ import annotations

__all__ = [
    "ARM_FE_PREDICTORS",
    "RATE_BIN_S",
    "N_HISTORY_BASIS",
    "N_HISTORY_LAGS",
    "N_REWARD_LAGS",
    "RECENCY_SPLINE_BOUNDS",
    "RECENCY_SPLINE_COLUMNS",
    "RECENCY_SPLINE_KNOTS",
    "REWARD_HISTORY_COLUMNS",
    "REWARD_HISTORY_INCOMPLETE",
    "REWARD_HISTORY_N_BASIS",
    "REWARD_HISTORY_N_LAGS",
]


# ── Arm fixed effects ──
#
# Eight indicator columns ``is_candidate_arm_0`` … ``is_candidate_arm_7`` (``arm_fe_k`` =
# 1 iff ``arm == k``). Arm 8 is the dropped reference category — with
# all nine dummies the set is collinear with the conditional
# likelihood's per-event normalization. These are generated at fit
# time from the canonical ``arm`` column by
# ``replay_models.model_specs.add_arm_fixed_effects`` (they are not stored in the
# canonical event-arm table).
ARM_FE_PREDICTORS: tuple[str, ...] = tuple(f"is_candidate_arm_{a}" for a in range(8))


# ── Visit-recency spline ──
#
# Natural-cubic-spline basis for visit recency, on the raw trial-count scale,
# masked to the arms where recency is not already determined by
# ``is_current_arm`` / ``is_prev_arm``, with one basis column dropped as
# reference. Why masked, why fixed global knots, and the raw-vs-log1p
# measurement: ``docs/design/model_history.md`` § "Visit-recency spline".
#
# Interior knot positions (in trial counts) and clamp bounds for the natural
# cubic spline on visit recency. The two knots (12, 40 trials) place flexibility
# across the bulk of the recency distribution; the bounds (3, 200) clamp
# extreme/right-censored recencies before the basis is evaluated. Values are
# empirical (chosen for the observed recency distribution), not derived — retune
# them together if the recency scale changes.
RECENCY_SPLINE_KNOTS: tuple[float, float] = (12.0, 40.0)
RECENCY_SPLINE_BOUNDS: tuple[float, float] = (3.0, 200.0)
RECENCY_SPLINE_COLUMNS: tuple[str, ...] = (
    "visit_recency_trials_event_leaf_centered_spline_1",
    "visit_recency_trials_event_leaf_centered_spline_2",
    "visit_recency_trials_event_leaf_centered_spline_3",
)


# ── Reward-history raised-cosine basis ──
#
# The smooth replacement for the ten per-lag dummies: the same known-outcome lag
# vector projected onto log-spaced raised-cosine bumps, each normalized over the
# lags actually known at the query time. Features are weighted reward fractions
# in [0, 1] (coefficients per unit rate, not per SD). Feature 0 is the
# recent-reward component: its bump weights the newest outcomes most (about
# 0.33 / 0.26 / 0.17 / 0.11 on lags 1-4 when all ten are known), so it is not the
# lag-1 outcome alone. ``REWARD_HISTORY_INCOMPLETE`` flags stops whose slowest
# bump has no known outcome in its support (fewer than two known outcomes) and
# whose features were therefore zero-filled -- a structural-missingness nuisance
# main effect, not a behavioral quantity to report.
REWARD_HISTORY_N_LAGS = 10
REWARD_HISTORY_N_BASIS = 3
REWARD_HISTORY_COLUMNS = (
    "reward_history_rcos_0",
    "reward_history_rcos_1",
    "reward_history_rcos_2",
)
REWARD_HISTORY_INCOMPLETE = "reward_history_incomplete"

# Span of the reward-history basis: the number of persisted known-outcome lag
# columns the bumps are built over (``reward_basis_from_lags``).
N_REWARD_LAGS = REWARD_HISTORY_N_LAGS


# ── Rate designs ──
#
# The width of a rate design's time bin. Fine bins are needed for the
# event-history terms and the time-rescaling check.
RATE_BIN_S = 0.015  # 15 ms (refractory <60 ms, bursty ~100 ms)
# The short history window: 10 lags of RATE_BIN_S = 150 ms after a past event.
N_HISTORY_LAGS = 10
# Raised-cosine bumps over the short window (``history_basis.py``).
N_HISTORY_BASIS = 4
# The long history window: 67 lags of RATE_BIN_S = 1.005 s after a past event,
# for a history that reaches past the short window. Six
# log-spaced bumps keep about the short basis's resolution: neighboring centers
# are exp(log(67) / 5) = 2.3x apart in lag (short: exp(log(10) / 3) = 2.2x), so
# the bumps sit near 15, 35, 80, 185, 430 and 1005 ms.
N_CROSS_LONG_LAGS = 67
N_CROSS_LONG_BASIS = 6
