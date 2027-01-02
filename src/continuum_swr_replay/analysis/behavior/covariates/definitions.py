"""Machine-readable scientific definitions for model-facing covariates.

The naming registry records how legacy columns became canonical columns.  This
catalog records what the canonical quantities *mean*.  It is intentionally
limited to scientific predictors/labels rather than every diagnostic column.
Model and timing tests use it so a fitted covariate cannot exist only as an
unexplained string in a formula.

``producer`` names the code that *emits the column onto the model table*. For
behavioral-model value covariates (the ``reward_belief_*`` /
``task_reward_probability_*`` family) that emitter is a *join*: the quantity is
fitted upstream by the Beta-Bernoulli behavioral model in
``analysis/behavior/covariates/qvals_table.py`` (persisted as ``qvals_table``) and merged
onto event-arm rows here. Their ``producer`` names both altitudes so a reader is
not sent to the joiner expecting the model.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum

import pandas as pd

from ..design_constants import (
    N_REWARD_LAGS,
    REWARD_HISTORY_COLUMNS,
    REWARD_HISTORY_INCOMPLETE,
)


class Availability(StrEnum):
    """Earliest inferentially safe availability class."""

    PRE_OUTCOME = "pre_outcome"
    POST_CHOICE = "post_choice_pre_outcome"
    POST_OUTCOME = "post_outcome"
    FUTURE_REFERENCING = "future_referencing"


class QueryClock(StrEnum):
    """Physical or logical clock at which a value is evaluated."""

    EVENT_START = "event_start"
    STOP_START = "stop_start"
    GOAL_ARRIVAL = "goal_arrival"
    OUTCOME_AVAILABILITY = "outcome_availability"
    MODEL_PREOUTCOME_STATE = "behavioral_model_preoutcome_state"
    EVENT_RESPONSE = "event_response"
    #: The left edge of a time bin inside a well visit (the visit rate series).
    VISIT_BIN = "visit_bin_left_edge"
    #: The first at-risk instant of such a bin (its left edge, or the end of an
    #: event ongoing there): the clock of the event history.
    VISIT_BIN_FIRST_AT_RISK = "visit_bin_first_at_risk_instant"
    FUTURE_CHOICE = "future_choice"


@dataclass(frozen=True, slots=True)
class CovariateDefinition:
    """Scientific contract for one canonical model-facing quantity.

    ``qvals_sourced`` is True when the value is joined from ``qvals_table``
    by ``stop_id``, so it is NaN on every stop with no qvals row (the qvals
    gap). ``qvals_row_gated`` is True when it is NaN *exactly* there, so its
    NaN alone says the stop has no qvals row; every row-gated covariate is
    qvals-sourced. A qvals-sourced covariate that is not row-gated is also NaN
    on stops that do have a row: the switch-minus-stay value and the
    belief-update magnitudes, which ``qvals_table`` masks next to a gap in the
    behavioral model's trials. The peri-switch fields would also be NaN in an
    epoch with no patch switch; no analyzed epoch lacks one (checked 2026-10-24).
    The current-outcome flags are not qvals-sourced: the event and stop tables
    carry them on stops with no qvals row too.
    """

    name: str
    description: str
    grain: str
    units: str
    query_clock: QueryClock
    availability: Availability
    support: str
    window: str | None
    missingness: str
    structural_zero: str | None
    producer: str
    qvals_sourced: bool = False
    qvals_row_gated: bool = False


def _definition(
    name: str,
    description: str,
    *,
    grain: str,
    units: str,
    clock: QueryClock,
    availability: Availability,
    support: str,
    producer: str,
    window: str | None = None,
    missingness: str = "unavailable at the declared query clock",
    structural_zero: str | None = None,
    qvals_sourced: bool = False,
    qvals_row_gated: bool = False,
) -> CovariateDefinition:
    return CovariateDefinition(
        name=name,
        description=description,
        grain=grain,
        units=units,
        query_clock=clock,
        availability=availability,
        support=support,
        window=window,
        missingness=missingness,
        structural_zero=structural_zero,
        producer=producer,
        # A row-gated value is NaN on the stops with no qvals row, so it is
        # qvals-sourced by definition.
        qvals_sourced=qvals_sourced or qvals_row_gated,
        qvals_row_gated=qvals_row_gated,
    )


_EVENT_ARM = "event × candidate_arm"
_STOP = "immobility stop"
_TRIAL_STOP = "behavioral-model trial broadcast at stop start"
# Absolute clock readings, not durations: only differences between them are
# interpretable, so they must never be standardized or entered as a predictor.
# The units string is load-bearing -- ``covariate_timing`` derives its
# absolute-clock deny set from it, so tagging a column with it is what keeps the
# raw clock out of every model.
ABSOLUTE_SECONDS_UNITS = "seconds on the absolute session clock (differences only)"

# The quantities of availability POST_CHOICE use a pre-outcome model state
# (or the visits before), but selecting one port needs the realized
# destination at goal arrival. The enforcement registry places them in its
# POST_OUTCOME gate by default, and admits them on bins inside the well visit
# (``assert_predictor_timing(..., in_visit_bin=True)``); the scientific catalog
# preserves their true earliest availability. ``POST_CHOICE_COVARIATES`` is
# derived from the catalog below.
_VISIT = "well visit (port experience), constant over its bins"

_DEFINITIONS = [
    _definition(
        "is_current_arm",
        "Candidate arm is the arm of the well being visited when the event "
        "starts (the single well arm occupied throughout the event, or the "
        "visit's well for an event that crosses the final poke-out).",
        grain=_EVENT_ARM,
        units="binary indicator",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="all nine candidate arms",
        producer="covariates.candidate_arm.attach_candidate_arm_covariates",
        missingness="event does not start inside a well visit",
    ),
    _definition(
        "is_prev_arm",
        "Candidate arm is the origin arm of the most recently completed trip.",
        grain=_EVENT_ARM,
        units="binary indicator",
        clock=QueryClock.GOAL_ARRIVAL,
        availability=Availability.PRE_OUTCOME,
        support="all nine candidate arms",
        producer="covariates.candidate_arm.attach_candidate_arm_covariates",
        missingness="no completed trip; encoded as all-zero candidate indicators",
    ),
    _definition(
        "is_last_rewarded_arm",
        "Candidate arm is the most recent arm with an outcome-known reward.",
        grain=_EVENT_ARM,
        units="binary indicator",
        clock=QueryClock.OUTCOME_AVAILABILITY,
        availability=Availability.PRE_OUTCOME,
        support="all nine candidate arms",
        producer="covariates.candidate_arm.attach_candidate_arm_covariates",
        missingness="no known reward; encoded as all-zero candidate indicators",
    ),
    _definition(
        "is_last_rewarded_noncurrent_arm",
        "Last-rewarded-arm indicator restricted to a noncurrent arm.",
        grain=_EVENT_ARM,
        units="binary indicator",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="all nine candidate arms",
        producer="covariates.candidate_arm.attach_candidate_arm_covariates",
        missingness="current occupancy is unresolved",
    ),
    _definition(
        "is_same_patch_as_current",
        "Candidate arm belongs to the patch of the well being visited when the "
        "event starts.",
        grain=_EVENT_ARM,
        units="binary indicator",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="all nine candidate arms",
        producer="covariates.candidate_arm.attach_candidate_arm_covariates",
        missingness="event does not start inside a well visit",
    ),
    _definition(
        "distance_to_candidate_arm_cm",
        "Shortest graph distance from the occupied well node to either endpoint of the candidate segment.",
        grain=_EVENT_ARM,
        units="cm",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="all nine candidate arms",
        producer="covariates.candidate_arm._distance_and_rank_by_event",
        missingness="event does not start inside a well visit",
    ),
    _definition(
        "candidate_arm_distance_rank",
        "Rank of candidate-arm graph distance among all nine task arms.",
        grain=_EVENT_ARM,
        units="ordinal rank",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="all nine candidate arms",
        producer="covariates.candidate_arm._distance_and_rank_by_event",
        missingness="event does not start inside a well visit",
    ),
    _definition(
        "visit_recency_trials",
        "Arrived port-experience count since the candidate reward-site arm was last visited, including the starting port.",
        grain=_EVENT_ARM,
        units="port experiences",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="six leaf arms; trunks are off-support",
        producer="covariates.history.visit_recency_and_never_visited_all_events",
        window="all arrivals through event start",
        missingness="query precedes the observed starting-port occupancy",
        structural_zero="trunk arms",
    ),
    _definition(
        "is_candidate_arm_never_visited",
        "Candidate reward-site arm has not been visited by event start (the "
        "starting-port experience counts as a visit).",
        grain=_EVENT_ARM,
        units="binary indicator",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="six leaf arms; trunks are off-support",
        producer="covariates.history.visit_recency_and_never_visited_all_events",
        window="all arrivals through event start",
        missingness="query precedes the observed starting-port occupancy",
        structural_zero="trunk arms",
    ),
    _definition(
        "reward_count_candidate_arm_last10_known_trials",
        "Rewards delivered on the candidate arm among the last ten outcome-known port experiences overall, including the starting port only when its outcome was observed.",
        grain=_EVENT_ARM,
        units="reward count",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="six leaf arms; trunks are off-support",
        producer="covariates.history.rolling_reward_count_all_events",
        window="last 10 outcome-known port experiences",
        missingness="no outcome-known port experience yet",
        structural_zero="trunk arms after history begins",
    ),
    _definition(
        "reward_fraction_candidate_arm_last10_visits",
        "Fraction rewarded among the last ten outcome-known visits to the "
        "candidate arm, including the starting port only when its outcome was observed.",
        grain=_EVENT_ARM,
        units="fraction",
        clock=QueryClock.EVENT_START,
        availability=Availability.PRE_OUTCOME,
        support="six leaf arms; trunks are off-support",
        producer="covariates.history.recent_reward_rate_all_events",
        window="last 10 visits to that arm with known outcomes",
        missingness="no outcome-known port experience yet",
        structural_zero="trunks and never-visited leaves after history begins",
    ),
    _definition(
        "task_reward_probability_candidate_arm",
        "Scheduled task reward probability for the candidate reward-site arm.",
        grain=_EVENT_ARM,
        units="probability",
        clock=QueryClock.STOP_START,
        availability=Availability.PRE_OUTCOME,
        support="six leaf arms; trunks are off-support",
        producer="analysis.behavior.covariates.qvals_table (Beta-Bernoulli fit) -> joined by covariates.history.attach_contingency_value_block",
        missingness="no qvals row for the stop",
        structural_zero="trunk arms when the qvals row is present",
        qvals_row_gated=True,
    ),
    _definition(
        "reward_belief_mean_candidate_arm_preoutcome",
        "Pre-outcome Beta-model mean reward belief for the candidate arm.",
        grain=_EVENT_ARM,
        units="probability",
        clock=QueryClock.MODEL_PREOUTCOME_STATE,
        availability=Availability.PRE_OUTCOME,
        support="six leaf arms; trunks are off-support",
        producer="analysis.behavior.covariates.qvals_table (Beta-Bernoulli fit) -> joined by covariates.history.attach_contingency_value_block",
        missingness="no qvals row for the stop",
        structural_zero="trunk arms when the qvals row is present",
        qvals_row_gated=True,
    ),
    _definition(
        "reward_belief_variance_candidate_arm_preoutcome",
        "Pre-outcome Beta-model reward-belief variance for the candidate arm.",
        grain=_EVENT_ARM,
        units="probability squared",
        clock=QueryClock.MODEL_PREOUTCOME_STATE,
        availability=Availability.PRE_OUTCOME,
        support="six leaf arms; trunks are off-support",
        producer="analysis.behavior.covariates.qvals_table (Beta-Bernoulli fit) -> joined by covariates.history.attach_arm_uncertainty",
        missingness="no qvals row for the stop",
        structural_zero="trunk arms when the qvals row is present",
        qvals_row_gated=True,
    ),
    _definition(
        "reward_fraction_last10_known_trials",
        "Fraction rewarded among the ten most recent outcome-known port experiences, including the starting port only when its outcome was observed.",
        grain=_STOP,
        units="fraction",
        clock=QueryClock.STOP_START,
        availability=Availability.PRE_OUTCOME,
        support="all stops",
        producer="covariates.history.recent_trial_reward_rate",
        window="last 10 outcome-known port experiences",
        missingness="no outcome-known port experience yet",
    ),
    _definition(
        "patch_switch_fraction_last5_completed_trips",
        "Fraction of the five most recently arrived trips that changed patch, including the latest arrival.",
        grain=_STOP,
        units="fraction",
        clock=QueryClock.GOAL_ARRIVAL,
        availability=Availability.PRE_OUTCOME,
        support="stops after at least one completed arrival",
        producer="covariates.history.canonical_trial_switch_history",
        window="last 5 completed arrivals",
        missingness="no completed arrival yet",
    ),
    _definition(
        "leaky_q_value_diff",
        "Pre-update difference between the largest and second-largest fixed-alpha local action values.",
        grain=_STOP,
        units="reward probability difference",
        clock=QueryClock.GOAL_ARRIVAL,
        availability=Availability.PRE_OUTCOME,
        support="stops after at least one completed arrival",
        producer="covariates.history.canonical_port_value_history",
        window="initial-port outcome and earlier destination outcomes; alpha=0.3",
        missingness="no completed arrival yet",
    ),
    _definition(
        "last_well_arrival_time_s",
        "Absolute session time at which the animal arrived at the well occupied at the start of the stop.",
        grain=_STOP,
        units=ABSOLUTE_SECONDS_UNITS,
        clock=QueryClock.GOAL_ARRIVAL,
        availability=Availability.PRE_OUTCOME,
        support="stops after at least one completed arrival",
        producer="covariates.context.add_trial_context -> event_tables.stop_table.build_stop_table",
        missingness="no completed arrival at the bout start",
    ),
    _definition(
        "outcome_known_time_s",
        "Absolute session time at which the outcome of that arrival became physically observable: pump onset when rewarded, the canonical latency/poke-out boundary when omitted.",
        grain=_STOP,
        units=ABSOLUTE_SECONDS_UNITS,
        clock=QueryClock.OUTCOME_AVAILABILITY,
        availability=Availability.POST_OUTCOME,
        support="stops after at least one completed arrival",
        producer="covariates.context.add_trial_context -> event_tables.stop_table.build_stop_table",
        missingness="no completed arrival at the bout start",
    ),
    _definition(
        "omission_streak",
        "Number of consecutive omissions in the physically known reward-lag vector.",
        grain=_STOP,
        units="trial count",
        clock=QueryClock.STOP_START,
        availability=Availability.PRE_OUTCOME,
        support="all stops with known lag 1",
        producer="covariates.history.value_uncertainty._omission_streak",
        window="known_reward_outcome_lag_1 through lag_10",
        missingness="lag 1 is unavailable",
    ),
    _definition(
        "rpe_postoutcome",
        "Realized reward minus the chosen-arm pre-outcome Beta belief mean.",
        grain=_TRIAL_STOP,
        units="reward probability difference",
        clock=QueryClock.OUTCOME_AVAILABILITY,
        availability=Availability.POST_OUTCOME,
        support="qvals-mapped stops",
        producer="analysis.behavior.covariates.qvals_table.add_experienced_value_columns",
        missingness="no qvals row for the stop",
        qvals_row_gated=True,
    ),
    _definition(
        "reward_belief_mean_update_l1_all_ports_postoutcome",
        "L1 magnitude of the current trial's Beta-belief mean update over all six ports.",
        grain=_TRIAL_STOP,
        units="summed absolute probability change",
        clock=QueryClock.OUTCOME_AVAILABILITY,
        availability=Availability.POST_OUTCOME,
        support="qvals-mapped stops",
        producer="analysis.behavior.covariates.qvals_table canonical ingestion adapter",
        missingness=(
            "no qvals row for the stop, or masked by qvals_table next to a "
            "behavioral-model trial gap"
        ),
        qvals_sourced=True,
    ),
    _definition(
        "relative_value_switch_minus_stay_preoutcome",
        "Pre-outcome switch value minus stay value for the current trial.",
        grain=_TRIAL_STOP,
        units="reward-belief value difference",
        clock=QueryClock.MODEL_PREOUTCOME_STATE,
        availability=Availability.PRE_OUTCOME,
        support="qvals-mapped stops",
        producer="analysis.behavior.covariates._spatial_bandit_rl via qvals adapter",
        missingness=(
            "no qvals row for the stop, or masked by qvals_table next to a "
            "behavioral-model trial gap"
        ),
        qvals_sourced=True,
    ),
    _definition(
        "reward_belief_differential_entropy_leaf_mean_preoutcome",
        "Mean differential entropy of the six pre-outcome Beta reward beliefs.",
        grain=_TRIAL_STOP,
        units="nats",
        clock=QueryClock.MODEL_PREOUTCOME_STATE,
        availability=Availability.PRE_OUTCOME,
        support="qvals-mapped stops",
        producer="analysis.behavior.covariates.qvals_table.add_beta_belief_entropy",
        missingness="no qvals row for the stop",
        qvals_row_gated=True,
    ),
    _definition(
        "periswitch_index_trials",
        "Signed distance to the nearest patch switch, including future switches.",
        grain=_TRIAL_STOP,
        units="trials",
        clock=QueryClock.FUTURE_CHOICE,
        availability=Availability.FUTURE_REFERENCING,
        support="sessions with at least one patch switch",
        producer="analysis.behavior.covariates.qvals_table.peri_switch_index",
        missingness="no qvals row for the stop, or no patch switch in the session",
        qvals_row_gated=True,
    ),
    _definition(
        "is_periswitch_post",
        "Nearest patch switch lies at or before the indexed trial.",
        grain=_TRIAL_STOP,
        units="binary indicator",
        clock=QueryClock.FUTURE_CHOICE,
        availability=Availability.FUTURE_REFERENCING,
        support="sessions with at least one patch switch",
        producer="analysis.behavior.covariates.qvals_table.peri_switch_index",
        missingness="no qvals row for the stop, or no patch switch in the session",
        qvals_row_gated=True,
    ),
    _definition(
        "is_stay",
        "The eventual outbound choice remains within the currently occupied patch.",
        grain=_STOP,
        units="binary indicator",
        clock=QueryClock.FUTURE_CHOICE,
        availability=Availability.FUTURE_REFERENCING,
        support="stops with an observed next choice",
        producer="event_tables.stop_table.build_stop_table (stop grain); also computed per "
        "event window in build_event_table (event_table.is_stay), which "
        "has wider coverage than the joined stop value",
        missingness="next choice unavailable",
    ),
    _definition(
        "wsls_deviation",
        "One for win-shift or lose-stay and zero for win-stay or lose-shift.",
        grain=_STOP,
        units="binary indicator",
        clock=QueryClock.FUTURE_CHOICE,
        availability=Availability.FUTURE_REFERENCING,
        support="stops with a completed outcome and observed next choice",
        producer="covariates.history.add_uncertainty_covariates",
        window="most recently completed trip plus its future outbound choice",
        missingness="completed outcome or next choice unavailable",
    ),
]

_DEFINITIONS.extend(
    [
        _definition(
            "visit_recency_trials_event_leaf_centered",
            "Candidate-arm visit recency minus the event-local mean over visited leaf arms.",
            grain=_EVENT_ARM,
            units="trials",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="six leaf arms; trunks are structural zero",
            producer="covariates.history.center_visit_recency_within_event",
            window="all arrivals through event start",
            missingness="no visited leaf arm at the event",
            structural_zero="trunk arms",
        ),
        _definition(
            "visit_recency_trials_patch",
            "Minimum visit recency over the two reward-site arms belonging to a candidate patch (the more-recently-visited leaf sets the patch value).",
            grain="event × candidate_patch",
            units="trials",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="all three candidate patches",
            producer="event_tables.arm_patch_tables.build_event_patch_table",
            window="all arrivals through event start",
            missingness="either leaf-arm recency in the patch is unavailable",
        ),
        _definition(
            "is_patch_never_visited",
            "Both reward-site arms in the candidate patch have never been visited (leaf-minimum of the per-arm never-visited indicator).",
            grain="event × candidate_patch",
            units="binary indicator",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="all three candidate patches",
            producer="event_tables.arm_patch_tables.build_event_patch_table",
            missingness="leaf-arm novelty support is incomplete",
        ),
        _definition(
            "is_current_patch",
            "Candidate patch contains the well being visited when the event starts.",
            grain="event × candidate_patch",
            units="binary indicator",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="all three candidate patches",
            producer="event_tables.arm_patch_tables.build_event_patch_table",
            missingness="event does not start inside a well visit",
        ),
        _definition(
            "is_prev_patch",
            "Candidate patch contains the origin of the most recently completed trip.",
            grain="event × candidate_patch",
            units="binary indicator",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.PRE_OUTCOME,
            support="all three candidate patches",
            producer="event_tables.arm_patch_tables.build_event_patch_table",
            missingness="no completed trip; encoded as all-zero indicators",
        ),
        _definition(
            "is_last_rewarded_noncurrent_patch",
            "Candidate patch is the most recently rewarded patch and is not current.",
            grain="event × candidate_patch",
            units="binary indicator",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="all three candidate patches",
            producer="event_tables.arm_patch_tables.build_event_patch_table",
            missingness="current occupancy is unresolved",
        ),
        _definition(
            "did_last_completed_trip_switch_patch",
            "The most recently completed trip changed task patch.",
            grain=_STOP,
            units="binary indicator",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.PRE_OUTCOME,
            support="stops after a completed trip",
            producer="covariates.context.add_trial_context",
            missingness="no completed trip",
        ),
        _definition(
            "time_since_stop_start_s",
            "Elapsed physical time from immobility-stop start to the response bin or event.",
            grain="stop × response time",
            units="seconds",
            clock=QueryClock.EVENT_RESPONSE,
            availability=Availability.PRE_OUTCOME,
            support="all response bins/events",
            producer="the replay table builders",
            missingness="response time or stop start unavailable",
        ),
        _definition(
            "n_nonlocal_bins",
            "Number of decoder time bins the non-local event spans.",
            grain="event",
            units="decoder bins",
            clock=QueryClock.EVENT_RESPONSE,
            availability=Availability.PRE_OUTCOME,
            support="all non-local events; at least one bin by construction",
            producer="event_tables.event_table.build_event_table",
            missingness="never missing on a materialized event",
        ),
        _definition(
            "trials_since_block_change",
            "Number of completed trials since the current reward-probability block began.",
            grain=_TRIAL_STOP,
            units="trials",
            clock=QueryClock.STOP_START,
            availability=Availability.PRE_OUTCOME,
            support="qvals-mapped stops",
            producer="analysis.behavior.covariates.qvals_table",
            missingness="no qvals row for the stop",
            qvals_row_gated=True,
        ),
        _definition(
            "task_reward_probability_patch_mean_gap_best_vs_second",
            "Difference between the largest and second-largest mean task reward probability across patches.",
            grain=_TRIAL_STOP,
            units="probability difference",
            clock=QueryClock.STOP_START,
            availability=Availability.PRE_OUTCOME,
            support="qvals-mapped stops",
            producer="analysis.behavior.covariates.qvals_table",
            missingness="no qvals row for the stop",
            qvals_row_gated=True,
        ),
        _definition(
            "reward_belief_mean_chosen_arm_preoutcome",
            "Pre-outcome Beta reward-belief mean selected at the realized destination arm.",
            grain=_TRIAL_STOP,
            units="probability",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="qvals-mapped stops after choice arrival",
            producer="analysis.behavior.covariates.qvals_table.add_experienced_value_columns",
            missingness="no qvals row for the stop",
            qvals_row_gated=True,
        ),
        _definition(
            "reward_belief_variance_chosen_arm_preoutcome",
            "Pre-outcome Beta reward-belief variance selected at the realized "
            "destination arm.",
            grain=_TRIAL_STOP,
            units="probability squared",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="qvals-mapped stops after choice arrival",
            producer="analysis.behavior.covariates.qvals_table canonical ingestion adapter",
            missingness="no qvals row for the stop",
            qvals_row_gated=True,
        ),
        _definition(
            "visit_index",
            "The visit's place among the session's port experiences "
            "(experience_id; 0 the initial experience).",
            grain=_VISIT,
            units="port experiences",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.PRE_OUTCOME,
            support="every well visit",
            producer="replay_models.series_form.outcome_columns",
            missingness="none",
        ),
        _definition(
            "visits_since_patch_entry",
            "Port experiences since the animal entered the patch of the visited "
            "well: 0 at the first visit in the patch, 1 at the next one. On the "
            "visits of the session's first patch it is counted from the "
            "session's first visit.",
            grain=_VISIT,
            units="port experiences",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="every well visit",
            producer="replay_models.visit_covariates.visits_since_patch_entry",
            window="the session's port experiences up to this one",
            missingness="none",
        ),
        _definition(
            "visits_until_patch_switch",
            "Port experiences until the animal leaves the patch of the visited "
            "well: 0 at the last visit in the patch, 1 at the one before it. On "
            "the visits of the session's last patch it is counted to the "
            "session's last visit.",
            grain=_VISIT,
            units="port experiences",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.FUTURE_REFERENCING,
            support="every well visit",
            producer="replay_models.visit_covariates.visits_until_patch_switch",
            window="the session's port experiences from this one on",
            missingness="none",
        ),
        _definition(
            "trials_since_previous_visit_to_well",
            "Trials since the visited well's visit before the present one: the "
            "port experiences from that visit to this one, plus one (2 for the "
            "well visited just before, 3 when the animal goes back and forth "
            "between two wells). With no earlier visit to the well in the "
            "session it holds a stand-in, the port experiences so far plus one, "
            "which no model reads.",
            grain=_VISIT,
            units="trials",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="every well visit",
            producer="replay_models.visit_covariates.trials_since_previous_visit",
            window="the session's port experiences up to this one",
            missingness="none",
        ),
        _definition(
            "well_visited_before",
            "1 when the visited well has an earlier visit in the session, 0 when "
            "this visit is its first.",
            grain=_VISIT,
            units="binary indicator",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="every well visit",
            producer="replay_models.visit_covariates.trials_since_previous_visit",
            window="the session's port experiences up to this one",
            missingness="none",
        ),
        _definition(
            "relative_value_next_choice_preoutcome",
            "The value of leaving the patch less the value of staying, for the "
            "choice the animal makes next from the visited well: the larger of "
            "the other two patches' mean pre-outcome reward beliefs less the "
            "belief about the other well of the visited patch. Not "
            "relative_value_switch_minus_stay_preoutcome, which is that of the "
            "choice that brought the animal to this well.",
            grain=_VISIT,
            units="probability",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="qvals-mapped visits",
            producer="replay_models.visit_covariates.next_choice_relative_value",
            missingness="no qvals row for the visit",
            qvals_row_gated=True,
        ),
        _definition(
            "visit_well",
            "The well of the visit: the port of its port experience (0 to 5). "
            "Which well it is reads the realized destination, so it is known "
            "after the choice: on a bin inside the visit.",
            grain=_VISIT,
            units="well (0 to 5)",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="every well visit",
            producer="replay_models.series_form.outcome_columns",
            missingness="none",
        ),
        _definition(
            "reward_this_visit",
            "This visit's outcome from the moment it is known: 1 from the pump "
            "onset of a rewarded visit on, 0 before it (a bin that holds the "
            "onset inside it too) and 0 on a visit with no reward. At a bin it "
            "holds only what is known at the bin's left edge; at any other grain "
            "(a stop, an event, a whole visit) it would be the outcome.",
            grain="in-visit time bin",
            units="binary indicator",
            clock=QueryClock.VISIT_BIN,
            availability=Availability.POST_OUTCOME,
            support="in-visit bins of the visit rate series",
            producer="replay_models.series_form.outcome_columns",
            missingness="none",
        ),
        *(
            _definition(
                f"history_lags_{which}_kind_s",
                "The lags (s) from the ends of the bin's past events of "
                + ("the kind modeled" if which == "same" else "the other kind")
                + ": the analyzed events that start "
                "inside the bin's visit and ended at or before the bin's first "
                "at-risk instant (its left edge, or the end of an event ongoing "
                "there), within 5 s, each lag to that instant. A past event has "
                "ended, and its kind is known, at that instant.",
                grain="in-visit time bin",
                units="list of seconds",
                clock=QueryClock.VISIT_BIN_FIRST_AT_RISK,
                availability=Availability.PRE_OUTCOME,
                support="in-visit bins of the visit rate series",
                producer="replay_models.visit_cohort.history_columns",
                window="the bin's visit, the last 5 s",
                missingness="none; an empty list with no past event",
            )
            for which in ("same", "other")
        ),
        _definition(
            "task_reward_probability_chosen_arm",
            "Scheduled reward probability selected at the realized destination arm.",
            grain=_TRIAL_STOP,
            units="probability",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.POST_CHOICE,
            support="qvals-mapped stops after choice arrival",
            producer="analysis.behavior.covariates.qvals_table.add_experienced_value_columns",
            missingness="no qvals row for the stop",
            qvals_row_gated=True,
        ),
        _definition(
            "reward_belief_mean_update_l1_alternative_patches_postoutcome",
            "L1 magnitude of the current-trial belief-mean update over ports in the two unchosen patches.",
            grain=_TRIAL_STOP,
            units="summed absolute probability change",
            clock=QueryClock.OUTCOME_AVAILABILITY,
            availability=Availability.POST_OUTCOME,
            support="qvals-mapped stops",
            producer="analysis.behavior.covariates.qvals_table canonical ingestion adapter",
            missingness=(
                "no qvals row for the stop, or masked by qvals_table next to a "
                "behavioral-model trial gap"
            ),
            qvals_sourced=True,
        ),
        _definition(
            "is_rewarded_outcome",
            "The current assigned trial delivered reward.",
            grain=_TRIAL_STOP,
            units="binary indicator",
            clock=QueryClock.OUTCOME_AVAILABILITY,
            availability=Availability.POST_OUTCOME,
            support="stops mapped to an outcome-known trial",
            producer="analysis.behavior.covariates.qvals_table",
            missingness="current outcome is not yet available",
        ),
        _definition(
            "is_omitted_outcome",
            "The current assigned trial delivered no reward.",
            grain=_TRIAL_STOP,
            units="binary indicator",
            clock=QueryClock.OUTCOME_AVAILABILITY,
            availability=Availability.POST_OUTCOME,
            support="stops mapped to an outcome-known trial",
            producer="analysis.behavior.covariates.qvals_table",
            missingness="current outcome is not yet available",
        ),
        _definition(
            "completed_trial_reward",
            "Eventual binary reward outcome of the most recently arrived trip; a "
            "descriptive/future-bearing column that stores the outcome at arrival, "
            "not gated on when feedback became observable.",
            grain=_STOP,
            units="binary reward",
            clock=QueryClock.OUTCOME_AVAILABILITY,
            availability=Availability.POST_OUTCOME,
            support="stops after a completed trip",
            producer="covariates.context.add_trial_context",
            missingness="no completed physical trip yet",
        ),
        _definition(
            "next_arm",
            "Arm reached by the future outbound trip after the current stop.",
            grain=_STOP,
            units="arm identifier",
            clock=QueryClock.FUTURE_CHOICE,
            availability=Availability.FUTURE_REFERENCING,
            support="stops with an observed subsequent trip",
            producer="event_tables.stop_table.build_stop_table",
            missingness="no subsequent trip",
        ),
        _definition(
            "is_next_arm",
            "Candidate arm equals the future outbound destination arm.",
            grain=_EVENT_ARM,
            units="binary indicator",
            clock=QueryClock.FUTURE_CHOICE,
            availability=Availability.FUTURE_REFERENCING,
            support="all candidate arms for events with a subsequent trip",
            producer="covariates.candidate_arm.attach_candidate_arm_covariates",
            missingness="no subsequent trip; encoded as all-zero indicators",
        ),
        _definition(
            "chosen_arm_fraction",
            "Decoded event content fraction assigned to the future chosen arm.",
            grain="event",
            units="fraction",
            clock=QueryClock.FUTURE_CHOICE,
            availability=Availability.FUTURE_REFERENCING,
            support="events with future choice and decoded arm fractions",
            producer="event_tables.retrospective_metrics.chosen_arm_fraction",
            missingness="future choice or decoded content unavailable",
        ),
        _definition(
            "ends_at_next",
            "Final decoded MAP arm equals the future chosen arm.",
            grain="event",
            units="binary indicator",
            clock=QueryClock.FUTURE_CHOICE,
            availability=Availability.FUTURE_REFERENCING,
            support="events with a future choice",
            producer="event_tables.retrospective_metrics.ends_at_next",
            missingness="future choice unavailable; missing endpoint is observed failure",
        ),
        _definition(
            "contains_path_to_next",
            "Decoded MAP-arm set contains every arm on the task route to the future chosen arm.",
            grain="event",
            units="binary indicator",
            clock=QueryClock.FUTURE_CHOICE,
            availability=Availability.FUTURE_REFERENCING,
            support="events with future choice and at least one decoded arm",
            producer="event_tables.retrospective_metrics.contains_path_to_next",
            missingness="future choice or decoded sequence unavailable",
        ),
        _definition(
            "replay_fraction",
            "Mean event-level candidate-arm decoded fraction within the stop.",
            grain="stop × candidate_arm",
            units="mean event fraction",
            clock=QueryClock.EVENT_RESPONSE,
            availability=Availability.PRE_OUTCOME,
            support="candidate arms in stops containing at least one replay event",
            producer="none: the retired choice dataset made it; no model reads it "
            "since 2026-12-05 (docs/history/2026-12-retired-model-families.md)",
            window="all selected replay events in the stop, equally weighted by event",
            missingness="stop contains no selected replay event",
        ),
        _definition(
            "replay_fraction_swr",
            "Mean candidate-arm decoded fraction over SWR-overlapping replay events in the stop.",
            grain="stop × candidate_arm",
            units="mean event fraction",
            clock=QueryClock.EVENT_RESPONSE,
            availability=Availability.PRE_OUTCOME,
            support="candidate arms in stops containing an SWR-overlapping replay event",
            producer="none: the retired choice dataset made it; no model reads it "
            "since 2026-12-05 (docs/history/2026-12-retired-model-families.md)",
            window="SWR-overlapping replay events in the stop, equally weighted by event",
            missingness="stop contains no SWR-overlapping replay event",
        ),
        _definition(
            "replay_fraction_non_swr",
            "Mean candidate-arm decoded fraction over non-SWR replay events in the stop.",
            grain="stop × candidate_arm",
            units="mean event fraction",
            clock=QueryClock.EVENT_RESPONSE,
            availability=Availability.PRE_OUTCOME,
            support="candidate arms in stops containing a non-SWR replay event",
            producer="none: the retired choice dataset made it; no model reads it "
            "since 2026-12-05 (docs/history/2026-12-retired-model-families.md)",
            window="non-SWR replay events in the stop, equally weighted by event",
            missingness="stop contains no non-SWR replay event",
        ),
    ]
)

for basis in range(1, 4):
    _DEFINITIONS.append(
        _definition(
            f"visit_recency_trials_event_leaf_centered_spline_{basis}",
            f"Spline basis {basis} of event-leaf-centered candidate-arm visit recency.",
            grain=_EVENT_ARM,
            units="basis value",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="six leaf arms; trunks are structural zero",
            producer="covariates.history.spline_visit_recency_within_event",
            window="all arrivals through event start",
            missingness="centered recency unavailable",
            structural_zero="trunk arms",
        )
    )

for arm in range(8):
    _DEFINITIONS.append(
        _definition(
            f"is_candidate_arm_{arm}",
            f"Candidate-arm fixed-effect indicator for arm {arm}; arm 8 is the reference.",
            grain=_EVENT_ARM,
            units="binary indicator",
            clock=QueryClock.EVENT_RESPONSE,
            availability=Availability.PRE_OUTCOME,
            support="all nine candidate arms",
            producer="none: the retired content ladders made it at fit time; no model "
            "reads it since 2026-12-05 (docs/history/2026-12-retired-model-families.md)",
            missingness="candidate arm unavailable",
        )
    )

for lag in range(1, N_REWARD_LAGS + 1):
    _DEFINITIONS.append(
        _definition(
            f"known_reward_outcome_lag_{lag}",
            f"The {lag}-th most recent physically known binary reward outcome at stop start.",
            grain=_STOP,
            units="binary reward",
            clock=QueryClock.STOP_START,
            availability=Availability.PRE_OUTCOME,
            support="stops with sufficient known outcome history",
            producer="covariates.history.lagged_trial_rewards",
            window=f"known-outcome lag {lag}",
            missingness=f"fewer than {lag} outcomes are known",
        )
    )

for lag in range(1, N_REWARD_LAGS + 1):
    _DEFINITIONS.append(
        _definition(
            f"past_visit_reward_lag_{lag}",
            f"The outcome of the {lag}-th port experience before the bin's visit: "
            "+1/2 a reward, -1/2 an omission, 0 where the session has no such "
            "visit.",
            grain="in-visit time bin",
            units="coded reward (+1/2, -1/2, 0)",
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.PRE_OUTCOME,
            support="in-visit bins of the visit rate series",
            producer="replay_models.series_form.outcome_columns",
            window=f"port-experience lag {lag}",
            missingness="none; 0 before the session's first visits",
        )
    )

for bump, name in enumerate(REWARD_HISTORY_COLUMNS):
    _DEFINITIONS.append(
        _definition(
            name,
            f"Raised-cosine reward-history component {bump} at stop start: the "
            "known-outcome lag vector averaged under bump "
            f"{bump} of a log-spaced basis, normalized over the lags actually "
            "known. Component 0 weights the most recent outcomes; later "
            "components weight progressively older ones.",
            grain=_STOP,
            units="weighted reward fraction",
            clock=QueryClock.STOP_START,
            availability=Availability.PRE_OUTCOME,
            support="all stops",
            producer="covariates.history.reward_history_basis_features",
            window=(
                "log-spaced raised-cosine bump over the last 10 known outcomes, "
                "normalized over the available lags"
            ),
            missingness=(
                "none; undefined bumps are zero-filled and flagged by "
                f"{REWARD_HISTORY_INCOMPLETE}"
            ),
        )
    )

_DEFINITIONS.append(
    _definition(
        REWARD_HISTORY_INCOMPLETE,
        "Structural-missingness nuisance term: 1 for stops with fewer than two "
        "known reward outcomes, whose slowest raised-cosine component had no "
        "outcome in its support and was zero-filled. It separates a zero-filled "
        "unknown history from a genuinely reward-free one; it is not a "
        "behavioral quantity and is never reported.",
        grain=_STOP,
        units="binary indicator",
        clock=QueryClock.STOP_START,
        availability=Availability.PRE_OUTCOME,
        support="all stops",
        producer="covariates.history.reward_history_basis_features",
        window="the last 10 known outcomes",
        missingness="none",
    )
)

_DEFINITIONS.append(
    _definition(
        "patch_fraction",
        "Share of the event's real-arm decoded timebins allocated to this patch.",
        grain="event × candidate_patch",
        units="fraction",
        clock=QueryClock.EVENT_RESPONSE,
        availability=Availability.PRE_OUTCOME,
        support="all three task patches",
        producer="event_tables.arm_patch_tables.build_event_patch_table",
        window="all in-event timebins whose MAP estimate lands on a real arm",
        missingness="event has no real-arm bins",
    )
)

_DEFINITIONS.append(
    _definition(
        "time_since_last_well_arrival_s",
        "Time elapsed since the most recent completed well arrival before the "
        "bout: the well occupied at the start of an at-well stop, and for an "
        "in-transit bout the well the animal has already left. On the event "
        "table it is the event's first timebin minus that arrival.",
        grain="event",
        units="seconds",
        clock=QueryClock.GOAL_ARRIVAL,
        availability=Availability.PRE_OUTCOME,
        support="event table; requires a completed arrival",
        producer="event_tables.event_table.build_event_table",
        missingness="no completed arrival before the event / at the bout start",
    )
)

# The well-visit clocks (``event_tables.visit_context``). A visit runs from the
# first poke-in at a well to the final poke-out there; the clocks are defined
# for the events that start inside one. Time until the visit ends and until the
# stretch ends embed when the animal will next move, so they are
# future-referencing: descriptive clocks, not predictive covariates.
_DEFINITIONS.extend(
    [
        _definition(
            "time_since_visit_start_s",
            "Event start minus the first poke-in of the well visit the event "
            "starts in.",
            grain="event",
            units="seconds",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="events that start inside a well visit",
            producer="event_tables.visit_context.event_visit_columns",
            missingness="event does not start inside a well visit",
        ),
        _definition(
            "time_until_visit_end_s",
            "Final poke-out of the well visit the event starts in minus the "
            "event start; positive.",
            grain="event",
            units="seconds",
            clock=QueryClock.EVENT_START,
            availability=Availability.FUTURE_REFERENCING,
            support="events that start inside a well visit",
            producer="event_tables.visit_context.event_visit_columns",
            missingness="event does not start inside a well visit",
        ),
        _definition(
            "time_until_stretch_end_s",
            "End of the immobility stop that holds the event, clipped at the "
            "visit's final poke-out, minus the event start.",
            grain="event",
            units="seconds",
            clock=QueryClock.EVENT_START,
            availability=Availability.FUTURE_REFERENCING,
            support="events that start inside a well visit",
            producer="event_tables.visit_context.event_visit_columns",
            missingness="event does not start inside a well visit",
        ),
        _definition(
            "n_visits_arrived",
            "Port experiences whose first poke-in is at or before the event "
            "start, the starting port included: the trial number in the "
            "epoch, counted in visits.",
            grain="event",
            units="port experiences",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="every event",
            producer="event_tables.visit_context.event_visit_columns",
            window="all arrivals through event start",
            missingness="none",
        ),
        _definition(
            "log1p_n_known_visits_candidate_arm",
            "Log of one plus the visits to the candidate arm's well earlier in "
            "the epoch whose outcome was known at or before the event start "
            "(the sample count), the starting port included when its outcome "
            "was observed.",
            grain=_EVENT_ARM,
            units="log(1 + visit count)",
            clock=QueryClock.EVENT_START,
            availability=Availability.PRE_OUTCOME,
            support="six leaf arms; trunks are off-support",
            producer="covariates.history.log1p_known_visit_count_all_events",
            window="all outcome-known visits through event start",
            missingness="none; 0 before the arm's first known visit",
            structural_zero="trunk arms",
        ),
        _definition(
            "visit_first_poke_in_s",
            "Absolute session time of the first poke-in of the well visit the "
            "stop overlaps.",
            grain=_STOP,
            units=ABSOLUTE_SECONDS_UNITS,
            clock=QueryClock.GOAL_ARRIVAL,
            availability=Availability.PRE_OUTCOME,
            support="stops that overlap a well visit",
            producer="event_tables.visit_context.stop_visit_columns",
            missingness="stop overlaps no well visit",
        ),
        _definition(
            "visit_last_poke_out_s",
            "Absolute session time of the final poke-out of the well visit the "
            "stop overlaps.",
            grain=_STOP,
            units=ABSOLUTE_SECONDS_UNITS,
            clock=QueryClock.FUTURE_CHOICE,
            availability=Availability.FUTURE_REFERENCING,
            support="stops that overlap a well visit",
            producer="event_tables.visit_context.stop_visit_columns",
            missingness="stop overlaps no well visit",
        ),
        _definition(
            "stop_end_kind",
            "How the stop ends: 'leaves' for the last stop of its visit, "
            "'small_movement' for an earlier one, 'outside_visit' for a stop "
            "that overlaps no visit.",
            grain=_STOP,
            units="category",
            clock=QueryClock.FUTURE_CHOICE,
            availability=Availability.FUTURE_REFERENCING,
            support="every stop",
            producer="event_tables.visit_context.stop_visit_columns",
            missingness="none",
        ),
    ]
)

COVARIATE_DEFINITIONS: dict[str, CovariateDefinition] = {
    definition.name: definition for definition in _DEFINITIONS
}
if len(COVARIATE_DEFINITIONS) != len(_DEFINITIONS):
    raise RuntimeError("duplicate canonical names in COVARIATE_DEFINITIONS")

#: The covariates known after the choice and before the outcome (a value of
#: the visited well): availability POST_CHOICE.
POST_CHOICE_COVARIATES: frozenset[str] = frozenset(
    name
    for name, definition in COVARIATE_DEFINITIONS.items()
    if definition.availability is Availability.POST_CHOICE
)


def definition_for(name: str) -> CovariateDefinition:
    """Return one definition or fail loudly for an undocumented covariate."""
    try:
        return COVARIATE_DEFINITIONS[name]
    except KeyError as error:
        raise KeyError(
            f"no scientific covariate definition is registered for {name!r}"
        ) from error


def definitions_frame() -> pd.DataFrame:
    """Return the catalog as a stable, human-readable dataframe."""
    return pd.DataFrame(
        [asdict(definition) for definition in COVARIATE_DEFINITIONS.values()]
    ).sort_values(["grain", "name"], ignore_index=True)
