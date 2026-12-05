"""What every part of the behavior summary shares: the tags of its values,
the note a value read through a refusing per-term gate carries, and the
checks that refuse a build."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from continuum_swr_replay.analysis.replay_models.contrast_aggregation import (
    MAX_UNIDENTIFIED_SHARE,
    MIN_SESSIONS_PER_TERM,
)
from continuum_swr_replay.data_loaders.epoch_register import analyzed_animals
from continuum_swr_replay.reported.formatting import format_number
from continuum_swr_replay.reported.values import (
    Tags,
)

TAGS = {
    "dwell": Tags(("3.11",)),
    "anchoring": Tags(("3.1",)),
    "estimators": Tags(("3.1", "3.6", "3.7"), ("content_estimators",)),
    "estimators_anchoring": Tags(("3.1",), ("content_estimators",)),
    "leaf_ladder": Tags(("3.7",), ("uncertainty_content",)),
    "choice": Tags(("3.4",)),
    "stay_leave": Tags(("3.5",)),
    "ripple_power": Tags(("3.8",)),
    "content_reward": Tags(("3.2",)),
    "content_value": Tags(("3.6",)),
    "content_uncertainty": Tags(("3.7",)),
    "content_reward_value": Tags(("3.2", "3.6")),
    "content_reward_uncertainty": Tags(("3.2", "3.7")),
    "rate_cohort": Tags(("3.12",), ("5",)),
    "rate_reward": Tags(("3.13",), ("3g",)),
    "rate_reward_curve": Tags(("3.13",), ("S4b",)),
    "rate_visit_time": Tags(("3.14",), ("S4c",)),
    "rate_leaving": Tags(("3.14",), ("S4m",)),
    "rate_after_swr": Tags(("3.15",), ("5a",)),
    "rate_after_no_swr": Tags(("3.15",), ("5a",)),
    "rate_next_kind": Tags(("3.16",), ("5b",)),
    "rate_reward_history": Tags(("3.3",), ("S4n",)),
    "rate_drift": Tags(("3.17",), ("S4o",)),
    "rate_rule_change": Tags(("3.17",), ("S4f",)),
    "rate_patch_stay": Tags(("3.17",), ("S4g",)),
    "rate_value_only": Tags(("3.18",), ("S4d",)),
    "rate_value_joint": Tags(("3.18",)),
    "rate_uncertainty": Tags(("3.19",), ("S4e",)),
    "rate_wells": Tags(("3.20",), ("S4h",)),
    "rate_heldout": Tags(("3.21",), ("S4p",)),
    "rate_heldout_visit_time": Tags(("3.14", "3.21"), ("3h", "S4p")),
    "rate_heldout_reward": Tags(("3.13", "3.21"), ("3h", "S4p")),
    "rate_heldout_clustering": Tags(("3.15", "3.21"), ("5e", "S4p")),
    "rate_heldout_wells": Tags(("3.20", "3.21"), ("S4p",)),
    "rate_heldout_slow": Tags(("3.17", "3.21"), ("S4p",)),
    "rate_heldout_reward_history": Tags(("3.3", "3.21"), ("S4p",)),
    "rate_heldout_value": Tags(("3.18", "3.21"), ("S4p",)),
    "rate_heldout_uncertainty": Tags(("3.19", "3.21"), ("S4i",)),
    "rate_heldout_value_smooth": Tags(("3.18", "3.21"), ("S4i",)),
    "rate_heldout_evidence": Tags(("3.19", "3.21"), ("S4i",)),
    "rate_heldout_variants": Tags(("3.21",), ("S4i",)),
    "rate_heldout_rival": Tags(("3.3", "3.18", "3.21")),
    "rate_observed": Tags(("3.14",), ("3e",)),
    "rate_kind_clock": Tags(("3.14",)),
    "rate_clock_arrival": Tags(("3.14",), ("S4c",)),
    "rate_clock_leaving": Tags(("3.14",), ("S4m",)),
    "content_series_where": Tags(("3.22",), ("4d",)),
    "content_series_even": Tags(("3.22",), ("4e",)),
    "content_series_current": Tags(("3.22",), ("4f",)),
    "content_series_previous": Tags(("3.23",), ("4g",)),
    "content_series_reward": Tags(("3.24",), ("4h",)),
    "content_series_successive": Tags(("3.25",), ("5d",)),
    "content_series_value": Tags(("3.26",), ("S5q",)),
    "content_series_heldout": Tags(("3.26",), ("S5p",)),
    "content_series_heldout_arm_role": Tags(("3.22", "3.23", "3.26"), ("4i", "S5p")),
    "content_series_heldout_visit_time": Tags(("3.22", "3.26"), ("4i", "S5p")),
    "content_series_heldout_reward": Tags(("3.24", "3.26"), ("4i", "S5p")),
    "content_series_heldout_recency": Tags(("3.23", "3.26"), ("4i", "S5p")),
    "content_series_heldout_previous_event": Tags(("3.25", "3.26"), ("5e", "S5p")),
}
"""Each group of values: the questions it answers and the figures that show it."""


def _gate_note(statistics: Mapping[str, Any], term: str) -> str | None:
    """Why the values read from a gated statistic are pending, or None.

    The per-term session gate refuses a term when it keeps too few sessions or
    leaves out too large a share of them
    (:attr:`~continuum_swr_replay.analysis.replay_models.contrast_aggregation.TermSessionGate.refusal`),
    and the audited aggregates publish no row for such a term. The values read
    here over the kept sessions are then kept and marked pending.
    """
    if not statistics["gate_refuses"]:
        return None
    return (
        f"the per-term session gate refuses {term}: it keeps fewer than "
        f"{MIN_SESSIONS_PER_TERM} sessions, or leaves out more than "
        f"{format_number(MAX_UNIDENTIFIED_SHARE, 'pct')} of the sessions with a fit"
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _require_every_animal(n_animals: float, what: str) -> None:
    """Refuse a statistic that does not span every analyzed animal."""
    expected = len(analyzed_animals())
    _require(
        n_animals == expected,
        f"{what}: {n_animals} animals, not the {expected} analyzed",
    )
