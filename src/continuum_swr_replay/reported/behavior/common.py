"""What every part of the behavior summary shares: the tags of its values and
the texts that name a series run's fits (the helpers that make values from a
summary row are in ``reported.series_values``)."""

from __future__ import annotations

from continuum_swr_replay.analysis.replay_models.series_run_reader import BY_ANIMAL
from continuum_swr_replay.reported.values import Tags

TAGS = {
    "rate_cohort": Tags(("3.12",), ("4", "6")),
    "rate_reward": Tags(("3.13",), ("4d",)),
    "rate_reward_curve": Tags(("3.13",), ("S4b",)),
    "rate_visit_time": Tags(("3.14",), ("S4c",)),
    "rate_leaving": Tags(("3.14",), ("S4m",)),
    "rate_after_swr": Tags(("3.15",), ("6b",)),
    "rate_after_no_swr": Tags(("3.15",), ("6b",)),
    "rate_next_kind": Tags(("3.16",), ("6c",)),
    "rate_reward_history": Tags(("3.3",), ("S4n",)),
    "rate_drift": Tags(("3.17",), ("S4o",)),
    "rate_rule_change": Tags(("3.17",), ("S4f",)),
    "rate_patch_stay": Tags(("3.17",), ("S4g",)),
    "rate_rule_change_shape": Tags(("3.17",)),
    "rate_patch_stay_shape": Tags(("3.17",)),
    "rate_patch_before_shape": Tags(("3.17",)),
    "rate_patch_first_visit": Tags(("3.17",)),
    "rate_patch_first_visit_joint": Tags(("3.17",), ("4e",)),
    "rate_value_only": Tags(("3.18",), ("S4d",)),
    "rate_value_joint": Tags(("3.18",)),
    "rate_uncertainty": Tags(("3.19",), ("S4e",)),
    "rate_wells": Tags(("3.20",), ("S4h",)),
    "rate_heldout": Tags(("3.21",), ("S4p",)),
    "rate_heldout_visit_time": Tags(("3.14", "3.21"), ("4f", "S4p")),
    "rate_heldout_reward": Tags(("3.13", "3.21"), ("4f", "S4p")),
    "rate_heldout_clustering": Tags(("3.15", "3.21"), ("6d", "S4p")),
    "rate_heldout_wells": Tags(("3.20", "3.21"), ("S4p",)),
    "rate_heldout_slow": Tags(("3.17", "3.21"), ("S4p",)),
    "rate_heldout_reward_history": Tags(("3.3", "3.21"), ("S4p",)),
    "rate_heldout_value": Tags(("3.18", "3.21"), ("S4p",)),
    "rate_heldout_uncertainty": Tags(("3.19", "3.21"), ("S4i",)),
    "rate_heldout_value_smooth": Tags(("3.18", "3.21"), ("S4i",)),
    "rate_heldout_evidence": Tags(("3.19", "3.21"), ("S4i",)),
    "rate_heldout_relative_value": Tags(("3.18", "3.21"), ("S4i",)),
    "rate_heldout_patch_switch": Tags(("3.17", "3.21")),
    "rate_heldout_patch_switch_curve": Tags(("3.17", "3.21"), ("4f",)),
    "rate_heldout_variants": Tags(("3.21",), ("S4i",)),
    "rate_heldout_rival": Tags(("3.3", "3.18", "3.21")),
    "rate_observed": Tags(("3.14",), ("4a",)),
    "rate_kind_clock": Tags(("3.14",)),
    "rate_clock_arrival": Tags(("3.14",), ("S4c",)),
    "rate_clock_leaving": Tags(("3.14",), ("S4m",)),
    "content_rate_leaving": Tags(("3.14", "3.22")),
    "content_rate_first_visit": Tags(("3.17", "3.27")),
    "content_rate_recency": Tags(("3.23",)),
    "content_series_where": Tags(("3.22",), ("5b", "5c", "S5r")),
    "content_series_even": Tags(("3.22",), ("5a", "5b", "5c")),
    "content_series_current": Tags(("3.22",), ("5b",)),
    "content_series_current_level": Tags(("3.22",), ("S5u",)),
    "content_series_near": Tags(("3.23",), ("S5u",)),
    "content_series_equal_recency": Tags(("3.22", "3.23")),
    "content_series_recency": Tags(("3.23",), ("5d",)),
    "content_series_reward": Tags(("3.24",), ("S5v",)),
    "content_series_first_visit": Tags(("3.27",), ("5a",)),
    "content_series_first_visit_alone": Tags(("3.27",)),
    "content_series_successive": Tags(("3.25",), ("6f",)),
    "content_series_successive_overlap": Tags(("3.25",), ("6e",)),
    "content_series_value": Tags(("3.26",), ("S5q",)),
    "content_series_heldout": Tags(("3.26",), ("S5p",)),
    "content_series_heldout_place": Tags(("3.22", "3.23", "3.26"), ("S5p",)),
    "content_series_heldout_since_arrival": Tags(("3.22", "3.26"), ("5c", "S5p")),
    "content_series_heldout_until_leaving": Tags(("3.22", "3.26"), ("5b", "S5p")),
    "content_series_heldout_reward": Tags(("3.24", "3.26"), ("S5p",)),
    "content_series_heldout_recency": Tags(("3.23", "3.26", "3.27"), ("5d", "S5p")),
    # both terms together, drawn in S5p only: 6g draws the two terms apart
    "content_series_heldout_previous_event": Tags(("3.25", "3.26"), ("S5p",)),
    "content_series_heldout_previous_event_terms": Tags(("3.25", "3.26"), ("6g",)),
    "content_series_heldout_first_visit": Tags(("3.26", "3.27"), ("5a",)),
}
"""Each group of values: the questions it answers and the figures that show it."""


# --- the values of a series run's summaries (the rate and the content series) -----

BY_DAY = "day"
JOINT, VALUE_ONLY = "joint", "Q-value"
"""The model with every term and the value-only model (value alone on the base)."""

#: The summaries' ``tested`` labels of a value over the animals, by key word.
TESTED = {"swr": "SWR", "no_swr": "No SWR", "difference": "SWR minus No SWR"}
TESTED_TEXT = {
    "swr": "SWR events",
    "no_swr": "No SWR events",
    "difference": "SWR less No SWR (each animal's difference, then summarized)",
}
#: :data:`TESTED_TEXT` for a held-out gain: the difference is of each
#: animal's gains.
HELDOUT_TESTED_TEXT = {
    **TESTED_TEXT,
    "difference": (
        "SWR less No SWR (each animal's difference in held-out gain, then summarized)"
    ),
}
KIND_WORDS = ("swr", "no_swr")
"""The key words of the two kinds of event (:data:`TESTED`'s, less the
difference)."""

ESTIMATE_TEXT = {
    BY_ANIMAL: "the mean over the animals of the animal fits' values",
    BY_DAY: "the animal-balanced mean of the day fits' values",
}
FIT_BY_TEXT = {
    BY_ANIMAL: (
        "one fit per animal; the mean over the animals with the t interval on "
        "A - 1 degrees of freedom (95 %)"
    ),
    BY_DAY: (
        "one fit per recording day; the animal-balanced mean over the days with "
        "the 95 % interval of the nested bootstrap (animals, then their days), "
        "t-corrected over the animals"
    ),
}
