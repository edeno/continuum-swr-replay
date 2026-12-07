"""What the memoryless comparison figure commits to: its settings and examples."""

from continuum_swr_replay.analysis.detection.memoryless_sequence import (
    comparison_claims as claims,
)
from continuum_swr_replay.analysis.detection.memoryless_sequence.comparison_simulation import (
    CONFIG,
    FRAGMENTED_EVENT,
)


def test_the_legend_settings_are_the_codes():
    claims.check_caption_settings(CONFIG)


def test_the_examples_name_distinct_events_reported_ones_first():
    events = [example.event for example in claims.EXAMPLES]
    assert len(set(events)) == len(events)
    # the columns run in the order of their headings, each heading's together
    groups = [example.group for example in claims.EXAMPLES]
    assert groups == sorted(groups, key=list(claims.EXAMPLE_GROUPS).index)
    # the scattered positions are not filed with the replays
    scattered = next(e for e in claims.EXAMPLES if e.event == FRAGMENTED_EVENT)
    assert scattered.group == "no_trajectory"
