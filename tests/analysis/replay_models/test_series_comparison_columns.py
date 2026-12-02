"""A family's part of the held-out comparison is refused at construction
when it cannot give the tables it states: ``GainColumns`` without a no-gain
kind the gains can give, and ``HeldoutFamily`` with a comparison of a model
it does not fit."""

from __future__ import annotations

import dataclasses

import pytest

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_comparison as csc,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    rate_series_comparison as rc,
)


@pytest.mark.parametrize("columns", [rc.COLUMNS, csc.COLUMNS])
def test_the_families_columns_pass(columns):
    dataclasses.replace(columns)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"no_gain_kinds": sc.NO_GAIN_KINDS[:2]}, "no-gain kinds"),
        ({"no_gain_kinds": (*sc.NO_GAIN_KINDS, "made up")}, "no-gain kinds"),
        ({"no_gain_kinds": (sc.TRAINING_FIT_FAILED, *sc.NO_GAIN_KINDS)}, "together"),
        ({"scored_set": "events_scored"}, "SCORED_ROWS_DIFFER|rows scored differ"),
        ({"not_common": ("n_bins_not_common",)}, "not_common"),
        ({"gain": (("n_bins", int),)}, "n_events"),
        ({"summary": (("n_events", float), ("other", int))}, "summary"),
    ],
)
def test_columns_that_cannot_give_their_tables_are_refused(change, match):
    with pytest.raises(ValueError, match=match):
        dataclasses.replace(rc.COLUMNS, **change)


def test_a_family_whose_comparison_reads_a_model_it_does_not_fit_is_refused():
    extra = sc.Comparison("x against B0", "step", "x", "q", "x", "B0")
    with pytest.raises(ValueError, match=r"'x'"):
        dataclasses.replace(rc.RATE, comparisons=(*rc.RATE.comparisons, extra))
