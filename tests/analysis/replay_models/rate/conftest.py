"""Synthetic visit bins for the visit rate series' tests.

``visit_rate_simulation.synthetic_visit_rows`` lays the in-visit at-risk bins
of one session as the cohort step returns them (``visit_rate.cohort_rows``):
visits of random length, each one or two immobile stretches (with a 0.3 s
movement between them), bins of ``bin_s`` from each stretch's start, the two
clocks at the bin center, this visit's outcome from its pump onset, the
outcomes of the ten visits before and the visit's index. The counts are zero;
a test draws them from a scenario's expected counts.
"""

from __future__ import annotations

import pytest

from continuum_swr_replay.analysis.replay_models.rate.visit_rate_simulation import (
    synthetic_cohort_rows,
    synthetic_visit_rows,
)

__all__ = ["synthetic_cohort_rows", "synthetic_visit_rows"]


@pytest.fixture
def make_visit_rows():
    """:func:`synthetic_visit_rows`, for a test to call with its own seed."""
    return synthetic_visit_rows


@pytest.fixture
def cohort_of():
    """:func:`synthetic_cohort_rows`."""
    return synthetic_cohort_rows
