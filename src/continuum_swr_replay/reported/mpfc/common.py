"""What the parts of the mpfc summary share: the tags of its values, the
words its keys use for the animals and the response classes, the timing
bootstrap's draws and seed, and the adder that leaves out a statistic over an
empty set."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from continuum_swr_replay.reported.values import (
    Tags,
    Value,
)

TAGS = {
    "modulation": Tags(("4.1",)),
    "figure_6d": Tags(("4.1",)),
    "units": Tags(("4.1",)),
    "series_cohort": Tags(("4.2",), ("6c",)),
    "series_shares": Tags(("4.2",), ("6e",)),
    "series_signs": Tags(("4.2",), ("6b",)),
    "series_similarity": Tags(("4.2",), ("6c",)),
    "series_peak_times": Tags(("4.2",), ("6d",)),
    "series_without_nonlocal": Tags(("4.4",), ("6e",)),
    "series_dependence": Tags(("4.5",), ("6g",)),
    "series_heldout_kinds": Tags(("4.3",), ("6f",)),
    "series_heldout_without_nonlocal": Tags(("4.3", "4.4"), ("6f",)),
    "series_heldout_dependence": Tags(("4.5",), ("6h",)),
}
"""Each group of values: the questions it answers and the panels of Figure 6
that show it. The older analysis's values (``modulation``, ``figure_6d``,
``units``) answer question 4.1 and name no figure: Figure 6 draws the mPFC
series since 2026-12-03 (:mod:`.series`, questions 4.2 to 4.5)."""


CLASS_LABELS = {
    "SWR": "SWR",
    "non_local": "all non-local events",
    "non_local_no_SWR": "non-SWR replay",
    "non_local_SWR": "SWR-coupled replay",
    "engagement": (
        "the engagement test (matched_control + non_local_no_SWR vs. matched_control)"
    ),
}

#: Animals by the word their keys use (a key holds no digits).
ANIMAL_WORDS = {
    "chimi": "chimi",
    "j16": "jsixteen",
    "peanut": "peanut",
    "senor": "senor",
    "wilbur": "wilbur",
}


#: What the timing intervals' bootstrap replicates
#: (``analysis.pfc.timing.TIMING_BOOTSTRAP_DRAWS``) resample.
TIMING_RESAMPLES = (
    "nested resamples (the animals, then each drawn animal's recording days, then "
    "each drawn day's units)"
)
#: An animal's own mean curve, in the timing values.
OWN_CURVE = "the mean over its recording days of each day's sign-aligned mean curve"


def _finite_adder(
    values: list[Value], make: Callable[..., Value]
) -> Callable[..., None]:
    """An ``add(key, value, ...)`` that appends ``make(key, value, ...)`` to
    ``values`` when the value is finite. A statistic over an empty set is
    absent, never invented."""

    def add(key: str, value: float, *args: Any, **kwargs: Any) -> None:
        if np.isfinite(float(value)):
            values.append(make(key, value, *args, **kwargs))

    return add
