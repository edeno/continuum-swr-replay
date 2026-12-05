"""What the parts of the mpfc summary share: the tags of its values."""

from __future__ import annotations

from continuum_swr_replay.reported.values import Tags

TAGS = {
    "series_cohort": Tags(("4.1",), ("7c",)),
    "series_shares": Tags(("4.1",), ("7e",)),
    "series_signs": Tags(("4.1",), ("7b",)),
    "series_similarity": Tags(("4.1",), ("7c",)),
    "series_peak_times": Tags(("4.1",), ("7d",)),
    "series_without_nonlocal": Tags(("4.3",), ("7e",)),
    "series_dependence": Tags(("4.4",), ("7g",)),
    "series_heldout_kinds": Tags(("4.2",), ("7f",)),
    "series_heldout_without_nonlocal": Tags(("4.2", "4.3"), ("7f",)),
    "series_heldout_dependence": Tags(("4.4",), ("7h",)),
}
"""Each group of values: the questions it answers and the panels of Figure 7
that show it (:mod:`.series`, questions 4.1 to 4.4)."""
