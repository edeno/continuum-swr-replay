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
    "series_dependence_not_drawn": Tags(("4.4",)),
    "series_heldout_kinds": Tags(("4.2",), ("7f",)),
    "series_heldout_without_nonlocal": Tags(("4.2", "4.3"), ("7f",)),
    "series_heldout_dependence": Tags(("4.4",), ("7h",)),
    "series_heldout_place": Tags(("4.4",)),
    "series_heldout_kinds_regions": Tags(("4.2",)),
    "series_heldout_without_nonlocal_regions": Tags(("4.2", "4.3")),
    "series_heldout_dependence_regions": Tags(("4.4",)),
}
"""Each group of values: the questions it answers and the panels of Figure 7
that show it, none for the values no panel draws (:mod:`.series`, questions
4.1 to 4.4). A ``..._regions`` group is its held-out group's gains over one
region of the held-out rows (inside or outside the event window)."""
