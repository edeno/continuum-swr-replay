"""The two kinds of non-local event and their difference.

Each behavior model is fitted for SWR events and for No SWR events, each kind
on its own, and an estimand is read for each kind and for their difference
(the difference of the two kinds' unit estimates, reduced like any other
estimand). The content series declares its estimands in
``content.content_series_statistics``; the rate series has no declared test
(its reward effect is a curve, shown with its band, ``rate.visit_rate``).
"""

from __future__ import annotations

__all__ = [
    "DIFFERENCE",
    "KINDS",
]

KINDS = ("SWR", "No SWR")
"""The two kinds of non-local event, each fit on its own."""

DIFFERENCE = "SWR minus No SWR"
"""The kind difference of an estimand."""
