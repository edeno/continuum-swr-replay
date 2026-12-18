"""Made-up example visits for Figure 6a: content cohort rows of two kinds
(``cohort_rows``), the events of one visit as ``example_visits.visit_events``
gives them, and a decode over them on the made-up track of
``_covariate_rows`` (``visit_decode``).

Used by ``tests/visualization/test_example_visits.py`` and the Figure 6
test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.visualization.example_visits import (
    ARMS,
    ExampleVisit,
    VisitDecode,
    choose_example_visits,
    visit_events,
)
from tests.support._covariate_rows import EDGE_ORDER, SPACING_CM, track_graph

#: One visit's events: kind, start and end (s since arrival), with an
#: event before the run (a gap over 0.5 s) and after it.
EVENTS = (
    ("SWR", 0.40, 0.46),
    ("No SWR", 2.00, 2.03),
    ("SWR", 2.20, 2.30),
    ("No SWR", 2.50, 2.52),
    ("SWR", 2.90, 2.95),
    ("No SWR", 3.00, 3.10),
    ("No SWR", 3.40, 3.43),
    ("SWR", 4.50, 4.56),
)
#: The run the rule finds in :data:`EVENTS`: its second to seventh events.
RUN = slice(1, 7)
ARRIVAL_S, VISIT_S, WELL_ARM = 1000.0, 6.0, 2


def cohort_rows(
    animal: str = "aa",
    events=EVENTS,
    visit: int = 7,
    arrival: float = ARRIVAL_S,
    first_id: int = 100,
) -> list[dict[tuple, pd.DataFrame]]:
    """Two cohorts (SWR, No SWR) of one session holding one visit's
    ``events``: nine rows per event, its content on arm ``i % 9`` (all of
    it) for its ``i``-th event but the last, which splits it over the trunk
    arms."""
    key = (animal, "20200101", "02_r1")
    rows: dict[str, list[dict]] = {"SWR": [], "No SWR": []}
    for i, (kind, start, end) in enumerate(events):
        share = np.zeros(len(ARMS))
        if i == len(events) - 1:
            share[6:] = 1 / 3
        else:
            share[i % 9] = 1.0
        for arm in ARMS:
            rows[kind].append(
                {
                    cc.UNIT: first_id + i,
                    cc.VISIT: float(visit),
                    cc.KIND: kind,
                    cc.ARM: arm,
                    cc.ROLE: "current" if arm == WELL_ARM else "other_leaf",
                    cc.RESPONSE: share[arm],
                    cc.EVENT_START: arrival + start,
                    cc.EVENT_END: arrival + end,
                    cc.ARRIVAL: start,
                    cc.LEAVING: VISIT_S - start,
                }
            )
    return [{key: pd.DataFrame(rows[kind])} for kind in ("SWR", "No SWR")]


def example_visit() -> ExampleVisit:
    """The visit of :func:`cohort_rows` with a second animal's copy, chosen
    by the rule: the first animal's."""
    events = visit_events([*cohort_rows(), *cohort_rows("bb", first_id=200)])
    (first, _), _ = choose_example_visits(events)
    return first


def visit_decode(visit: ExampleVisit, step: float = 0.002) -> VisitDecode:
    """A decode over ``visit``'s run on the made-up track: 2 cm place bins,
    each event's posterior a bump moving along the track, the animal at a
    fixed place."""
    time = np.arange(visit.run["start"].min(), visit.run["end"].max() + step, step)
    position = np.arange(1.0, 600.0, 2.0)
    center = 100 + 300 * (time - time[0]) / np.ptp(time)
    probability = np.exp(-0.5 * ((position[None, :] - center[:, None]) / 6) ** 2)
    probability /= probability.sum(axis=1, keepdims=True)
    return VisitDecode(
        time=time,
        position=position,
        probability=probability,
        linear_position=pd.Series(np.full(len(time), 180.0), index=time),
        track_graph=track_graph(),
        edge_order=EDGE_ORDER,
        edge_spacing=SPACING_CM,
    )
