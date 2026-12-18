"""Made-up example visits for Figure 6a: content cohort rows of two kinds
(``cohort_rows``), the events of one visit as ``example_visits.visit_events``
gives them, and a decode over them on the made-up track of
``_covariate_rows`` (``visit_decode``).

Used by ``tests/visualization/test_example_visits.py`` and the Figure 6
test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.visualization.example_visits import (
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
#: The animal's place on the linearized track (cm) in :func:`visit_decode`.
ANIMAL_CM = 180.0
#: The nine arms of a cohort's rows.
ARMS = tuple(range(9))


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


ANIMALS = ("aa", "bb")
"""The animals of :func:`write_cohorts`, each with the visit of
:func:`cohort_rows`."""


def write_cohorts(run_dir: Path) -> list[Path]:
    """Store :data:`ANIMALS`' cohorts of both kinds in ``run_dir`` as the
    content series stores them (``content.family.save_content_cohort``)."""
    from continuum_swr_replay.analysis.event_definition.analysis_rules import (
        analysis_rules,
    )
    from continuum_swr_replay.analysis.replay_models.content.family import (
        save_content_cohort,
    )
    from continuum_swr_replay.runs.series_pieces import cohort_path

    written = []
    for k, animal in enumerate(ANIMALS):
        for kind, rows in zip(
            ("swr", "no_swr"), cohort_rows(animal, first_id=100 * (k + 1)), strict=True
        ):
            path = cohort_path(run_dir, animal, kind)
            stored = {
                "cohort": rows,
                "counts": {},
                "reference_log_duration": 0.0,
                cc.NOT_AT_RISK_LEFT_OUT: {},
                "sessions_without_events": [],
            }
            written.append(save_content_cohort(path, analysis_rules(), stored))
    return written


def example_visits() -> list[tuple[ExampleVisit, VisitDecode]]:
    """The visit the rule chooses among :data:`ANIMALS`' cohorts (the first
    animal's), with its decode (:func:`visit_decode`, every event clear)."""
    events = visit_events(
        [
            *cohort_rows(ANIMALS[0], first_id=100),
            *cohort_rows(ANIMALS[1], first_id=200),
        ]
    )
    return choose_example_visits(events, visit_decode)[0]


def example_visit() -> ExampleVisit:
    """The first of :func:`example_visits`."""
    return example_visits()[0][0]


def visit_decode(visit: ExampleVisit, step: float = 0.002) -> VisitDecode:
    """A decode over ``visit``'s events on the made-up track: 2 cm place
    bins, the posterior a bump moving along the track, the animal at a fixed
    place (:data:`ANIMAL_CM`, the end of arm 1, at well 1)."""
    time = np.arange(visit.visit["start"].min(), visit.visit["end"].max() + step, step)
    position = np.arange(1.0, 600.0, 2.0)
    center = 100 + 300 * (time - time[0]) / np.ptp(time)
    probability = np.exp(-0.5 * ((position[None, :] - center[:, None]) / 6) ** 2)
    probability /= probability.sum(axis=1, keepdims=True)
    return VisitDecode(
        time=time,
        position=position,
        probability=probability,
        linear_position=pd.Series(np.full(len(time), ANIMAL_CM), index=time),
        track_graph=track_graph(),
        edge_order=EDGE_ORDER,
        edge_spacing=SPACING_CM,
    )
