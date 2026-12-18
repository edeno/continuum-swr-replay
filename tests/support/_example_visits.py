"""Made-up example visits for Figure 6a: content cohort rows of two kinds
(``cohort_rows``), the events of one visit as ``example_visits.visit_events``
gives them, and a decode over them on the made-up track of
``_covariate_rows`` (``visit_decode``).

Used by ``tests/visualization/test_example_visits.py`` and the Figure 6
test.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.data_loaders.constants import ALL_ARMS
from continuum_swr_replay.visualization.example_visits import (
    SHARES,
    VisitDecode,
    bin_places,
    choose_example_visit,
    visit_events,
)
from tests.support._covariate_rows import EDGE_ORDER, NODE_POS, SPACING_CM

#: One visit's events: kind, start and end (s since arrival), and the arm
#: that holds its content (all of it; ``None``: split evenly over the trunk
#: arms 6 to 8). The No SWR events repeat one another's arm (4), the SWR
#: events each take another; three gaps are short (0.09 to 0.10 s).
EVENTS = (
    ("No SWR", 0.40, 0.46, 4),
    ("No SWR", 0.55, 0.60, 4),
    ("SWR", 0.70, 0.80, 0),
    ("SWR", 2.00, 2.06, 3),
    ("No SWR", 2.15, 2.20, 4),
    ("No SWR", 3.00, 3.04, 4),
    ("SWR", 3.50, 3.58, 5),
    ("SWR", 4.50, 4.56, None),
)
ARRIVAL_S, VISIT_S, WELL_ARM = 1000.0, 6.0, 1
#: The animal's place in :func:`visit_decode`: well 1, the end of arm 1.
ANIMAL_XY = NODE_POS[1]


def cohort_rows(
    animal: str = "aa", first_id: int = 100
) -> list[dict[tuple, pd.DataFrame]]:
    """Two cohorts (SWR, No SWR) of one session holding visit 7, its events
    :data:`EVENTS` from :data:`ARRIVAL_S`, ids from ``first_id`` on: nine
    rows per event, its content on its arm."""
    key = (animal, "20200101", "02_r1")
    rows: dict[str, list[dict]] = {"SWR": [], "No SWR": []}
    for i, (kind, start, end, arm_of_content) in enumerate(EVENTS):
        share = np.zeros(len(ALL_ARMS))
        if arm_of_content is None:
            share[6:] = 1 / 3
        else:
            share[arm_of_content] = 1.0
        for arm in ALL_ARMS:
            rows[kind].append(
                {
                    cc.UNIT: first_id + i,
                    cc.VISIT: 7.0,
                    cc.KIND: kind,
                    cc.ARM: arm,
                    cc.ROLE: "current" if arm == WELL_ARM else "other_leaf",
                    cc.RESPONSE: share[arm],
                    cc.EVENT_START: ARRIVAL_S + start,
                    cc.EVENT_END: ARRIVAL_S + end,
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


def example_visit() -> tuple[pd.DataFrame, VisitDecode]:
    """The visit the rule chooses among :data:`ANIMALS`' cohorts (the first
    animal's), its events and its decode (:func:`visit_decode`, every event
    clear and away from the animal)."""
    events = visit_events(
        [
            *cohort_rows(ANIMALS[0], first_id=100),
            *cohort_rows(ANIMALS[1], first_id=200),
        ]
    )
    visit, decode, _ = choose_example_visit(
        events, visit_decode, visit_animal, visit_rows
    )
    return visit, decode


def visit_rows(events: pd.DataFrame) -> pd.DataFrame:
    """The event table's rows of a visit (``choose_example_visit``'
    ``rows_of``): its events, each ``event_id`` with its ``event_end_s``,
    the visit whole."""
    return pd.DataFrame(
        {"event_id": events["event_id"].to_numpy(), "event_end_s": events["end"]}
    )


def write_event_table(events: pd.DataFrame) -> Path:
    """A canonical event table under the data root
    (``paths.table_path("event_table")``) holding ``events``
    (``example_visits.visit_events``' rows) with the columns criterion g
    reads, stamped with the SWR source and the code's rules, as the table
    build writes it (``tables.io.write_table``)."""
    from continuum_swr_replay import paths
    from continuum_swr_replay.analysis.event_definition.analysis_rules import (
        RULES,
        analysis_rules,
    )
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        stamp_swr_source,
    )
    from continuum_swr_replay.tables.io import write_table

    table = pd.DataFrame(
        {
            "animal": events["animal"].astype(str),
            "session_date": events["session_date"].astype(int),
            "epoch": events["epoch"].astype(str),
            "well_visit_id": events["visit"].astype(int),
            "event_id": events["event_id"].astype("uint64"),
            "event_end_s": events["end"].astype(float),
        }
    )
    table.attrs[RULES] = analysis_rules(selects=False)
    return write_table(stamp_swr_source(table), paths.table_path("event_table"))


@cache
def environment():
    """A fitted decode environment (``non_local_detector.Environment``, 2 cm
    bins) on the made-up track of ``_covariate_rows``: its nodes and arms,
    each arm as long as its nodes are apart, 15 cm between arms."""
    from non_local_detector import Environment

    graph = nx.Graph()
    graph.add_nodes_from(sorted(NODE_POS))  # the library indexes nodes by id
    for u, v in EDGE_ORDER:
        distance = float(np.hypot(*np.subtract(NODE_POS[u], NODE_POS[v])))
        graph.add_edge(u, v, distance=distance, edge_id=v)
    nx.set_node_attributes(graph, NODE_POS, "pos")
    return Environment(
        track_graph=graph, edge_order=EDGE_ORDER, edge_spacing=SPACING_CM,
        place_bin_size=2.0,
    ).fit_place_grid()  # fmt: skip


def arm_bin(arm: int) -> int:
    """The place bin at the middle of ``arm`` of :func:`environment`."""
    edge = environment().place_bin_centers_nodes_df_["edge_id"].to_numpy()
    bins = np.flatnonzero(edge == arm)
    return int(bins[len(bins) // 2])


def on_bins(time: np.ndarray, events: pd.DataFrame, bins) -> np.ndarray:
    """A posterior over :func:`environment`'s bins, shape ``(n_time,
    n_bins)``: from each event's start to the next event's start, all of a
    time bin's probability on the event's bin of ``bins``."""
    n_bins = len(np.asarray(environment().place_bin_centers_).ravel())
    event = np.searchsorted(events["start"].to_numpy(), time, side="right") - 1
    probability = np.zeros((len(time), n_bins))
    probability[np.arange(len(time)), np.asarray(bins)[np.maximum(event, 0)]] = 1.0
    return probability


def content_bins(events: pd.DataFrame) -> np.ndarray:
    """Each event's :func:`arm_bin` of the arm that holds most of its
    content, shape ``(n_events,)``: away from the animal (at well 1)."""
    arms = events[list(SHARES)].to_numpy().argmax(axis=1)
    return np.array([arm_bin(arm) for arm in arms])


def visit_decode(
    events: pd.DataFrame,
    probability: Callable[[np.ndarray, pd.DataFrame], np.ndarray] | None = None,
    step: float = 0.002,
) -> VisitDecode:
    """A decode over a visit's ``events`` on :func:`environment`: time bins of
    ``step`` s from the first event's start to the last event's end, the
    posterior ``probability(time, events)`` (by default all of each event's
    on its :func:`content_bins`, :func:`on_bins`; NaN off the track), the
    bins' places on the track (``example_visits.bin_places``); the animal's
    place is :func:`visit_animal`'s."""
    env = environment()
    time = np.arange(events["start"].min(), events["end"].max() + step, step)
    if probability is None:
        probability = lambda t, e: on_bins(t, e, content_bins(e))  # noqa: E731
    posterior = np.asarray(probability(time, events), dtype=float)
    posterior[:, ~np.asarray(env.is_track_interior_).ravel()] = np.nan
    return VisitDecode(
        time=time,
        places=bin_places(env),
        probability=posterior,
        track_graph=env.track_graph,
        edge_order=env.edge_order,
        environment=env,
    )


def animal_linear() -> float:
    """The animal's linearized position in :func:`visit_animal`: the center
    of arm 1's place bin nearest well 1 (:data:`ANIMAL_XY`)."""
    env = environment()
    on_arm = np.flatnonzero(
        env.place_bin_centers_nodes_df_["edge_id"].to_numpy() == WELL_ARM
    )
    nearest = on_arm[np.hypot(*(bin_places(env)[on_arm] - ANIMAL_XY).T).argmin()]
    return float(np.asarray(env.place_bin_centers_).ravel()[nearest])


def visit_animal(
    events: pd.DataFrame, step: float = 0.002, linear: float | None = None
) -> pd.DataFrame:
    """The animal's position over a visit's ``events``
    (``choose_example_visit``' ``animal_of``): at one place, well 1 (its
    linearized position ``linear``, by default :func:`animal_linear`, and
    :data:`ANIMAL_XY` on the track seen from above), on the time bins of
    :func:`visit_decode`."""
    time = np.arange(events["start"].min(), events["end"].max() + step, step)
    return pd.DataFrame(
        {
            "linear_position": animal_linear() if linear is None else linear,
            "projected_x_position": ANIMAL_XY[0],
            "projected_y_position": ANIMAL_XY[1],
        },
        index=time,
    )
