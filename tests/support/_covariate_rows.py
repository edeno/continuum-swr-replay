"""Made-up cohort rows of one session, in the columns of the rate series'
stored cohort (``visit_cohort.CohortRows.rows``), and the animal's made-up
behavior over them, for the covariate diagram of the supplement to Figure 4.

Fourteen visits on bins of 0.25 s: rewarded visits of 8 s (pump 1 s after
the poke-in) with SWR starts at 2 and 4 s and No SWR starts at 3 and 6 s,
unrewarded visits of 2 s with none, runs of 5 s between them. The wells move
from patch 2 to patch 3 at the eighth visit and the reward rule changes at
the sixth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import models as rate_models

BIN_S = 0.25
N_SESSION_VISITS = 14
WELLS = (2, 3, 2, 3, 2, 3, 2, 4, 5, 4, 5, 4, 5, 4)
RULE_CHANGE_AT, PATCH_MOVE_AT = 5, 7
SWR_STARTS_S, NO_SWR_STARTS_S = (2.0, 4.0), (3.0, 6.0)
EVENT_S = 0.1
FIRST_VISIT_INDEX = 30


def _lags(starts: tuple[float, ...], at: float) -> list[float]:
    """The lags from the ends of the events of ``starts`` that ended by
    ``at``, up to 5 s back."""
    ends = np.asarray(starts) + EVENT_S
    lags = at - ends[ends <= at]
    return [float(lag) for lag in lags if lag <= 5.0]


def session_rows(
    animal: str = "aa", session_date: str = "20200101", epoch: str = "02_r1"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The SWR rows and the No SWR rows of one made-up session."""
    rewarded = np.arange(N_SESSION_VISITS) % 2 == 0
    rows = []
    t0 = 1000.0
    for i, well in enumerate(WELLS):
        duration = 8.0 if rewarded[i] else 2.0
        edges = np.arange(0.0, duration, BIN_S)
        for left in edges:
            mid = left + BIN_S / 2
            row = {
                "animal": animal,
                "session_date": session_date,
                "epoch": epoch,
                rate_models.UNIT: i,
                "bin_start_s": t0 + left,
                "bin_end_s": t0 + left + BIN_S,
                "risk_start_s": t0 + left,
                rate_models.RESPONSE: float(
                    rewarded[i] and any(left <= s < left + BIN_S for s in SWR_STARTS_S)
                ),
                "no_swr": float(
                    rewarded[i]
                    and any(left <= s < left + BIN_S for s in NO_SWR_STARTS_S)
                ),
                rate_models.REWARD: float(rewarded[i] and left >= 1.0),
                rate_models.VISIT_REWARDED: float(rewarded[i]),
                rate_models.ARRIVAL: mid,
                rate_models.LEAVING: duration - mid,
                rate_models.WELL: well,
                "visit_index": float(FIRST_VISIT_INDEX + i),
                "reward_belief_mean_chosen_arm_preoutcome": 0.3 + 0.04 * i,
                "reward_belief_variance_chosen_arm_preoutcome": 0.02 + 0.002 * i,
                "visits_since_patch_entry": float(
                    10 + i if i < PATCH_MOVE_AT else i - PATCH_MOVE_AT
                ),
                "trials_since_block_change": float(
                    40 + i if i < RULE_CHANGE_AT else i - RULE_CHANGE_AT
                ),
                "after_first_patch_switch": 1.0,
                "after_first_rule_change": float(i >= RULE_CHANGE_AT),
                "history_lags_same_kind_s": (
                    _lags(SWR_STARTS_S, left) if rewarded[i] else []
                ),
                "history_lags_other_kind_s": (
                    _lags(NO_SWR_STARTS_S, left) if rewarded[i] else []
                ),
            }
            for k, column in enumerate(rate_models.PAST_OUTCOME_COLUMNS, start=1):
                row[column] = 0.0 if i - k < 0 else (0.5 if rewarded[i - k] else -0.5)
            rows.append(row)
        t0 += duration + 5.0
    swr = pd.DataFrame(rows)
    no_swr = swr.assign(**{rate_models.RESPONSE: swr["no_swr"]})
    return swr.drop(columns="no_swr"), no_swr.drop(columns="no_swr")


#: A made-up track in the decode's edge order: every arm 50 cm long, 15 cm
#: between arms; each node's place in the room (cm).
EDGE_ORDER = [(9, 6), (6, 0), (6, 1), (9, 7), (7, 2), (7, 3), (9, 8), (8, 4), (8, 5)]
ARM_CM, SPACING_CM = 50.0, 15.0
NODE_POS = {
    9: (100.0, 100.0), 6: (150.0, 80.0), 7: (100.0, 150.0), 8: (50.0, 80.0),
    0: (150.0, 30.0), 1: (200.0, 100.0), 2: (150.0, 190.0), 3: (50.0, 190.0),
    4: (0.0, 100.0), 5: (50.0, 30.0),
}  # fmt: skip
RUN_SPEED = 30.0


def track_graph():
    """The made-up track: wells 0 to 5, patch junctions 6 to 8, center 9; an
    edge's id is its arm (the well's id for a leaf, the junction's for a
    trunk)."""
    import networkx as nx

    graph = nx.Graph()
    for u, v in EDGE_ORDER:
        graph.add_edge(u, v, distance=ARM_CM, edge_id=v)
    nx.set_node_attributes(graph, NODE_POS, "pos")
    return graph


def session_behavior(
    swr: pd.DataFrame | None = None,
    rewarded_pokes: int = 2,
    nonlocal_probability: np.ndarray | None = None,
    ripple_z: np.ndarray | None = None,
):
    """The animal's made-up behavior over :func:`session_rows`' session
    (``rate_covariate_diagram.Behavior``): at each visit's well (the end of its
    arm) and still through the visit, running between visits; a visit's
    nose in the port as ``rewarded_pokes`` beam breaks (one for an unrewarded
    visit), the pump at 1 s after the poke-in of a rewarded visit.

    The decode's signals on the same 0.01 s grid, from 5 s before the first
    visit to 5 s after the last: ``nonlocal_probability`` (split 0.7 and 0.3
    between the Continuous and the Fragmented state) and ``ripple_z``
    (``SWR_zscore``). By default the non-local probability is 0.95 for
    :data:`EVENT_S` from each event start of a rewarded visit and 0.05
    elsewhere, and the ripple power 4 over the SWR starts' events and 0
    elsewhere; the SWR label (``SWR_event``) is 1 over the SWR starts' events.
    """
    from continuum_swr_replay.visualization import rate_covariate_diagram as diagram

    if swr is None:
        swr, _ = session_rows()
    graph = track_graph()
    arms = diagram.arm_ranges(graph, EDGE_ORDER, SPACING_CM)
    well_cm = arms.set_index("well")["well_cm"]
    visits = swr.groupby(rate_models.UNIT).agg(
        start=("bin_start_s", "min"), end=("bin_end_s", "max"),
        well=(rate_models.WELL, "first"), rewarded=(rate_models.VISIT_REWARDED, "first"),
    )  # fmt: skip
    time = np.arange(visits["start"].min() - 5.0, visits["end"].max() + 5.0, 0.01)
    anchors_t = np.ravel(np.column_stack([visits["start"], visits["end"]]))
    anchors_cm = np.repeat(well_cm.loc[visits["well"]].to_numpy(), 2)
    linear = np.interp(time, anchors_t, anchors_cm)
    inside = np.zeros(time.size, dtype=bool)
    pokes, pumps = [], []
    for visit in visits.itertuples():
        inside |= (time >= visit.start) & (time < visit.end)
        n = rewarded_pokes if visit.rewarded else 1
        edges = np.linspace(visit.start, visit.end, n + 1)
        pokes += [
            {"start_time": a, "end_time": b - 0.05 * (k < n - 1), "well": visit.well}
            for k, (a, b) in enumerate(zip(edges[:-1], edges[1:], strict=True))
        ]
        if visit.rewarded:
            pumps.append({"start_time": visit.start + 1.0, "well": visit.well})
    index = pd.Index(time, name="time")
    position = pd.DataFrame(
        {"linear_position": linear, "head_speed": np.where(inside, 0.5, RUN_SPEED)},
        index=index,
    )
    swr_starts = [v.start + s for v in visits.itertuples() if v.rewarded
                  for s in SWR_STARTS_S]  # fmt: skip
    no_swr_starts = [v.start + s for v in visits.itertuples() if v.rewarded
                     for s in NO_SWR_STARTS_S]  # fmt: skip

    def during(starts: list[float]) -> np.ndarray:
        return np.logical_or.reduce(
            [(time >= s) & (time < s + EVENT_S) for s in starts]
        )

    if nonlocal_probability is None:
        nonlocal_probability = np.where(during(swr_starts + no_swr_starts), 0.95, 0.05)
    if ripple_z is None:
        ripple_z = np.where(during(swr_starts), 4.0, 0.0)
    decode = pd.DataFrame(
        {
            "Non-Local_Continuous_prob": 0.7 * np.asarray(nonlocal_probability),
            "Non-Local_Fragmented_prob": 0.3 * np.asarray(nonlocal_probability),
            "SWR_zscore": np.asarray(ripple_z, dtype=float),
            "SWR_event": np.where(during(swr_starts), 1.0, 0.0),
        },
        index=index,
    )
    # the session's head in the room: out along each arm and back
    head = np.array(
        [NODE_POS[node] for edge in EDGE_ORDER for node in (*edge, edge[0])]
    )
    head_position = pd.DataFrame(head, columns=["head_position_x", "head_position_y"])
    return diagram.Behavior(
        position=position, pokes=pd.DataFrame(pokes), pumps=pd.DataFrame(pumps),
        track_graph=graph, edge_order=EDGE_ORDER, edge_spacing=SPACING_CM,
        head_position=head_position, decode=decode,
    )  # fmt: skip


def stretch(**session):
    """The made-up session's stretch (``rate_covariate_diagram.Stretch``)."""
    from continuum_swr_replay.visualization import rate_covariate_diagram as diagram

    swr, no_swr = session_rows(**session)
    visits = diagram.visit_table(swr, no_swr)
    return diagram.stretch_of(swr, no_swr, diagram.choose_stretch(visits))
