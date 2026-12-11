"""Rule 1 on a fetched session, for its session-cache entry: each visit's two
ends and the poke bouts that decide them.

A beam break by a turned-around animal is not a poke, so a well visit ends at
its last nose poke: the end of the last bout that the turned-around rule keeps
(``event_definition.visit_rules``, rule 1; the lead's decision of 2026-12-07). The session cache keeps both ends of every visit and
the epoch's poke bouts with the rule's evidence (``session_cache``); the table
builders give :func:`classify_session_bouts` to
``session_cache.load_behavioral_context``, which calls it on a session it
fetches.

Every input is read, never written: the poke bouts from Spyglass's DIO
(``data_loaders.tracking.read_poke_bouts``), the decode frame's head position
and direction (``visit_rule_inputs.read_epoch_position``) and the camera's lost
stretches (``visit_rule_inputs.read_lost_stretches``: the raw LED frames the
upstream pipeline rejects, or the DeepLabCut frames below its likelihood).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition import visit_rules
from continuum_swr_replay.analysis.event_definition.visit_rule_inputs import (
    DIO_MARGIN_S,
    EpochPosition,
    present_visits,
    read_epoch_position,
    read_lost_stretches,
)
from continuum_swr_replay.data_loaders import tracking
from continuum_swr_replay.session_cache import POKE_BOUT_CACHE_COLUMNS, VISIT_END_RULES

__all__ = ["classify_session_bouts", "entry_visit_ends"]


def entry_visit_ends(
    port_experiences: pd.DataFrame,
    bouts: pd.DataFrame,
    position: EpochPosition,
    stretches: pd.DataFrame,
    track_graph: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One session's port experiences with both visit ends, and its classified
    poke bouts, as the session cache stores them.

    Parameters
    ----------
    port_experiences : pd.DataFrame
        The session's port experiences, as ``load_data`` makes them.
    bouts : pd.DataFrame
        ``start_time``, ``end_time``, ``port``: its physical poke bouts, which
        must make its visits (``visit_rule_inputs.present_visits``).
    position : EpochPosition
        The head position and direction on the decode frame's grid.
    stretches : pd.DataFrame
        The lost stretches (``visit_rules.lost_stretches``).
    track_graph : networkx.Graph
        The task's track graph (well nodes 0 to 5 with ``pos``).

    Returns
    -------
    port_experiences : pd.DataFrame
        The input with ``last_nose_poke_out_time`` and ``n_ignored_bouts``
        added; every other column unchanged.
    poke_bouts : pd.DataFrame
        ``session_cache.POKE_BOUT_CACHE_COLUMNS``, one row per bout of the
        visits, in time order; ``experience_id`` is its visit's; its ``attrs``
        hold the rule's constants (``session_cache.VISIT_END_RULES``).

    Raises
    ------
    ValueError
        If the bouts do not make the visits, or their final beam breaks differ
        from the port experiences'.
    """
    visits, inside = present_visits(port_experiences, bouts)
    ordered = port_experiences.sort_values("arrival_time", kind="stable")
    classified = visit_rules.classify_poke_bouts(
        inside,
        ordered["is_reward"].to_numpy(dtype=bool),
        position.time,
        position.head_x,
        position.head_y,
        position.head_direction,
        stretches,
        position.well_xy,
        visit_rules.into_port_angles(track_graph),
    )
    ends = visit_rules.visit_ends(classified)
    final = ordered["final_poke_out_time"].to_numpy(dtype=float)
    if not np.array_equal(ends["final_poke_out_time"].to_numpy(dtype=float), final):
        raise ValueError(
            "the poke bouts' final beam breaks are not the port experiences'"
        )
    experience_id = ordered["experience_id"].to_numpy(dtype=np.int64)
    added = pd.DataFrame(
        {
            "last_nose_poke_out_time": ends["last_nose_poke_out_time"].to_numpy(),
            "n_ignored_bouts": ends["n_ignored_bouts"].to_numpy(dtype=np.int64),
        },
        index=ordered.index,
    )
    experiences = port_experiences.copy()
    experiences[added.columns] = added
    poke_bouts = classified.assign(
        experience_id=experience_id[classified["visit"].to_numpy(dtype=np.int64)]
    )[list(POKE_BOUT_CACHE_COLUMNS)].reset_index(drop=True)
    poke_bouts.attrs[VISIT_END_RULES] = visit_rules.visit_end_rule_constants()
    return experiences, poke_bouts


def classify_session_bouts(
    session: dict,
    port_experiences: pd.DataFrame,
    track_graph: Any,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``session_cache.ClassifyBouts`` for a fetched session: its poke bouts
    read and classified (:func:`entry_visit_ends`).

    Parameters
    ----------
    session : dict
        ``nwb_file_name``, ``epoch_name`` and ``session_id`` (the epoch id,
        such as ``"chimi20200212_02_r1_HPC"``, whose decode frame holds the
        head position).
    port_experiences : pd.DataFrame
    track_graph : networkx.Graph

    Returns
    -------
    port_experiences, poke_bouts : pd.DataFrame
        As :func:`entry_visit_ends`.
    """
    position = read_epoch_position(session["session_id"], track_graph=track_graph)
    span = position.span
    stretches, _, _ = read_lost_stretches(
        session["nwb_file_name"], session["epoch_name"], span
    )
    # The beam breaks of every visit, also of one outside the decode frame.
    first = float(port_experiences["arrival_time"].min())
    last = float(port_experiences["departure_time"].max())
    bouts = tracking.read_poke_bouts(
        session["nwb_file_name"],
        (min(span[0], first) - DIO_MARGIN_S, max(span[1], last) + DIO_MARGIN_S),
    )
    return entry_visit_ends(port_experiences, bouts, position, stretches, track_graph)
