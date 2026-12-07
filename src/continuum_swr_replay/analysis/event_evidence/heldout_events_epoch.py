"""One epoch's held-out non-local events: the tables, the checks and the record.

:func:`run_epoch` is the held-out event runner's epoch
(``scripts/event_evidence/detect_heldout_events.py``, whose docstring lists
the steps and the files): it reads the restriction run's per-bin table, the
decode frame as the decoder saved it, the per-bin facts and the canonical event
table; checks that their time axes are one and that the canonical event rule
(:mod:`.heldout_events`) on the canonical decode's own probabilities gives the
canonical labels, the event table's events, their SWR group and their start
inside a well visit; applies the rule to the held-out probabilities; writes the
held-out events, the canonical events found again and the epoch's time sums;
and returns the epoch's record. The runner drives the loop over the epochs and
gathers the manifest.

The rule and the statistics over the cohort stay in :mod:`.heldout_events`,
which the events summary reads; this module reads and writes the epoch's files
and loads :mod:`.nonlocal_restriction` (JAX) for its column names.
"""

from __future__ import annotations

import time as clock
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.event_definition.analyzed_time import (
    read_swr_table,
    with_swr_source,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    select_analyzed_events,
)
from continuum_swr_replay.analysis.event_definition.nonlocal_event_rule import (
    NON_LOCAL_STATES,
)
from continuum_swr_replay.analysis.event_definition.swr_source import event_epoch_ids
from continuum_swr_replay.analysis.event_evidence import heldout_events as he
from continuum_swr_replay.analysis.event_evidence import restriction_totals as rt
from continuum_swr_replay.analysis.event_evidence import restriction_windows as rw
from continuum_swr_replay.analysis.event_evidence.nonlocal_restriction import (
    STATE_PROBABILITY_COLUMNS,
)
from continuum_swr_replay.analysis.event_evidence.per_event_run import (
    file_input,
    restriction_bin_columns,
)
from continuum_swr_replay.analysis.event_evidence.state_evidence.windows import (
    SWR_LABELS,
)
from continuum_swr_replay.decoding.files import decode_paths
from continuum_swr_replay.decoding.identifiers import parse_epoch_identifier
from continuum_swr_replay.intervals import sample_step
from continuum_swr_replay.paths import (
    BIN_FACTS_NAME,
    CANONICAL_EVENTS_FOUND_NAME,
    EVENT_BIN_FACTS_DIR,
    EVENT_NONLOCAL_RESTRICTION_DIR,
    HELDOUT_EVENTS_NAME,
    HELDOUT_TIME_SUMS_NAME,
    NONLOCAL_RESTRICTION_BINS_NAME,
)
from continuum_swr_replay.runs.io import (
    json_ready,
    output_path,
)
from continuum_swr_replay.tables.io import write_table

__all__ = [
    "BIN_COLUMNS",
    "EVENT_COLUMNS",
    "HELDOUT_PROBABILITIES",
    "read_raw_frame",
    "run_epoch",
]

HELDOUT_PROBABILITIES = tuple(STATE_PROBABILITY_COLUMNS[s] for s in NON_LOCAL_STATES)
"""The per-bin table's held-out P(Non-Local Continuous) and P(Non-Local
Fragmented) of the ``full`` model."""
BIN_COLUMNS = [*rt.TIME_SUM_BIN_COLUMNS, *HELDOUT_PROBABILITIES]
"""The per-bin table's columns the epoch reads: the time sums' (which hold the
window sums'), and the held-out probabilities."""
EVENT_COLUMNS = [
    "animal",
    "session_date",
    "epoch",
    "event_id",
    "non_local_event",
    "is_swr",
    "visit_context",
    "time_since_visit_start_s",
]
"""The event table's columns the epoch reads: its epoch
(``swr_source.event_epoch_ids``), the events' ids, labels and SWR class, and
their well-visit label (``cohort_selection.select_analyzed_events``)."""


def read_raw_frame(epoch_id: str, data_dir: Path) -> pd.DataFrame:
    """The epoch's decode frame as the decoder saved it (not read through the
    SWR source)."""
    return pd.read_pickle(decode_paths(epoch_id, data_dir).data_over_time)


def run_epoch(
    epoch_id: str,
    event_table: Path,
    data_dir: Path,
    output: Path,
    restriction_dir: Path | None = None,
    facts_dir: Path | None = None,
) -> dict:
    """Detect one epoch's held-out events, write its tables and return its record.

    ``restriction_dir`` is the restriction run read, by default
    ``data_dir / EVENT_NONLOCAL_RESTRICTION_DIR``, and ``facts_dir`` the
    per-bin facts run, by default ``data_dir / EVENT_BIN_FACTS_DIR``.

    Raises
    ------
    ValueError
        If the per-bin table's or the per-bin facts' time is not the decode
        frame's, the rule on the canonical decode's probabilities does not give
        its canonical labels, those labels are not the event table's events
        of the epoch, or the rule gives one of them another SWR group than the
        table's ``is_swr`` or another start inside a well visit than
        ``cohort_selection.select_analyzed_events``.
    """
    started = clock.time()
    restriction_dir = restriction_dir or data_dir / EVENT_NONLOCAL_RESTRICTION_DIR
    facts_dir = facts_dir or data_dir / EVENT_BIN_FACTS_DIR
    bins_path = output_path(epoch_id, restriction_dir, NONLOCAL_RESTRICTION_BINS_NAME)
    facts_path = output_path(epoch_id, facts_dir, BIN_FACTS_NAME)
    decode_path = decode_paths(epoch_id, data_dir).data_over_time
    bins = pd.read_parquet(
        bins_path, columns=restriction_bin_columns(bins_path, BIN_COLUMNS)
    )
    facts = pd.read_parquet(facts_path)
    raw = read_raw_frame(epoch_id, data_dir)
    time = raw.index.to_numpy(dtype=float)
    for name, table in (("per-bin table's", bins), ("per-bin facts'", facts)):
        if not np.array_equal(table["time"].to_numpy(dtype=float), time):
            raise ValueError(f"the {name} time is not the decode frame's")

    # the canonical labels as every analysis reads them, and the rule's check
    canonical = with_swr_source(raw)["non_local_event"].to_numpy()
    again_frame = he.labeled_frame(
        raw, *(raw[column].to_numpy() for column in he.PROBABILITY_COLUMNS)
    )
    again = again_frame["non_local_event"].to_numpy()
    if not np.array_equal(again, canonical):
        raise ValueError(
            f"the rule on the canonical decode's probabilities gives other labels "
            f"than its canonical ones at {int((again != canonical).sum())} bins"
        )
    table = read_swr_table(event_table, columns=EVENT_COLUMNS)
    table = table[event_epoch_ids(table) == epoch_id]
    labels = np.unique(canonical[canonical > 0])
    if not np.array_equal(np.sort(table["non_local_event"].to_numpy()), labels):
        raise ValueError(
            "the decode frame's canonical labels are not the event table's events "
            "of the epoch"
        )
    # the rule's SWR group and start inside a well visit of each canonical event
    in_visit = facts["in_well_visit"].to_numpy(dtype=bool)
    rule = (
        he.event_rows(again_frame, in_visit)
        .set_index("label")
        .loc[table["non_local_event"].to_numpy()]
    )
    del again_frame  # the rule's rows are all the checks below need of it
    selected = table["event_id"].isin(select_analyzed_events(table)["event_id"])
    for name, theirs, ours in (
        (
            "SWR group than the event table's is_swr",
            table["is_swr"].to_numpy(dtype=bool),
            rule["group"].to_numpy() == SWR_LABELS[True],
        ),
        (
            "start inside a well visit than select_analyzed_events",
            selected.to_numpy(),
            rule["starts_in_well_visit"].to_numpy(dtype=bool),
        ),
    ):
        if (theirs != ours).any():
            raise ValueError(
                f"the rule on the canonical decode's probabilities gives another "
                f"{name} for {int((theirs != ours).sum())} of the epoch's events"
            )

    # the held-out events
    frame = he.labeled_frame(
        raw, *(bins[column].to_numpy() for column in HELDOUT_PROBABILITIES)
    )
    heldout = frame["non_local_event"].to_numpy()
    events = he.event_rows(frame, in_visit)
    animal = parse_epoch_identifier(epoch_id).animal
    windows = events.assign(
        window_id=np.arange(len(events)),
        event_id=[f"{epoch_id}:{label}" for label in events["label"]],
        kind="event",
    )
    sums = rw.window_table(bins, facts, windows)
    found = he.shared_bin_events(heldout, canonical)
    rows = pd.concat(
        [
            pd.DataFrame(
                {
                    "epoch_id": epoch_id,
                    "animal": animal,
                    "heldout_event_id": windows["event_id"].to_numpy(),
                    "label": events["label"].to_numpy(),
                    "kind": "event",
                    "group": events["group"].to_numpy(),
                    "event_start_s": events["event_start_s"].to_numpy(),
                    "event_end_s": events["event_end_s"].to_numpy(),
                    "starts_in_well_visit": events["starts_in_well_visit"].to_numpy(),
                    "shares_bin_with_canonical": found.reindex(
                        events["label"].to_numpy()
                    ).to_numpy(dtype=bool),
                }
            ),
            sums.drop(columns=list(rw.WINDOW_KEYS)),
        ],
        axis=1,
    )
    write_table(rows, output_path(epoch_id, output, HELDOUT_EVENTS_NAME))

    # the canonical events found again
    found_canonical = he.shared_bin_events(canonical, heldout)
    found_table = pd.DataFrame(
        {
            "epoch_id": epoch_id,
            "animal": animal,
            "event_id": table["event_id"].to_numpy(),
            "label": table["non_local_event"].to_numpy(),
            "group": np.where(
                table["is_swr"].to_numpy(dtype=bool),
                SWR_LABELS[True],
                SWR_LABELS[False],
            ),
            "shares_bin_with_heldout": found_canonical.reindex(
                table["non_local_event"].to_numpy()
            ).to_numpy(dtype=bool),
        }
    )
    write_table(found_table, output_path(epoch_id, output, CANONICAL_EVENTS_FOUND_NAME))

    # the epoch's time, with the held-out events' windows as the event windows
    time_sums = rt.restriction_time_sums(bins, facts, windows)
    time_sums.insert(0, "animal", animal)
    time_sums.insert(0, "epoch_id", epoch_id)
    write_table(time_sums, output_path(epoch_id, output, HELDOUT_TIME_SUMS_NAME))
    not_observed = rt.outside_swr_not_observed_counts(time_sums)
    left_out = rw.not_observed_outside_swr_bins(
        time_sums["category"], time_sums["swr_observed"]
    )

    return json_ready(
        {
            "status": "ok",
            "n_heldout_events": len(rows),
            "n_heldout_events_by_group_start": {
                f"{group}, {'in' if inside else 'outside'} a visit": int(n)
                for (group, inside), n in rows.groupby(
                    ["group", "starts_in_well_visit"]
                )
                .size()
                .items()
            },
            "n_heldout_events_sharing_a_bin": int(
                rows["shares_bin_with_canonical"].sum()
            ),
            "n_canonical_events": len(found_table),
            "n_canonical_events_sharing_a_bin": int(
                found_table["shares_bin_with_heldout"].sum()
            ),
            "n_events_without_bins_outside_swr": int(
                (rows["n_bins_outside_swr"] == 0).sum()
            ),
            "n_bins_outside_swr_not_observed": int(
                time_sums.loc[left_out, "n_bins"].sum()
            ),
            "n_bins_outside_swr_not_observed_in_well_visit": not_observed["n_bins"],
            "bin_s": sample_step(time),
            "epoch_inputs": {
                "bins": file_input(bins_path),
                "bin_facts": file_input(facts_path),
                "data_over_time": file_input(Path(decode_path)),
            },
            "seconds": round(clock.time() - started, 1),
        }
    )
