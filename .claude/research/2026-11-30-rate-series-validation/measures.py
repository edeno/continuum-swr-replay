#!/usr/bin/env python
"""Write the measures of the rate series' validation for a set of stored
data sets (SIMULATION numbers): the tables of
``continuum_swr_replay.analysis.replay_models.rate.validation_measures``
(``exclusion``, ``recovery``, ``along_axis``, ``no_value``, ``per_data_set``,
``over_animals_exclusion``, ``over_animals_recovery``) and the event rule's
drop by state (``event_rule_drop``, from each run's drawn events), as CSV.
Nothing is fitted.

Usage::

    python measures.py --runs <run folder> [<run folder> ...] --out <folder>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import validation_measures as vm

#: The cells of the time from an event's start to its piece's end (s).
TO_END_EDGES = [0.0, 0.25, 0.5, 1.0, 2.0, np.inf]


def event_rule_drop(runs: list[Path]) -> pd.DataFrame:
    """Per data set, kind, reward state at the start and cell of the time to
    the piece's end: the drawn events, those that leave their piece
    (``crosses_piece_end``) and their share."""
    parts = []
    for run in runs:
        record = vm.run_record(run)
        for path in sorted((Path(run) / "truth").glob("*.events.pkl")):
            for events in pd.read_pickle(path).values():
                cell = pd.cut(events["time_to_piece_end_s"], TO_END_EDGES, right=False)
                parts.append(
                    events.assign(
                        animal=path.name.split(".")[0],
                        kind=np.where(events["is_swr"], "SWR", "No SWR"),
                        to_piece_end_s=cell.astype(str),
                        **record,
                    )
                )
    if not parts:
        return pd.DataFrame()
    events = pd.concat(parts, ignore_index=True)
    keys = [
        "response",
        "scenario",
        "seed",
        "animal",
        "kind",
        "rew_at_start",
        "visit_rewarded",
    ]
    out = []
    for by in (keys, [*keys, "to_piece_end_s"]):
        table = (
            events.groupby(by, dropna=False)
            .agg(
                n_drawn=("crosses_piece_end", "size"),
                n_leave=("crosses_piece_end", "sum"),
            )
            .reset_index()
        )
        out.append(table.assign(share_leave=table["n_leave"] / table["n_drawn"]))
    return pd.concat(out, ignore_index=True).fillna({"to_piece_end_s": "all"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tables = vm.tables(args.runs)
    tables["event_rule_drop"] = event_rule_drop(args.runs)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if "response" not in table:  # a table over data sets: all simulated
            table.insert(0, "response", "simulated (every data set)")
        table.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "runs.json").write_text(
        json.dumps([str(r) for r in args.runs], indent=1) + "\n"
    )
    print(f"wrote {sorted(tables)} to {args.out}")


if __name__ == "__main__":
    main()
