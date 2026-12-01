#!/usr/bin/env python
"""Checks of the drawn events of simulated-response runs (SIMULATION numbers).

For each run and animal: the drawn events and those in the tables
(``in_tables``), per kind, their rate per at-risk
second, the events dropped by the event rule, the shortest gap from an
event's end to the next start in a session, the starts not at risk, and the
rate that the planted log rate gives with no history and no visit term
(``exp(base + arrival + reward + effects)`` averaged over the at-risk bins)
beside the drawn rate.

Usage::

    python check_draw.py <run folder> [...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import simulated_response as sr
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr


def main() -> None:
    for run in map(Path, sys.argv[1:]):
        scenario = json.loads((run / "run.json").read_text())["response"].split(":")[1]
        for truth in sorted((run / "truth").glob("*.events.pkl")):
            animal = truth.name.split(".")[0]
            events = pd.read_pickle(truth)
            gaps = []
            for table in events.values():
                ordered = table.sort_values("event_start_s")
                gaps.append(
                    ordered["event_start_s"].to_numpy()[1:]
                    - ordered["event_end_s"].to_numpy()[:-1]
                )
            gaps = np.concatenate(gaps)
            prov = json.loads((run / "truth" / f"{animal}.provenance.json").read_text())
            dropped = sum(prov["n_dropped_by_event_rule"].values())
            on_end = sum(prov.get("n_starts_on_piece_end_not_kept", {}).values())
            print(f"== {run.name} {animal}")
            print(
                f"sessions {len(events)}, events drawn "
                f"{sum(map(len, events.values()))}, in the tables "
                f"{sum(int(t['in_tables'].sum()) for t in events.values())}, "
                f"dropped by the event rule {dropped}, starts on a piece end not kept "
                f"{on_end}, shortest gap {gaps.min():.4f} s, "
                f"gaps < 0.1 s {np.mean(gaps < 0.1):.3f}"
            )
            for kind, name in (("swr", "SWR"), ("no_swr", "No SWR")):
                cohort = pd.read_pickle(run / "cohorts" / f"{animal}__{kind}.pkl")
                rows = pd.concat([c.rows for c in cohort["cohort"].values()])
                n = rows[vr.RESPONSE].sum()
                risk = rows[vr.EXPOSURE].sum()
                not_at_risk = sum(
                    c.counts["starts_not_at_risk"] for c in cohort["cohort"].values()
                )
                scales = sr.scales_of({k: c.rows for k, c in cohort["cohort"].items()})
                eta = (
                    sr.BASE_LOG_RATE[name]
                    + sr.arrival_curve(rows[vr.ARRIVAL])
                    + sr.REWARD_LOG_RATIO * rows[vr.REWARD]
                    + sr.planted_log_ratio(rows, sr.SCENARIOS[scenario], scales)
                )
                planted = float(np.sum(np.exp(eta) * rows[vr.EXPOSURE]) / risk)
                visits = rows.drop_duplicates(["session_date", "epoch", vr.UNIT])
                per_visit = rows.groupby(["session_date", "epoch", vr.UNIT])[
                    vr.RESPONSE
                ].sum()
                print(
                    f"  {name}: starts {n:.0f} in {risk:.0f} at-risk s = {n / risk:.3f}/s; "
                    f"planted without history and visit term {planted:.3f}/s; "
                    f"not at risk {not_at_risk}; visits {len(visits)}, "
                    f"share with none {np.mean(per_visit == 0):.3f}, "
                    f"variance/mean per visit {per_visit.var() / per_visit.mean():.2f}"
                )


if __name__ == "__main__":
    main()
