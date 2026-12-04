"""Read the raw poke (beam-break) intervals inside the long visits.

READ-ONLY Spyglass access: ``spyglass.common.DIOEvents`` through the project's
``data_loaders.events._load_dio_event_type`` (a fetch_nwb of the Poke% DIO
channels, restricted to each visit's window +/- 5 s). Nothing is inserted,
populated, deleted or exported. Writes ``tables/D_pokes_in_long_visits.parquet``.

Usage: python read_pokes.py MIN_SPAN_S
"""

import sys

import pandas as pd
from common import TABLES

from continuum_swr_replay.data_loaders.events import _load_dio_event_type


def main(min_span: float) -> None:
    v = pd.read_parquet(TABLES / "all_visits.parquet")
    lv = v[v.span > min_span]
    out = []
    for nwb, g in lv.groupby("nwb_file_name"):
        # one read per file, over the span of its long visits
        bb = _load_dio_event_type(
            nwb, "Poke%", (g.arrival_time.min() - 5, g.departure_time.max() + 5)
        ).reset_index()
        for _, r in g.iterrows():
            w = bb[(bb.end_time >= r.arrival_time - 5) & (bb.start_time <= r.departure_time + 5)].copy()
            w["epoch_id"] = r.epoch_id
            w["visit"] = r.visit
            out.append(w)
            print(r.epoch_id, r.visit, len(w), flush=True)
    pd.concat(out, ignore_index=True).to_parquet(TABLES / "D_pokes_in_long_visits.parquet")


if __name__ == "__main__":
    main(float(sys.argv[1]))
