"""Read the Pump DIO intervals of every cohort epoch (READ-ONLY Spyglass).

``spyglass.common.DIOEvents`` through the project's
``data_loaders.events._load_dio_event_type`` (a fetch_nwb of the Pump% channels),
one read per NWB file over the span of its epochs' decode frames. Nothing is
inserted, populated, deleted or exported. Writes inputs/dio/<nwb stem>_pumps.parquet.

Used only to check that a re-poke at the same well (after an excursion) is never
rewarded: every pump onset is matched to the poke bout that holds it.
"""

from pathlib import Path

import pandas as pd

from continuum_swr_replay.data_loaders.events import _load_dio_event_type

OUT = Path(__file__).resolve().parent
v = pd.read_parquet(OUT / "inputs" / "all_visits.parquet")
ep = v.groupby("epoch_id").agg(nwb=("nwb_file_name", "first"), t0=("frame_start", "first"),
                               t1=("frame_end", "first")).reset_index()
for nwb, g in ep.groupby("nwb"):
    out = OUT / "inputs" / "dio" / f"{nwb.replace('_.nwb', '')}_pumps.parquet"
    if out.exists():
        continue
    bb = _load_dio_event_type(nwb, "Pump%", (g.t0.min() - 1, g.t1.max() + 1)).reset_index()
    bb.to_parquet(out)
    print(nwb, len(bb), flush=True)
