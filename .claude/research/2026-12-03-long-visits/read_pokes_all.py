"""Read the Poke DIO bouts of every cohort epoch (READ-ONLY Spyglass).

``spyglass.common.DIOEvents`` through the project's
``data_loaders.events._load_dio_event_type`` (a fetch_nwb of the Poke% channels),
one read per NWB file over the span of its epochs' decode frames. Nothing is
inserted, populated, deleted or exported. Writes dio/<nwb stem>_pokes.parquet.
"""

import pandas as pd
from common import OUT, TABLES

from continuum_swr_replay.data_loaders.events import _load_dio_event_type

v = pd.read_parquet(TABLES / "all_visits.parquet")
ep = v.groupby("epoch_id").agg(nwb=("nwb_file_name", "first"), t0=("frame_start", "first"),
                               t1=("frame_end", "first")).reset_index()
for nwb, g in ep.groupby("nwb"):
    out = OUT / "dio" / f"{nwb.replace('_.nwb', '')}_pokes.parquet"
    if out.exists():
        continue
    bb = _load_dio_event_type(nwb, "Poke%", (g.t0.min() - 1, g.t1.max() + 1)).reset_index()
    bb.to_parquet(out)
    print(nwb, len(bb), flush=True)
