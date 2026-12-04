"""Is a re-poke at the same well ever rewarded? (pump DIO against the visits)

For every Pump DIO onset inside a cohort epoch's frame, find the visit at that
port that holds it (arrival - 0.05 s to departure) and the poke bout it follows.
A pump in a visit's first bout (onset within 0.5 s of the first poke-in) is the
ordinary reward; a pump later in a visit would be a rewarded re-poke.
Reads inputs/dio/*_pumps.parquet (read_pumps.py) and per_epoch/*_visits/_pokes.
Writes tables/reward_pump_check.csv (one row per pump) and prints the summary.
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PE = OUT / "per_epoch"
rows = []
for vf in sorted(PE.glob("*_visits.parquet")):
    v = pd.read_parquet(vf)
    eid = v.epoch_id.iloc[0]
    pk = pd.read_parquet(PE / f"{eid}_pokes.parquet")
    nwb_stem = eid[: eid.index("_")]
    pumps = pd.read_parquet(OUT / "inputs" / "dio" / f"{nwb_stem}_pumps.parquet")
    pumps = pumps[(pumps.start_time >= v.frame_start.iloc[0]) & (pumps.start_time <= v.frame_end.iloc[0])]
    pumps = pumps.assign(port=pumps.event_name.str[4:].astype(int) - 1)
    for r in pumps.itertuples():
        vv = v[(v.port == r.port) & (v.arrival_time - 0.05 <= r.start_time) & (r.start_time < v.departure_time + 0.5)]
        b = pk[(pk.port == r.port) & (pk.start_time <= r.start_time)]
        last_in = b.start_time.max() if len(b) else np.nan
        rows.append(dict(epoch_id=eid, port=r.port, pump_on=r.start_time,
                         n_visits_matched=len(vv),
                         visit=int(vv.experience_id.iloc[0]) if len(vv) else -1,
                         is_reward=bool(vv.is_reward.iloc[0]) if len(vv) else None,
                         since_arrival=r.start_time - vv.arrival_time.iloc[0] if len(vv) else np.nan,
                         since_last_poke_in=r.start_time - last_in,
                         in_later_bout=bool(len(vv) and last_in > vv.first_poke_in_time.iloc[0] + 1e-6)))
df = pd.DataFrame(rows)
df.to_csv(OUT / "tables" / "reward_pump_check.csv", index=False)
print("pumps", len(df), "unmatched to a visit", (df.n_visits_matched == 0).sum())
print("pump onset after arrival (s):", df.since_arrival.describe().round(3).to_dict())
print("pumps in a later bout than the first poke-in:", int(df.in_later_bout.sum()))
print("pumps whose visit is not is_reward:", int((df.is_reward == False).sum()))  # noqa: E712
nv = sum(len(pd.read_parquet(f)) for f in PE.glob("*_visits.parquet"))
nr = sum(int(pd.read_parquet(f).is_reward.sum()) for f in PE.glob("*_visits.parquet"))
print("visits", nv, "rewarded visits", nr)
