"""What kind of excursion: a brief walk-and-return, or going somewhere and staying.

For each primary excursion (tables/excursions.csv): the track segment and patch
at the farthest sample, the next visit's well and patch (did the animal later go
where it had walked?), the time from the return to the next poke-in at the same
well, and a kind: "brief" (away < 10 s) or "stayed away" (>= 10 s). Joins the
video verdicts (video/verdicts.csv). Writes tables/excursion_kinds.csv.
"""

import numpy as np
import pandas as pd
from common import PER_EPOCH, TABLES

from continuum_swr_replay.data_loaders.constants import TRACK_SEGMENT_TO_PATCH, WELL_PATCH_MAPPING

ex = pd.read_csv(TABLES / "excursions.csv")
rows = []
for r in ex.itertuples():
    s = pd.read_parquet(PER_EPOCH / f"{r.epoch_id}_samples.parquet")
    v = pd.read_parquet(PER_EPOCH / f"{r.epoch_id}_visits.parquet")
    m = (s.visit == r.visit) & (s.t >= r.leave) & (s.t < r.back)
    k = s[m].d_track.idxmax()
    seg = s.loc[k, "seg"]
    nxt = v[v.experience_id == r.visit + 1]
    next_port = int(nxt.port.iloc[0]) if len(nxt) else -1
    far_patch = TRACK_SEGMENT_TO_PATCH.get(int(seg), -1) if np.isfinite(seg) else -1
    rows.append(dict(epoch_id=r.epoch_id, visit=r.visit, leave=r.leave, well=r.well, away_s=r.away_s,
                     max_track_cm=r.max_track_cm, far_segment=seg, far_patch=far_patch,
                     own_patch=WELL_PATCH_MAPPING[r.well], next_well=next_port,
                     next_patch=WELL_PATCH_MAPPING.get(next_port, -1),
                     return_to_repoke_s=r.first_poke_in_after - r.back,
                     kind="brief" if r.away_s < 10 else "stayed away",
                     immobile_frac=r.immobile_frac))
k = pd.DataFrame(rows)
k["next_trip_toward_far_patch"] = k.next_patch == k.far_patch
k["far_is_other_patch"] = k.far_patch != k.own_patch
vd = pd.read_csv(TABLES.parent / "video" / "verdicts.csv")
k = k.merge(vd[["epoch_id", "visit", "leave_rel_s", "verdict", "note"]].assign(
    leave_rel_s=lambda x: x.leave_rel_s.round()), how="left",
    left_on=["epoch_id", "visit", (k.leave - ex.arrival).round()], right_on=["epoch_id", "visit", "leave_rel_s"])
k.to_csv(TABLES / "excursion_kinds.csv", index=False)
print(k.drop(columns=["leave"]).round(2).to_string())
