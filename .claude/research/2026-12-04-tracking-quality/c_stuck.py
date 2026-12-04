"""For each impossible-speed event not in A or B: how long the analysis head stayed within 5 cm
of where it was 0.5 s before the event (looking back) and 0.5 s after it (looking forward), and
when that is relative to the epoch start. Writes tables/v2_c_stuck.csv. Usage: python c_stuck.py"""

import numpy as np
import pandas as pd
from common import TABLES, dot_path

c = pd.read_csv(TABLES / "v2_c_events.csv")
c = c[~c.in_A_or_B]
rows = []
for r in c.itertuples():
    f = pd.read_pickle(dot_path(r.epoch_id))[["head_position_x", "head_position_y", "head_speed"]]
    t = f.index.to_numpy()
    xy = f[["head_position_x", "head_position_y"]].to_numpy()
    out = dict(epoch_id=r.epoch_id, t0_from_epoch_start_s=r.t0 - t[0], what=r.what)
    for side, tt in (("before", r.t0 - 0.5), ("after", r.t1 + 0.5)):
        i = np.searchsorted(t, tt)
        d = np.hypot(*(xy - xy[i]).T) < 5
        if side == "before":
            j = i - np.argmin(d[i::-1]) if not d[: i + 1].all() else 0
            out["still_before_s"] = t[i] - t[j]
            out["still_before_reaches_epoch_start"] = j == 0
        else:
            j = i + np.argmin(d[i:]) if not d[i:].all() else len(t) - 1
            out["still_after_s"] = t[j] - t[i]
    rows.append(out)
d = pd.DataFrame(rows)
d.to_csv(TABLES / "v2_c_stuck.csv", index=False, float_format="%.2f")
print(d.round(2).to_string())
