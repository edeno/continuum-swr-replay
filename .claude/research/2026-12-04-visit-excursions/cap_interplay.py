"""How many excursions and how much away / after-return time remain under a cap
on time since arrival (no cap, 60 s, 20 s), on the present visit clock (A).

For each primary excursion: does it start before the cap; away seconds,
immobile away seconds, events in the away time before the cap; the same for
the time after the return. Reads tables/excursions.csv and per_epoch samples and
events. Writes tables/cap_interplay.csv (totals per cap) and
tables/cap_interplay_by_excursion.csv.
"""

import numpy as np
import pandas as pd
from common import DT, PER_EPOCH, SPEED_THRESHOLD, TABLES

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT

ex = pd.read_csv(TABLES / "excursions.csv")
rows = []
for r in ex.itertuples():
    s = pd.read_parquet(PER_EPOCH / f"{r.epoch_id}_samples.parquet")
    s = s[s.visit == r.visit]
    ev = pd.read_parquet(PER_EPOCH / f"{r.epoch_id}_events.parquet")
    ev = ev[ev.visit_context.isin(STARTS_IN_WELL_VISIT)]
    ia = (s.speed < SPEED_THRESHOLD) & s.analyzed
    for cap in (np.inf, 60.0, 20.0):
        lim = r.arrival + cap
        for part, (a, b) in (("away", (r.leave, r.back)), ("after", (r.back, r.departure))):
            m = (s.t >= a) & (s.t < min(b, lim))
            e = (ev.event_start_s >= a) & (ev.event_start_s < min(b, lim))
            rows.append(dict(epoch_id=r.epoch_id, visit=r.visit, leave=r.leave, cap=cap, part=part,
                             starts_before_cap=r.leave_after_arrival_s < cap,
                             seconds=m.sum() * DT, immobile_s=(m & ia).sum() * DT,
                             nl_swr=int((e & ev.is_swr).sum()), nl_noswr=int((e & ~ev.is_swr).sum())))
d = pd.DataFrame(rows)
d.to_csv(TABLES / "cap_interplay_by_excursion.csv", index=False)
g = d.groupby(["cap", "part"]).agg(n_excursions_starting_before_cap=("starts_before_cap", "sum"),
                                   n_with_time=("seconds", lambda x: int((x > 0).sum())),
                                   seconds=("seconds", "sum"), immobile_s=("immobile_s", "sum"),
                                   nl_swr=("nl_swr", "sum"), nl_noswr=("nl_noswr", "sum"))
g.to_csv(TABLES / "cap_interplay.csv")
print(g.round(1).to_string())
