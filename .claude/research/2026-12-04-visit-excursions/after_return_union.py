"""After-return time of each excursion visit without double counting (union over
the visit's excursions): in-visit time from the first return to the final
poke-out that is not itself away. No cap, 60 s and 20 s caps on the present
arrival clock. Writes tables/after_return_union.csv."""
import numpy as np
import pandas as pd
from common import DT, PER_EPOCH, SPEED_THRESHOLD, TABLES

from continuum_swr_replay.analysis.constants import STARTS_IN_WELL_VISIT

x = pd.read_csv(TABLES / "excursions.csv")
out = []
for (e, v), g in x.groupby(["epoch_id", "visit"]):
    s = pd.read_parquet(PER_EPOCH / f"{e}_samples.parquet")
    s = s[s.visit == v]
    ev = pd.read_parquet(PER_EPOCH / f"{e}_events.parquet")
    ev = ev[ev.visit_context.isin(STARTS_IN_WELL_VISIT)]
    a, dep, first_back = g.arrival.iloc[0], g.departure.iloc[0], g.back.min()
    away = np.zeros(len(s), bool)
    ea = np.zeros(len(ev), bool)
    for r in g.itertuples():
        away |= ((s.t >= r.leave) & (s.t < r.back)).to_numpy()
        ea |= ((ev.event_start_s >= r.leave) & (ev.event_start_s < r.back)).to_numpy()
    ia = ((s.speed < SPEED_THRESHOLD) & s.analyzed).to_numpy()
    for cap in (np.inf, 60.0, 20.0):
        m = ((s.t >= first_back) & (s.t < min(dep, a + cap))).to_numpy() & ~away
        em = ((ev.event_start_s >= first_back) & (ev.event_start_s < min(dep, a + cap))).to_numpy() & ~ea
        sw = ev.is_swr.to_numpy(bool)
        out.append(dict(animal=g.animal.iloc[0], epoch_id=e, visit=v, cap=cap, seconds=m.sum() * DT,
                        immobile_s=(m & ia).sum() * DT, nl_swr=int((em & sw).sum()), nl_noswr=int((em & ~sw).sum())))
d = pd.DataFrame(out)
d.to_csv(TABLES / "after_return_union.csv", index=False)
print(d.groupby("cap")[["seconds", "immobile_s", "nl_swr", "nl_noswr"]].sum().round(1))
print(d[d.cap == np.inf].groupby("animal")[["seconds", "immobile_s", "nl_swr", "nl_noswr"]].sum().round(1))
