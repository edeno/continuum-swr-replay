"""Plot one touched visit (T = 2, a) by epoch and visit: python leave_plot_one.py EPOCH VISIT."""
import sys

import pandas as pd
from common import OUT, PLOTS, TABLES

from leave_plots import plot

t = pd.read_csv(TABLES / "leave" / "touched_visits.csv")
r = t[(t.epoch_id == sys.argv[1]) & (t.visit == int(sys.argv[2])) & (t["T"] == 2) & (t.variant == "a")].iloc[0]
dio = pd.read_parquet(OUT / "dio" / f"{r.epoch_id.split('_')[0]}_pokes.parquet")
dio["port"] = dio.event_name.str[4:].astype(int) - 1
plot(r, dio, PLOTS / "leave" / f"check_{r.epoch_id}_v{r.visit}_{r.judgment}.png")
