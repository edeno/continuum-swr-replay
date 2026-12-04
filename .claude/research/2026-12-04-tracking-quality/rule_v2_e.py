"""Adds candidate E (epoch_start.py) to the v2 measurement. Writes tables/v2_measure_e.csv."""
import pandas as pd
from common import TABLES, cohort
from rule_v2 import FIRST_EXPOSURE, measure

coh = cohort()
coh = coh[~coh.epoch_id.isin(FIRST_EXPOSURE)]
iv = pd.read_parquet(TABLES / "v2_intervals.parquet")
e = pd.read_csv(TABLES / "v2_epoch_start.csv")
iv = pd.concat([iv, e[["epoch_id", "start_s", "end_s"]].assign(cond="E")], ignore_index=True)
sets = {"E": ["E"], "A+B": ["A", "B1", "B2"], "A+B+C": ["A", "B1", "B2", "C"], "A+B+E": ["A", "B1", "B2", "E"],
        "A+B+C+E": ["A", "B1", "B2", "C", "E"], "A+B+C+D+E": ["A", "B1", "B2", "C", "D", "E"]}
m = measure(coh, iv, sets)
m.to_csv(TABLES / "v2_measure_e.csv", float_format="%.4g")
pd.set_option("display.width", 250)
print(m[["flagged_s", "analyzed_s", "imm_visit_s", "moving_s", "swr_obs", "swr_exp", "noswr_obs", "noswr_exp",
         "noswr_p_excess", "share_analyzed", "n_epochs"]].astype(float).round(4))
