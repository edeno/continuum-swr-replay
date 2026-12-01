"""Made-up cohort rows of one session, in the columns of the rate series'
stored cohort (``visit_rate.CohortRows.rows``), for the covariate diagram of
the supplement to Figure 4.

Fourteen visits on bins of 0.25 s: rewarded visits of 8 s (pump 1 s after
the poke-in) with SWR starts at 2 and 4 s and No SWR starts at 3 and 6 s,
unrewarded visits of 2 s with none, runs of 5 s between them. The wells move
from patch 2 to patch 3 at the eighth visit and the reward rule changes at
the sixth.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr

BIN_S = 0.25
N_SESSION_VISITS = 14
WELLS = (2, 3, 2, 3, 2, 3, 2, 4, 5, 4, 5, 4, 5, 4)
RULE_CHANGE_AT, PATCH_MOVE_AT = 5, 7
SWR_STARTS_S, NO_SWR_STARTS_S = (2.0, 4.0), (3.0, 6.0)
EVENT_S = 0.1
FIRST_VISIT_INDEX = 30


def _lags(starts: tuple[float, ...], at: float) -> list[float]:
    """The lags from the ends of the events of ``starts`` that ended by
    ``at``, up to 5 s back."""
    ends = np.asarray(starts) + EVENT_S
    lags = at - ends[ends <= at]
    return [float(lag) for lag in lags if lag <= 5.0]


def session_rows(
    animal: str = "aa", session_date: str = "20200101", epoch: str = "02_r1"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The SWR rows and the No SWR rows of one made-up session."""
    rewarded = np.arange(N_SESSION_VISITS) % 2 == 0
    rows = []
    t0 = 1000.0
    for i, well in enumerate(WELLS):
        duration = 8.0 if rewarded[i] else 2.0
        edges = np.arange(0.0, duration, BIN_S)
        for left in edges:
            mid = left + BIN_S / 2
            row = {
                "animal": animal,
                "session_date": session_date,
                "epoch": epoch,
                vr.UNIT: i,
                "bin_start_s": t0 + left,
                "bin_end_s": t0 + left + BIN_S,
                "risk_start_s": t0 + left,
                vr.RESPONSE: float(
                    rewarded[i] and any(left <= s < left + BIN_S for s in SWR_STARTS_S)
                ),
                "no_swr": float(
                    rewarded[i]
                    and any(left <= s < left + BIN_S for s in NO_SWR_STARTS_S)
                ),
                vr.REWARD: float(rewarded[i] and left >= 1.0),
                vr.VISIT_REWARDED: float(rewarded[i]),
                vr.ARRIVAL: mid,
                vr.LEAVING: duration - mid,
                vr.WELL: well,
                "visit_index": float(FIRST_VISIT_INDEX + i),
                "reward_belief_mean_chosen_arm_preoutcome": 0.3 + 0.04 * i,
                "reward_belief_variance_chosen_arm_preoutcome": 0.02 + 0.002 * i,
                "visits_since_patch_entry": float(
                    10 + i if i < PATCH_MOVE_AT else i - PATCH_MOVE_AT
                ),
                "trials_since_block_change": float(
                    40 + i if i < RULE_CHANGE_AT else i - RULE_CHANGE_AT
                ),
                "after_first_patch_switch": 1.0,
                "after_first_rule_change": float(i >= RULE_CHANGE_AT),
                "history_lags_same_kind_s": (
                    _lags(SWR_STARTS_S, left) if rewarded[i] else []
                ),
                "history_lags_other_kind_s": (
                    _lags(NO_SWR_STARTS_S, left) if rewarded[i] else []
                ),
            }
            for k, column in enumerate(vr.PAST_OUTCOME_COLUMNS, start=1):
                row[column] = 0.0 if i - k < 0 else (0.5 if rewarded[i - k] else -0.5)
            rows.append(row)
        t0 += duration + 5.0
    swr = pd.DataFrame(rows)
    no_swr = swr.assign(**{vr.RESPONSE: swr["no_swr"]})
    return swr.drop(columns="no_swr"), no_swr.drop(columns="no_swr")


def stretch(**session):
    """The made-up session's stretch (``rate_covariate_diagram.Stretch``)."""
    from continuum_swr_replay.visualization import rate_covariate_diagram as diagram

    swr, no_swr = session_rows(**session)
    visits = diagram.visit_table(swr, no_swr)
    return diagram.stretch_of(swr, no_swr, diagram.choose_stretch(visits))
