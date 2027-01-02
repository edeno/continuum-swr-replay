"""Synthetic sessions for the content series tests.

Each session is a walk over the six wells (never the same well twice in a
row): its port experiences, the rate series' visit table of those visits
(the trials since the rule change in blocks of :data:`BLOCK` visits; the visits
since the patch entry), and an event-arm table of a few events in each visit,
nine rows per event, whose candidate-arm columns follow the event-arm table's
rules (the current arm 1 trial since its last visit, the previous one 2, a leaf
arm not yet visited the censored count and the never-visited flag; the belief
of a Beta model with forgetting; trunk rows without a belief). The shares are
placeholders (``1/9``): a test draws them (:func:`draw_shares`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.likelihoods import softmax_by_group
from continuum_swr_replay.analysis.replay_models import content_cohort
from continuum_swr_replay.analysis.replay_models import visit_covariates as vc
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING
from continuum_swr_replay.parameters import DECODE_SAMPLE_S

N_ARMS = 9
#: The visits of each rule block.
BLOCK = 40


def port_experiences(
    wells: list[int], rewarded: np.ndarray, *, gap_s: float = 10.0, dwell_s=None
) -> pd.DataFrame:
    """The port experiences of a walk: visit ``v`` from ``gap_s * v + 1`` s
    for ``dwell_s[v]`` s (6 s by default), the outcome known 0.5 s after the
    first poke-in (the pump onset of a rewarded visit)."""
    n = len(wells)
    dwell = np.full(n, 6.0) if dwell_s is None else np.asarray(dwell_s, dtype=float)
    arrival = gap_s * np.arange(n) + 1.0
    known = arrival + 0.5
    rewarded = np.asarray(rewarded, dtype=bool)
    return pd.DataFrame(
        {
            "experience_id": np.arange(n),
            "movement_trial_number": pd.array([pd.NA, *range(1, n)], dtype="Int64"),
            "is_initial_experience": np.arange(n) == 0,
            "is_boundary_derived": np.zeros(n, dtype=bool),
            "outcome_observed": np.ones(n, dtype=bool),
            "port": wells,
            "patch": [WELL_PATCH_MAPPING[w] for w in wells],
            "arrival_time": arrival,
            "departure_time": arrival + dwell,
            "reward_on_time": np.where(rewarded, known, np.nan),
            "outcome_known_time": known,
            "is_reward": rewarded,
        }
    )


def belief(rewarded: np.ndarray, wells: list[int], v: int, well: int) -> tuple:
    """The made-up belief (mean, variance) about ``well`` before the outcome of
    visit ``v``: a Beta of its last ten outcomes, discounted by the trials
    since its last visit."""
    visits = [i for i, w in enumerate(wells[: v + 1]) if w == well]
    outcomes = rewarded[[i for i in visits if i < v]][-10:]
    recency = (v + 1) - visits[-1] if visits else v + 2
    a = 1 + outcomes.sum() * 0.9 ** (recency - 1)
    b = 1 + (len(outcomes) - outcomes.sum()) * 0.9 ** (recency - 1)
    return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))


def _port_beliefs(experiences: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each visit's belief about every well (:func:`belief`)."""
    wells = experiences["port"].astype(int).tolist()
    rewarded = experiences["is_reward"].to_numpy(dtype=bool)
    n = len(wells)
    of = np.array(
        [[belief(rewarded, wells, v, w) for w in range(6)] for v in range(n)]
    ).reshape(n, 6, 2)
    return {
        column: of[:, w, k]
        for k, columns in enumerate((vc.PORT_BELIEFS, vc.PORT_VARIANCES))
        for w, column in enumerate(columns)
    }


def visit_table(key: tuple[str, str, str], experiences: pd.DataFrame) -> pd.DataFrame:
    """The rate series' visit table of every visit (the columns
    ``attach_visit_covariates`` joins): rule blocks of :data:`BLOCK` visits,
    the visits since the patch entry (``visits_since_patch_entry``) and the
    trials since the well's previous visit (``trials_since_previous_visit``)."""
    n = len(experiences)
    patch = experiences["patch"].to_numpy()
    since_rule = np.arange(n) % BLOCK
    since_patch = vc.visits_since_patch_entry(patch)
    switched = np.r_[False, patch[1:] != patch[:-1]]
    since_visit, never = vc.trials_since_previous_visit(
        np.arange(n), experiences["port"].to_numpy()
    )
    return pd.DataFrame(
        {
            "animal": key[0],
            "session_date": key[1],
            "epoch": key[2],
            "well_visit_id": np.arange(n),
            vc.VALUE: 0.5,
            vc.UNCERTAINTY: 0.05,
            **_port_beliefs(experiences),
            vc.SINCE_RULE_CHANGE: since_rule.astype(float),
            vc.SINCE_PATCH_SWITCH: since_patch,
            vc.AFTER_RULE_CHANGE: (np.arange(n) >= BLOCK).astype(float),
            vc.AFTER_PATCH_SWITCH: np.maximum.accumulate(switched).astype(float),
            vc.UNTIL_PATCH_SWITCH: vc.visits_until_patch_switch(patch),
            vc.BEFORE_PATCH_SWITCH: vc._before_last_switch(patch),
            vc.SINCE_WELL_VISIT: since_visit,
            vc.VISITED_BEFORE: (~never).astype(float),
            vc.RELATIVE_VALUE: 0.0,
            "qvals_missing_reason": None,
        }
    )


def walk(
    n_visits: int, rng: np.random.Generator, stay: float | None = None
) -> list[int]:
    """A walk over the six wells, never the same well twice in a row: each
    next well drawn among the five others, or, with ``stay``, the other well
    of the patch with probability ``stay`` and a well of another patch
    otherwise (most visits then stay in their patch, as the animals' do: the
    first visits after a patch switch are a minority, and a session has
    events before its first switch)."""
    wells = [int(rng.integers(6))]
    for _ in range(n_visits - 1):
        last = wells[-1]
        if stay is None:
            wells.append(int(rng.choice([w for w in range(6) if w != last])))
            continue
        same = rng.random() < stay
        choices = [
            w
            for w in range(6)
            if w != last and (WELL_PATCH_MAPPING[w] == WELL_PATCH_MAPPING[last]) == same
        ]
        wells.append(int(rng.choice(choices)))
    return wells


def event_arm_rows(
    key: tuple[str, str, str],
    wells: list[int],
    rewarded: np.ndarray,
    experiences: pd.DataFrame,
    events: list[tuple[int, float, float, bool]],
    first_event_id: int = 1,
) -> pd.DataFrame:
    """The event-arm rows of ``events``: each ``(visit, start_s, duration_s,
    is_swr)``, the event starting inside its visit. As in the event table, the
    duration is the number of samples times the sample interval and the end is
    the last sample's time: ``start_s + duration_s`` less one sample interval
    (``parameters.DECODE_SAMPLE_S``)."""
    arrival = experiences["arrival_time"].to_numpy()
    departure = experiences["departure_time"].to_numpy()
    rows = []
    for e, (v, start, duration, is_swr) in enumerate(events):
        history = wells[:v]
        context = "spans_visit_end" if start + duration > departure[v] else "in_visit"
        for arm in range(N_ARMS):
            row = {
                "animal": key[0],
                "session_date": key[1],
                "epoch": key[2],
                "event_id": first_event_id + e,
                "candidate_arm": arm,
                "arm_fraction": 1.0 / N_ARMS,
                "is_swr": is_swr,
                "visit_context": context,
                "occupancy_well_arm": float(wells[v]),
                "prev_arm": float(history[-1]) if history else np.nan,
                "well_visit_id": v,
                "event_start_s": start,
                "event_end_s": start + duration - DECODE_SAMPLE_S,
                "event_duration_s": duration,
                "time_since_visit_start_s": start - arrival[v],
                "time_until_visit_end_s": departure[v] - start,
            }
            if arm >= 6:
                row |= {
                    "visit_recency_trials": 0.0,
                    "is_candidate_arm_never_visited": 0.0,
                    content_cohort.VALUE_ARM: 0.0,
                    content_cohort.UNCERT_ARM: 0.0,
                }
            else:
                visits = [i for i, w in enumerate(wells[: v + 1]) if w == arm]
                recency = (v + 1) - visits[-1] if visits else v + 2
                mean, variance = belief(rewarded, wells, v, arm)
                row |= {
                    "visit_recency_trials": float(recency),
                    "is_candidate_arm_never_visited": float(not visits),
                    content_cohort.VALUE_ARM: mean,
                    content_cohort.UNCERT_ARM: variance,
                }
            rows.append(row)
    table = pd.DataFrame(rows)
    table["event_id"] = table["event_id"].astype(np.uint64)
    return table


def synthetic_sessions(
    keys: tuple[tuple[str, str, str], ...] = (("a1", "20200101", "02_r1"),),
    *,
    n_visits: int = 120,
    events_per_visit: float = 3.0,
    swr_share: float = 0.5,
    seed: int = 0,
    no_overlap: bool = False,
    stay: float | None = None,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """The event-arm table, the port experiences and the visit table of
    synthetic sessions (module docstring). The events start at random inside
    their visit (some cross its final poke-out). With ``no_overlap`` an
    event's duration is cut to the next event's start in its visit (its last
    sample one sample interval before that start), as real non-local events
    do not overlap (the same draws otherwise). ``stay`` is :func:`walk`'s
    (None: the next well among the five others, as before)."""
    rng = np.random.default_rng(seed)
    tables, experiences, visits = [], {}, []
    first = 1
    for key in keys:
        wells = walk(n_visits, rng, stay)
        p_reward = rng.uniform(0.2, 0.9, 6)
        rewarded = rng.random(n_visits) < p_reward[wells]
        dwell = rng.uniform(3.0, 8.0, n_visits)
        pe = port_experiences(wells, rewarded, dwell_s=dwell)
        arrival = pe["arrival_time"].to_numpy()
        events = []
        for v in range(n_visits):
            for _ in range(rng.poisson(events_per_visit)):
                start = float(arrival[v] + rng.uniform(0.02, dwell[v] - 0.01))
                duration = float(np.exp(rng.normal(np.log(0.08), 0.5)))
                events.append((v, start, duration, bool(rng.random() < swr_share)))
        if no_overlap:
            order = sorted(range(len(events)), key=lambda j: events[j][:2])
            for j, k in zip(order[:-1], order[1:], strict=True):
                v, start, duration, is_swr = events[j]
                if events[k][0] == v:
                    duration = min(duration, events[k][1] - start)
                events[j] = (v, start, duration, is_swr)
        tables.append(event_arm_rows(key, wells, rewarded, pe, events, first))
        first += len(events)
        experiences[key] = pe
        visits.append(visit_table(key, pe))
    return (
        pd.concat(tables, ignore_index=True),
        experiences,
        pd.concat(visits, ignore_index=True),
    )


def softmax_shares(rows: pd.DataFrame, eta: np.ndarray) -> np.ndarray:
    """Each row's share of its event under the linear predictor ``eta``,
    shape ``(n_rows,)``."""
    shares, _ = softmax_by_group(eta, pd.factorize(rows[content_cohort.UNIT])[0])
    return shares


def draw_shares(
    rows: pd.DataFrame, eta: np.ndarray, n_bins: int, seed: int
) -> pd.DataFrame:
    """``rows`` with ``arm_fraction`` drawn as multinomial counts over
    ``n_bins`` bins per event under ``eta``, divided by ``n_bins``."""
    rng = np.random.default_rng(seed)
    expected = softmax_shares(rows, eta)
    out = rows.copy()
    share = np.empty(len(rows))
    for _, index in rows.groupby(content_cohort.UNIT, sort=False).indices.items():
        p = expected[index] / expected[index].sum()
        share[index] = rng.multinomial(n_bins, p) / n_bins
    out[content_cohort.RESPONSE] = share
    return out
