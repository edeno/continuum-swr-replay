"""A forward simulator of non-local events with history and a shared risk set.

The tests of the event-history terms (``rate/event_history.py``) need events
whose rate depends on the events before them, so the events are drawn forward
in time, one 15 ms bin after another, and then go through the real cohort
step (``visit_rate.cohort_rows``: the bins, their exposure, the past events of
each bin's visit). Only the events are drawn; every other step is the
pipeline's.

In each visit the bins are laid from the first poke-in, as ``visit_timebins``
lays them. In a bin with left edge ``L`` the rate of kind ``k`` per at-risk
second is

    exp(log_rate[k] + sum_e self_k(L - end_e) + sum_e cross_k(L - end_e))

over the past events ``e`` of the visit that ended at or before ``L`` within
``MAX_LAG_S`` (the first sum over those of kind ``k``, the second over those
of the other kind): the model's form, constant inside the bin. While an event
of either kind is ongoing no event starts (the shared risk set); in the rest
of the bin the starts are a Poisson process at the two rates, and a started
event takes a duration drawn from a log-normal law. Events of one visit do
not act on the next. The visit lengths are log-normal with medians near 0.9 s
after an omission and 5.4 s after a reward, the shape of the real visits.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.design_constants import RATE_BIN_S
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.event_history import MAX_LAG_S
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING

__all__ = ["Planted", "SimulatedSession", "simulate_session", "simulated_cohort"]

KINDS = ("SWR", "No SWR")
Kernel = Callable[[np.ndarray], np.ndarray]


def _zero(lag: np.ndarray) -> np.ndarray:
    return np.zeros_like(np.asarray(lag, dtype=float))


@dataclass(frozen=True)
class Planted:
    """What is planted, for each kind (``"SWR"``, ``"No SWR"``).

    Attributes
    ----------
    log_rate : dict of str to float
        The log rate per at-risk second with no past event.
    self_kernel, cross_kernel : dict of str to callable
        Lag (s from a past event's end) -> the log rate ratio of one past
        event of the same kind, of the other kind; zero when not given.
    """

    log_rate: dict = field(
        default_factory=lambda: {"SWR": np.log(0.6), "No SWR": np.log(0.6)}
    )
    self_kernel: dict = field(default_factory=dict)
    cross_kernel: dict = field(default_factory=dict)

    def kernel(self, kind: str, past_kind: str) -> Kernel:
        kernels = self.self_kernel if kind == past_kind else self.cross_kernel
        return kernels.get(kind, _zero)


@dataclass(frozen=True)
class SimulatedSession:
    """One session's tables, as ``visit_rate.cohort_rows`` takes them."""

    key: tuple[str, str, str]
    stop_table: pd.DataFrame
    events: pd.DataFrame
    port_experiences: pd.DataFrame
    excluded_intervals: pd.DataFrame


def _visits(rng, n_visits: int, p_reward: float, sigma: float):
    rewarded = rng.random(n_visits) < p_reward
    median = np.where(rewarded, 5.4, 0.9)
    length = np.maximum(median * np.exp(sigma * rng.standard_normal(n_visits)), 0.1)
    gap = 5.0 + rng.uniform(0.0, 10.0, n_visits)
    arrival = np.cumsum(np.concatenate([[10.0], (length + gap)[:-1]]))
    return rewarded, arrival, arrival + length


def _forward(
    rng,
    arrival: float,
    departure: float,
    planted: Planted,
    bin_s: float,
    duration: tuple[float, float],
) -> list[tuple[float, float, bool]]:
    """The events of one visit, drawn forward in time bin by bin."""
    events: list[tuple[float, float, bool]] = []
    ends = {k: [] for k in KINDS}  # each kind's past ends in the visit
    ongoing = -np.inf
    n_bins = max(int(np.ceil((departure - arrival - 1e-5) / bin_s)), 1)
    for j in range(n_bins):
        left = arrival + j * bin_s
        right = departure if j == n_bins - 1 else left + bin_s
        rate = np.empty(2)
        for i, kind in enumerate(KINDS):
            eta = planted.log_rate[kind]
            for past in KINDS:
                lag = left - np.asarray(ends[past])
                lag = lag[(lag >= 0.0) & (lag <= MAX_LAG_S)]
                if lag.size:
                    eta += float(np.sum(planted.kernel(kind, past)(lag)))
            rate[i] = np.exp(eta)
        total = rate.sum()
        t = max(left, ongoing)
        while t < right:
            t += rng.exponential(1.0 / total)
            if t >= right:
                break
            kind = KINDS[0] if rng.random() < rate[0] / total else KINDS[1]
            length = max(
                duration[0] * np.exp(duration[1] * rng.standard_normal()), 0.012
            )
            events.append((t, t + length, kind == "SWR"))
            ends[kind].append(t + length)
            t = ongoing = t + length
    return events


def simulate_session(
    key: tuple[str, str, str],
    *,
    n_visits: int,
    seed: int,
    planted: Planted | None = None,
    bin_s: float = RATE_BIN_S,
    p_reward: float = 0.5,
    sigma: float = 0.6,
    duration: tuple[float, float] = (0.06, 0.5),
) -> SimulatedSession:
    """One session of ``n_visits`` visits with events drawn forward.

    Each visit has one stop, from its first poke-in to 1 s after its final
    poke-out (so an event that crosses the poke-out stays in the stop). A
    rewarded visit's pump onset is 0.1 to 0.6 s after the first poke-in (at
    most its length); an omission is known 0.3 s after it (or at the final
    poke-out).

    Parameters
    ----------
    key : (animal, session_date, epoch)
    n_visits, seed : int
    planted : Planted, optional
        Nothing planted (both log rates log 0.6) by default.
    bin_s : float
        The bins of the forward draw, which are the design's.
    p_reward, sigma : float
        The chance of a reward; the SD of the log visit length.
    duration : (median, sigma)
        The events' log-normal durations (s), at least 12 ms.
    """
    planted = planted or Planted()
    rng = np.random.default_rng(seed)
    rewarded, arrival, departure = _visits(rng, n_visits, p_reward, sigma)
    session = dict(zip(("animal", "session_date", "epoch"), key, strict=True))
    rows = []
    for visit in range(n_visits):
        for start, end, is_swr in _forward(
            rng, arrival[visit], departure[visit], planted, bin_s, duration
        ):
            rows.append((start, end, is_swr, visit))
    events = pd.DataFrame(
        rows, columns=["event_start_s", "event_end_s", "is_swr", "visit"]
    )
    visit = events["visit"].to_numpy(dtype=int)
    start = events["event_start_s"].to_numpy()
    events["visit_context"] = np.where(
        events["event_end_s"].to_numpy() <= departure[visit],
        "in_visit",
        "spans_visit_end",
    )
    events["well_visit_id"] = pd.array(visit, dtype="Int64")
    events["time_since_visit_start_s"] = start - arrival[visit]
    events["time_until_visit_end_s"] = departure[visit] - start
    events["is_swr"] = events["is_swr"].astype(bool)
    events = events.drop(columns="visit").assign(**session)
    stops = pd.DataFrame(
        {
            "stop_id": np.arange(n_visits),
            "stop_start": arrival,
            "stop_end": departure + 1.0,
            "visit_context": "spans_visit_end",
            "overlapping_visit_id": pd.array(np.arange(n_visits), dtype="Int64"),
            "visit_first_poke_in_s": arrival,
            "visit_last_poke_out_s": departure,
            "visit_stretch_index": pd.array(np.zeros(n_visits, int), dtype="Int64"),
        }
    ).assign(**session)
    length = departure - arrival
    delay = np.minimum(rng.uniform(0.1, 0.6, n_visits), length)
    known = arrival + np.where(rewarded, delay, np.minimum(0.3, length))
    ports = np.arange(n_visits) % 6
    experiences = pd.DataFrame(
        {
            "experience_id": np.arange(n_visits),
            "movement_trial_number": pd.array(
                [pd.NA, *range(1, n_visits)], dtype="Int64"
            ),
            "is_initial_experience": np.arange(n_visits) == 0,
            "is_boundary_derived": False,
            "outcome_observed": True,
            "port": ports,
            "patch": [WELL_PATCH_MAPPING[p] for p in ports],
            "arrival_time": arrival,
            "departure_time": departure,
            "reward_on_time": np.where(rewarded, known, np.nan),
            "outcome_known_time": known,
            "is_reward": rewarded,
        }
    )
    excluded = pd.DataFrame(
        {"start_time": pd.Series(dtype=float), "end_time": pd.Series(dtype=float)}
    ).assign(**{c: pd.Series(dtype=object) for c in session})
    return SimulatedSession(key, stops, events, experiences, excluded)


def simulated_cohort(
    sessions: list[SimulatedSession], kind: str
) -> dict[tuple, vr.CohortRows]:
    """Each session's cohort rows of one kind (``visit_rate.cohort_rows``)."""
    return {
        s.key: vr.cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        )
        for s in sessions
    }
