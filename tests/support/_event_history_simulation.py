"""A forward simulator of non-local events with history and a shared risk set.

The tests of the event-history terms (``rate/event_history.py``) need events
whose rate depends on the events before them, so the events are drawn forward
in time, one 15 ms bin after another, and then go through the real cohort
step (``visit_cohort.cohort_rows``: the bins, their exposure, the past events of
each bin's visit). Only the events are drawn; every other step is the
pipeline's.

In each visit the bins are laid from the first poke-in, as ``visit_timebins``
lays them. By default the draw goes bin by bin: in a bin whose first at-risk
instant is ``L`` (its left edge, or the end of the dead time after an event
ongoing there) the rate of kind ``k`` per at-risk
second is

    exp(log_rate[k] + sum_e self_k(L - end_e) + sum_e cross_k(L - end_e))

over the past events ``e`` of the visit that ended at or before ``L`` within
``MAX_LAG_S`` (the first sum over those of kind ``k``, the second over those
of the other kind): the model's form, constant over the bin's at-risk time.
A finer step (``step_s``, 1 ms) is the nearly continuous reference: the rate
follows the lag within a bin, which the model resolves only to the bin. The
starts are on the decode's 2 ms grid (``forward_draw.draw_events``): while an
event of either kind is ongoing no event starts (the shared risk set), the
first sample that can start the next event is two samples after an end, and
a started event takes a duration drawn from a log-normal law, in whole
samples. The truth and the design's exposure (one sample of dead time) agree
sample by sample. Events of one visit do
not act on the next. The visit lengths are log-normal with medians near 0.9 s
after an omission and 5.4 s after a reward, the shape of the real visits.
An ``effect`` of the visit, the time since arrival and the outcome can be
added to the log rates at each step's left edge (``simulate_session``).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ek
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate.forward_draw import (
    KINDS,
    Kernel,
    Planted,
    draw_events,
    lognormal_duration,
)
from continuum_swr_replay.analysis.replay_models.series_form import RATE_BIN_S
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING

from ._visit_rate_cohorts import with_visit_covariates

__all__ = [
    "DIP",
    "EXCITATION",
    "Effect",
    "KINDS",
    "Planted",
    "SimulatedSession",
    "drawn_cohort",
    "exp_kernel",
    "kind_cohort",
    "session_tables",
    "simulate_session",
    "simulated_cohort",
    "starts_not_at_risk",
]

#: (visit index, time since arrival at a step's left edge (s), rew 0/1 there)
#: -> the log rate ratio of each kind (in the order of :data:`KINDS`).
Effect = Callable[[int, float, float], np.ndarray]


def exp_kernel(weight: float, tau: float) -> Kernel:
    """The kernel ``weight * exp(-lag / tau)`` (lag in s)."""

    def kernel(lag: np.ndarray) -> np.ndarray:
        return weight * np.exp(-np.asarray(lag) / tau)

    return kernel


#: A refractory dip and an excitation, the history the tests plant.
DIP = exp_kernel(-1.5, 0.3)
EXCITATION = exp_kernel(1.0, 0.15)


@dataclass(frozen=True)
class SimulatedSession:
    """One session's tables, as ``visit_cohort.cohort_rows`` takes them."""

    key: tuple[str, str, str]
    stop_table: pd.DataFrame
    events: pd.DataFrame
    port_experiences: pd.DataFrame
    excluded_intervals: pd.DataFrame


def _visits(rng, n_visits: int, p_reward: float, sigma: float, gap_s):
    rewarded = rng.random(n_visits) < p_reward
    median = np.where(rewarded, 5.4, 0.9)
    length = np.maximum(median * np.exp(sigma * rng.standard_normal(n_visits)), 0.1)
    gap = rng.uniform(*gap_s, n_visits)
    arrival = np.cumsum(np.concatenate([[10.0], (length + gap)[:-1]]))
    return rewarded, arrival, arrival + length, gap


def _forward(
    rng,
    arrival: float,
    departure: float,
    planted: Planted,
    step_s: float,
    duration: tuple[float, float],
    modulation: Callable[[float], np.ndarray] | None = None,
) -> list[tuple[float, float, bool]]:
    """The events of one visit, drawn forward in steps of ``step_s`` from the
    first poke-in (``forward_draw.draw_events``), with log-normal durations.
    ``modulation``, if given, maps a step's left edge to a log rate ratio
    for each kind (in the order of :data:`KINDS`) added to the rates in the
    step: a covariate effect, read at the left edge as the model reads its
    covariates."""
    n_steps = max(int(np.ceil((departure - arrival - 1e-5) / step_s)), 1)
    left = arrival + np.arange(n_steps) * step_s
    right = np.append(left[:-1] + step_s, departure)
    log_ratio = None
    if modulation is not None:
        log_ratio = np.array([modulation(edge) for edge in left], dtype=float)
    events, _ = draw_events(
        rng,
        left,
        right,
        planted,
        lognormal_duration(*duration),
        log_ratio=log_ratio,
    )
    return events


def session_tables(
    key: tuple[str, str, str],
    arrival: np.ndarray,
    departure: np.ndarray,
    rewarded: np.ndarray,
    events: list[tuple[float, float, bool, int]],
    *,
    stops: list[tuple[float, float, int]] | None = None,
    seed: int = 0,
) -> SimulatedSession:
    """One session's tables from its visits and its events ``(start, end,
    is_swr, visit)``. ``stops`` are ``(start, end, visit)``, the visit the stop
    is labeled with (the last it overlaps); by default one stop for each visit
    from its first poke-in to 1 s after its final poke-out (at most half way to
    the next visit). Every event starts inside its visit."""
    arrival, departure = np.asarray(arrival, float), np.asarray(departure, float)
    rewarded = np.asarray(rewarded, bool)
    n_visits = arrival.size
    rng = np.random.default_rng(seed)
    session = dict(zip(("animal", "session_date", "epoch"), key, strict=True))
    events = pd.DataFrame(
        events, columns=["event_start_s", "event_end_s", "is_swr", "visit"]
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
    if stops is None:
        room = np.append((arrival[1:] - departure[:-1]) / 2, 1.0)
        stops = [
            (a, d + min(1.0, r), v)
            for v, (a, d, r) in enumerate(zip(arrival, departure, room, strict=True))
        ]
    stop_visit = np.array([v for *_, v in stops])
    stop_table = pd.DataFrame(
        {
            "stop_id": np.arange(len(stops)),
            "stop_start": [a for a, *_ in stops],
            "stop_end": [e for _, e, _ in stops],
            "visit_context": "spans_visit_end",
            "overlapping_visit_id": pd.array(stop_visit, dtype="Int64"),
            "visit_first_poke_in_s": arrival[stop_visit],
            "visit_last_poke_out_s": departure[stop_visit],
            "visit_stretch_index": pd.array(np.zeros(len(stops), int), dtype="Int64"),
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
    return SimulatedSession(key, stop_table, events, experiences, excluded)


def simulate_session(
    key: tuple[str, str, str],
    *,
    n_visits: int,
    seed: int,
    planted: Planted | None = None,
    bin_s: float = RATE_BIN_S,
    step_s: float | None = None,
    p_reward: float = 0.5,
    sigma: float = 0.6,
    duration: tuple[float, float] = (0.06, 0.5),
    gap_s: tuple[float, float] = (5.0, 15.0),
    effect: Effect | None = None,
) -> SimulatedSession:
    """One session of ``n_visits`` visits with events drawn forward.

    Each visit has one stop, from its first poke-in to 1 s after its final
    poke-out (at most half way to the next visit; so an event that crosses
    the poke-out stays in the stop). A rewarded visit's pump onset is 0.1 to
    0.6 s after the first poke-in (at most its length); an omission is known
    0.3 s after it (or at the final poke-out).

    Parameters
    ----------
    key : (animal, session_date, epoch)
    n_visits, seed : int
    planted : Planted, optional
        Nothing planted (both log rates log 0.6) by default.
    bin_s : float
        The design's bins.
    step_s : float, optional
        The steps of the forward draw. None draws in the design's bins (the
        model's own convention: a past event acts from the first bin whose
        left edge is after its end); a smaller step (1 ms) lets a past event
        act from its end, as a continuous-time process would.
    p_reward, sigma : float
        The chance of a reward; the SD of the log visit length.
    duration : (median, sigma)
        The events' log-normal durations (s), at least 12 ms.
    gap_s : (low, high)
        The time from a visit's final poke-out to the next first poke-in
        (uniform, s); under 5 s an event of a visit could reach the next one
        if history crossed visits.
    effect : callable, optional
        ``effect(visit, time since arrival (s), rew)`` -> the log rate ratio
        of each kind (in the order of :data:`KINDS`), added at each step's
        left edge (``rew`` 1 at or after the visit's pump onset, as the model
        reads it). With an effect the seed of the tables (the pump onsets) is
        drawn before the events, since the effect reads the onsets; without
        one it is drawn after them.
    """
    planted = planted or Planted()
    rng = np.random.default_rng(seed)
    rewarded, arrival, departure, _ = _visits(rng, n_visits, p_reward, sigma, gap_s)
    modulations = [None] * n_visits
    if effect is not None:
        table_seed = int(rng.integers(2**31))
        # the pump onsets depend on the table seed only, not on the events
        onset = (
            session_tables(key, arrival, departure, rewarded, [], seed=table_seed)
            .port_experiences["reward_on_time"]
            .to_numpy(dtype=float)
        )
        modulations = [
            _modulation(effect, visit, arrival[visit], onset[visit])
            for visit in range(n_visits)
        ]
    rows = [
        (start, end, is_swr, visit)
        for visit in range(n_visits)
        for start, end, is_swr in _forward(
            rng,
            arrival[visit],
            departure[visit],
            planted,
            bin_s if step_s is None else step_s,
            duration,
            modulation=modulations[visit],
        )
    ]
    if effect is None:
        table_seed = int(rng.integers(2**31))
    return session_tables(key, arrival, departure, rewarded, rows, seed=table_seed)


def _modulation(
    effect: Effect, visit: int, arrival: float, onset: float
) -> Callable[[float], np.ndarray]:
    """``effect`` of one visit as a function of a step's left edge."""

    def modulation(left: float) -> np.ndarray:
        rew = float(np.isfinite(onset) and left >= onset - 1e-9)
        return np.asarray(effect(visit, left - arrival, rew), dtype=float)

    return modulation


def starts_not_at_risk(cohort: dict) -> int:
    """The event starts of the cohort's kind that the cohort step did not
    count, having no at-risk time before them (at the start of a piece of
    analyzed time): with the grid draw, which starts no event on a visit's
    first poke-in nor closer than two samples to an end, none."""
    return int(sum(rows.counts["starts_not_at_risk"] for rows in cohort.values()))


def simulated_cohort(
    sessions: list[SimulatedSession], kind: str
) -> dict[tuple, rate_models.CohortRows]:
    """Each session's cohort rows of one kind (``visit_cohort.cohort_rows``)."""
    return {
        s.key: vc.cohort_rows(
            s.stop_table,
            s.events,
            s.port_experiences,
            kind=kind,
            excluded_intervals=s.excluded_intervals,
        )
        for s in sessions
    }


def kind_cohort(session: SimulatedSession) -> rate_models.CohortRows:
    """A session's rows of the kind model, made from the cohort rows of its
    two kinds as the runner makes them (``event_kind_model.kind_cohort_from``)."""
    return ek.kind_cohort_from(
        *(simulated_cohort([session], kind)[session.key] for kind in KINDS)
    )


def drawn_cohort(
    keys: Sequence[tuple[str, str, str]],
    *,
    seed: int | Sequence[int],
    n_visits: int,
    planted: Planted | None = None,
    kind: str = "SWR",
    covariates: dict | None = None,
    **draw,
) -> dict[tuple, rate_models.CohortRows]:
    """The cohort rows of one kind of sessions drawn forward.

    Parameters
    ----------
    keys : sequence of (animal, session_date, epoch)
    seed : int or sequence of int
        The seed of each session: ``seed + i`` for the session ``i``, or one
        given for each key.
    n_visits : int
    planted : Planted, optional
    kind : str
        The event kind of the cohort rows.
    covariates : dict, optional
        The arguments of ``with_visit_covariates`` but the seed (each
        session's seed plus 10); None gives no covariates.
    **draw
        Passed to :func:`simulate_session`.

    Returns
    -------
    dict of key to rate_models.CohortRows
    """
    if np.ndim(seed) == 0:
        seeds = [seed + i for i in range(len(keys))]
    else:
        seeds = list(seed)
    sessions = [
        simulate_session(key, n_visits=n_visits, seed=s, planted=planted, **draw)
        for key, s in zip(keys, seeds, strict=True)
    ]
    cohort = simulated_cohort(sessions, kind)
    if covariates is None:
        return cohort
    return {
        key: dataclasses.replace(
            rows, rows=with_visit_covariates(rows.rows, s + 10, **covariates)
        )
        for (key, rows), s in zip(cohort.items(), seeds, strict=True)
    }
