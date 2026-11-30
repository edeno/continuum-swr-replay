"""The visit rate series' scenario list for the simulation engine: step B2.

Every number a run of this list writes is a simulation number: the counts are
drawn from a planted rate on the model's real rows (``regression.simulation``);
the model's real outcome is never fitted.

Each run fits the same drawn data sets with the series' step B2
(``visit_rate.MODELS["B2"]``: ``session + s(t_arr) + rew``) at every unit of
``Config.fit_by`` (``"session"``, ``"day"`` and ``"animal"`` by default: one
model per unit and prior SD, named ``<fit_by>_sd<SD>``; the units of the
series are the day and the animal, ``fit_by.BEHAVIOR_FIT_BY``, and the session
is the earlier design, kept for comparison). Its one value is the coefficient
of ``rew`` (``visit_rate_scenarios.ESTIMAND``). The arrival curve is on the
log axis at the default constant. Each unit is fitted with its own design,
built on its own rows, and its curve's penalty is set by the real rule
(``sessions.PENALTY_RULES``; ``Model.unit_design``, ``Model.reml_terms``,
``Model.penalties_from_animal``): chosen by REML in an animal's fit; at a day
or a session, held at the value the animal's fit of the same data set chose.
The simulation of the other steps' curves is not built yet.

``scripts/checks/run_simulations.py --model visit_rate --config CONFIG`` runs
it. :func:`simulation` builds one run for one kind of event:

- the rows: B2's rows (``visit_rate.model_rows``) of the cohort step
  (``visit_rate.cohort_rows``) of the analyzed sessions of the canonical stop
  and event tables, with ``sessions_per_animal`` sessions of each animal
  spread over its sessions (:func:`spread_sessions`), or all; the quick
  configuration uses a synthetic cohort instead (:func:`synthetic_visit_rows`),
  so a test runs it without the data;
- the planted curves (:func:`shaped_clocks`): the arrival and leaving curves
  of the model-free event rates stored by
  ``scripts/replay_models/rate/describe_visit_clocks.py``
  (``models_convention/descriptive/visit_clock_curves.parquet``, read only),
  pooled over the animals and smoothed (:func:`smoothed_log_rate`); each
  session's expected total of events is its real number of events of the kind
  (the only use of the real counts but the rate table);
- the scenarios (:data:`SCENARIOS`, from ``visit_rate_scenarios``), each an
  outside scenario of the engine: its expected counts and its planted values;
- the models: B2 at each unit of ``Config.fit_by`` and each prior SD of
  :data:`PRIOR_SDS`, all fitted to the same data sets.

The planted values (each scenario's truth for each model,
``visit_rate_scenarios.Planted.pooled``): each session's truth reduced as
the estimates are, session -> recording day -> animal, the animals' mean
(``planted``); the engine adds ``planted_unit``, the unit model fitted to the
expected counts. The truth is the projection's coefficient onto B2's form.

Which truths depend on the real outcome. On the real cohort, every scenario's
planted clock curves are shaped by the stored model-free curves of the real
event starts, and each session's expected total is its real number of events;
those set the curves and the baseline, not a reward effect. The reward effect
of "no effect" (zero) and of "constant" (:data:`LOG_RATIO`) does not depend
on the real outcome, nor do the fading and differing effects. The rate
table's does (:data:`TRUTH_FROM_REAL_COUNTS`): its planted rate is a
tabulation of the rows' REAL counts by ``rew`` and both clocks
(:func:`_rate_table`), and its "planted" value is an unpenalized Poisson
projection onto that tabulation (``visit_rate_scenarios.rate_table_truth``):
in substance the real data's pooled model-free value, not a chosen truth. It
is not a result and is not to be quoted; the table carries
``truth_from_real_counts`` on its rows and the run's ``attrs`` the same note.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.contrasts import coefficient_contrast
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.newton import (
    CONVERGED,
)
from continuum_swr_replay.analysis.regression.record import PenaltySet
from continuum_swr_replay.analysis.regression.sessions import (
    PENALTY_RULES,
    SessionKey,
    fit_sessions,
)
from continuum_swr_replay.analysis.regression.simulation import (
    Model,
    OutsideScenario,
    Simulation,
    SimulationResult,
)
from continuum_swr_replay.analysis.regression.terms import (
    Design,
    Offset,
    Smooth,
    build_design,
)
from continuum_swr_replay.analysis.shared_statistics import animal_day_session_values
from continuum_swr_replay.data_loaders.constants import WELL_PATCH_MAPPING
from continuum_swr_replay.runs.threads import pool_context

from . import visit_rate as vr
from . import visit_rate_scenarios as sc

__all__ = [
    "Config",
    "DATA_SEED",
    "FIT_BYS",
    "MODEL",
    "PRIOR_SDS",
    "SCENARIOS",
    "TRUTH_FROM_REAL_COUNTS",
    "VALIDATION_COHORT",
    "model_name",
    "real_cohort",
    "shaped_clocks",
    "simulation",
    "smoothed_log_rate",
    "spread_sessions",
    "synthetic_cohort_rows",
    "table",
]

#: The series' model the list fits.
MODEL = "B2"
#: The prior SDs of the weak penalty, one model each: the decided SD first,
#: then the sensitivity pair (``visit_rate.WEAK_PRIOR_SD``,
#: ``WEAK_PRIOR_SD_SENSITIVITY``), that is (2, 1, 4).
PRIOR_SDS: tuple[float, ...] = (vr.WEAK_PRIOR_SD, *vr.WEAK_PRIOR_SD_SENSITIVITY)
#: The units each run fits the same data sets at (the decided day and animal,
#: and the session for comparison).
FIT_BYS: tuple[str, ...] = ("session", "day", "animal")
#: The run's seed (``regression.simulation.data_seed``).
DATA_SEED = 20261124
#: The seed of the session and animal log ratios of ``differing_ratio``.
DIFFERING_SEED = 20261123
#: The rate ratio of the constant scenario, per kind.
LOG_RATIO: dict[str, float] = {"SWR": float(np.log(2.5)), "No SWR": float(np.log(1.3))}
#: The fading ratio: constant to 6 s since arrival, linear to 1 at 10 s.
FADE_S = (6.0, 10.0)
#: The animal and session SDs of the differing log ratios.
DIFFERING_SD = (0.2, 0.3)
#: The rate table's cells (s) and its shrinkage and floor (``rate_table_from_bins``).
RATE_TABLE_ARRIVAL_EDGES = np.append(np.arange(0.0, 10.0 + 1e-9, 0.25), np.inf)
RATE_TABLE_LEAVING_EDGES = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 3.0, np.inf])
RATE_TABLE_SHRINK_S = 50.0
RATE_TABLE_FLOOR = 5e-4
#: The smoothing of the stored model-free curves: the log penalty of each
#: clock's P-spline on the log axis (the model's basis sizes).
SMOOTHING = {vr.ARRIVAL: 4.0, vr.LEAVING: 4.0}
#: The stored model-free curves, under the replay-content root.
DESCRIPTIVE = Path("models_convention") / "descriptive" / "visit_clock_curves.parquet"

#: The scenarios whose planted values are read from the real counts (the
#: module docstring): their rows of :func:`table` carry
#: ``truth_from_real_counts``.
TRUTH_FROM_REAL_COUNTS: tuple[str, ...] = ("rate_table",)

#: The scenarios of each kind, in the list's order (the order fixes the seeds).
SCENARIOS: dict[str, tuple[str, ...]] = {
    "SWR": (
        "no_effect",
        "constant_ratio",
        "fading_ratio",
        "rate_table",
        "differing_ratio",
    ),
    "No SWR": (
        "no_effect",
        "constant_ratio",
        "rate_table",
    ),
}

#: The quick configuration's synthetic cohort: animals, days per animal,
#: sessions per day, visits per session, events per session, the range of a
#: visit's length (s) and that of a rewarded visit (None: the same).
QUICK_COHORT = (5, 2, 1, 40, 150.0, (1.5, 12.0), None)
#: The first validation's synthetic cohort (the author's sizes): five
#: animals of four days of two sessions, 100 visits and 200 expected events
#: a session; rewarded visits longer (1 to 14 s against 0.5 to 12 s).
VALIDATION_COHORT = (5, 4, 2, 100, 200.0, (0.5, 12.0), (1.0, 14.0))
#: The quick configuration's planted curves: a rise after arrival, and a flat
#: leaving curve (B2 has none).
QUICK_CLOCKS = sc.PlantedClocks(
    arrival=sc.interpolated_curve(
        np.array([0.0, 1.0, 3.0]), np.array([-2.0, 0.0, 0.5])
    ),
    leaving=sc.interpolated_curve(np.array([0.0, 1.0]), np.array([0.0, 0.0])),
)


@dataclass(frozen=True)
class Config:
    """One run of the list.

    Attributes
    ----------
    kind : {"SWR", "No SWR"}
    fit_by : tuple of str
        The units of the fit, one model each (:data:`FIT_BYS`).
    sessions_per_animal : int or None
        Sessions of each animal (:func:`spread_sessions`); None takes all.
    n_data_sets, n_draws : int
    prior_sds : tuple of float
        The weak penalty's prior SDs, one model each at each unit.
    synthetic : tuple or None
        A synthetic cohort of this shape (as :data:`QUICK_COHORT`, for
        example :data:`VALIDATION_COHORT`) and :data:`QUICK_CLOCKS` in place
        of the real rows; no table is read.
    """

    kind: str = "SWR"
    fit_by: tuple[str, ...] = FIT_BYS
    sessions_per_animal: int | None = None
    n_data_sets: int = 20
    n_draws: int = 1000
    prior_sds: tuple[float, ...] = PRIOR_SDS
    synthetic: tuple | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "fit_by", tuple(self.fit_by))
        object.__setattr__(self, "prior_sds", tuple(self.prior_sds))
        if self.synthetic is not None:
            object.__setattr__(self, "synthetic", tuple(self.synthetic))


QUICK = Config(
    n_data_sets=2,
    n_draws=200,
    prior_sds=(2.0,),
    fit_by=("session",),
    synthetic=QUICK_COHORT,
)


# --- The rows --------------------------------------------------------------------


def synthetic_visit_rows(
    key: tuple[str, str, str],
    *,
    n_visits: int,
    seed: int,
    bin_s: float = 0.05,
    p_reward: float = 0.6,
    two_stretch_share: float = 0.5,
    length_s: tuple[float, float] = (1.5, 8.0),
    rewarded_length_s: tuple[float, float] | None = None,
    pump_delay_s: tuple[float, float] = (0.1, 0.6),
    p_reward_of: Sequence[float] | None = None,
) -> pd.DataFrame:
    """One session's synthetic in-visit bins, as the cohort step returns them.

    A session of ``n_visits`` port experiences, one each 100 s: each of
    random length, with one or two immobile stretches (with a 0.3 s movement
    between them), bins of ``bin_s`` from each stretch's start, and the two
    clocks at the bin center. A rewarded visit's pump onset is
    ``pump_delay_s`` after its first poke-in (uniform, at most its length);
    an omission is known 0.3 s after it (or at the final poke-out). The
    outcome columns come from ``visit_rate.outcome_columns`` on these port
    experiences, the path the real cohort takes. The counts are zero.

    Parameters
    ----------
    key : tuple of str
        (animal, session_date, epoch).
    n_visits : int
    seed : int
    bin_s : float
        Bin width (s).
    p_reward : float
        The chance that a visit is rewarded.
    two_stretch_share : float
        The share of visits with two stretches (a visit shorter than 0.9 s
        has one).
    length_s : tuple of float
        The range of the visits' lengths (uniform).
    rewarded_length_s : tuple of float, optional
        The range of the rewarded visits' lengths; None draws them from
        ``length_s`` too.
    pump_delay_s : tuple of float
        The range of the pump onset after the first poke-in (s).
    p_reward_of : sequence of float, optional
        Each visit's chance of a reward in place of ``p_reward`` (0 for an
        omission, 1 for a reward).

    Returns
    -------
    pd.DataFrame
        One row per bin.
    """
    gap_s = 0.3
    rng = np.random.default_rng(seed)
    chance = (
        np.full(n_visits, p_reward) if p_reward_of is None else np.asarray(p_reward_of)
    )
    rewarded = rng.random(n_visits) < chance
    arrival = 100.0 * np.arange(n_visits)
    lengths, parts = np.empty(n_visits), []
    for visit in range(n_visits):
        span = rewarded_length_s if rewarded[visit] and rewarded_length_s else length_s
        length = lengths[visit] = rng.uniform(*span)
        # A visit too short for two stretches of 0.3 s and the gap has one.
        if rng.random() < two_stretch_share and length > 2 * 0.3 + gap_s:
            cut = rng.uniform(0.3, length - gap_s - 0.3)
            stretches = [(0.0, cut), (cut + gap_s, length)]
        else:
            stretches = [(0.0, length)]
        for index, (start, end) in enumerate(stretches):
            left = np.arange(start, end - 1e-9, bin_s)
            right = np.minimum(left + bin_s, end)
            center = (left + right) / 2
            parts.append(
                pd.DataFrame(
                    {
                        "well_visit_id": visit,
                        "visit_stretch_index": index,
                        "bin_start_s": arrival[visit] + left,
                        "bin_end_s": arrival[visit] + right,
                        "exposure": right - left,
                        "count": 0.0,
                        vr.ARRIVAL: center,
                        vr.LEAVING: length - center,
                    }
                )
            )
    delay = np.minimum(rng.uniform(*pump_delay_s, n_visits), lengths)
    known = arrival + np.where(rewarded, delay, np.minimum(0.3, lengths))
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
            "departure_time": arrival + lengths,
            "reward_on_time": np.where(rewarded, known, np.nan),
            "outcome_known_time": known,
            "is_reward": rewarded,
        }
    )
    rows = pd.concat(parts, ignore_index=True)
    rows["visit_context"] = "in_visit"
    rows["well_visit_id"] = pd.array(rows["well_visit_id"], dtype="Int64")
    rows = pd.concat([rows, vr.outcome_columns(rows, experiences)], axis=1)
    for column, value in zip(("animal", "session_date", "epoch"), key, strict=True):
        rows.insert(0, column, value)
    return rows


def synthetic_cohort_rows(rows: pd.DataFrame, kind: str) -> vr.CohortRows:
    """Synthetic rows as the cohort step gives them (no step counts but the
    rows selected)."""
    counts = {
        "bins_selected": len(rows),
        "events_selected": int(rows[vr.RESPONSE].sum()),
    }
    return vr.CohortRows(kind, rows, counts)


def _synthetic_cohort(kind: str, shape: tuple) -> dict[SessionKey, vr.CohortRows]:
    """A synthetic cohort of ``shape`` (:data:`QUICK_COHORT`); each session's
    counts are drawn once from :data:`QUICK_CLOCKS` with a ratio of 1.5, so
    that the rate table and the totals have counts to read."""
    n_animals, n_days, n_per_day, n_visits, total, length_s, rewarded_s = shape
    rng = np.random.default_rng(0)
    out = {}
    for a in range(n_animals):
        for d in range(n_days):
            for e in range(n_per_day):
                key = (f"animal{a}", f"2026{d + 1:04d}", f"{2 * e + 2:02d}_r{e + 1}")
                rows = synthetic_visit_rows(
                    key,
                    n_visits=n_visits,
                    seed=(n_days * a + d) * n_per_day + e,
                    length_s=tuple(length_s),
                    rewarded_length_s=None if rewarded_s is None else tuple(rewarded_s),
                )
                truth = sc.constant_ratio(
                    rows, QUICK_CLOCKS, log_ratio=float(np.log(1.5)), total=total
                )
                rows["count"] = rng.poisson(truth.expected).astype(float)
                out[key] = synthetic_cohort_rows(rows, kind)
    return out


def spread_sessions(keys: Sequence[SessionKey], per_animal: int) -> list[SessionKey]:
    """``per_animal`` sessions of each animal, spread evenly over its
    sessions in sorted order (all of an animal with fewer)."""
    out = []
    for animal in sorted({key[0] for key in keys}):
        own = sorted(key for key in keys if key[0] == animal)
        if len(own) <= per_animal:
            out += own
            continue
        picks = np.unique(np.round(np.linspace(0, len(own) - 1, per_animal)))
        out += [own[int(i)] for i in picks]
    return out


#: A worker's tables, set once by the pool's initializer.
_TABLES: dict = {}


def _load_tables() -> None:
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        excluded_intervals_by_session,
        read_swr_table,
    )
    from continuum_swr_replay.paths import table_path
    from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

    stops = read_swr_table(table_path("stop_table"))
    events = read_swr_table(table_path("event_table"))
    for table in (stops, events):
        for column in SESSION_COLUMNS:
            table[column] = table[column].astype(str)
    keys = list(SESSION_COLUMNS)
    excluded = excluded_intervals_by_session(stops)
    _TABLES["stops"] = dict(tuple(stops.groupby(keys, sort=True, observed=True)))
    _TABLES["events"] = dict(tuple(events.groupby(keys, sort=False, observed=True)))
    _TABLES["excluded"] = dict(tuple(excluded.groupby(keys, sort=False, observed=True)))
    _TABLES["empty"] = (events.iloc[:0], excluded.iloc[:0])


def _session_rows(key: SessionKey, kind: str) -> vr.CohortRows:
    from continuum_swr_replay.analysis.event_tables import prepare_data
    from continuum_swr_replay.decoding.identifiers import (
        format_epoch_identifier,
        nwb_file_name,
    )

    empty_events, empty_excluded = _TABLES["empty"]
    experiences = prepare_data.cached_port_experiences(
        format_epoch_identifier(nwb_file_name(key[0], key[1]), key[2], "HPC")
    )
    return vr.cohort_rows(
        _TABLES["stops"][key],
        _TABLES["events"].get(key, empty_events),
        experiences,
        kind=kind,
        excluded_intervals=_TABLES["excluded"].get(key, empty_excluded),
    )


def real_cohort(
    kind: str, sessions_per_animal: int | None, workers: int = 1
) -> tuple[dict[SessionKey, vr.CohortRows], dict]:
    """The cohort rows of one kind in the analyzed sessions of the canonical
    tables (``visit_rate.cohort_rows``), and their record.

    Each session's port experiences are read from the session cache only.

    Returns
    -------
    cohort : dict of (animal, session_date, epoch) to CohortRows
    record : dict
        The tables' SHA-256, the commit, the sessions and the rows.
    """
    from continuum_swr_replay.paths import table_path
    from continuum_swr_replay.runs.io import sha256_file
    from continuum_swr_replay.runs.provenance import described_commit

    _load_tables()
    keys = list(_TABLES["stops"])
    if sessions_per_animal is not None:
        keys = spread_sessions(keys, sessions_per_animal)
    if workers > 1:
        with pool_context().Pool(workers, _load_tables) as pool:
            rows = pool.starmap(_session_rows, [(key, kind) for key in keys])
    else:
        rows = [_session_rows(key, kind) for key in keys]
    cohort = dict(zip(keys, rows, strict=True))
    record = {
        "tables": {
            name: sha256_file(table_path(name))
            for name in ("stop_table", "event_table")
        },
        "commit": described_commit(),
        "sessions": ["/".join(key) for key in keys],
        "n_sessions": len(keys),
        "n_rows": int(sum(len(c.rows) for c in cohort.values())),
    }
    return cohort, record


# --- The planted curves ------------------------------------------------------------


def smoothed_log_rate(
    starts: np.ndarray,
    at_risk_s: np.ndarray,
    x: np.ndarray,
    lo: float,
    hi: float,
    n_basis: int,
    log_penalty: float,
    axis_constant_s: float = vr.AXIS_CONSTANT_S,
) -> sc.LogCurve:
    """A smooth log rate through binned event counts, by the shared fitter,
    on the model's log axis ``log(t + c)``.

    A Poisson P-spline (``terms.Smooth`` of ``log(x + c)`` over
    ``[log(lo + c), log(hi + c)]``, ``n_basis`` functions, knots even on
    that axis, at ``log_penalty``) with the intercept and the offset
    ``log(at_risk_s)``, fitted to the bins' event starts at their clock
    values ``x``; returned as :func:`.visit_rate_scenarios.interpolated_curve`
    on a 0.01 s grid (flat beyond the range). So a fast rise after arrival
    can be planted.

    Parameters
    ----------
    starts, at_risk_s, x : np.ndarray, shape (n_bins,)
        Each bin's event starts, at-risk seconds and clock value (s).
    lo, hi : float
        The range (s).
    n_basis : int
    log_penalty, axis_constant_s : float
    """
    c = axis_constant_s
    rows = pd.DataFrame(
        {
            "x": np.log(np.asarray(x, dtype=float) + c),
            "exposure": at_risk_s,
            "count": starts,
            "unit": np.arange(len(x)),
        }
    )
    rows = rows[rows["exposure"] > 0].reset_index(drop=True)
    lo_axis, hi_axis = float(np.log(lo + c)), float(np.log(hi + c))
    design = build_design(
        [Smooth("x", lo_axis, hi_axis, n_basis, log_penalty), Offset("exposure")],
        rows,
        intercept=True,
    )
    (record,) = fit_sessions(
        design,
        {("curve", "", ""): rows},
        Poisson(),
        model="smoothed_log_rate",
        kind="",
        response="count",
        unit="unit",
        table_sha256={},
    )
    if record.status != CONVERGED:
        raise ValueError(f"the smoothing fit did not converge: {record.status}")
    grid = np.round(np.arange(lo, hi + 1e-9, 0.01), 10)
    X = design.build(pd.DataFrame({"x": np.log(grid + c), "exposure": 1.0})).X
    return sc.interpolated_curve(grid, X @ np.asarray(record.coef))


def shaped_clocks(kind: str, curves: pd.DataFrame) -> sc.PlantedClocks:
    """The planted arrival and leaving curves of a kind, shaped like the
    stored model-free curves (module docstring): each clock's event starts
    and at-risk seconds summed over the animals, smoothed by
    :func:`smoothed_log_rate` (:data:`SMOOTHING`). The curves are log rates,
    not centered: the simulation scales each session to its event total, so a
    curve's constant does not matter.

    Parameters
    ----------
    kind : {"SWR", "No SWR"}
    curves : pd.DataFrame
        The stored curves (``describe_visit_clocks.py``).
    """
    out = {}
    for clock in (vr.ARRIVAL, vr.LEAVING):
        part = curves[(curves["kind"] == kind) & (curves["clock"] == clock)]
        pooled = (
            part.groupby(["clock_bin_start_s", "clock_bin_end_s"], as_index=False)[
                ["n_starts", "at_risk_s"]
            ]
            .sum()
            .sort_values("clock_bin_start_s")
        )
        lo, hi, n_basis = vr.CLOCK_BASES[clock]
        log_penalty = SMOOTHING[clock]
        x = 0.5 * (pooled["clock_bin_start_s"] + pooled["clock_bin_end_s"])
        out[clock] = smoothed_log_rate(
            pooled["n_starts"].to_numpy(dtype=float),
            pooled["at_risk_s"].to_numpy(dtype=float),
            x.to_numpy(dtype=float),
            lo,
            hi,
            n_basis,
            log_penalty,
        )
    return sc.PlantedClocks(out[vr.ARRIVAL], out[vr.LEAVING])


# --- The scenarios -------------------------------------------------------------------


def _scenario_truth(
    name: str,
    rows: pd.DataFrame,
    clocks: sc.PlantedClocks,
    kind: str,
    total: float,
    log_ratios: Mapping[SessionKey, float],
    table: sc.RateTable,
) -> sc.Planted:
    """One session's planted scenario."""
    common = {"total": total}
    if name == "rate_table":
        return sc.rate_table_truth(rows, table, **common)
    if name == "no_effect":
        return sc.no_effect(rows, clocks, **common)
    if name == "constant_ratio":
        return sc.constant_ratio(rows, clocks, log_ratio=LOG_RATIO[kind], **common)
    if name == "fading_ratio":
        return sc.fading_ratio(
            rows,
            clocks,
            log_ratio=LOG_RATIO[kind],
            fade_start_s=FADE_S[0],
            fade_end_s=FADE_S[1],
            **common,
        )
    if name == "differing_ratio":
        return sc.differing_ratio(rows, clocks, log_ratios=log_ratios, **common)
    raise ValueError(f"no scenario {name!r}")


def _session_planted(
    rows: pd.DataFrame,
    names: Sequence[str],
    clocks: sc.PlantedClocks,
    kind: str,
    total: float,
    log_ratios: Mapping[SessionKey, float],
    table: sc.RateTable,
) -> dict[str, dict]:
    """Each scenario's expected counts and truth in one session."""
    out = {}
    for name in names:
        planted = _scenario_truth(name, rows, clocks, kind, total, log_ratios, table)
        out[name] = {"expected": planted.expected, "pooled": dict(planted.pooled)}
    return out


def _balanced(values: Mapping[SessionKey, float]) -> float:
    """The session -> day -> animal reduction of one value per session: the
    mean of the animals' values (as ``estimand_summary``'s estimate); NaN
    when no session has a finite value."""
    keys = [key for key, value in values.items() if np.isfinite(value)]
    if not keys:
        return np.nan
    index = pd.RangeIndex(len(keys))
    per_animal = animal_day_session_values(
        pd.Series([values[k] for k in keys], index=index, dtype=float),
        *(pd.Series([k[i] for k in keys], index=index) for i in range(3)),
    )
    return _snapped(float(per_animal.mean()))


def _snapped(value: float) -> float:
    """A truth that is zero in exact arithmetic comes out of the projection
    as a rounding error (below 1e-12): it is zero, so that its bias has no
    share."""
    return 0.0 if abs(value) < 1e-12 else value


def _expected_column(
    sessions: Mapping[SessionKey, pd.DataFrame],
    rng: np.random.Generator,
    *,
    column: str,
) -> dict[SessionKey, np.ndarray]:
    """An outside scenario's expected counts, read from the rows' column."""
    return {key: rows[column].to_numpy(dtype=float) for key, rows in sessions.items()}


def _planted_of(model: Model, *, values: Mapping[str, float]) -> float:
    """A planted value that depends on the model: its level's truth."""
    return values[model.name]


# --- The models ------------------------------------------------------------------


def model_name(fit_by: str, prior_sd: float) -> str:
    """A model's name in the tables: its unit and prior SD."""
    return f"{fit_by}_sd{prior_sd:g}"


def _unit_design(rows: pd.DataFrame, settings: vr.VisitRateSettings) -> Design:
    """B2's design on one unit's rows, as the real fit builds it."""
    return vr.build_visit_rate_design(MODEL, rows, settings)


def _models(pooled: pd.DataFrame, config: Config) -> list[Model]:
    """The models of the run: B2 at each unit of ``config.fit_by`` and prior
    SD, each unit fitted with its own design (built on its own rows) and its
    curve's penalty set by the real rule (``sessions.PENALTY_RULES``: REML at
    the animal, held from the animal's fit at a day or a session)."""
    models = []
    for fit_by in config.fit_by:
        for sd in config.prior_sds:
            settings = vr.VisitRateSettings(fit_by=fit_by, weak_prior_sd=sd)
            design = vr.build_visit_rate_design(MODEL, pooled, settings)
            models.append(
                Model(
                    model_name(fit_by, sd),
                    design,
                    Poisson(),
                    vr.RESPONSE,
                    vr.UNIT,
                    {
                        sc.ESTIMAND: coefficient_contrast(
                            design.coef_names, (vr.REWARD,)
                        )
                    },
                    fit_by=fit_by,
                    reml_terms=vr.curve_terms(vr.model_terms(MODEL, settings)),
                    unit_design=partial(_unit_design, settings=settings),
                    penalties_from_animal=PENALTY_RULES[fit_by]
                    == PenaltySet.HELD_FROM_ANIMAL,
                )
            )
    return models


# --- The run ---------------------------------------------------------------------


def _rate_table(sessions: Mapping[SessionKey, pd.DataFrame]) -> sc.RateTable:
    """The rate table of the scenario taken from a table of rates: the rows'
    counts by ``rew`` and both clocks, pooled over every session (a
    model-free tabulation; ``rate_table_from_bins``). On the real cohort
    these are the REAL counts, so the scenario's planted rate and its truths
    are the real data's pooled model-free values
    (:data:`TRUTH_FROM_REAL_COUNTS`)."""
    pooled = pd.concat(
        [
            rows[[vr.ARRIVAL, vr.LEAVING, vr.REWARD, vr.EXPOSURE, vr.RESPONSE]]
            for rows in sessions.values()
        ],
        ignore_index=True,
    )
    return sc.rate_table_from_bins(
        pooled,
        RATE_TABLE_ARRIVAL_EDGES,
        RATE_TABLE_LEAVING_EDGES,
        shrink_s=RATE_TABLE_SHRINK_S,
        floor=RATE_TABLE_FLOOR,
    )


def _planted_task(args) -> dict[str, dict]:
    return _session_planted(*args)


def simulation(
    quick: bool, workers: int, config: Mapping[str, object] | None = None
) -> Simulation:
    """One run of the list (module docstring).

    Parameters
    ----------
    quick : bool
        The quick configuration (:data:`QUICK`) with ``config``'s kind,
        whatever else ``config`` says.
    workers : int
        Processes for building the rows and the planted values.
    config : mapping, optional
        The fields of :class:`Config`; None is the default :class:`Config`.

    Returns
    -------
    Simulation
        Its ``attrs`` hold the run's configuration, the series' model, the
        rows' record and each scenario's truths (``truths``).
    """
    config = Config(**dict(config or {}))
    if quick:
        config = replace(QUICK, kind=config.kind)
    kind = config.kind
    names = SCENARIOS[kind]
    if config.synthetic is not None:
        cohort = _synthetic_cohort(kind, config.synthetic)
        record = {"rows": "synthetic", "shape": list(config.synthetic)}
        clocks = QUICK_CLOCKS
    else:
        from continuum_swr_replay.paths import replay_content_dir

        cohort, record = real_cohort(kind, config.sessions_per_animal, workers)
        clocks = shaped_clocks(
            kind, pd.read_parquet(replay_content_dir() / DESCRIPTIVE)
        )
    settings = vr.VisitRateSettings()
    sessions = {
        key: vr.model_rows(rows.rows, MODEL, settings)[0]
        for key, rows in cohort.items()
    }
    totals = {key: float(rows[vr.RESPONSE].sum()) for key, rows in sessions.items()}
    table_rates = _rate_table(sessions)
    keys_frame = pd.DataFrame(
        list(sessions), columns=["animal", "session_date", "epoch"]
    )
    log_ratios = sc.session_log_ratios(
        keys_frame,
        mean=LOG_RATIO[kind],
        animal_sd=DIFFERING_SD[0],
        session_sd=DIFFERING_SD[1],
        seed=DIFFERING_SEED,
    )
    tasks = [
        (rows, names, clocks, kind, totals[key], log_ratios, table_rates)
        for key, rows in sessions.items()
    ]
    if workers > 1 and config.synthetic is None:
        with pool_context().Pool(workers) as pool:
            planted_list = pool.map(_planted_task, tasks, chunksize=1)
    else:
        planted_list = [_planted_task(task) for task in tasks]
    planted = dict(zip(sessions, planted_list, strict=True))
    pooled = pd.concat(list(sessions.values()), ignore_index=True)
    models = _models(pooled, config)
    rows_out = {}
    for key, rows in sessions.items():
        rows_out[key] = rows.assign(
            **{f"expected_{n}": planted[key][n]["expected"] for n in names}
        )
    scenarios, truths = [], {}
    for name in names:
        by_session = {key: planted[key][name]["pooled"] for key in sessions}
        truth = {
            e: _balanced({k: v[e] for k, v in by_session.items()})
            for e in next(iter(by_session.values()))
        }
        truths[name] = truth
        planted_values = {
            e: partial(_planted_of, values={m.name: truth[e] for m in models})
            for e in truth
        }
        scenarios.append(
            OutsideScenario(
                name,
                partial(_expected_column, column=f"expected_{name}"),
                planted=planted_values,
                columns=(f"expected_{name}",),
            )
        )
    attrs = {
        "config": {
            **dict(config.__dict__),
            "prior_sds": list(config.prior_sds),
            "fit_by": list(config.fit_by),
            "synthetic": None if config.synthetic is None else list(config.synthetic),
        },
        "rows": record,
        "series_model": MODEL,
        "axis_constant_s": settings.axis_constant_s,
        "penalty_rule": {
            fit_by: str(PENALTY_RULES[fit_by]) for fit_by in config.fit_by
        },
        "truths": truths,
        "truth_from_real_counts": {
            "scenarios": [n for n in names if n in TRUTH_FROM_REAL_COUNTS],
            "note": (
                "the planted rate is a tabulation of the rows' counts (the real "
                "counts on the real cohort) and its planted values a Poisson "
                "projection onto it: the real data's pooled model-free values, "
                "not a result"
            ),
        },
        "planted_constants": {
            "log_ratio": LOG_RATIO[kind],
            "fade_s": list(FADE_S),
            "differing_sd": list(DIFFERING_SD),
            "differing_seed": DIFFERING_SEED,
        },
    }
    return Simulation(
        models,
        rows_out,
        scenarios,
        config.n_data_sets,
        config.n_draws,
        DATA_SEED,
        attrs,
    )


def table(result: SimulationResult, simulation: Simulation) -> pd.DataFrame:
    """The engine's summary with the run's kind and series model, each
    model's prior SD (its unit is the engine's ``fit_by``) and
    ``truth_from_real_counts`` (:data:`TRUTH_FROM_REAL_COUNTS`)."""
    config = simulation.attrs["config"]
    out = result.summary.copy()
    out.insert(0, "kind", config["kind"])
    out.insert(1, "series_model", simulation.attrs["series_model"])
    out["prior_sd"] = [float(m.rpartition("_sd")[2]) for m in out["model"]]
    out["truth_from_real_counts"] = out["scenario"].isin(TRUTH_FROM_REAL_COUNTS)
    return out
