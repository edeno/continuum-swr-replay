"""Not a script: the run folder, the pieces and the response switch that the
rate series runner's scripts share (``fit_rate_series.py``,
``read_rate_series.py``, ``assess_rate_series.py``, ``launch_rate_series.py``),
and the content series runner's (``scripts/replay_models/content/``) with
them: a plan names its family (:data:`FAMILIES`), which sets its stages, its
models, its simulated scenarios and its root; everything else is the same code.

A run is one folder under ``paths.rate_series_root()``, named
``<run id>__response-<response>``: ``response-real`` for the real event
starts, ``response-simulated-<scenario>-<seed>`` for events drawn from a
planted scenario (:class:`Response`). ``run.json`` (:class:`Plan`) fixes everything the pieces
share: the response, the animals and their sessions, the kinds, the models,
the units of the fit, the settings of the series and the input tables'
hashes. Every piece reads its settings from there, so the pieces of one run
cannot differ.

The work is cut into pieces (:class:`Piece`), each one stage of one animal,
kind, model or unit of the fit (:func:`pieces`). A piece writes its outputs,
each with a ``.provenance.json`` sidecar (``runs.fit_provenance``), and then
its status, ``pieces/<stage>/<piece>.json`` (``ok`` or ``failed`` with the
error, its time, the process's peak memory and the device). A piece with the
status ``ok`` is skipped unless asked to run again (``--overwrite``); a failed
piece runs again. A worker takes a piece by making its claim file
(``claims/<stage>/<piece>``, made only if absent), so many workers can run one
stage at once; a worker never stops at a failed piece.

THE RESPONSE. With ``simulated:<scenario>:<seed>`` the events of both kinds
are drawn forward in time on the real visits from a planted truth
(``simulated_response``), and the cohort step makes the rows from the drawn
events (:func:`simulated_cohort`): every count, lag, exposure and duration of
a simulated run is of the drawn events; only the design (the visits, their
bins before any event, the covariates) is real. The truth is stored beside
the data set (``truth/<animal>.parquet``). The response ``real`` is refused
unless the caller says so twice (:func:`require_response_allowed`).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import os
import re
import resource
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models.rate import event_kind_model as ekm
from continuum_swr_replay.analysis.replay_models.rate import (
    rate_series_comparison as rsc,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    series_io,
)
from continuum_swr_replay.analysis.replay_models.rate import (
    simulated_response as sr,
)
from continuum_swr_replay.analysis.replay_models.rate import visit_rate as vr
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_simulation import (
    spread_sessions,
)
from continuum_swr_replay.analysis.replay_models.rate.visit_rate_statistics import (
    settings_id,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    Status,
    read_register,
    register_entry,
)
from continuum_swr_replay.decoding.identifiers import nwb_file_name, parse_nwb_filename
from continuum_swr_replay.paths import (
    content_series_root,
    mpfc_series_root,
    rate_series_root,
)
from continuum_swr_replay.runs.cli import parse_run_id
from continuum_swr_replay.runs.fit_provenance import (
    fit_provenance_path,
    record_inputs,
    write_fit_provenance,
)
from continuum_swr_replay.runs.io import json_ready, sha256_file, write_json
from continuum_swr_replay.tables.io import write_atomically
from continuum_swr_replay.tables.session_keys import SESSION_COLUMNS

# --- The response ----------------------------------------------------------------

#: The flag that allows the real response, at every command that runs a piece.
ALLOW_REAL = "--allow-real-response"


@dataclass(frozen=True)
class Response:
    """Which events are fitted: the real ones, or events drawn from a planted
    scenario.

    Attributes
    ----------
    real : bool
    seed : int or None
        The seed of the drawn response (None for the real response).
    scenario : str or None
        The scenario of a simulated response (``simulated_response.SCENARIOS``);
        None for the others.
    """

    real: bool
    seed: int | None = None
    scenario: str | None = None

    @classmethod
    def parse(cls, text: str, scenarios: Mapping | None = None) -> Response:
        """``"real"`` or ``"simulated:<scenario>:<seed>"`` (an argparse type).

        Parameters
        ----------
        text : str
        scenarios : mapping, optional
            The family's scenarios (:attr:`Family.scenarios`); default the
            rate series' (``simulated_response.SCENARIOS``).

        Raises
        ------
        argparse.ArgumentTypeError
            For any other text, or a scenario not in ``scenarios``.
        """
        scenarios = sr.SCENARIOS if scenarios is None else scenarios
        if text == "real":
            return cls(True)
        match = re.fullmatch(r"simulated:([a-z_]+):(\d+)", text)
        if match is not None and match.group(1) in scenarios:
            return cls(False, int(match.group(2)), match.group(1))
        raise argparse.ArgumentTypeError(
            "--response must be 'real' or 'simulated:<scenario>:<seed>' (a "
            f"scenario of {list(scenarios)}): "
            f"{text!r}"
        )

    @property
    def simulated(self) -> bool:
        return self.scenario is not None

    @property
    def text(self) -> str:
        """The form :meth:`parse` reads."""
        return "real" if self.real else f"simulated:{self.scenario}:{self.seed}"

    @property
    def label(self) -> str:
        """The form in folder names: ``real`` or
        ``simulated-<scenario>-<seed>``."""
        return self.text.replace(":", "-")


def require_response_allowed(response: Response, allowed: bool) -> None:
    """Refuse the real response unless :data:`ALLOW_REAL` was given.

    Raises
    ------
    SystemExit
        For the real response without the flag.
    """
    if response.real and not allowed:
        raise SystemExit(
            "the response 'real' fits the real event starts; the project lead has "
            f"to allow it. Give {ALLOW_REAL} as well to run it."
        )


def simulated_cohort(
    sessions: Mapping[tuple, tuple],
    no_events: pd.DataFrame,
    qvals: pd.DataFrame | None,
    response: Response,
    *,
    animal: str,
    fit_bys: Sequence[str],
    settings: vr.VisitRateSettings,
) -> tuple[dict, dict, pd.DataFrame]:
    """One animal's cohort rows of both rate kinds from events drawn forward on
    its real visits (``simulated_response``), and the planted truth.

    Each session's in-visit bins with no event give the time, the clocks, the
    outcome and the covariates; the events are drawn there
    (``simulated_response.draw_session``) and go through the cohort step
    (``visit_rate.cohort_rows``) as real events do. No real event is read.

    Parameters
    ----------
    sessions : mapping of session key to (stops, port experiences, excluded)
    no_events : pd.DataFrame
        An event table with no row (the columns only).
    qvals : pd.DataFrame or None
    response : Response
        A simulated response.
    animal : str
    fit_bys : sequence of str
        The run's units (the truth is made for each).
    settings : VisitRateSettings
        The run's settings (the grids of the truth).

    Returns
    -------
    rate : dict
        ``"SWR"`` and ``"No SWR"`` -> session key -> CohortRows.
    events : dict
        Session key -> every drawn event (``simulated_response.draw_session``:
        with ``in_tables``, the events the rows are made from).
    truth : pd.DataFrame
        ``simulated_response.truth_table``.
    """
    scenario = sr.SCENARIOS[response.scenario]
    free = {
        key: vr.cohort_rows(
            stops,
            no_events,
            experiences,
            kind="SWR",
            excluded_intervals=excluded,
            qvals=qvals,
        ).rows
        for key, (stops, experiences, excluded) in sessions.items()
    }
    scales = sr.scales_of(free)
    rate: dict = {"SWR": {}, "No SWR": {}}
    events = {}
    for key, (stops, experiences, excluded) in sessions.items():
        events[key] = sr.draw_session(
            free[key],
            stops,
            experiences,
            excluded,
            animal=animal,
            scenario=scenario,
            scales=scales,
            seed=response.seed,
            key=key,
        )
        for kind in rate:
            rate[kind][key] = vr.cohort_rows(
                stops,
                sr.table_events(events[key]),
                experiences,
                kind=kind,
                excluded_intervals=excluded,
                qvals=qvals,
            )
    truth = sr.truth_table(
        {key: rows.rows for key, rows in rate["SWR"].items()},
        scenario,
        scales,
        animal=animal,
        fit_bys=fit_bys,
        settings=settings,
    )
    return rate, events, truth


def truth_path(run_dir: Path, animal: str) -> Path:
    """The planted truth of a simulated response, per animal."""
    return Path(run_dir) / "truth" / f"{safe(animal)}.parquet"


# --- The kinds, models and units --------------------------------------------------

#: The kinds of the runner, by their name on the command line and in file
#: names: the two rates and the kind given an event.
KINDS: dict[str, str] = {"swr": "SWR", "no_swr": "No SWR", "kind": ekm.KIND}
#: The kinds whose rows are bins (the rate models).
RATE_KINDS: tuple[str, ...] = ("swr", "no_swr")
#: The units of the fit, in the order a run fits them: a day holds the
#: penalties of its animal's fit of the same run.
FIT_BYS: tuple[str, ...] = ("animal", "day")


def models_of(kind: str, family: str = "rate") -> Mapping[str, vr.SeriesModel]:
    """The table of models of a kind of a family (:attr:`Family.kind_models`)."""
    return FAMILIES[family].kind_models(kind)


def write_pickle(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda temporary: pd.to_pickle(value, temporary))


@dataclass(frozen=True)
class Family:
    """What sets one series' runs apart; every other part of the runner is
    shared.

    The shared stage functions (:func:`fit_piece`, :func:`read_piece`,
    :func:`summarize_piece`, :func:`checks_piece`, :func:`checks_summary_piece`,
    :func:`heldout_piece`, :func:`heldout_summary_piece`) read what differs
    from here; a family's own stages (``cohort``, ``rates``) are its scripts'.
    A fit is opaque to the runner: one stored object per piece and unit
    (:func:`fit_path`), made by ``fit``, written by ``save_fit`` and read back
    by ``load_fit``.

    Attributes
    ----------
    name : str
        The plan's ``family``.
    stages : tuple of str
        Its stages, of :data:`STAGES`, in order.
    kinds : tuple of str
        Its kinds, of :data:`KINDS`.
    models : callable
        () -> its table of models, by name (every kind's).
    kind_models : callable
        kind -> the table of that kind's models (:func:`models_of`).
    plan_models : callable
        () -> the table a plan's ``--models`` are chosen from, every one by
        default.
    scenarios : callable
        () -> its simulated scenarios, by name (dataclasses).
    root : callable
        () -> the folder of its runs.
    provenance_name : str
        The ``analysis`` of its outputs' provenance.
    drawn_by : str
        The function that draws a simulated response, for the provenance.
    response_help : str
        What a simulated response of the family draws (the plan's help).
    settings : tuple of str
        The fields of ``VisitRateSettings`` a plan of the family sets (the
        others keep their defaults).
    check_models : tuple of str or None
        The models the ``checks`` stage checks, among the plan's; None for
        every model of the plan.
    pins_model_terms : bool
        Whether a plan records each planned model's terms
        (``Plan.model_terms``) and every stage refuses a plan whose models
        are not the table's now (:func:`require_planned_models`): a name the
        table no longer has, or a name whose terms changed.
    heldout : callable or None
        () -> its part of the held-out comparison
        (``series_comparison.HeldoutFamily``), for the held-out pieces that
        run the shared harness (:func:`heldout_piece`,
        :func:`heldout_summary_piece`); None without one.
    load_fit : callable
        path -> a stored fit of the ``fit`` stage.
    plan_script : str
        The script whose ``plan`` command writes a run's plan.
    pieces : callable or None
        (plan, stage, tag) -> the pieces of one of its stages, for a family whose
        pieces are not :func:`pieces`' (animals, kinds, models, units); None
        for those.
    scripts : dict of str to str
        Each of its stages -> the script that runs it, relative to the
        repository (the launcher reads it); the ``cohort`` stage's script
        also writes the manifest and clears claims.
    compared_models : callable or None
        () -> the models a gain of its held-out comparison reads (each with
        ``name``), which name the comparison's settings (:func:`heldout_tag`,
        :func:`heldout_settings`); needed with a ``heldout`` stage.
    fit : callable or None
        (cohort, piece, settings, table_sha256, animal_fit, collinearity) ->
        the fit of a ``fit`` piece at the unit of ``settings`` (``cohort``:
        the stored cohort's ``cohort``, :func:`read_cohort`; ``animal_fit``:
        the piece's animal fit at another unit, else None; ``collinearity``:
        whether the records' collinearity is measured).
    fit_record : callable or None
        fit -> what the provenance of its stored file adds.
    save_fit : callable
        (fit, path) -> store it (the folder exists); the files it writes
        beside ``path`` are named from it (:func:`remove_outputs`).
    reading_tables : callable or None
        (fit, seed, cohort) -> the ``read`` piece's tables, by name.
    summaries : callable or None
        (tables, plan) -> the ``summarize`` piece's tables by name, and the
        errors by name (:func:`summaries`).
    checks : callable or None
        (fit, cohort) -> the ``checks`` piece's tables, as attributes named
        by ``check_tables``.
    check_tables : callable or None
        () -> the names of a ``checks`` piece's tables.
    truth_files : callable
        piece -> the planted truth of a simulated response that its outputs
        are judged against, relative to the run folder (the provenance's
        ``truth``); default ``truth/<animal>.parquet``.
    depends_on : callable
        (plan, piece, tag) -> the pieces of the same stage (and settings) that
        must be ``ok`` before it runs (:func:`run_stage`); default none.
    affinity : callable or None
        piece -> a key; a worker takes next, among the free pieces, one of
        the same key as the piece it ran last (a family whose worker keeps
        something prepared for it, as one day's data), else the first. It
        orders which free piece a worker takes, never which pieces run.
        None: the order of :func:`pieces`.

    Raises
    ------
    ValueError
        At construction, if the stages hold ``heldout`` without
        ``compared_models``, or ``check_models`` names a model the table does
        not have.
    """

    name: str
    stages: tuple[str, ...]
    kinds: tuple[str, ...]
    models: Callable[[], Mapping]
    scenarios: Callable[[], Mapping]
    root: Callable[[], Path]
    provenance_name: str
    drawn_by: str
    response_help: str
    settings: tuple[str, ...]
    kind_models: Callable[[str], Mapping]
    plan_models: Callable[[], Mapping]
    check_models: tuple[str, ...] | None = None
    pins_model_terms: bool = False
    heldout: Callable[[], sc.HeldoutFamily] | None = None
    load_fit: Callable[[Path], object] = pd.read_pickle
    plan_script: str = "fit_rate_series.py"
    pieces: Callable[[Plan, str, str], list[Piece]] | None = None
    scripts: dict[str, str] = field(default_factory=dict)
    compared_models: Callable[[], Sequence] | None = None
    fit: Callable[..., object] | None = None
    fit_record: Callable[[object], Mapping] | None = None
    save_fit: Callable[[object, Path], object] = write_pickle
    reading_tables: Callable[..., Mapping[str, pd.DataFrame]] | None = None
    summaries: Callable[..., tuple[dict, dict]] | None = None
    checks: Callable[[object, object], object] | None = None
    check_tables: Callable[[], Sequence[str]] | None = None
    truth_files: Callable[[Piece], list[Path]] = field(
        default_factory=lambda: animal_truth
    )
    depends_on: Callable[..., list[Piece]] = field(
        default_factory=lambda: no_dependency
    )
    affinity: Callable[[Piece], object] | None = None

    def __post_init__(self) -> None:
        if "heldout" in self.stages and self.compared_models is None:
            raise ValueError(
                f"{self.name}: a heldout stage needs compared_models (the models "
                "its gains read)"
            )
        if self.check_models is not None:
            unknown = sorted(set(self.check_models) - set(self.models()))
            if unknown:
                raise ValueError(
                    f"{self.name}: check_models names models it does not have: "
                    f"{unknown}"
                )

    def hook(self, name: str) -> Callable:
        """The field ``name``, refused when the family leaves it None (its
        stage is not the shared one).

        Raises
        ------
        ValueError
        """
        value = getattr(self, name)
        if value is None:
            raise ValueError(
                f"the {self.name} series has no {name}: this stage is not the "
                "runner's shared one for it"
            )
        return value


def animal_truth(piece: Piece) -> list[Path]:
    """The planted truth of a piece, ``truth/<animal>.parquet``
    (:func:`truth_path`); a piece of the whole run reads every animal's."""
    animal = "<animal>" if piece.animal is None else safe(piece.animal)
    return [Path("truth") / f"{animal}.parquet"]


def no_dependency(plan: Plan, piece: Piece, tag: str = "") -> list[Piece]:
    """No piece depends on another (:attr:`Family.depends_on`)."""
    return []


def heldout_parents(plan: Plan, piece: Piece, tag: str = "") -> list[Piece]:
    """The pieces a piece of the rate and content series depends on
    (:attr:`Family.depends_on`): a ``heldout`` fold piece, the full-data
    fits of its animal and kind that the plan does not hold
    (:func:`heldout_full_fit_pieces`; none under ``"reml"`` penalties); any
    other piece, none."""
    if piece.stage != "heldout" or piece.fold is None:
        return []
    return heldout_full_fit_pieces(plan, piece.animal, piece.kind, tag)


def lazy(module: str, name: str) -> Callable:
    """A function that imports ``module`` when called and calls its ``name``
    (a family's part that lives in its scripts or a module imported late)."""

    def call(*args, **kwargs):
        return getattr(importlib.import_module(module), name)(*args, **kwargs)

    return call


def stage_scripts(folder: str, series: str) -> dict[str, str]:
    """A family's stage -> script table of the runner's three scripts:
    ``scripts/replay_models/<folder>/{fit,read,assess}_<series>_series.py``."""
    by_script = {
        "fit": ("cohort", "fit"),
        "read": ("read", "rates", "summarize"),
        "assess": ("heldout", "heldout_summary", "checks", "checks_summary"),
    }
    return {
        stage: f"scripts/replay_models/{folder}/{verb}_{series}_series.py"
        for verb, stages in by_script.items()
        for stage in stages
    }


def fit_statuses(fit: object) -> dict:
    """What the provenance of a stored rate or content fit adds: each unit's
    status (:attr:`Family.fit_record`)."""
    return {"statuses": [r.status for r in fit.records]}


#: The stored cohort last read (:func:`read_cohort`), kept for the next piece.
_COHORT: dict = {}

#: The design cache of the last animal a rate fit was made for (both rate
#: kinds share it: their rows are the same bins), kept for its next pieces.
_DESIGNS: dict = {}


def read_cohort(run_dir: Path, animal: str, kind: str) -> dict:
    """An animal's stored cohort of a kind (the cohort stage's dict), kept
    for the next piece; a file written again is read again."""
    path = cohort_path(run_dir, animal, kind)
    key = (path, path.stat().st_mtime_ns)
    if _COHORT.get("key") != key:
        _COHORT.clear()
        _COHORT.update(key=key, value=pd.read_pickle(path))
    return _COHORT["value"]


def design_cohort(animal: str, cohort: Mapping) -> vr.PreparedCohort:
    """A rate kind's cohort rows with the animal's design cache: the fits of
    one animal that a worker makes one after another (:func:`pieces` orders
    them so) compute each design column once. The cache is dropped when the
    worker moves to another animal. The fits are those of the plain cohort,
    to the bit (``visit_rate.PreparedCohort``); the columns are keyed by
    their values, so nothing of an older cohort file is read for them."""
    if _DESIGNS.get("animal") != animal:
        _DESIGNS.clear()
        _DESIGNS.update(animal=animal, cache=vr.DesignCache())
    return vr.prepare_cohort(cohort, cache=_DESIGNS["cache"])


def rate_fit(
    cohort: Mapping,
    piece: Piece,
    settings: vr.VisitRateSettings,
    table_sha256: Mapping,
    animal_fit: vr.VisitRateFit | None,
    collinearity: bool = True,
) -> vr.VisitRateFit:
    """One rate series model's fit of one kind at one unit (the rate family's
    :attr:`Family.fit`): the kind given an event
    (``event_kind_model.fit_event_kind``) or a rate
    (``visit_rate.fit_visit_rate``, with the animal's design cache)."""
    if piece.kind == "kind":
        return ekm.fit_event_kind(
            cohort,
            model=piece.model,
            settings=settings,
            table_sha256=table_sha256,
            animal_fit=animal_fit,
            collinearity=collinearity,
        )
    return vr.fit_visit_rate(
        design_cohort(piece.animal, cohort),
        model=piece.model,
        kind=KINDS[piece.kind],
        settings=settings,
        table_sha256=table_sha256,
        animal_fit=animal_fit,
        collinearity=collinearity,
    )


def _content_models() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    return cs.ALL_MODELS


def _content_heldout() -> sc.HeldoutFamily:
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series_comparison,
    )

    return content_series_comparison.CONTENT


def _mpfc_models() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms

    return ms.ALL_MODELS


def _mpfc_scenarios() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.mpfc import (
        mpfc_series_simulation,
    )

    return mpfc_series_simulation.SCENARIOS


def _mpfc_load_fit(path: Path) -> object:
    from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series_io

    return mpfc_series_io.load_day_fit(path)


def _mpfc_pieces(plan: Plan, stage: str, tag: str = "") -> list[Piece]:
    # a piece of the mPFC series is a recording day (and a model, or a fold of
    # the held-out comparison, whose folds and full-fit pieces the tag sets)
    from scripts.replay_models.mpfc import _mpfc_run

    return _mpfc_run.pieces(plan, stage, tag)


def _content_scenarios() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series_simulation,
    )

    return content_series_simulation.SCENARIOS


def content_fit(
    cohort: Mapping,
    piece: Piece,
    settings: vr.VisitRateSettings,
    table_sha256: Mapping,
    animal_fit: object | None,
    collinearity: bool = True,
) -> object:
    """One content series model's fit of one kind at one unit
    (``content_series.fit_content_series``; the content family's
    :attr:`Family.fit`)."""
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    return cs.fit_content_series(
        cohort,
        model=piece.model,
        kind=KINDS[piece.kind],
        settings=settings,
        animal_fit=animal_fit,
        table_sha256=table_sha256,
        collinearity=collinearity,
    )


def content_fit_family() -> series_io.FitFamily:
    """The content series' fits as ``series_io`` stores them: the family
    ``content``, the digest of its table of models, ``ContentSeriesFit``."""
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    return series_io.FitFamily(
        "content",
        series_io.models_digest("content", cs.ALL_MODELS),
        cs.ContentSeriesFit,
    )


def save_content_fit(fit: object, path: Path) -> Path:
    """Store a content fit (``series_io.save_fit`` with its family)."""
    return series_io.save_fit(fit, path, content_fit_family())


def load_content_fit(path: Path) -> object:
    """A stored content fit (``series_io.load_fit`` with its family)."""
    return series_io.load_fit(path, content_fit_family())


#: The stages of both series' runs, in order.
_SERIES_STAGES = (
    "cohort",
    "fit",
    "read",
    "rates",
    "summarize",
    "heldout",
    "heldout_summary",
    "checks",
    "checks_summary",
)

#: The families a run can be of, by the plan's ``family``.
FAMILIES: dict[str, Family] = {
    "rate": Family(
        "rate",
        _SERIES_STAGES,
        tuple(KINDS),
        lambda: {**vr.ALL_MODELS, **ekm.KIND_MODELS},
        lambda: sr.SCENARIOS,
        lambda: rate_series_root(),
        "visit_rate_series",
        "simulated_response.draw_session",
        "events drawn forward on the real visits from a planted truth "
        "(simulated_response)",
        ("weak_prior_sd", "axis_constant_s", "history_axis_constant_s"),
        # the rate's table and the variants of its joint model; the kind model
        # has the table's models only
        kind_models=lambda kind: ekm.KIND_MODELS if kind == "kind" else vr.ALL_MODELS,
        plan_models=lambda: vr.ALL_MODELS,
        heldout=lambda: rsc.RATE,
        load_fit=series_io.load_fit,
        scripts=stage_scripts("rate", "rate"),
        compared_models=lambda: rsc.RATE.compared_models(),
        fit=rate_fit,
        depends_on=heldout_parents,
        fit_record=fit_statuses,
        save_fit=series_io.save_fit,
        reading_tables=lazy(
            "scripts.replay_models.rate.read_rate_series", "reading_tables"
        ),
        summaries=lazy("scripts.replay_models.rate.read_rate_series", "summaries"),
        checks=lazy(
            "continuum_swr_replay.analysis.replay_models.rate.series_checks",
            "series_checks",
        ),
        check_tables=lambda: ("time_rescaling", "residuals", "visit_influence"),
    ),
    "content": Family(
        "content",
        _SERIES_STAGES,
        RATE_KINDS,
        _content_models,
        _content_scenarios,
        lambda: content_series_root(),
        "content_series",
        "content_series_simulation.draw_response",
        "each event's shares drawn on the real rows from a planted truth "
        "(content_series_simulation)",
        ("weak_prior_sd", "axis_constant_s"),
        kind_models=lambda kind: _content_models(),
        plan_models=_content_models,
        # the base and the model with every term
        check_models=("C6", "joint"),
        pins_model_terms=True,
        heldout=_content_heldout,
        load_fit=load_content_fit,
        plan_script="fit_content_series.py",
        scripts=stage_scripts("content", "content"),
        compared_models=lambda: _content_heldout().compared_models(),
        fit=content_fit,
        depends_on=heldout_parents,
        fit_record=fit_statuses,
        save_fit=save_content_fit,
        reading_tables=lazy(
            "scripts.replay_models.content.read_content_series", "reading_tables"
        ),
        summaries=lazy(
            "scripts.replay_models.content.read_content_series", "summaries"
        ),
        checks=lazy(
            "continuum_swr_replay.analysis.replay_models.content.content_series_checks",
            "content_checks",
        ),
        check_tables=lambda: importlib.import_module(
            "continuum_swr_replay.analysis.replay_models.content.content_series_checks"
        ).CHECK_TABLES,
    ),
    "mpfc": Family(
        "mpfc",
        tuple(stage for stage in _SERIES_STAGES if stage != "rates"),
        (),
        _mpfc_models,
        _mpfc_scenarios,
        lambda: mpfc_series_root(),
        "mpfc_series",
        "mpfc_series_simulation.draw_response",
        "each cell's spikes drawn on the real rows of its day from a planted "
        "truth (mpfc_series_simulation)",
        (),
        kind_models=lambda kind: _mpfc_models(),
        plan_models=_mpfc_models,
        # the base and the model with every term, Q-kinds and joint on both bases
        check_models=("B6", "Q-kinds", "Q-kinds on B0", "joint", "joint on B0"),
        pins_model_terms=True,
        load_fit=_mpfc_load_fit,
        plan_script="fit_mpfc_series.py",
        # its stages are run by its own scripts' piece functions (a day's fit
        # holds every cell of the day), on this runner's pieces, claims,
        # status and provenance
        pieces=_mpfc_pieces,
        # a child model's fit piece waits for its parent's of the same day
        depends_on=lazy("scripts.replay_models.mpfc._mpfc_run", "depends_on"),
        # the three truth files of the piece's day
        truth_files=lazy("scripts.replay_models.mpfc._mpfc_run", "truth_files"),
        # a worker keeps the last day it made ready (_mpfc_run.prepared_day)
        affinity=lambda piece: (piece.animal, piece.fit_by),
        scripts=stage_scripts("mpfc", "mpfc"),
        compared_models=lazy(
            "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_comparison",
            "compared_models",
        ),
    ),
}


def safe(text: str) -> str:
    """A name made safe for a file name: every character but letters, digits,
    ``.``, ``_`` and ``-`` replaced by ``_``."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


# --- The plan ----------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """What every piece of one run shares (``run.json``).

    Attributes
    ----------
    run_id : str
    response : str
        :attr:`Response.text`.
    sessions : dict of str to list of list of str
        Animal -> its sessions, each ``[animal, session_date, epoch]``: the
        tables' sessions that the epoch register analyzes.
    kinds, models, fit_bys : list of str
        The kinds (:data:`KINDS`), the models (of the family's
        :attr:`Family.plan_models`, for the rate ``visit_rate.ALL_MODELS``; a
        kind's pieces are those of its table, :func:`models_of`) and the units
        (:data:`FIT_BYS`).
    settings : dict
        The fields of ``visit_rate.VisitRateSettings`` but ``fit_by`` and
        the penalties.
    seed : int
        The seed of the bands' draws and of the summaries' bootstrap.
    n_draws : int
        The summaries' bootstrap draws.
    inputs : dict
        The input tables' records (``fit_provenance.record_inputs``).
    source : dict
        What the rows were read from (the session cache's record, for the
        real tables).
    commit : str
    code : dict
        The code the plan was written with (:func:`code_state`: the commit
        and whether the tree was dirty).
    created_at : str
    not_analyzed : dict of str to list of list of str
        The tables' sessions the epoch register does not analyze (tables built
        before an exclusion), left out of the run: reason -> sessions
        (:func:`analyzed_sessions`).
    family : str
        The series (:data:`FAMILIES`): its stages, models and scenarios.
    model_terms : dict of str to list of str
        Each planned model's terms when the plan was written, for a family
        that pins them (``Family.pins_model_terms``); empty otherwise.
    """

    run_id: str
    response: str
    sessions: dict
    kinds: list
    models: list
    fit_bys: list
    settings: dict
    seed: int = 0
    n_draws: int = 2000
    inputs: dict = field(default_factory=dict)
    source: dict = field(default_factory=dict)
    commit: str = ""
    code: dict = field(default_factory=dict)
    created_at: str = ""
    not_analyzed: dict = field(default_factory=dict)
    family: str = "rate"
    model_terms: dict = field(default_factory=dict)

    @property
    def animals(self) -> list[str]:
        return list(self.sessions)

    @property
    def parsed_response(self) -> Response:
        return Response.parse(self.response, FAMILIES[self.family].scenarios())

    def visit_settings(self, fit_by: str) -> vr.VisitRateSettings:
        """The series' settings of this run at a unit of the fit."""
        return vr.VisitRateSettings(fit_by=fit_by, **self.settings)

    def session_keys(self, animal: str) -> list[tuple[str, str, str]]:
        return [tuple(key) for key in self.sessions[animal]]


def analyzed_sessions(
    keys: Iterable[tuple[str, str, str]],
) -> tuple[list[tuple[str, str, str]], dict[str, list[list[str]]]]:
    """The sessions of `keys` that the epoch register analyzes, and the others
    by their register reason.

    The tables may hold a session the register has since excluded (they are
    rebuilt as one set later); a run never fits it, and its plan says so.

    Parameters
    ----------
    keys : iterable of (animal, session_date, epoch)

    Returns
    -------
    analyzed : list of (animal, session_date, epoch)
        Sorted.
    not_analyzed : dict of str to list of list of str
        Reason -> the sessions left out for it, sorted.

    Raises
    ------
    EpochRegisterError
        If the register has no entry for a session.
    """
    register = read_register()
    analyzed, not_analyzed = [], {}
    for key in sorted(keys):
        entry = register_entry(nwb_file_name(key[0], key[1]), key[2], register)
        if entry.status is Status.ANALYZED:
            analyzed.append(tuple(key))
        else:
            not_analyzed.setdefault(entry.reason.value, []).append(list(key))
    return analyzed, not_analyzed


#: The start of the keys, in a family's tables' ``source`` (and so in its
#: plans'), of the epochs the register analyzes that have no row in one of
#: its tables (:func:`analyzed_without_rows`); a plan prints each.
WITHOUT_ROWS = "analyzed_epochs_without_"
#: The rate series' key: the analyzed epochs with no row of the stop table.
WITHOUT_STOP_ROWS = f"{WITHOUT_ROWS}stop_rows"


def register_analyzed_keys() -> list[tuple[str, str, str]]:
    """The epochs the epoch register analyzes, as session keys
    ``(animal, session_date, epoch)``, sorted (the register alone, no
    database)."""
    register = read_register()
    analyzed = register.index[register["status"] == Status.ANALYZED]
    keys = []
    for name, epoch in analyzed:
        animal, date = parse_nwb_filename(name)
        keys.append((animal, str(date), str(epoch)))
    return sorted(keys)


def analyzed_without_rows(keys: Iterable[tuple]) -> dict:
    """The epochs the register analyzes that are not among a table's
    sessions ``keys``: ``sessions`` (``animal/session_date/epoch``) and
    ``n``, as a plan's ``source`` records them."""
    present = {tuple(k) for k in keys}
    absent = ["/".join(k) for k in register_analyzed_keys() if k not in present]
    return {"sessions": absent, "n": len(absent)}


def run_folder(
    run_id: str, response: Response, root: Path | None = None, family: str = "rate"
) -> Path:
    """A run's folder: ``<root>/<run id>__response-<response label>``; the
    family's root (:attr:`Family.root`) by default."""
    root = FAMILIES[family].root() if root is None else Path(root)
    return root / f"{run_id}__response-{response.label}"


def plan_path(run_dir: Path) -> Path:
    return Path(run_dir) / "run.json"


#: The fields of a plan that may differ when the same plan is written again.
_WRITE_TIMES = ("created_at", "commit", "code", "hashed_at", "mtime")


def _without_times(record: object) -> object:
    if isinstance(record, dict):
        return {
            k: _without_times(v) for k, v in record.items() if k not in _WRITE_TIMES
        }
    return record


def write_plan(run_dir: Path, plan: Plan) -> None:
    """Write ``run.json``; an existing plan must be the same (a run's plan is
    never changed: a new plan is a new run)."""
    path = plan_path(run_dir)
    record = json_ready(dataclasses.asdict(plan))
    if path.exists():
        old = json_ready(dataclasses.asdict(Plan(**json.loads(path.read_text()))))
        if _without_times(old) != _without_times(record):
            raise SystemExit(
                f"{path} holds another plan; a new plan is a new run (another --run-id)"
            )
        return
    write_json(path, record, indent=2, sort_keys=True, final_newline=True)


def read_plan(run_dir: Path, family: str | None = None) -> Plan:
    """The plan of a run folder; ``family``, when known, names the script
    that writes it in the refusal.

    Raises
    ------
    SystemExit
        If the folder has no plan, or its name does not carry the plan's
        response.
    """
    path = plan_path(run_dir)
    if not path.exists():
        scripts = (
            [FAMILIES[family].plan_script]
            if family is not None
            else [f.plan_script for f in FAMILIES.values()]
        )
        command = " or ".join(f"'{script} plan'" for script in scripts)
        raise SystemExit(f"{run_dir} has no run.json: run {command}")
    plan = Plan(**json.loads(path.read_text()))
    label = plan.parsed_response.label
    if not Path(run_dir).name.endswith(f"__response-{label}"):
        raise SystemExit(
            f"the folder {Path(run_dir).name} does not end in __response-{label}, "
            "the plan's response"
        )
    return plan


# --- The code a run runs -------------------------------------------------------------

#: The repository the runner's code is in.
REPO = Path(__file__).resolve().parents[3]


def code_state(repo: Path = REPO) -> dict:
    """The code this process runs: ``commit`` (``git rev-parse HEAD``) and
    ``dirty`` (a tracked file differs from the commit, or an untracked file
    is under ``src/`` or ``scripts/``, where it can change how the code
    runs)."""
    from continuum_swr_replay.runs.provenance import git, git_commit, git_dirty

    untracked = git(
        repo, "ls-files", "--others", "--exclude-standard", "--", "src", "scripts"
    )
    return {
        "commit": git_commit(repo),
        "dirty": git_dirty(repo) or bool(untracked.strip()),
    }


#: The stages that only read what a run stored (its cohorts, fits and scores)
#: and make no fit: a run of the real response may run them at a later clean
#: commit than its plan's, so that a new reading does not force a refit (the
#: lead, 2026-12-03). Each piece's provenance records the commit that made it.
STAGES_OF_STORED_OUTPUTS: tuple[str, ...] = (
    "read",
    "rates",
    "summarize",
    "checks",
    "checks_summary",
    "heldout_summary",
)


def require_code(plan: Plan, code: Mapping, stage: str | None = None) -> None:
    """Refuse, for a run of the real response, a dirty tree, and a commit
    other than the plan's in a stage that makes fits; for any other response,
    warn (the status records it).

    A stage of :data:`STAGES_OF_STORED_OUTPUTS` may run at another clean
    commit than the plan's (said on stderr; the pieces record their commit).
    ``stage`` None is a stage that makes fits.

    Raises
    ------
    SystemExit
        For the real response, when the tree is dirty, or the commit is not
        the plan's in a stage that makes fits.
    """
    problems = []
    if code["dirty"]:
        problems.append("the tree is dirty (changed or untracked files)")
    planned = plan.code.get("commit")
    if planned and code["commit"] != planned:
        other = f"the commit is {code['commit']}, the plan's {planned}"
        if stage in STAGES_OF_STORED_OUTPUTS and not code["dirty"]:
            print(
                f"note: {stage} runs at a commit that is not the plan's ({other}); "
                "its pieces record it",
                file=sys.stderr,
            )
        else:
            problems.append(other)
    if not problems:
        return
    if plan.parsed_response.real:
        raise SystemExit(
            "a run of the real response runs the plan's commit on a clean tree: "
            + "; ".join(problems)
        )
    print("warning: " + "; ".join(problems) + " (recorded)", file=sys.stderr)


# --- The pieces -------------------------------------------------------------------

#: The stages, in the order they run, and what one piece of each is.
STAGES: dict[str, str] = {
    "cohort": "an animal: its cohort rows of every kind of the run",
    "fit": "an animal, kind and model: the fit at each unit of the run",
    "read": "an animal, kind, model and unit: the unit tables of the fit",
    "rates": "an animal and rate kind: the plain rates and the event rule's drop",
    "summarize": "the whole run: the readings over animals and over days",
    "heldout": "an animal and rate kind: a compared model's full-data animal fit "
    "that the plan does not hold; or an animal, rate kind, unit and fold: the "
    "held-out scores",
    "heldout_summary": "the whole run: the held-out gains and their summary",
    "checks": "an animal, rate kind, model and unit: the goodness-of-fit tables",
    "checks_summary": "the whole run: the goodness-of-fit tables of every piece",
}


@dataclass(frozen=True)
class Piece:
    """One stage of one animal, kind, model, unit of the fit or fold of the
    held-out comparison (None where the stage has no such part; the fold is
    in the name, ``fold<k>``, only when set)."""

    stage: str
    animal: str | None = None
    kind: str | None = None
    model: str | None = None
    fit_by: str | None = None
    fold: int | None = None

    @property
    def name(self) -> str:
        parts = [self.animal, self.kind, self.model, self.fit_by]
        named = [safe(p) for p in parts if p is not None]
        if self.fold is not None:
            named.append(f"fold{self.fold}")
        return "__".join(named) if named else "all"


def pieces(plan: Plan, stage: str, tag: str = "") -> list[Piece]:
    """The pieces of a stage, in the order workers take them (an animal's
    and kind's pieces together, so a worker can keep their cohort rows);
    ``tag``, the settings of a stage that can run with several, is given to
    a family's own pieces (:attr:`Family.pieces`); the rate and content
    series' pieces do not read it."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {list(STAGES)}: {stage!r}")
    if stage not in FAMILIES[plan.family].stages:
        return []
    if FAMILIES[plan.family].pieces is not None:
        return FAMILIES[plan.family].pieces(plan, stage, tag)
    rate = [k for k in plan.kinds if k in RATE_KINDS]
    if stage == "cohort":
        return [Piece(stage, a) for a in plan.animals]
    if stage in ("summarize", "heldout_summary", "checks_summary"):
        return [Piece(stage)]
    if stage == "rates":
        return [Piece(stage, a, k) for a in plan.animals for k in rate]
    if stage == "heldout":
        full = [
            p
            for a in plan.animals
            for k in rate
            for p in heldout_full_fit_pieces(plan, a, k, tag)
        ]
        return full + [
            Piece(stage, a, k, None, f, fold)
            for a in plan.animals
            for k in rate
            for f in plan.fit_bys
            for fold in range(tag_folds(tag))
        ]
    kinds = rate if stage == "checks" else plan.kinds
    checked = FAMILIES[plan.family].check_models
    out = []
    for animal in plan.animals:
        for kind in kinds:
            for model in plan.models:
                if model not in models_of(kind, plan.family):
                    continue
                if stage == "checks" and checked is not None and model not in checked:
                    continue
                if stage == "fit":
                    out.append(Piece(stage, animal, kind, model))
                else:
                    out += [Piece(stage, animal, kind, model, f) for f in plan.fit_bys]
    return out


def summarize_checks(
    plan: Plan, piece: Piece, run_dir: Path, args, names: Sequence[str]
) -> list[Path]:
    """The ``checks_summary`` piece of either family: each table ``names`` of
    every ``checks`` piece read (``completeness``) in one table,
    ``checks/summary/<name>.parquet``, with ``partial``."""
    folder = Path(run_dir) / "checks"
    read, complete = completeness(run_dir, plan, ("checks",), args.allow_partial)
    outputs = []
    for name in names:
        parts = [
            without_labels(pd.read_parquet(folder / p.name / f"{name}.parquet"))
            for p in read
        ]
        parts = [p for p in parts if len(p)] or parts
        path = folder / "summary" / f"{name}.parquet"
        table = pd.concat(parts, ignore_index=True).assign(**complete["columns"])
        write_parquet(path, table, plan)
        provenance(
            plan,
            piece,
            path,
            {
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
            },
        )
        outputs.append(path)
    return outputs


# --- Where the outputs are ----------------------------------------------------------


def cohort_path(run_dir: Path, animal: str, kind: str) -> Path:
    return Path(run_dir) / "cohorts" / f"{safe(animal)}__{kind}.pkl"


def fit_path(run_dir: Path, animal: str, kind: str, model: str, fit_by: str) -> Path:
    return (
        Path(run_dir) / "fits" / f"{safe(animal)}__{kind}__{safe(model)}__{fit_by}.pkl"
    )


def _stage_folder(piece: Piece, tag: str) -> str:
    return f"{piece.stage}__{tag}" if tag else piece.stage


def status_path(run_dir: Path, piece: Piece, tag: str = "") -> Path:
    """A piece's status file; ``tag`` names the settings of a stage that can
    run with several (the held-out comparison's)."""
    return Path(run_dir) / "pieces" / _stage_folder(piece, tag) / f"{piece.name}.json"


def claim_path(run_dir: Path, piece: Piece, tag: str = "") -> Path:
    return Path(run_dir) / "claims" / _stage_folder(piece, tag) / piece.name


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # another user's process
        return True
    return True


def claim_alive(path: Path) -> bool:
    """Whether a claim may still be held: it names another host (which
    cannot be checked from here) or a live process of this host. A claim of
    this host whose process is gone, one that does not name a host and a
    process, and one removed meanwhile are not."""
    try:
        parts = Path(path).read_text().split()
    except FileNotFoundError:  # its piece finished meanwhile
        return False
    if len(parts) != 2 or not parts[1].isdigit():
        return False
    return parts[0] != os.uname().nodename or _process_alive(int(parts[1]))


def clear_claims(
    run_dir: Path, stage: str, tag: str = "", stale_only: bool = False
) -> list[str]:
    """Remove a stage's claims, and return the pieces whose claims were
    removed.

    Parameters
    ----------
    stale_only : bool
        Remove only the claims of processes that are gone: a claim names its
        host and process id; a claim of this host whose process is not alive
        is removed, a claim of another host (which cannot be checked from
        here) or of a live process is kept. False removes every claim: call
        it only when no worker of the stage runs.
    """
    folder = Path(run_dir) / "claims" / (f"{stage}__{tag}" if tag else stage)
    if not folder.exists():
        return []
    removed = []
    for claim in sorted(folder.iterdir()):
        if stale_only and claim_alive(claim):
            continue
        claim.unlink()
        removed.append(claim.name)
    return removed


#: The columns every reading and summary table carries, so that a table
#: copied out of its run folder still says what it is.
LABEL_COLUMNS: tuple[str, ...] = ("response", "run_id")


def write_parquet(path: Path, table: pd.DataFrame, plan: Plan | None = None) -> None:
    """Write a table atomically; with ``plan``, with :data:`LABEL_COLUMNS`."""
    if plan is not None:
        table = table.assign(response=plan.response, run_id=plan.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(path, lambda temporary: table.to_parquet(temporary, index=False))


def without_labels(table: pd.DataFrame) -> pd.DataFrame:
    """A stored table without :data:`LABEL_COLUMNS`, for a function that reads
    a table by its contract."""
    return table.drop(columns=[c for c in LABEL_COLUMNS if c in table])


# --- The input tables ----------------------------------------------------------------


@dataclass
class Tables:
    """The rows' inputs, by session.

    Attributes
    ----------
    stops, events, excluded : dict of (animal, session_date, epoch) to DataFrame
    qvals : pd.DataFrame or None
    experiences_of : callable
        Session key -> its port experiences.
    inputs : dict of str to Path
        The table files read (hashed into the plan).
    source : dict
        What else the rows were read from, for the plan: the session cache's
        record and the register's analyzed epochs with no row of the stop
        table (:data:`WITHOUT_STOP_ROWS`).
    """

    stops: dict
    events: dict
    excluded: dict
    qvals: pd.DataFrame | None
    experiences_of: Callable
    inputs: dict
    source: dict = field(default_factory=dict)

    def session_keys(self) -> list[tuple]:
        """The sessions the tables hold (a plan's sessions are those the epoch
        register analyzes of these)."""
        return list(self.stops)

    def session(self, key: tuple) -> tuple:
        """A session's stops, events, port experiences and excluded time (no
        row where the session has none)."""
        some_events = next(iter(self.events.values()))
        none_excluded = pd.DataFrame(
            {
                **{c: pd.Series(dtype=object) for c in SESSION_COLUMNS},
                "start_time": pd.Series(dtype=float),
                "end_time": pd.Series(dtype=float),
            }
        )
        return (
            self.stops[key],
            self.events.get(key, some_events.iloc[:0]),
            self.experiences_of(key),
            self.excluded.get(key, none_excluded),
        )

    def visits(self, key: tuple) -> pd.DataFrame:
        """A session's visit covariates: those of its in-visit bins with no
        event counted (every analyzed visit, whatever the kind). The content
        series' rows and Figure S5a read them."""
        from continuum_swr_replay.analysis.replay_models.visit_covariates import (
            visit_covariates,
        )

        stops, events, experiences, excluded = self.session(key)
        bins = vr.cohort_rows(
            stops, events.iloc[:0], experiences, kind="SWR", excluded_intervals=excluded
        ).rows
        return visit_covariates(bins, experiences, self.qvals)


def load_tables() -> Tables:
    """The canonical stop, event and qvals tables under the data root, with
    the excluded time of each session and its port experiences from the
    session cache only (no database)."""
    from continuum_swr_replay.analysis.event_definition.analyzed_time import (
        excluded_intervals_by_session,
        read_swr_table,
    )
    from continuum_swr_replay.analysis.event_tables import prepare_data
    from continuum_swr_replay.decoding.identifiers import (
        format_epoch_identifier,
        nwb_file_name,
    )
    from continuum_swr_replay.paths import table_path
    from continuum_swr_replay.tables.io import read_table

    inputs = {
        name: table_path(name) for name in ("stop_table", "event_table", "qvals_table")
    }
    stops = read_swr_table(inputs["stop_table"])
    events = read_swr_table(inputs["event_table"])
    for table in (stops, events):
        for column in SESSION_COLUMNS:
            table[column] = table[column].astype(str)
    keys = list(SESSION_COLUMNS)
    excluded = excluded_intervals_by_session(stops)

    def experiences_of(key):
        return prepare_data.cached_port_experiences(
            format_epoch_identifier(nwb_file_name(key[0], key[1]), key[2], "HPC")
        )

    by_session = dict(tuple(stops.groupby(keys, sort=True, observed=True)))
    epoch_ids = [
        format_epoch_identifier(nwb_file_name(k[0], k[1]), k[2], "HPC")
        for k in by_session
    ]
    return Tables(
        stops=by_session,
        events=dict(tuple(events.groupby(keys, sort=False, observed=True))),
        excluded=dict(tuple(excluded.groupby(keys, sort=False, observed=True))),
        qvals=read_table(inputs["qvals_table"]),
        experiences_of=experiences_of,
        inputs=inputs,
        source={
            "session_cache": prepare_data.session_cache_record(epoch_ids),
            WITHOUT_STOP_ROWS: analyzed_without_rows(by_session),
        },
    )


def input_hashes(plan: Plan) -> dict[str, str]:
    """The input tables' SHA-256 of the plan, by table name (the fits'
    ``table_sha256``)."""
    return {name: record["sha256"] for name, record in plan.inputs.items()}


def check_inputs(plan: Plan, tables: Tables) -> None:
    """Refuse tables that are not the bytes the plan recorded, and a source
    (the session cache's record) that is not the plan's."""
    for name in sorted(set(plan.source) | set(tables.source)):
        if json_ready(tables.source.get(name)) != plan.source.get(name):
            raise ValueError(
                f"the {name} record has changed since the plan was written: a new "
                "plan is a new run"
            )
    for name, path in tables.inputs.items():
        if name not in plan.inputs:
            raise ValueError(f"the plan has no record of the input {name}")
        if sha256_file(path) != plan.inputs[name]["sha256"]:
            raise ValueError(
                f"{name} ({path}) has changed since the plan was written: a new "
                "plan is a new run"
            )


# --- Running pieces -----------------------------------------------------------------

#: This process's device record (:func:`setup_device`).
_DEVICE: dict = {}

#: The piece this process runs now (:func:`run_stage`): its run folder,
#: piece, tag, start and the outputs it has written so far.
_CURRENT: dict = {}


def setup_device(
    device: str, gpu: int | None, mem_fraction: float, workers_per_gpu: int = 1
) -> dict:
    """Put this process's JAX on the CPU or on one GPU, before any fit, and
    check that it is there.

    On the CPU: ``JAX_PLATFORMS`` is set to cpu whatever it was (and JAX's
    ``jax_platforms`` config with it); the process computes on the CPUs it is
    allowed (pin it with ``taskset`` and set ``OMP_NUM_THREADS`` and the others
    to the same count before it starts: ``launch_rate_series.py`` does). On a
    GPU: one card, ``runs.device.configure_jax_gpu`` (the card ``gpu``, or a
    free one; ``XLA_PYTHON_CLIENT_PREALLOCATE`` false and a memory fraction),
    as one of ``workers_per_gpu`` workers that share the card (one claim slot
    each; 1 claims the whole card). The record holds ``workers_per_card`` (1
    on the CPU) and ``allocator`` (``XLA_PYTHON_CLIENT_ALLOCATOR``, or
    ``"default"``).

    Returns
    -------
    dict
        The device record each piece's status and provenance carry, with
        ``backend`` (``jax.default_backend()``) and ``jax_device`` (the device
        JAX computes on).

    Raises
    ------
    SystemExit
        If JAX's backend is not the one asked for.
    """
    import jax

    from continuum_swr_replay.runs.device import configure_jax_gpu

    if device == "cpu":
        os.environ["JAX_PLATFORMS"] = "cpu"
        jax.config.update("jax_platforms", "cpu")
        record = {"jax_backend": "cpu"}
    else:
        os.environ["JAX_PLATFORMS"] = "cuda"
        jax.config.update("jax_platforms", "cuda")
        record = configure_jax_gpu(
            gpu=gpu, mem_fraction=mem_fraction, slots=workers_per_gpu
        )
    backend = jax.default_backend()
    if backend != device:
        raise SystemExit(
            f"--device {device} was asked for, but JAX computes on the {backend!r} "
            "backend"
        )
    record |= {
        "backend": backend,
        "jax_device": str(jax.devices()[0]),
        "cpus": sorted(os.sched_getaffinity(0)),
        "threads": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "host": os.uname().nodename,
        "workers_per_card": workers_per_gpu if device == "gpu" else 1,
        "allocator": os.environ.get("XLA_PYTHON_CLIENT_ALLOCATOR", "default"),
    }
    _DEVICE.clear()
    _DEVICE.update(record)
    return record


def _gpu_peak_bytes() -> int | None:
    if _DEVICE.get("jax_backend") != "gpu":
        return None
    import jax

    stats = jax.devices()[0].memory_stats() or {}
    return stats.get("peak_bytes_in_use")


def _file_record(path: Path) -> dict:
    stat = Path(path).stat()
    return {
        "path": str(path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": sha256_file(path),
    }


def _write_status(record: Mapping) -> None:
    write_json(
        status_path(_CURRENT["run_dir"], _CURRENT["piece"], _CURRENT["tag"]),
        json_ready(record),
        indent=2,
    )


def record_output(path: Path) -> None:
    """Add a file to the outputs of the piece this process runs, in its status
    at once, so that a rerun removes it even if the piece stops later."""
    if not _CURRENT:
        return
    _CURRENT["outputs"].append(_file_record(path))
    _write_status({**_CURRENT["record"], "outputs": _CURRENT["outputs"]})


def provenance(
    plan: Plan, piece: Piece, output: Path, extra: Mapping | None = None
) -> None:
    """The sidecar of one output of a piece: the plan's inputs, the commit,
    the command line, the run, the response, the settings and the device; and
    the output is recorded in the piece's status (:func:`record_output`)."""
    response = plan.parsed_response
    family = FAMILIES[plan.family]
    write_fit_provenance(
        output,
        plan.inputs,
        family.provenance_name,
        list(sys.argv),
        extra=json_ready(
            {
                "run_id": plan.run_id,
                "response": response.text,
                "response_is_real": response.real,
                "simulated": None
                if response.real
                else {
                    "scenario": response.scenario,
                    "seed": response.seed,
                    **dataclasses.asdict(family.scenarios()[response.scenario]),
                    "truth": ", ".join(str(p) for p in family.truth_files(piece)),
                    "drawn_by": family.drawn_by,
                },
                "piece": dataclasses.asdict(piece),
                "settings": plan.settings,
                "settings_id": {
                    fit_by: settings_id(plan.visit_settings(fit_by))
                    for fit_by in plan.fit_bys
                },
                "device": dict(_DEVICE),
                # the stage's (run_stage), read once for all its outputs
                "code": _CURRENT["record"]["code"] if _CURRENT else code_state(),
                **dict(extra or {}),
            }
        ),
    )
    record_output(output)


def _owned_files(output: str) -> list[Path]:
    """An output and the files written beside it under names made from it:
    its provenance sidecar and, for a fit, its records."""
    path = Path(output)
    return [
        path,
        fit_provenance_path(path),
        path.with_name(f"{path.stem}.records.jsonl"),
    ]


def remove_outputs(status: Mapping) -> list[str]:
    """Remove the outputs a piece's status records (each by its name, with the
    files written beside it); returns the files removed."""
    removed = []
    for entry in status.get("outputs", []):
        output = entry if isinstance(entry, str) else entry["path"]
        for path in _owned_files(output):
            if path.exists():
                path.unlink()
                removed.append(str(path))
    return removed


def _status(run_dir: Path, piece: Piece, tag: str = "") -> dict | None:
    path = status_path(run_dir, piece, tag)
    return json.loads(path.read_text()) if path.exists() else None


def finished(
    run_dir: Path, piece: Piece, tag: str = "", before: str | None = None
) -> bool:
    """Whether a piece has the status ``ok`` (with ``before``, an ISO time:
    and finished at or after it, so a piece run again since is finished)."""
    status = _status(run_dir, piece, tag)
    return (
        status is not None
        and status.get("status") == "ok"
        and (before is None or status["finished"] >= before)
    )


class SourceNotReady(RuntimeError):
    """A piece's source piece is not finished, failed, finished after the
    piece started, or its output is not the file its status recorded."""


def require_source(
    run_dir: Path,
    source: Piece,
    path: Path | None = None,
    *,
    tag: str = "",
    started: str | None = None,
) -> dict:
    """Refuse a source piece that a piece reads unless it is ``ok``, finished
    before the reading piece started, and (with ``path``) its output is the
    file its status recorded (the same size and time; the digest is in the
    status).

    Parameters
    ----------
    source : Piece
    path : Path, optional
        The source's output the piece reads.
    started : str, optional
        The reading piece's start (ISO); default the piece this process runs.

    Returns
    -------
    dict
        The source's status.

    Raises
    ------
    SourceNotReady
        With a message that names the source piece.
    """
    name = f"{_stage_folder(source, tag)}/{source.name}"
    status = _status(run_dir, source, tag)
    if status is None:
        raise SourceNotReady(f"the source piece {name} has not run")
    if status.get("status") != "ok":
        raise SourceNotReady(
            f"the source piece {name} is {status.get('status')!r}: "
            f"{status.get('error', '')}"
        )
    started = started or _CURRENT.get("started")
    if started is not None and status["finished"] > started:
        raise SourceNotReady(
            f"the source piece {name} finished at {status['finished']}, after this "
            f"piece started at {started}"
        )
    if path is not None:
        recorded = {
            e["path"]: e for e in status.get("outputs", []) if isinstance(e, dict)
        }
        entry = recorded.get(str(path))
        stat = Path(path).stat() if Path(path).exists() else None
        if (
            entry is None
            or stat is None
            or (stat.st_size, stat.st_mtime_ns) != (entry["bytes"], entry["mtime_ns"])
        ):
            raise SourceNotReady(
                f"{path} is not the file its source piece {name} recorded"
            )
    return status


def planned_sources(
    run_dir: Path, plan: Plan, stages: Sequence[str], tag: str = ""
) -> tuple[list[Piece], list[str]]:
    """The planned pieces of ``stages`` that a summary may read (each
    :func:`require_source`), and the others with why."""
    read, not_read = [], []
    for stage in stages:
        for piece in pieces(plan, stage, tag):
            try:
                require_source(run_dir, piece, tag=tag)
            except SourceNotReady as error:
                not_read.append(str(error))
            else:
                read.append(piece)
    return read, not_read


def completeness(
    run_dir: Path, plan: Plan, stages, allow_partial: bool, tag: str = ""
) -> tuple[list[Piece], dict]:
    """The planned pieces a summary reads, and its completeness: the columns
    ``partial``, ``animals_planned`` and ``animals_read`` (the animals all of
    whose planned pieces are read) that every summary table carries, and
    ``pieces_not_read`` (with why) for its provenance.

    Raises
    ------
    RuntimeError
        If no planned piece is ok, or a planned piece is not ok and
        ``allow_partial`` is False; the message lists every such piece.
    """
    read, not_read = planned_sources(run_dir, plan, stages, tag)
    planned = [p for stage in stages for p in pieces(plan, stage, tag)]
    if not read:
        raise RuntimeError(
            f"no planned piece of the stage {', '.join(stages)} is ok, so there is "
            "nothing to summarize: " + "; ".join(not_read)
        )
    if not_read and not allow_partial:
        raise RuntimeError(
            f"{len(not_read)} planned pieces are not ok (give --allow-partial for a "
            "partial summary): " + "; ".join(not_read)
        )
    columns = {
        "partial": bool(not_read),
        "animals_planned": ",".join(sorted(plan.animals)),
        "animals_read": ",".join(
            sorted(
                {p.animal for p in read if p.animal}
                - {p.animal for p in planned if p.animal and p not in read}
            )
        ),
    }
    return read, {"columns": columns, "pieces_not_read": not_read}


def units_table(fit: object) -> pd.DataFrame:
    """One row per unit of a fit of any family (with ``records``, ``kind``,
    ``model`` and ``settings``): its key, the fit's status and counts, and its
    penalties and edf (JSON)."""
    rows = []
    for record in fit.records:
        rows.append(
            {
                **vr.unit_columns(record),
                "kind": fit.kind,
                "model": fit.model,
                "settings": settings_id(fit.settings),
                "status": record.status,
                "no_fit": record.no_fit,
                "n_rows": record.n_rows,
                "n_units": record.n_units,
                "n_events": float(record.n_events),
                "n_sessions": len(record.sessions),
                "newton_decrement": float(record.newton_decrement),
                "n_iter": record.n_iter,
                "left_out": json.dumps(json_ready(record.left_out)),
                "log_penalty": json.dumps(json_ready(record.log_penalty)),
                "edf": json.dumps(json_ready(record.edf)),
            }
        )
    return pd.DataFrame(rows)


def gathered(run_dir: Path, sources: list[Piece]) -> dict[str, pd.DataFrame]:
    """Every table of the given pieces' readings (the outputs their status
    records), concatenated by name, without the label columns."""
    tables: dict[str, list] = {}
    for source in sources:
        status = require_source(run_dir, source)
        for entry in status["outputs"]:
            path = Path(entry["path"])
            if path.suffix == ".parquet":
                table = without_labels(pd.read_parquet(path))
                tables.setdefault(path.stem, []).append(table)
    return {
        name: pd.concat([p for p in parts if len(p)], ignore_index=True)
        if any(len(p) for p in parts)
        else parts[0]
        for name, parts in tables.items()
    }


def summaries(
    tables: dict[str, pd.DataFrame],
    plan: Plan,
    curve_tables: Iterable[str],
    more: Callable[[str, str, pd.DataFrame, pd.DataFrame], Mapping] | None = None,
) -> tuple[dict, dict]:
    """The readings over units of a run's gathered tables, and the errors by
    name: every table as it is; each curve table (``curve_tables``) over the
    animals at each unit (``<name>__over_animals__<unit>``); the values over
    the animals for each kind and their difference, per model, where a model
    has both event kinds (``values__over_animals__<unit>__<model>``); at the
    day, each curve table's and the values' spread over days; and what
    ``more(name, fit_by, part, table)`` adds (summary name -> a function that
    makes it). A summary that fails is listed in the errors; the others are
    made."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        visit_rate_statistics as vst,
    )

    curve_tables = set(curve_tables)
    out, errors = {}, {}
    draws = {"n_draws": plan.n_draws, "seed": plan.seed}

    def attempt(name, make):
        try:
            out[name] = make()
        except Exception as error:  # listed; the other summaries are made
            errors[name] = f"{type(error).__name__}: {error}"

    for name, table in tables.items():
        out[name] = table
        if not len(table) or "fit_by" not in table:
            continue
        for fit_by, part in table.groupby("fit_by"):
            if name in curve_tables:
                attempt(
                    f"{name}__over_animals__{fit_by}",
                    lambda p=part: vst.curve_over_animals(p, **draws),
                )
            elif name == "values":
                rate = part[part["kind"].isin([KINDS[k] for k in RATE_KINDS])]
                for model, values in rate.groupby("model"):
                    if set(values["kind"]) != {"SWR", "No SWR"}:
                        continue  # the summary is of both kinds and their difference
                    attempt(
                        f"values__over_animals__{fit_by}__{model}",
                        lambda v=values: vst.summarize_estimands(v, **draws),
                    )
            for summary, make in (
                more(name, fit_by, part, table) if more else {}
            ).items():
                attempt(summary, make)
            if fit_by == "day" and (name in curve_tables or name == "values"):
                attempt(
                    f"{name}__spread_over_days",
                    lambda p=part: vst.spread_over_days(p),
                )
    return out, errors


def _claim(run_dir: Path, piece: Piece, tag: str) -> bool:
    path = claim_path(run_dir, piece, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(handle, f"{os.uname().nodename} {os.getpid()}\n".encode())
    os.close(handle)
    return True


#: The seconds a worker waits before it looks again at the pieces a piece
#: depends on that another worker runs (:func:`run_stage`).
DEPENDENCY_POLL_S = 5.0

#: :func:`_dependency`'s answer for a piece still to run or running.
_WAIT = object()


def _dependency(
    run_dir: Path,
    parent: Piece,
    planned: Sequence[Piece],
    queued: Sequence[Piece],
    tag: str,
    before: str | None,
) -> object:
    """Whether a piece can run as to one piece it depends on: None when that
    piece is ok, :data:`_WAIT` while it is still to run in this worker
    (``queued``) or runs in a live worker, else why it cannot (the piece then
    fails with it)."""
    name = f"{_stage_folder(parent, tag)}/{parent.name}"
    if parent not in planned:
        return f"it depends on {name}, which is not planned"
    if finished(run_dir, parent, tag, before):
        return None
    if parent in queued:
        return _WAIT
    claim = claim_path(run_dir, parent, tag)
    if claim_alive(claim):
        return _WAIT
    if finished(run_dir, parent, tag, before):  # finished meanwhile
        return None
    status = _status(run_dir, parent, tag) or {}
    if status.get("status") == "failed":
        return f"it depends on {name}, which failed: {status.get('error', '')}"
    if claim.exists():
        return f"it depends on {name}, whose worker is gone (its claim is stale)"
    return f"it depends on {name}, which has not run"


def _next_piece(
    pending: Sequence[Piece], affinity: Callable | None, last: Piece | None
) -> Piece:
    """The free piece a worker takes next: with an affinity, the first of the
    same key as the piece it ran last; else the first."""
    if affinity is not None and last is not None:
        return next((p for p in pending if affinity(p) == affinity(last)), pending[0])
    return pending[0]


def run_stage(
    run_dir: Path,
    stage: str,
    work: Callable[[Plan, Piece], Sequence[Path]],
    *,
    only: Sequence[str] = (),
    overwrite: bool = False,
    overwrite_before: str | None = None,
    tag: str = "",
    options: Mapping | None = None,
) -> dict[str, int]:
    """Run each piece of a stage that is not finished and that no other
    worker holds; record each piece's status.

    A piece first removes the outputs its last status records
    (:func:`remove_outputs`), so that no output of an earlier run is left to
    be read; its status records each output as it is written, with its size
    and digest (:func:`record_output`), the code (:func:`code_state`), the
    response and the device.

    A piece that depends on others of the stage (:attr:`Family.depends_on`)
    runs only when they are ok: while one is still to run in this worker or
    runs in a live worker (:func:`claim_alive`) it waits (the worker takes
    the other pieces meanwhile, and looks again every
    :data:`DEPENDENCY_POLL_S` seconds when none is left); when one failed,
    is not planned, has not run with no worker holding it, or its worker is
    gone, the piece fails, naming it. With :attr:`Family.affinity`, a worker
    takes next the free piece of the same key as the one it ran last.

    Parameters
    ----------
    run_dir : Path
    stage : str
    work : callable
        (plan, piece) -> the outputs it wrote.
    only : sequence of str
        Piece names to run (empty: every piece).
    overwrite : bool
        Run again the pieces finished before ``overwrite_before`` (default:
        this call's start), once: a piece another worker ran again since is
        finished.
    overwrite_before : str, optional
        An ISO time (UTC); the launcher gives its start, so that the workers
        of one launch run each piece once.
    tag : str
        The settings of a stage that can run with several (its status and
        claims are kept apart by it; a family's own pieces read it).
    options : mapping, optional
        The stage's options that change what a piece stores (the fit stage's
        ``collinearity``), recorded in each piece's status (``options``).

    Returns
    -------
    dict
        The pieces ``ok``, ``failed``, ``skipped`` (finished) and ``held``
        (another worker's), in this call.
    """
    plan = read_plan(run_dir)
    family = FAMILIES[plan.family]
    out = {"ok": 0, "failed": 0, "skipped": 0, "held": 0}
    before = None
    if overwrite:
        before = overwrite_before or datetime.now(UTC).isoformat()
    code = code_state()
    planned = pieces(plan, stage, tag)
    pending = [p for p in planned if not only or p.name in only]
    waiting, last, progressed = [], None, False
    while pending:
        piece = _next_piece(pending, family.affinity, last)
        pending.remove(piece)
        if finished(run_dir, piece, tag, before):
            out["skipped"] += 1
        else:
            blocked = None
            for parent in family.depends_on(plan, piece, tag):
                blocked = _dependency(
                    run_dir, parent, planned, pending + waiting, tag, before
                )
                if blocked is not None:
                    break
            if blocked is _WAIT:
                waiting.append(piece)
            elif not _claim(run_dir, piece, tag):
                out["held"] += 1
            elif finished(run_dir, piece, tag, before):  # finished while we claimed it
                claim_path(run_dir, piece, tag).unlink(missing_ok=True)
                out["skipped"] += 1
            else:
                run = (
                    work
                    if blocked is None
                    else partial(_refuse, f"the piece {piece.name} {blocked}")
                )
                out[_run_piece(run_dir, plan, piece, run, tag, code, options)] += 1
                last, progressed = piece, True
        if not pending and waiting:
            if not progressed:
                time.sleep(DEPENDENCY_POLL_S)
            pending, waiting, progressed = waiting, [], False
    print(f"[{stage}] {out}", flush=True)
    return out


def _refuse(message: str, plan: Plan, piece: Piece) -> None:
    raise SourceNotReady(message)


def _run_piece(
    run_dir: Path,
    plan: Plan,
    piece: Piece,
    work: Callable[[Plan, Piece], Sequence[Path]],
    tag: str,
    code: Mapping,
    options: Mapping | None,
) -> str:
    """Run one claimed piece and record its status; returns ``"ok"`` or
    ``"failed"``."""
    stage = piece.stage
    old = _status(run_dir, piece, tag) or {}
    removed = remove_outputs(old)
    started = datetime.now(UTC).isoformat()
    clock = time.perf_counter()
    record = {
        "piece": dataclasses.asdict(piece),
        "name": piece.name,
        "tag": tag,
        "status": "running",
        "started": started,
        "removed_before_start": removed,
        "code": code,
        "commit": code["commit"],
        "response": plan.response,
        "options": dict(options or {}),
    }
    _CURRENT.clear()
    _CURRENT.update(
        run_dir=run_dir,
        piece=piece,
        tag=tag,
        started=started,
        outputs=[],
        record=record,
    )
    _write_status({**record, "outputs": []})
    try:
        print(f"[{stage}] {piece.name} ...", flush=True)
        work(plan, piece)
        record |= {"status": "ok"}
    except Exception as error:  # a failed piece is recorded; the others run
        record |= {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        print(f"[{stage}] {piece.name} FAILED: {record['error']}", flush=True)
    finally:
        record |= {
            "outputs": _CURRENT["outputs"],
            "finished": datetime.now(UTC).isoformat(),
            "seconds": time.perf_counter() - clock,
            "process_max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            / 1e6,
            "gpu_peak_bytes": _gpu_peak_bytes(),
            "device": dict(_DEVICE),
        }
        _write_status(record)
        _CURRENT.clear()
        claim_path(run_dir, piece, tag).unlink(missing_ok=True)
    return record["status"]


def manifest(run_dir: Path) -> dict:
    """What ran: per stage (and per settings of a tagged stage), the pieces
    planned, ``ok``, ``failed`` and not run, each failed piece's error and the
    seconds of the pieces run; the distinct code states of the pieces
    (``code``: the plan's first); written to ``manifest.json``."""
    plan = read_plan(run_dir)
    folders = {stage: (stage, "") for stage in FAMILIES[plan.family].stages}
    for folder in sorted((Path(run_dir) / "pieces").glob("*__*")):
        stage, tag = folder.name.split("__", 1)
        folders[folder.name] = (stage, tag)
        read_tag_models(run_dir, tag)
    stages, codes = {}, []
    for name, (stage, tag) in folders.items():
        status = {p.name: _status(run_dir, p, tag) for p in pieces(plan, stage, tag)}
        for s in status.values():
            if s and s.get("code") and s["code"] not in codes:
                codes.append(s["code"])
        failed = {
            n: s.get("error", "")
            for n, s in status.items()
            if s and s["status"] != "ok"
        }
        stages[name] = {
            "planned": len(status),
            "ok": sum(1 for s in status.values() if s and s["status"] == "ok"),
            "failed": len(failed),
            "not_run": sum(1 for s in status.values() if s is None),
            "errors": failed,
            "seconds": sum(s.get("seconds", 0.0) for s in status.values() if s),
        }
    record = {
        "run_id": plan.run_id,
        "response": plan.response,
        "plan_code": plan.code,
        "code": codes,
        "written_at": datetime.now(UTC).isoformat(),
        "sessions": {
            "planned": sum(len(keys) for keys in plan.sessions.values()),
            "not_analyzed": {r: len(k) for r, k in plan.not_analyzed.items()},
        },
        "stages": stages,
    }
    write_json(Path(run_dir) / "manifest.json", json_ready(record), indent=2)
    return record


def heldout_tag(
    n_folds: int,
    block_visits: int | None,
    penalties: str,
    models: Sequence[str] | None,
    family: str = "rate",
) -> str:
    """The name of a held-out comparison's settings (its folder and its
    status): the folds, the block, the penalties, and a digest of the models
    in sorted order (the default models when None: every model a gain of the
    family reads, :attr:`Family.compared_models`)."""
    names = sorted(models or _compared_names(family))
    block = "part" if block_visits is None else block_visits
    tag = f"folds{n_folds}_block{block}_{penalties}_models{_digest(names)}"
    _TAG_MODELS[tag] = names
    return tag


#: The models of each held-out settings tag made in this process
#: (:func:`heldout_tag`) or read from a run (:func:`read_tag_models`).
_TAG_MODELS: dict[str, list[str]] = {}


def _compared_names(family: str) -> list[str]:
    return [spec.name for spec in FAMILIES[family].hook("compared_models")()]


def _digest(names: Sequence[str]) -> str:
    return hashlib.sha256(" ".join(names).encode()).hexdigest()[:8]


def tag_models(family: str, tag: str) -> list[str]:
    """The models a held-out settings tag names, in the order of the
    family's compared models: those :func:`heldout_tag` was given in this
    process or :func:`read_tag_models` read; with no tag, or a tag of the
    default models, every compared model.

    Raises
    ------
    ValueError
        If the tag names other models that are not known here.
    """
    compared = _compared_names(family)
    if tag in _TAG_MODELS:
        names = set(_TAG_MODELS[tag])
        return [m for m in compared if m in names]
    if not tag or tag.endswith(f"_models{_digest(sorted(compared))}"):
        return compared
    raise ValueError(
        f"the models of the held-out settings {tag!r} are not known: compute the "
        "tag with heldout_tag, or read the run's record (read_tag_models)"
    )


def tag_penalties(tag: str) -> str:
    """The folds' penalties a held-out settings tag names (:func:`heldout_tag`);
    the default (``HeldoutSettings.penalties``) with no tag."""
    return tag.split("_")[2] if tag else sc.HeldoutSettings.penalties


def tag_folds(tag: str) -> int:
    """The folds a held-out settings tag names (:func:`heldout_tag`);
    ``series_comparison.N_FOLDS`` with no tag."""
    return int(tag.split("_", 1)[0].removeprefix("folds")) if tag else sc.N_FOLDS


def _tag_models_path(run_dir: Path, tag: str) -> Path:
    return Path(run_dir) / "heldout" / tag / "models.json"


def write_tag_models(run_dir: Path, tag: str, models: Sequence[str]) -> None:
    """Record the models of a held-out settings tag in the run
    (``heldout/<tag>/models.json``), for a later process that reads only
    the tag (:func:`read_tag_models`)."""
    path = _tag_models_path(run_dir, tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, sorted(models), indent=2)


def read_tag_models(run_dir: Path, tag: str) -> None:
    """Make the models of a run's held-out settings tag known
    (:func:`tag_models`) from its record (:func:`write_tag_models`), when it
    has one."""
    path = _tag_models_path(run_dir, tag)
    if tag and tag not in _TAG_MODELS and path.exists():
        _TAG_MODELS[tag] = json.loads(path.read_text())


# --- The plan command and the run's administration -------------------------------


def plan_parser(family: str = "rate") -> argparse.ArgumentParser:
    """The options of ``plan`` for a family's run (:data:`FAMILIES`)."""
    spec = FAMILIES[family]
    parser = argparse.ArgumentParser(description=f"Plan a run of the {family} series.")
    parser.add_argument("command", choices=["plan"])
    parser.add_argument("--run-id", type=parse_run_id, required=True)
    parser.add_argument(
        "--response",
        type=partial(Response.parse, scenarios=spec.scenarios()),
        required=True,
        help=f"'simulated:<scenario>:<seed>' ({spec.response_help}; a scenario of "
        f"{list(spec.scenarios())}) or 'real'.",
    )
    parser.add_argument(ALLOW_REAL, action="store_true")
    parser.add_argument("--animals", nargs="*", default=None, help="Default: all.")
    parser.add_argument(
        "--max-sessions-per-animal",
        type=int,
        default=None,
        help="Smoke runs: this many sessions of each animal, spread over its days.",
    )
    parser.add_argument(
        "--kinds", nargs="+", choices=list(spec.kinds), default=list(spec.kinds)
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(spec.plan_models()),
        help=f"Models of the family's table (default: all, {list(spec.plan_models())}).",
    )
    parser.add_argument(
        "--fit-by", nargs="+", choices=list(FIT_BYS), default=list(FIT_BYS)
    )
    defaults = vr.VisitRateSettings()
    for name in spec.settings:
        parser.add_argument(
            f"--{name.replace('_', '-')}", type=float, default=getattr(defaults, name)
        )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Bands and bootstrap (default: a simulated response's seed, so that "
        "each data set's bands have their own draws; else 0).",
    )
    parser.add_argument("--n-draws", type=int, default=2000, help="Bootstrap draws.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Default: the family's root under the data root "
        f"(paths.{family}_series_root()).",
    )
    return parser


def make_plan(
    argv: Sequence[str],
    family: str = "rate",
    load: Callable[[], object] | None = None,
) -> Path:
    """Write a run's plan; returns the run folder.

    Parameters
    ----------
    argv : sequence of str
    family : str
        The series (``_rate_series_run.FAMILIES``).
    load : callable, optional
        () -> the family's input tables (with ``session_keys()``, ``inputs``
        and ``source``); default ``_rate_series_run.load_tables``.
    """
    args = plan_parser(family).parse_args(argv)
    require_response_allowed(args.response, args.allow_real_response)
    table = FAMILIES[family].plan_models()
    unknown = sorted(set(args.models) - set(table))
    if unknown:
        raise SystemExit(f"models not in the {family} series' table: {unknown}")
    code = code_state()
    if code["dirty"]:
        if args.response.real:
            raise SystemExit(
                "a plan of the real response needs a clean tree: the tree is dirty "
                "(changed files, or untracked files under src/ or scripts/)"
            )
        print("warning: the tree is dirty; the plan records it", file=sys.stderr)
    tables = (load or load_tables)()
    keys, not_analyzed = analyzed_sessions(tables.session_keys())
    if args.max_sessions_per_animal is not None:
        keys = spread_sessions(keys, args.max_sessions_per_animal)
    animals = sorted({k[0] for k in keys})
    if args.animals is not None:
        missing = sorted(set(args.animals) - set(animals))
        if missing:
            raise SystemExit(f"animals with no session in the tables: {missing}")
        animals = sorted(args.animals)
    plan = Plan(
        run_id=args.run_id,
        response=args.response.text,
        sessions={a: [list(k) for k in keys if k[0] == a] for a in animals},
        not_analyzed={
            reason: [k for k in left if k[0] in animals]
            for reason, left in not_analyzed.items()
            if any(k[0] in animals for k in left)
        },
        kinds=list(args.kinds),
        models=list(args.models),
        fit_bys=[f for f in FIT_BYS if f in args.fit_by],
        settings={name: getattr(args, name) for name in FAMILIES[family].settings},
        seed=args.seed
        if args.seed is not None
        else (args.response.seed if args.response.simulated else 0),
        n_draws=args.n_draws,
        inputs=record_inputs(tables.inputs),
        source=tables.source,
        commit=code["commit"],
        code=code,
        created_at=datetime.now(UTC).isoformat(),
        family=family,
        model_terms={m: list(table[m].terms) for m in args.models}
        if FAMILIES[family].pins_model_terms
        else {},
    )
    run_dir = run_folder(args.run_id, args.response, args.output_root, family)
    write_plan(run_dir, plan)
    n_pieces = {stage: len(pieces(plan, stage)) for stage in FAMILIES[family].stages}
    n_left = {reason: len(left) for reason, left in plan.not_analyzed.items()}
    print(
        f"run folder: {run_dir}\nsessions: "
        f"{sum(len(k) for k in plan.sessions.values())} planned, "
        f"{sum(n_left.values())} left out ("
        + ", ".join(f"{reason}: {n}" for reason, n in sorted(n_left.items()))
        + ") as the epoch register does not analyze them"
        f"\npieces per stage: {n_pieces}",
        flush=True,
    )
    for key, record in sorted(plan.source.items()):
        if key.startswith(WITHOUT_ROWS):
            print(
                f"{key}: {record['n']} epochs the register analyzes have no row "
                f"there ({', '.join(record['sessions']) or 'none'})",
                flush=True,
            )
    return run_dir


def run_admin(argv: Sequence[str]) -> bool:
    """Run ``manifest`` or ``clear-claims`` (of a run of any family); False
    for any other command."""
    if argv and argv[0] in ("manifest", "clear-claims"):
        parser = argparse.ArgumentParser()
        parser.add_argument("command")
        parser.add_argument("--run-dir", type=Path, required=True)
        parser.add_argument("--stage", choices=list(STAGES))
        parser.add_argument("--tag", default="", help="A held-out stage's settings.")
        parser.add_argument(
            "--stale-only",
            action="store_true",
            help="clear-claims: remove only claims of this host whose process is gone.",
        )
        args = parser.parse_args(argv)
        if args.command == "manifest":
            record = manifest(args.run_dir)
            print(f"code of the pieces: {record['code']} (plan: {record['plan_code']})")
            for stage, counts in record["stages"].items():
                print(
                    f"{stage}: {counts['ok']} ok, {counts['failed']} failed, "
                    f"{counts['not_run']} not run of {counts['planned']}"
                )
        else:
            removed = clear_claims(
                args.run_dir, args.stage, args.tag, stale_only=args.stale_only
            )
            print(f"claims removed: {removed}")
        return True
    return False


# --- The command line every stage shares ----------------------------------------------


def stage_parser(description: str, stages: Sequence[str]) -> argparse.ArgumentParser:
    """The options of a command that runs the pieces of one stage."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("stage", choices=list(stages))
    parser.add_argument("--run-dir", type=Path, required=True, help="The run folder.")
    parser.add_argument(
        "--piece", nargs="*", default=[], help="Run only these pieces (by name)."
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Run finished pieces again (once)."
    )
    parser.add_argument(
        "--overwrite-before",
        default=None,
        help="With --overwrite: rerun the pieces finished before this ISO time "
        "(the launcher's start); default this command's start.",
    )
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument(
        "--gpu",
        type=int,
        default=None,
        help="With --device gpu: the card (nvidia-smi index); default a free card.",
    )
    parser.add_argument(
        "--mem-fraction",
        type=float,
        default=0.5,
        help="With --device gpu: the share of the card JAX may take.",
    )
    parser.add_argument(
        "--workers-per-gpu",
        type=int,
        default=1,
        help="With --device gpu: the workers that share the card (one claim slot "
        "each; launch_rate_series.py sets it).",
    )
    parser.add_argument(
        ALLOW_REAL,
        action="store_true",
        help="Allow a run whose response is the real event starts.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="A summary stage: summarize the pieces that are ok when some planned "
        "piece is not (the tables and provenance say partial).",
    )
    return parser


def _block(text: str) -> int | None:
    return None if text == "none" else int(text)


def add_heldout_arguments(parser: argparse.ArgumentParser) -> None:
    """The held-out comparison's settings (``series_comparison``)."""
    parser.add_argument("--n-folds", type=int, default=sc.N_FOLDS)
    parser.add_argument(
        "--block-visits",
        type=_block,
        default=sc.BLOCK_VISITS,
        help="Visits per block of the folds (default 5); 'none': one part per fold.",
    )
    parser.add_argument(
        "--penalties",
        choices=list(sc.PENALTIES),
        default=sc.HeldoutSettings.penalties,
        help="The folds' penalties (default reml: chosen again in each fold).",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Held-out models (default: every model a gain reads).",
    )


def heldout_settings(
    args: argparse.Namespace, family: str
) -> tuple[sc.HeldoutSettings, list[str], str]:
    """The held-out settings, the models, and the tag that names them, for a
    family's run (``--models`` must name models a gain of the family
    reads)."""
    settings = sc.HeldoutSettings(
        n_folds=args.n_folds, block_visits=args.block_visits, penalties=args.penalties
    )
    compared = [spec.name for spec in FAMILIES[family].hook("compared_models")()]
    models = list(args.models or compared)
    unknown = sorted(set(models) - set(compared))
    if unknown:
        raise SystemExit(f"models that no gain reads: {unknown}")
    tag = heldout_tag(
        settings.n_folds, settings.block_visits, settings.penalties, args.models, family
    )
    return settings, models, tag


def heldout_full_fit_pieces(
    plan: Plan, animal: str, kind: str, tag: str = ""
) -> list[Piece]:
    """The ``heldout`` pieces of one animal and kind that each make a
    compared model's full-data animal fit (:func:`heldout_full_fit_piece`):
    under ``"held"`` penalties, one per model of the settings
    (:func:`tag_models`) that the plan does not hold (a model not planned,
    or a plan without the animal unit; the drop-one and the group's models);
    under ``"reml"`` none (a fold's fit reads no full-data fit,
    ``series_comparison.fold_fit``)."""
    if tag_penalties(tag) == "reml":
        return []
    return [
        Piece("heldout", animal, kind, name, "animal")
        for name in tag_models(plan.family, tag)
        if not _plan_holds(plan, name)
    ]


def _plan_holds(plan: Plan, model: str) -> bool:
    """Whether the run's ``fit`` stage stores the model's animal fit."""
    return model in plan.models and "animal" in plan.fit_bys


def heldout_full_fit_path(run_dir: Path, tag: str, piece: Piece) -> Path:
    """Where a full-fit piece stores its fit: ``heldout/<settings>/full_fits/
    <animal>__<kind>__<model>.pkl``."""
    name = f"{safe(piece.animal)}__{piece.kind}__{safe(piece.model)}.pkl"
    return Path(run_dir) / "heldout" / tag / "full_fits" / name


def heldout_full_fit_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """A full-fit piece of the ``heldout`` stage: the model's full-data
    animal fit on the stored cohort (``HeldoutFamily.fit_full``, the plan's
    animal settings), stored by the family (:attr:`Family.save_fit`) at
    :func:`heldout_full_fit_path`."""
    family = FAMILIES[plan.family]
    harness = family.hook("heldout")()
    settings, models, tag = heldout_settings(args, plan.family)
    path = cohort_path(run_dir, piece.animal, piece.kind)
    require_source(run_dir, Piece("cohort", piece.animal), path)
    cohort = pd.read_pickle(path)["cohort"]
    clock = time.perf_counter()
    fit = harness.fit_full(
        cohort,
        harness.resolve(piece.model),
        KINDS[piece.kind],
        plan.visit_settings("animal"),
        table_sha256=input_hashes(plan),
    )
    seconds = time.perf_counter() - clock
    out = heldout_full_fit_path(run_dir, tag, piece)
    out.parent.mkdir(parents=True, exist_ok=True)
    family.save_fit(fit, out)
    provenance(
        plan,
        piece,
        out,
        {
            "fit_by": "animal",
            "fit_seconds": seconds,
            **family.hook("fit_record")(fit),
            "heldout": settings.record(),
            "cohort": str(path),
        },
    )
    return [out]


def heldout_full_fits(
    plan: Plan, run_dir: Path, piece: Piece, models: Sequence[str], tag: str
) -> dict:
    """Each model's full-data animal fit for a fold piece, by name: the run's
    stored fit for a model the plan holds (its ``fit`` piece), else the fit
    of its full-fit piece of the stage (:func:`heldout_full_fit_pieces`);
    each source must be ok and unchanged (``require_source``)."""
    family = FAMILIES[plan.family]
    out = {}
    for name in models:
        if _plan_holds(plan, name):
            source = Piece("fit", piece.animal, piece.kind, name)
            path, source_tag = (
                fit_path(run_dir, piece.animal, piece.kind, name, "animal"),
                "",
            )
        else:
            source = Piece("heldout", piece.animal, piece.kind, name, "animal")
            path, source_tag = heldout_full_fit_path(run_dir, tag, source), tag
        require_source(run_dir, source, path, tag=source_tag)
        out[name] = family.load_fit(path)
    return out


def heldout_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``heldout`` piece of either family: a full-fit piece (a model,
    :func:`heldout_full_fit_piece`), or one animal's, kind's, unit's and
    fold's held-out scores (``series_comparison.heldout_fold_scores`` on the
    family's part; under ``"held"`` from the stored full-data fits, under
    ``"reml"`` from none), ``heldout/<settings>/<piece>.parquet``."""
    if piece.model is not None:
        return heldout_full_fit_piece(plan, piece, run_dir, args)
    harness = FAMILIES[plan.family].hook("heldout")()
    settings, models, tag = heldout_settings(args, plan.family)
    path = cohort_path(run_dir, piece.animal, piece.kind)
    require_source(run_dir, Piece("cohort", piece.animal), path)
    cohort = pd.read_pickle(path)["cohort"]
    scores = sc.heldout_fold_scores(
        cohort,
        family=harness,
        models=[harness.resolve(m) for m in models],
        kind=KINDS[piece.kind],
        settings=plan.visit_settings(piece.fit_by),
        heldout=settings,
        full_fits=None
        if settings.penalties == "reml"
        else heldout_full_fits(plan, run_dir, piece, models, tag),
        fold=piece.fold,
    )
    path = Path(run_dir) / "heldout" / tag / f"{piece.name}.parquet"
    write_parquet(path, scores, plan)
    refused = sc.refused_fold_fits(scores)
    if refused:
        print(
            f"{piece.name}: training fits refused (model -> fold -> units): {refused}"
        )
    provenance(
        plan,
        piece,
        path,
        {
            "heldout": settings.record(),
            "models": models,
            "fold_fits_refused": refused,
        },
    )
    return [path]


def heldout_units_read(
    run_dir: Path, plan: Plan, read: Sequence[Piece], tag: str, allow_partial: bool
) -> tuple[pd.DataFrame, dict]:
    """The scores of each (animal, kind, unit) of the ``heldout`` stage that
    enters the summary whole, and the units left out with why.

    A unit enters with every one of its fold pieces or not at all: one with a
    fold piece not read (``read``, from ``completeness``) is left out, with
    its missing fold pieces. With ``allow_partial``, a unit in which every
    training fit of a model was refused
    (``series_comparison.refuse_models_never_fitted``) is left out too, with
    the check's message; without it, the check refuses every unit's scores
    at once.

    Returns
    -------
    scores : pd.DataFrame
        The units' fold pieces' scores, in the order of the pieces.
    left_out : dict
        Unit piece name (``<animal>__<kind>__<unit>``) ->
        ``{"missing_fold_pieces": [...]}`` or ``{"reason": message}``.

    Raises
    ------
    RuntimeError
        If no fold piece was read, or no unit has every fold piece read (or,
        with ``allow_partial``, is left), naming the settings folder.
    ValueError
        Without ``allow_partial``, if a model was never fitted in a unit.
    """
    folder = Path(run_dir) / "heldout" / tag
    units: dict[Piece, list[Piece]] = {}
    for p in pieces(plan, "heldout", tag):
        if p.fold is not None:
            units.setdefault(dataclasses.replace(p, fold=None), []).append(p)
    parts, left_out = {}, {}
    for unit, folds in units.items():
        missing = [p.name for p in folds if p not in read]
        if missing:
            left_out[unit.name] = {"missing_fold_pieces": missing}
            continue
        parts[unit] = pd.concat(
            [
                without_labels(pd.read_parquet(folder / f"{p.name}.parquet"))
                for p in folds
            ],
            ignore_index=True,
        )
    if not any(p.fold is not None for p in read):
        raise RuntimeError(
            "no fold piece of the heldout stage was read, so there is nothing to "
            f"summarize (settings folder {folder})"
        )
    if not parts:
        raise RuntimeError(
            "no unit of the heldout stage has every fold piece read (settings "
            f"folder {folder}): " + json.dumps(left_out)
        )
    if not allow_partial:
        sc.refuse_models_never_fitted(pd.concat(parts.values(), ignore_index=True))
    else:
        for unit, part in list(parts.items()):
            try:
                sc.refuse_models_never_fitted(part)
            except ValueError as error:
                left_out[unit.name] = {"reason": str(error)}
                del parts[unit]
        if not parts:
            raise RuntimeError(
                f"no unit of the heldout stage is left to summarize (settings "
                f"folder {folder}): " + json.dumps(left_out)
            )
    return pd.concat(parts.values(), ignore_index=True), left_out


def heldout_summary_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``heldout_summary`` piece of either family: the scores of each
    (animal, kind, unit) whose fold pieces were all read, the others left out
    whole (:func:`heldout_units_read`, after ``completeness``, which counts
    the full-fit pieces too), the gains of the family's comparisons whose two
    models were scored, their summary over animals and their spread over
    days: ``heldout/<settings>/summary/``; the units left out, with why, in
    the provenance (``units_left_out``)."""
    harness = FAMILIES[plan.family].hook("heldout")()
    settings, models, tag = heldout_settings(args, plan.family)
    folder = Path(run_dir) / "heldout" / tag
    read, complete = completeness(run_dir, plan, ("heldout",), args.allow_partial, tag)
    scores, left_out = heldout_units_read(run_dir, plan, read, tag, args.allow_partial)
    if left_out:
        kept = set(scores["animal"])
        animals = complete["columns"]["animals_read"].split(",")
        complete["columns"] |= {
            "partial": True,
            "animals_read": ",".join(a for a in animals if a in kept),
        }
    present = set(scores["model"])
    comparisons = [c for c in harness.comparisons if {c.model, c.against} <= present]
    gains = sc.heldout_gains(scores, comparisons, harness.columns)
    tables = {
        "scores": scores,
        "gains": gains,
        "gain_summary": sc.gain_summary(
            gains, harness.columns, n_draws=plan.n_draws, seed=plan.seed
        ),
    }
    day = gains[gains["fit_by"] == "day"]
    if len(day):
        tables["day_spread"] = sc.day_spread(day)
    outputs = []
    for name, table in tables.items():
        path = folder / "summary" / f"{name}.parquet"
        write_parquet(path, table.assign(**complete["columns"]), plan)
        provenance(
            plan,
            piece,
            path,
            {
                "heldout": settings.record(),
                "models": models,
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
                "units_left_out": left_out,
            },
        )
        outputs.append(path)
    return outputs


def require_planned_models(plan: Plan) -> None:
    """Refuse a plan of a family that pins its models' terms
    (``Family.pins_model_terms``) whose models are not the table's now: a
    model the table no longer has, a model whose terms changed since the plan
    was written, or a plan written before the terms were recorded. A new plan
    is a new run.

    Raises
    ------
    SystemExit
        Naming the models and what changed.
    """
    spec = FAMILIES[plan.family]
    if not spec.pins_model_terms:
        return
    table = spec.models()
    unknown = sorted(set(plan.models) - set(table))
    if unknown:
        raise SystemExit(
            f"the plan names models the {plan.family} series no longer has: "
            f"{unknown}; plan a new run"
        )
    if not plan.model_terms:
        raise SystemExit(
            f"the plan of this {plan.family} run records no model terms, so its "
            "models cannot be checked against the table now; plan a new run"
        )
    changed = sorted(
        m
        for m in plan.models
        if list(plan.model_terms.get(m, [])) != list(table[m].terms)
    )
    if changed:
        raise SystemExit(
            f"the terms of the planned models {changed} differ from the "
            f"{plan.family} series' table now; plan a new run"
        )


def start_stage(args: argparse.Namespace, family: str) -> Plan:
    """Read the plan, refuse a run of another family than the calling
    script's (``family``) and the real response without the flag, and set
    the device: the first steps of every stage command.

    Raises
    ------
    SystemExit
        For a run of another family, or the real response without the flag.
    """
    plan = read_plan(args.run_dir, family)
    if plan.family != family:
        raise SystemExit(
            f"{args.run_dir} is a run of the {plan.family} series, not of the "
            f"{family} series"
        )
    require_response_allowed(plan.parsed_response, args.allow_real_response)
    require_planned_models(plan)
    require_code(plan, code_state(), getattr(args, "stage", None))
    setup_device(args.device, args.gpu, args.mem_fraction, args.workers_per_gpu)
    return plan


# --- The stages every family shares ---------------------------------------------------

#: The fit stage's ``--collinearity`` choices.
COLLINEARITY = ("measure", "skip")


def require_collinearity_allowed(plan: Plan, collinearity: str) -> None:
    """Refuse an unknown ``--collinearity``, and ``skip`` for the real
    response: the paper's fits keep the collinearity record.

    Raises
    ------
    SystemExit
    """
    if collinearity not in COLLINEARITY:
        raise SystemExit(f"--collinearity must be one of {COLLINEARITY}")
    if collinearity == "skip" and plan.parsed_response.real:
        raise SystemExit(
            "--collinearity skip is for synthetic responses: the fits of the real "
            "response keep the collinearity record"
        )


def fit_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``fit`` piece of any family: one animal's, kind's and model's fits
    at each unit of the run, the animal's first (a day's fit holds the
    penalties of the animal fit, ``animal_fit``), each made by the family
    (:attr:`Family.fit`) from the stored cohort and stored by it
    (:attr:`Family.save_fit`) at :func:`fit_path`; ``args.collinearity``
    "skip": the records' collinearity is not measured (refused for the real
    response)."""
    family = FAMILIES[plan.family]
    fit_one, save_fit, record = (
        family.hook(name) for name in ("fit", "save_fit", "fit_record")
    )
    require_collinearity_allowed(plan, args.collinearity)
    path = cohort_path(run_dir, piece.animal, piece.kind)
    require_source(run_dir, Piece("cohort", piece.animal), path)
    cohort = read_cohort(run_dir, piece.animal, piece.kind)["cohort"]
    animal_fit, outputs = None, []
    for fit_by in plan.fit_bys:
        clock = time.perf_counter()
        fit = fit_one(
            cohort,
            piece,
            plan.visit_settings(fit_by),
            input_hashes(plan),
            animal_fit if fit_by != "animal" else None,
            args.collinearity == "measure",
        )
        seconds = time.perf_counter() - clock
        out = fit_path(run_dir, piece.animal, piece.kind, piece.model, fit_by)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_fit(fit, out)
        provenance(
            plan,
            piece,
            out,
            {
                "fit_by": fit_by,
                "fit_seconds": seconds,
                **record(fit),
                "collinearity": args.collinearity,
                "cohort": str(path),
            },
        )
        outputs.append(out)
        if fit_by == "animal":
            animal_fit = fit
    return outputs


def _stored_fit_and_cohort(plan: Plan, piece: Piece, run_dir: Path) -> tuple:
    """A piece's stored fit (:attr:`Family.load_fit`) and the stored cohort
    rows of its kind, each from a source piece that is ok and unchanged."""
    fit_file = fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    rows = cohort_path(run_dir, piece.animal, piece.kind)
    require_source(
        run_dir, Piece("fit", piece.animal, piece.kind, piece.model), fit_file
    )
    require_source(run_dir, Piece("cohort", piece.animal), rows)
    fit = FAMILIES[plan.family].load_fit(fit_file)
    return fit, pd.read_pickle(rows)["cohort"]


def write_tables(
    plan: Plan, piece: Piece, folder: Path, tables: Mapping[str, pd.DataFrame]
) -> list[Path]:
    """Write each table of a piece, ``<folder>/<name>.parquet``, with its
    provenance; returns the files."""
    outputs = []
    for name, table in tables.items():
        path = Path(folder) / f"{name}.parquet"
        write_parquet(path, table, plan)
        provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def read_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``read`` piece of any family: the unit tables of one stored fit
    (:attr:`Family.reading_tables`, with the cohort rows it was made from),
    ``readings/<piece>/<table>.parquet``."""
    reading_tables = FAMILIES[plan.family].hook("reading_tables")
    fit, cohort = _stored_fit_and_cohort(plan, piece, run_dir)
    tables = reading_tables(fit, plan.seed, cohort)
    return write_tables(plan, piece, Path(run_dir) / "readings" / piece.name, tables)


def write_summaries(
    plan: Plan,
    piece: Piece,
    folder: Path,
    made: Mapping[str, pd.DataFrame],
    errors: Mapping[str, str],
    complete: Mapping,
) -> list[Path]:
    """Write a summary piece's tables, each with its completeness columns and
    provenance (``completeness``), and ``errors.json``; returns the tables'
    files.

    Raises
    ------
    RuntimeError
        After writing, if a summary failed (``errors``).
    """
    folder = Path(folder)
    outputs = []
    for name, table in made.items():
        path = folder / f"{name}.parquet"
        write_parquet(path, table.assign(**complete["columns"]), plan)
        provenance(
            plan,
            piece,
            path,
            {
                "partial": complete["columns"]["partial"],
                "pieces_not_read": complete["pieces_not_read"],
            },
        )
        outputs.append(path)
    write_json(folder / "errors.json", errors, indent=2)
    record_output(folder / "errors.json")
    if errors:
        raise RuntimeError(f"{len(errors)} summaries failed: {sorted(errors)}")
    return outputs


def summarize_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``summarize`` piece of any family: every planned ``read`` and
    ``rates`` piece read (``completeness``), summarized by the family
    (:attr:`Family.summaries`), in ``summaries/``."""
    summarize = FAMILIES[plan.family].hook("summaries")
    read, complete = completeness(run_dir, plan, ("read", "rates"), args.allow_partial)
    made, errors = summarize(gathered(run_dir, read), plan)
    folder = Path(run_dir) / "summaries"
    return write_summaries(plan, piece, folder, made, errors, complete)


def checks_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``checks`` piece of any family: the checks of one stored fit on
    the stored cohort rows of its kind (:attr:`Family.checks`), one table per
    name of :attr:`Family.check_tables`, ``checks/<piece>/<table>.parquet``."""
    family = FAMILIES[plan.family]
    check, names = family.hook("checks"), family.hook("check_tables")()
    checks = check(*_stored_fit_and_cohort(plan, piece, run_dir))
    tables = {name: getattr(checks, name) for name in names}
    return write_tables(plan, piece, Path(run_dir) / "checks" / piece.name, tables)


def checks_summary_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``checks_summary`` piece of any family (:func:`summarize_checks`
    on :attr:`Family.check_tables`)."""
    names = FAMILIES[plan.family].hook("check_tables")()
    return summarize_checks(plan, piece, run_dir, args, names)


#: The stage functions every family shares, by stage: each (plan, piece,
#: run folder, the command's options) -> the outputs.
SHARED_WORK: dict[str, Callable[..., list[Path]]] = {
    "fit": fit_piece,
    "read": read_piece,
    "summarize": summarize_piece,
    "heldout": heldout_piece,
    "heldout_summary": heldout_summary_piece,
    "checks": checks_piece,
    "checks_summary": checks_summary_piece,
}


def command_parser(description: str, stages: Sequence[str]) -> argparse.ArgumentParser:
    """The options of a stage script's command (:func:`stage_parser`), with
    ``--collinearity`` when it runs ``fit`` and the held-out settings when it
    runs a held-out stage (:func:`add_heldout_arguments`); the launcher reads
    a held-out stage's settings with it too."""
    parser = stage_parser(description, stages)
    if "fit" in stages:
        parser.add_argument(
            "--collinearity",
            choices=COLLINEARITY,
            default="measure",
            help="fit: 'skip' leaves the records' collinearity out (synthetic "
            "responses only; each term's entry says it was not computed).",
        )
    if any(stage.startswith("heldout") for stage in stages):
        add_heldout_arguments(parser)
    return parser


def stage_main(
    argv: Sequence[str] | None,
    family: str,
    stages: Sequence[str],
    own: Mapping[str, Callable[..., list[Path]]] | None = None,
    *,
    description: str,
    make_plan: Callable[[Sequence[str]], Path] | None = None,
) -> None:
    """The command of a family's stage script: with ``make_plan``, also the
    ``plan``, ``manifest`` and ``clear-claims`` commands; else the pieces of
    one of ``stages`` (:func:`run_stage`), each by the family's own function
    of the stage (``own``) or the shared one (:data:`SHARED_WORK`), called
    as (plan, piece, run folder, options). It reads the plan and refuses a
    run of another family (:func:`start_stage`), refuses a ``fit`` with
    ``--collinearity skip`` for the real response before any piece, and
    ends with exit status 1 when a piece failed."""
    argv = sys.argv[1:] if argv is None else list(argv)
    if make_plan is not None:
        if argv and argv[0] == "plan":
            make_plan(argv)
            return
        if run_admin(argv):
            return
    args = command_parser(description, stages).parse_args(argv)
    tag = ""
    if args.stage.startswith("heldout"):
        _, models, tag = heldout_settings(args, family)
    plan = start_stage(args, family)
    if tag:
        write_tag_models(args.run_dir, tag, models)
    options = {}
    if args.stage == "fit":
        require_collinearity_allowed(plan, args.collinearity)
        options = {"collinearity": args.collinearity}
    work = {**SHARED_WORK, **(own or {})}[args.stage]
    counts = run_stage(
        args.run_dir,
        args.stage,
        lambda plan, piece: work(plan, piece, args.run_dir, args),
        only=args.piece,
        overwrite=args.overwrite,
        overwrite_before=args.overwrite_before,
        tag=tag,
        options=options,
    )
    exit_on_failure(counts)


def exit_on_failure(counts: Mapping[str, int]) -> None:
    """End a stage command with exit status 1 when a piece failed, so that a
    driver stops before the next stage."""
    if counts["failed"]:
        raise SystemExit(1)


__all__ = [
    "ALLOW_REAL",
    "COLLINEARITY",
    "DEPENDENCY_POLL_S",
    "FAMILIES",
    "FIT_BYS",
    "Family",
    "KINDS",
    "LABEL_COLUMNS",
    "Piece",
    "Plan",
    "RATE_KINDS",
    "Response",
    "SHARED_WORK",
    "STAGES",
    "SourceNotReady",
    "Tables",
    "WITHOUT_ROWS",
    "WITHOUT_STOP_ROWS",
    "add_heldout_arguments",
    "analyzed_sessions",
    "analyzed_without_rows",
    "animal_truth",
    "check_inputs",
    "checks_piece",
    "checks_summary_piece",
    "claim_alive",
    "clear_claims",
    "code_state",
    "cohort_path",
    "command_parser",
    "completeness",
    "content_fit",
    "content_fit_family",
    "design_cohort",
    "exit_on_failure",
    "finished",
    "fit_path",
    "fit_piece",
    "fit_statuses",
    "gathered",
    "heldout_full_fit_path",
    "heldout_full_fit_piece",
    "heldout_full_fit_pieces",
    "heldout_full_fits",
    "heldout_parents",
    "heldout_piece",
    "heldout_settings",
    "heldout_summary_piece",
    "heldout_tag",
    "heldout_units_read",
    "input_hashes",
    "lazy",
    "load_content_fit",
    "load_tables",
    "make_plan",
    "manifest",
    "models_of",
    "no_dependency",
    "pieces",
    "plan_parser",
    "planned_sources",
    "provenance",
    "rate_fit",
    "read_cohort",
    "read_piece",
    "read_plan",
    "read_tag_models",
    "record_output",
    "register_analyzed_keys",
    "remove_outputs",
    "require_code",
    "STAGES_OF_STORED_OUTPUTS",
    "require_collinearity_allowed",
    "require_response_allowed",
    "require_source",
    "run_admin",
    "run_folder",
    "run_stage",
    "safe",
    "save_content_fit",
    "setup_device",
    "simulated_cohort",
    "stage_main",
    "stage_parser",
    "stage_scripts",
    "start_stage",
    "status_path",
    "summaries",
    "summarize_checks",
    "summarize_piece",
    "tag_folds",
    "tag_penalties",
    "tag_models",
    "truth_path",
    "units_table",
    "without_labels",
    "write_parquet",
    "write_pickle",
    "write_plan",
    "write_summaries",
    "write_tables",
    "write_tag_models",
]
