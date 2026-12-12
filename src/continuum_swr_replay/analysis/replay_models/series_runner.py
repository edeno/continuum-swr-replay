"""The runner of the model series (rate, content and mPFC): the plan of a
run, the families, and the stages every family shares. Each family's scripts
(``scripts/replay_models/<family>/{fit,read,assess}_<family>_series.py``)
call it: a plan names its family (:data:`FAMILIES`), which sets its stages,
its models, its simulated scenarios and its root; everything else is the same
code. The bookkeeping that needs no model (the pieces, their claims and
status, the loop that runs a stage's pieces, the device, the stage command's
options) is ``runs.series_pieces``.

A run is one folder under the family's root (``paths.rate_series_root()``
and the others), named ``<run id>__response-<response>``: ``response-real``
for the real event starts, ``response-simulated-<scenario>-<seed>`` for
events drawn from a planted scenario (:class:`Response`). ``run.json``
(:class:`Plan`) fixes everything the pieces share: the response, the animals
and their sessions, the kinds, the models, the units of the fit, the settings
of the series and the input tables' hashes. Every piece reads its settings
from there, so the pieces of one run cannot differ.

The work is cut into pieces (``series_pieces.Piece``), each one stage of one
animal, kind, model or unit of the fit (:func:`pieces`). A piece writes its
outputs, each with a ``.provenance.json`` sidecar (``runs.fit_provenance``),
and then its status, ``pieces/<stage>/<piece>.json`` (``ok`` or ``failed``
with the error, its time, the process's peak memory and the device). A piece
with the status ``ok`` is skipped unless asked to run again
(``--overwrite``); a failed piece runs again. A worker takes a piece by
making its claim file (``claims/<stage>/<piece>``, made only if absent), so
many workers can run one stage at once; a worker never stops at a failed
piece.

THE RESPONSE. With ``simulated:<scenario>:<seed>`` the events of both kinds
are drawn forward in time on the real visits from a planted truth
(``rate.simulation``), and the cohort step makes the rows from the drawn
events (``rate.simulation.simulated_cohort``): every count, lag, exposure
and duration of a simulated run is of the drawn events; only the design (the
visits, their bins before any event, the covariates) is real. The truth is
stored beside the data set (``truth/<animal>.parquet``). The response
``real`` is refused unless the caller says so twice
(:func:`require_response_allowed`).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.event_definition import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_definition.cohort_selection import (
    table_staleness,
)
from continuum_swr_replay.analysis.replay_models import series_comparison as sc
from continuum_swr_replay.analysis.replay_models import series_io
from continuum_swr_replay.analysis.replay_models.series_form import (
    SETTING_TYPES,
    BaseSeriesModel,
    VisitRateSettings,
)
from continuum_swr_replay.analysis.replay_models.series_readings import settings_id
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    SUMMARIES,
    VERIFIED_FITS,
    stored_fit_files,
)
from continuum_swr_replay.analysis.replay_models.visit_design import (
    KIND_GIVEN_AN_EVENT,
)
from continuum_swr_replay.runs.cli import add_run_id_argument
from continuum_swr_replay.runs.fit_provenance import (
    record_inputs,
    write_fit_provenance,
)
from continuum_swr_replay.runs.io import json_ready, sha256_file, write_json
from continuum_swr_replay.runs.series_pieces import (
    ALLOW_REAL,
    FIT_HEADER,
    STAGES,
    STAGES_OF_STORED_OUTPUTS,
    WITHOUT_ROWS,
    Piece,
    SourceNotReady,
    analyzed_sessions,
    clear_claims,
    code_state,
    cohort_path,
    current_piece,
    device_record,
    exit_on_failure,
    fit_path,
    piece_status,
    plan_path,
    record_output,
    require_source,
    run_pieces,
    safe,
    setup_device,
    spread_sessions,
    stage_parser,
    without_labels,
    without_times,
)
from continuum_swr_replay.tables.io import write_parquet_atomically

# --- The response ----------------------------------------------------------------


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
        The scenario of a simulated response (``rate.simulation.SCENARIOS``);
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
            rate series' (``rate.simulation.SCENARIOS``).

        Raises
        ------
        argparse.ArgumentTypeError
            For any other text, or a scenario not in ``scenarios``.
        """
        scenarios = FAMILIES["rate"].scenarios() if scenarios is None else scenarios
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


# --- The kinds, models and units ------------------------------------------------------

#: The kinds of the runner, by their name on the command line and in file
#: names: the two rates and the kind given an event.
KINDS: dict[str, str] = {"swr": "SWR", "no_swr": "No SWR", "kind": KIND_GIVEN_AN_EVENT}


#: The kinds whose rows are bins (the rate models).
RATE_KINDS: tuple[str, ...] = ("swr", "no_swr")


#: The units of the fit, in the order a run fits them: a day holds the
#: penalties of its animal's fit of the same run.
FIT_BYS: tuple[str, ...] = ("animal", "day")


#: The units a run fits by default: the animal only (the lead's decision of
#: 2026-12-11). A fit by day is run with ``--fit-by animal day``; days are to be
#: shrunk toward the animal once the models are settled.
DEFAULT_FIT_BYS: tuple[str, ...] = ("animal",)


def models_of(kind: str, family: str = "rate") -> Mapping[str, BaseSeriesModel]:
    """The table of models of a kind of a family (:attr:`Family.kind_models`)."""
    return FAMILIES[family].kind_models(kind)


@dataclass(frozen=True)
class Family:
    """What sets one series' runs apart; every other part of the runner is
    shared.

    The shared stage functions (:func:`fit_piece`, :func:`read_piece`,
    :func:`summarize_piece`, :func:`checks_piece`, :func:`checks_summary_piece`,
    :func:`heldout_piece`, :func:`heldout_summary_piece`) read what differs
    from here; a family's own stages (``cohort``, ``rates``) are its scripts'.
    A fit is opaque to the runner: one stored fit per piece and unit
    (:func:`fit_path`, its header file), made by ``fit``, written by
    ``save_fit`` and read back by ``load_fit`` with the cohort rows it was
    made from; a cohort is written by the family's cohort stage
    (:func:`write_cohort`) and read back by ``read_cohort``
    (:func:`read_cohort`). Neither is a pickle for the rate and content
    series (``series_io``).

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
    load_fit : callable or None
        (path, cohort) -> a stored fit of the ``fit`` stage as a read takes
        it, each unit's design built again on ``cohort`` (the stored cohort's
        ``cohort``) and its terms checked, no matrix of the rows (the read
        stage); every family's takes the cohort. None: no shared stage reads
        a fit.
    load_checked_fit : callable or None
        (path, cohort) -> as ``load_fit``, each unit's design fully checked
        (``stored_designs.checked_designs``: the support, the columns left
        out and the column sums too): the checks and held-out stages read
        with it, and :func:`verify_fits` (every family), which gives ``memo=``
        (``series_io.load_fit``), one per animal and kind, so that a day fit's
        animal fit is not checked again.
    read_cohort : callable or None
        path -> the stored cohort of a kind, as the cohort stage's dict
        (:func:`read_cohort`); None for a family whose stages read their own.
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
    save_fit : callable or None
        (fit, path, cohort) -> store it with the visit rules of ``cohort``,
        the stored cohort rows it was made from (the folder exists; a day
        fit's animal fit is stored first); the files it writes beside
        ``path`` are named from it (``runs.series_pieces.remove_outputs``).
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
    load_fit: Callable[..., object] | None = None
    load_checked_fit: Callable[..., object] | None = None
    read_cohort: Callable[[Path], dict] | None = None
    plan_script: str = "fit_rate_series.py"
    pieces: Callable[[Plan, str, str], list[Piece]] | None = None
    scripts: dict[str, str] = field(default_factory=dict)
    compared_models: Callable[[], Sequence] | None = None
    fit: Callable[..., object] | None = None
    fit_record: Callable[[object], Mapping] | None = None
    save_fit: Callable[[object, Path, object], object] | None = None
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


def stage_scripts(series: str) -> dict[str, str]:
    """A family's stage -> script table of the runner's three scripts:
    ``scripts/replay_models/<series>/{fit,read,assess}_<series>_series.py``."""
    by_script = {
        "fit": ("cohort", "fit"),
        "read": ("read", "plain", "rates", "summarize"),
        "assess": ("heldout", "heldout_summary", "checks", "checks_summary"),
    }
    return {
        stage: f"scripts/replay_models/{series}/{verb}_{series}_series.py"
        for verb, stages in by_script.items()
        for stage in stages
    }


def fit_statuses(fit: object) -> dict:
    """What the provenance of a stored rate or content fit adds: each unit's
    status (:attr:`Family.fit_record`)."""
    return {"statuses": [r.status for r in fit.records]}


#: The stages of both series' runs, in order.
SERIES_STAGES = (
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


#: The families a run can be of, by the plan's ``family``. Each family
#: registers itself from its own module: the rate series from
#: ``rate/family.py``, the content series from
#: ``content/family.py``, the mPFC series from
#: ``mpfc/family.py``; the ``families`` subpackage imports the
#: three.
FAMILIES: dict[str, Family] = {}


# --- The plan -------------------------------------------------------------------------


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
        :attr:`Family.plan_models`, for the rate ``rate.models.ALL_MODELS``; a
        kind's pieces are those of its table, :func:`models_of`) and the units
        (:data:`FIT_BYS`).
    settings : dict
        The fields of ``series_form.VisitRateSettings`` but ``fit_by`` and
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
    rules : dict
        The record of the rules of the run (``analysis_rules.analysis_rules``
        of its settings); a plan without it was written before the rules were
        recorded, and its run is not continued (:func:`check_inputs`).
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
    rules: dict = field(default_factory=dict)

    @property
    def animals(self) -> list[str]:
        return list(self.sessions)

    @property
    def parsed_response(self) -> Response:
        return Response.parse(self.response, FAMILIES[self.family].scenarios())

    def visit_settings(self, fit_by: str) -> VisitRateSettings:
        """The series' settings of this run at a unit of the fit."""
        return VisitRateSettings(fit_by=fit_by, **self.settings)

    def session_keys(self, animal: str) -> list[tuple[str, str, str]]:
        return [tuple(key) for key in self.sessions[animal]]


def plan_settings(args: argparse.Namespace, names: Sequence[str]) -> dict:
    """A plan's settings from its command line: each of the family's
    settings."""
    return {name: getattr(args, name) for name in names}


def run_folder(
    run_id: str, response: Response, root: Path | None = None, family: str = "rate"
) -> Path:
    """A run's folder: ``<root>/<run id>__response-<response label>``; the
    family's root (:attr:`Family.root`) by default."""
    root = FAMILIES[family].root() if root is None else Path(root)
    return root / f"{run_id}__response-{response.label}"


def write_plan(run_dir: Path, plan: Plan) -> None:
    """Write ``run.json``; an existing plan must be the same (a run's plan is
    never changed: a new plan is a new run)."""
    path = plan_path(run_dir)
    record = json_ready(dataclasses.asdict(plan))
    if path.exists():
        old = json_ready(dataclasses.asdict(Plan(**json.loads(path.read_text()))))
        if without_times(old) != without_times(record):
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


# --- The code a run runs --------------------------------------------------------------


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


# --- The pieces -----------------------------------------------------------------------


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
    made = {}
    for name in names:
        parts = [
            without_labels(pd.read_parquet(folder / p.name / f"{name}.parquet"))
            for p in read
        ]
        parts = [p for p in parts if len(p)] or parts
        made[name] = pd.concat(parts, ignore_index=True)
    return write_summaries(plan, piece, folder / "summary", made, None, complete)


# --- Where the outputs are ------------------------------------------------------------


def write_parquet(path: Path, table: pd.DataFrame, plan: Plan | None = None) -> None:
    """Write a table atomically; with ``plan``, with :data:`LABEL_COLUMNS`."""
    if plan is not None:
        table = table.assign(response=plan.response, run_id=plan.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomically(table, path)


# --- The input tables -----------------------------------------------------------------


def input_hashes(plan: Plan) -> dict[str, str]:
    """The input tables' SHA-256 of the plan, by table name (the fits'
    ``table_sha256``)."""
    return {name: record["sha256"] for name, record in plan.inputs.items()}


#: The input tables that keep the record of the rules they were built under
#: (``cohort_selection.stamp_table_rules``, by
#: ``table_runner.publish_replay_tables``).
VISIT_STAMPED_INPUTS = ("stop_table", "event_table", "event_arm_table")


def check_inputs(plan: Plan, tables: object, sources: bool = True) -> None:
    """Refuse a plan without its record of the rules or with other rules than
    its run's now (``analysis_rules.rules_staleness`` in CONTINUE mode: a run
    is continued only under its own rules; a pinned analysis-only intervals
    run made under other rules than the code's included), tables that are not
    the bytes the plan recorded, tables of :data:`VISIT_STAMPED_INPUTS` whose
    record of the rules is not the code's (``cohort_selection.table_staleness``;
    a run is made from tables of the code's rules, and the cohort stage and
    every later stage check their inputs here), and, unless ``sources`` is
    False, a source (the session cache's record and the rules of the visits
    the tables read) that is not the plan's. A stage that only reads the
    tables checks their bytes: the session cache's record holds its
    checkout's path."""
    if not plan.rules:
        raise ValueError(
            "the plan (run.json) was written before the rules were recorded: "
            "its run is not continued; a new plan is a new run"
        )
    if (
        note := analysis_rules.rules_staleness(
            plan.rules,
            "the plan (run.json)",
            run_settings=plan.settings,
            advice="a run is not continued under other rules than its own; a new "
            "plan is a new run",
        )
    ) is not None:
        raise ValueError(note)
    for name in sorted(set(plan.source) | set(tables.source)) if sources else ():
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
    stale = [
        note
        for name, path in tables.inputs.items()
        if name in VISIT_STAMPED_INPUTS
        and (note := table_staleness(Path(path))) is not None
    ]
    if stale:
        raise ValueError(
            f"the input tables are not of the code's settings: {'; '.join(stale)}"
        )


# --- Running pieces -------------------------------------------------------------------


def provenance(
    plan: Plan, piece: Piece, output: Path, extra: Mapping | None = None
) -> None:
    """The sidecar of one output of a piece: the plan's inputs, the commit,
    the command line, the run, the response, the settings and the device; and
    the output is recorded in the piece's status (:func:`record_output`)."""
    response = plan.parsed_response
    family = FAMILIES[plan.family]
    current = current_piece()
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
                "device": device_record(),
                # the stage's (series_pieces.run_pieces), read once for all its outputs
                "code": current["record"]["code"] if current else code_state(),
                **dict(extra or {}),
            }
        ),
    )
    record_output(output)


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
    """Run each piece of a stage of the run ``run_dir`` that is not finished
    and that no other worker holds (``series_pieces.run_pieces``, with the
    family's :attr:`Family.depends_on` and :attr:`Family.affinity`).

    Parameters
    ----------
    run_dir : Path
    stage : str
    work : callable
        (plan, piece) -> the outputs it wrote.
    only, overwrite, overwrite_before, tag, options
        As ``series_pieces.run_pieces``.

    Returns
    -------
    dict
        The pieces ``ok``, ``failed``, ``skipped`` (finished) and ``held``
        (another worker's), in this call.
    """
    plan = read_plan(run_dir)
    family = FAMILIES[plan.family]
    out = run_pieces(
        run_dir,
        plan,
        pieces(plan, stage, tag),
        work,
        depends_on=family.depends_on,
        affinity=family.affinity,
        code=code_state(),
        only=only,
        overwrite=overwrite,
        overwrite_before=overwrite_before,
        tag=tag,
        options=options,
    )
    print(f"[{stage}] {out}", flush=True)
    return out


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
        status = {
            p.name: piece_status(run_dir, p, tag) for p in pieces(plan, stage, tag)
        }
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


# --- The plan command and the run's administration ------------------------------------


def plan_parser(family: str = "rate") -> argparse.ArgumentParser:
    """The options of ``plan`` for a family's run (:data:`FAMILIES`)."""
    spec = FAMILIES[family]
    parser = argparse.ArgumentParser(description=f"Plan a run of the {family} series.")
    parser.add_argument("command", choices=["plan"])
    add_run_id_argument(parser, required=True)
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
        "--fit-by",
        nargs="+",
        choices=list(FIT_BYS),
        default=list(DEFAULT_FIT_BYS),
        help=f"Units of the fit (default: {list(DEFAULT_FIT_BYS)}; add day for day fits).",
    )
    defaults = VisitRateSettings()
    for name in spec.settings:
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            type=SETTING_TYPES.get(name, float),
            default=getattr(defaults, name),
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
    family: str,
    load: Callable[[], object],
) -> Path:
    """Write a run's plan; returns the run folder.

    Parameters
    ----------
    argv : sequence of str
    family : str
        The series (:data:`FAMILIES`).
    load : callable
        () -> the family's input tables (with ``session_keys()``, ``inputs``
        and ``source``): for the rate series ``visit_tables.load_tables``.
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
    tables = load()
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
        settings=(settings := plan_settings(args, FAMILIES[family].settings)),
        rules=analysis_rules.analysis_rules(settings),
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
    compared = _compared_names(family)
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
    <animal>__<kind>__<model>.fit.json`` (its header file)."""
    name = f"{safe(piece.animal)}__{piece.kind}__{safe(piece.model)}{FIT_HEADER}"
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
    cohort = read_cohort(plan, run_dir, piece.animal, piece.kind)["cohort"]
    series_io.require_current_rules(cohort, path, plan.settings)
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
    family.hook("save_fit")(fit, out, cohort)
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
    plan: Plan,
    run_dir: Path,
    piece: Piece,
    models: Sequence[str],
    tag: str,
    cohort: Mapping,
) -> dict:
    """Each model's full-data animal fit for a fold piece, by name: the run's
    stored fit for a model the plan holds (its ``fit`` piece), else the fit
    of its full-fit piece of the stage (:func:`heldout_full_fit_pieces`);
    each source must be ok and unchanged (``require_source``), and each is
    read with the piece's cohort rows (``cohort``) and fully checked
    (:attr:`Family.load_checked_fit`): the fold fits build the matrix of the
    rows anyway."""
    load_checked = FAMILIES[plan.family].hook("load_checked_fit")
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
        out[name] = load_checked(path, cohort)
    return out


def heldout_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``heldout`` piece of either family: a full-fit piece (a model,
    :func:`heldout_full_fit_piece`), or one animal's, kind's, unit's and
    fold's held-out scores (``series_comparison.heldout_fold_scores`` on the
    family's part; under ``"held"`` from the stored full-data fits, under
    ``"reml"`` from none), ``heldout/<settings>/<piece>.parquet``. A cohort
    made under other rules than the run's is refused
    (``series_io.require_current_rules``)."""
    if piece.model is not None:
        return heldout_full_fit_piece(plan, piece, run_dir, args)
    harness = FAMILIES[plan.family].hook("heldout")()
    settings, models, tag = heldout_settings(args, plan.family)
    path = cohort_path(run_dir, piece.animal, piece.kind)
    require_source(run_dir, Piece("cohort", piece.animal), path)
    cohort = read_cohort(plan, run_dir, piece.animal, piece.kind)["cohort"]
    series_io.require_current_rules(cohort, path, plan.settings)
    scores = sc.heldout_fold_scores(
        cohort,
        family=harness,
        models=[harness.resolve(m) for m in models],
        kind=KINDS[piece.kind],
        settings=plan.visit_settings(piece.fit_by),
        heldout=settings,
        full_fits=None
        if settings.penalties == "reml"
        else heldout_full_fits(plan, run_dir, piece, models, tag, cohort),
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
    extra = {"heldout": settings.record(), "models": models, "units_left_out": left_out}
    return write_summaries(
        plan, piece, folder / "summary", tables, None, complete, extra
    )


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
    response). A cohort made under other visit rules than the code's is
    refused (``series_io.require_current_rules``), and each fit's header
    records its cohort's rules. A day fit's stored header names its animal fit's file
    (``series_io.save_fit``): in a plan without the animal unit, the animal
    fit the day fit made is stored too, at its path, before it."""
    family = FAMILIES[plan.family]
    fit_one, save_fit, record = (
        family.hook(name) for name in ("fit", "save_fit", "fit_record")
    )
    require_collinearity_allowed(plan, args.collinearity)
    path = cohort_path(run_dir, piece.animal, piece.kind)
    require_source(run_dir, Piece("cohort", piece.animal), path)
    cohort = read_cohort(plan, run_dir, piece.animal, piece.kind)["cohort"]
    # a run is fitted only under its own rules
    series_io.require_current_rules(cohort, path, plan.settings)
    animal_fit, outputs = None, []

    def stored(fit, fit_by: str, seconds: float) -> None:
        out = fit_path(run_dir, piece.animal, piece.kind, piece.model, fit_by)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_fit(fit, out, cohort)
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
        if fit_by != "animal" and animal_fit is None and fit.animal_fit is not None:
            # the animal fit the day fit made, which its header names
            stored(fit.animal_fit, "animal", seconds)
            animal_fit = fit.animal_fit
        stored(fit, fit_by, seconds)
        if fit_by == "animal":
            animal_fit = fit
    return outputs


def _stored_fit_and_cohort(plan: Plan, piece: Piece, run_dir: Path) -> tuple:
    """A piece's stored fit as a read takes it (:attr:`Family.load_fit`: its
    designs' terms checked, no matrix of the rows) and the stored cohort rows
    of its kind, each from a source piece that is ok and unchanged."""
    return _fit_and_cohort(plan, piece, run_dir, "load_fit")


def _checked_fit_and_cohort(plan: Plan, piece: Piece, run_dir: Path) -> tuple:
    """As :func:`_stored_fit_and_cohort`, the fit fully checked
    (:attr:`Family.load_checked_fit`), for a stage that builds the matrix of
    the rows anyway (the checks)."""
    return _fit_and_cohort(plan, piece, run_dir, "load_checked_fit")


def _fit_and_cohort(plan: Plan, piece: Piece, run_dir: Path, loader: str) -> tuple:
    fit_file = fit_path(run_dir, piece.animal, piece.kind, piece.model, piece.fit_by)
    rows = cohort_path(run_dir, piece.animal, piece.kind)
    require_source(
        run_dir, Piece("fit", piece.animal, piece.kind, piece.model), fit_file
    )
    require_source(run_dir, Piece("cohort", piece.animal), rows)
    cohort = read_cohort(plan, run_dir, piece.animal, piece.kind)["cohort"]
    return FAMILIES[plan.family].hook(loader)(fit_file, cohort), cohort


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


def write_cohort(
    plan: Plan,
    piece: Piece,
    run_dir: Path,
    kind: str,
    write: Callable[[Path, dict], object],
    extra: Mapping,
) -> Path:
    """Store a cohort piece's cohort of one kind at :func:`cohort_path` (its
    header file) by the family's writer, ``write(path, rules)``
    (``rate.io.save_cohort``, ``content.family.save_content_cohort``; the
    record of the run's rules, ``analysis_rules.analysis_rules`` of the
    plan's settings), with its provenance (``extra``); returns the header
    file."""
    path = cohort_path(run_dir, piece.animal, kind)
    write(path, analysis_rules.analysis_rules(plan.settings))
    provenance(plan, piece, path, extra)
    return path


#: The stored cohort last read (:func:`read_cohort`), kept for the next piece.
_COHORT: dict = {}


def read_cohort(plan: Plan, run_dir: Path, animal: str, kind: str) -> dict:
    """An animal's stored cohort of a kind (the cohort stage's dict, read by
    the family's :attr:`Family.read_cohort`), kept for the next piece; a file
    written again is read again."""
    path = cohort_path(run_dir, animal, kind)
    key = (path, path.stat().st_mtime_ns)
    if _COHORT.get("key") != key:
        _COHORT.clear()
        _COHORT.update(key=key, value=FAMILIES[plan.family].hook("read_cohort")(path))
    return _COHORT["value"]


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
    errors: Mapping[str, str] | None,
    complete: Mapping,
    extra: Mapping | None = None,
) -> list[Path]:
    """Write a summary piece's tables, each with its completeness columns and
    provenance (``completeness``, and ``extra``), and, with ``errors`` (None
    for a piece that makes no summary that may fail), ``errors.json``;
    returns the tables' files.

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
                **dict(extra or {}),
            },
        )
        outputs.append(path)
    if errors is None:
        return outputs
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
    folder = Path(run_dir) / SUMMARIES
    return write_summaries(plan, piece, folder, made, errors, complete)


def checks_piece(plan: Plan, piece: Piece, run_dir: Path, args) -> list[Path]:
    """The ``checks`` piece of any family: the checks of one stored fit on
    the stored cohort rows of its kind (:attr:`Family.checks`), one table per
    name of :attr:`Family.check_tables`, ``checks/<piece>/<table>.parquet``."""
    family = FAMILIES[plan.family]
    check, names = family.hook("checks"), family.hook("check_tables")()
    checks = check(*_checked_fit_and_cohort(plan, piece, run_dir))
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


# --- The verify step -------------------------------------------------------------------
# The record (VERIFIED_FITS) and the stored fits (stored_fit_files) are
# series_run_reader's: its reader of the record cannot import this module.


def verify_fits(run_dir: Path, family: str | None = None) -> dict:
    """Fully check every stored fit of a run (:attr:`Family.load_checked_fit`,
    with the run's stored cohort of the fit's animal and kind) and record,
    per fit, that it passed: the verify step of a finished run (the lead's
    decision of 2026-12-07, B: a read checks only what needs no matrix of
    the rows).

    Parameters
    ----------
    run_dir : Path
        The run folder (or a trial folder in its layout).
    family : str, optional
        The family; the plan's (``run.json``) when None.

    Returns
    -------
    dict
        What :data:`VERIFIED_FITS` holds: ``family``, ``code``
        (``code_state``), ``verified_at``, ``fits`` (each fit's path in the
        run -> ``sha256`` of its header, ``passed``, ``error`` (empty when
        passed) and ``seconds``), ``n_fits``, ``n_passed`` and
        ``all_passed``.
    """
    run_dir = Path(run_dir)
    family = family or read_plan(run_dir).family
    hooks = FAMILIES[family]
    load, read = hooks.hook("load_checked_fit"), hooks.hook("read_cohort")
    cohorts: dict[tuple[str, str], object] = {}
    memo: dict = {}  # the fits checked with the cohorts kept
    fits = {}
    for path in stored_fit_files(run_dir):
        animal, kind = path.name.split("__")[:2]
        clock = time.perf_counter()
        error = ""
        try:
            if (animal, kind) not in cohorts:
                cohorts.clear()  # one animal's cohorts kept at a time
                memo.clear()
                cohorts[animal, kind] = read(cohort_path(run_dir, animal, kind))
            cohort = cohorts[animal, kind]["cohort"]
            load(path, cohort, memo=memo)
        except (ValueError, FileNotFoundError) as failed:
            # RebuiltDesignMismatch is a ValueError
            error = f"{type(failed).__name__}: {failed}"
        fits[str(path.relative_to(run_dir))] = {
            "sha256": sha256_file(path),
            "passed": not error,
            "error": error,
            "seconds": time.perf_counter() - clock,
        }
    n_passed = sum(entry["passed"] for entry in fits.values())
    record = {
        "family": family,
        "code": code_state(),
        "verified_at": datetime.now(UTC).isoformat(),
        "fits": fits,
        "n_fits": len(fits),
        "n_passed": n_passed,
        "all_passed": n_passed == len(fits),
    }
    write_json(run_dir / VERIFIED_FITS, json_ready(record), indent=1)
    return record
