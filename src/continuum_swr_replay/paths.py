"""Output locations and the canonical table-name registry.

One place spells where the pipeline's outputs live, so moving an output
(staging, a backup, a renamed directory) is a change here rather than a hunt
through every reader and writer. Every location is under the processed-data
root, :func:`processed_data_dir`, and is resolved when called: the root is
``$CSR_PROCESSED_DATA_DIR`` when set, else the checkout's ``Processed-Data/``.
That environment variable is the one place a run (or a test) moves every data
root, its child processes included. No library module, and no supported
script's function or default, binds a root at import.

The canonical tables are named once, by :data:`CANONICAL_TABLES`; their
basenames (:data:`CANONICAL_TABLE_BASENAMES`), ``tables.io.SWR_SOURCE_TABLES``
and the covariate registry's row keys follow from it. :func:`table_path` turns
a name and a root into the file, and refuses a name outside the registry.

The stored outputs the events summary and the figures read are
:class:`EventsInputs` (:func:`default_inputs`).

The pinned runs, which stored run of each analysis is the canonical one, are
in :mod:`continuum_swr_replay.pinned_runs`; the functions here that turn a pin
into a folder read it there when called.

The repository's own files (the summaries, the macros, the manuscript, the
figures) are found from :func:`repository_root`, also when called: the package
may be installed without the repository (a wheel), so nothing here derives a
path from the package's own file at import.

The upper-case names this module once bound at import (``REPLAY_CONTENT_DIR``
and the rest of :data:`_LEGACY_ROOTS`) still resolve, through the module's
``__getattr__``, for notebooks and exploratory scripts; library code and
supported scripts call the functions.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from continuum_swr_replay import pinned_runs

__all__ = [
    "REPOSITORY_ROOT_ENV",
    "PROJECT_NAME",
    "RepositoryNotFoundError",
    "repository_root",
    "summary_dir",
    "reported_values_tex",
    "manuscript_path",
    "figure_dir",
    "PROCESSED_DATA_DIR_ENV",
    "HDF5_WITHOUT_LOCKING",
    "BRAIN_STATE_REFERENCE_DIR",
    "EVENT_GAMMA_DIR",
    "RIPPLE_CLASS_STRUCTURE_DIR",
    "NONLOCAL_BY_SIGNAL_DIR",
    "STATE_BY_SIGNAL_DIR",
    "EXAMPLE_SESSION_DIR",
    "EVENT_GAMMA_TRIGGER_WINDOWS_DIR",
    "EVENT_TRIGGER_WINDOWS_DIR",
    "NONLOCAL_PROBABILITY_DIR",
    "EVENT_RULE_SWEEP_DIR",
    "EVENT_START_REST_THETA_DIR",
    "EVENT_SPEED_DIR",
    "CONTENT_ALONG_ARMS_DIR",
    "CONTENT_MASS_ALONG_ARMS_DIR",
    "CONTENT_MAPS_DIR",
    "EVENT_PROPERTY_BOOTSTRAP_DIR",
    "DECODER_QUALITY_DIR",
    "STATE_EVIDENCE_DIR",
    "STATE_CALIBRATION_IN_VISITS_DIR",
    "NL_BOUTS_BY_SWR_STEM",
    "EVENT_LIKELIHOOD_ADVANTAGE_DIR",
    "EVENT_TETRODE_HOLDOUT_DIR",
    "EVENT_NONLOCAL_RESTRICTION_DIR",
    "EVENT_NONLOCAL_RESTRICTION_WINDOWS_DIR",
    "EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR",
    "EVENT_BIN_FACTS_DIR",
    "EVENT_PARTICIPATION_DIR",
    "PARTICIPATION_NAME",
    "TETRODE_HOLDOUT_NAME",
    "NONLOCAL_RESTRICTION_NAME",
    "NONLOCAL_RESTRICTION_BINS_NAME",
    "NONLOCAL_RESTRICTION_WINDOWS_NAME",
    "HELDOUT_EVENTS_NAME",
    "CANONICAL_EVENTS_FOUND_NAME",
    "HELDOUT_TIME_SUMS_NAME",
    "BIN_FACTS_NAME",
    "EVENT_CONTENT_PLACE_RATE_DIR",
    "CONTENT_PLACE_RATE_NAME",
    "EXPOSURE_IN_VISITS_DIR",
    "CANONICAL_TABLES",
    "BASENAME_TO_TABLE",
    "CANONICAL_TABLE_BASENAMES",
    "STANDARDIZATION_REFERENCE",
    "QVALS_STANDARDIZATION_REFERENCE",
    "processed_data_dir",
    "replay_content_dir",
    "rate_series_root",
    "content_series_root",
    "mpfc_series_root",
    "rate_series_run_dir",
    "content_series_run_dir",
    "mpfc_series_run_dir",
    "series_heldout_dir",
    "detection_comparison_dir",
    "swr_inventory_root",
    "memoryless_root",
    "carey_root",
    "inventory_comparison_root",
    "event_features_root",
    "analysis_only_intervals_root",
    "artifact_intervals_root",
    "event_spike_evidence_dir",
    "table_path",
    "EventsInputs",
    "default_inputs",
]

REPOSITORY_ROOT_ENV = "CSR_REPOSITORY_ROOT"
"""The environment variable that names the repository's checkout."""

PROJECT_NAME = "continuum-swr-replay"
"""The ``[project] name`` of the repository's ``pyproject.toml``."""


class RepositoryNotFoundError(RuntimeError):
    """No checkout of the repository was found (:func:`repository_root`)."""


def _is_checkout(folder: Path) -> bool:
    """Whether ``folder`` holds a ``pyproject.toml`` whose ``[project] name`` is
    :data:`PROJECT_NAME`."""
    file = folder / "pyproject.toml"
    if not file.is_file():
        return False
    try:
        project = tomllib.loads(file.read_text()).get("project", {})
    except tomllib.TOMLDecodeError:
        return False
    return project.get("name") == PROJECT_NAME


def repository_root() -> Path:
    """The checkout of the repository (continuum-swr-replay/, not src/), read
    when called.

    In this order:

    1. ``$CSR_REPOSITORY_ROOT`` when set; it must hold the project's
       ``pyproject.toml``.
    2. The folder that holds the package's ``src/``, when it is a checkout:
       the editable install, wherever it is run from. This comes before the
       working directory so that an editable install behaves as it always
       has: a worktree's scripts run with ``PYTHONPATH=<worktree>/src`` use
       that worktree, and a checkout's code run from another folder (another
       worktree, ``/tmp``) still uses its own checkout.
    3. The nearest folder, from the working directory up, that holds the
       project's ``pyproject.toml``: a package installed without the
       repository (a wheel, in ``site-packages``) run from inside a checkout.

    A ``pyproject.toml`` counts only when its ``[project] name`` is
    ``continuum-swr-replay``.

    Raises
    ------
    RepositoryNotFoundError
        When the variable names a folder that is not a checkout, or when it is
        unset and neither the package's ancestry nor the working directory's is
        one.
    """
    named = os.environ.get(REPOSITORY_ROOT_ENV)
    if named:
        root = Path(named)
        if not _is_checkout(root):
            raise RepositoryNotFoundError(
                f"${REPOSITORY_ROOT_ENV} is {named}, which holds no pyproject.toml "
                f"of {PROJECT_NAME}; set it to a checkout of the repository"
            )
        return root
    package_root = Path(__file__).parent.parent.parent
    if _is_checkout(package_root):
        return package_root
    cwd = Path.cwd()
    for folder in (cwd, *cwd.parents):
        if _is_checkout(folder):
            return folder
    raise RepositoryNotFoundError(
        f"this needs a checkout of the {PROJECT_NAME} repository, and none was "
        f"found: the package is installed outside one and {cwd} is not inside "
        f"one. Run from inside a checkout, or set ${REPOSITORY_ROOT_ENV} to one."
    )


def summary_dir() -> Path:
    """Where the summaries of the reported values live (``<name>.json``)."""
    return repository_root() / "paper" / "reported"


def reported_values_tex() -> Path:
    """The LaTeX macros the summaries' values are emitted to."""
    return repository_root() / "paper" / "reported_values.tex"


def manuscript_path() -> Path:
    """The manuscript's LaTeX source."""
    return repository_root() / "paper" / "main.tex"


def figure_dir() -> Path:
    """The folder of the publication figures, ``paper/figures/``."""
    return repository_root() / "paper" / "figures"


PROCESSED_DATA_DIR_ENV = "CSR_PROCESSED_DATA_DIR"
"""The environment variable that moves the processed-data root."""

HDF5_WITHOUT_LOCKING = {"locking": False}
"""How a netCDF file of the project is opened for reading: ``xarray.open_dataset``'s
``driver_kwds`` (``h5py.File``'s ``locking``), without the shared ``flock`` HDF5
takes by default. On an NFS data root a lock drops the client's cached pages of the
file, so a file just read (hashed) is read again over the network. The lock guards
against a writer of the same file; here every writer replaces the file whole
(``tables.io.write_atomically``)."""


def processed_data_dir() -> Path:
    """The processed-data root, read when called.

    ``$CSR_PROCESSED_DATA_DIR`` when set, so a run from any checkout can read
    and write one root; otherwise the checkout's ``Processed-Data/``
    (:func:`repository_root`, whose error is raised when there is no checkout).
    """
    if PROCESSED_DATA_DIR_ENV in os.environ:
        return Path(os.environ[PROCESSED_DATA_DIR_ENV])
    return repository_root() / "Processed-Data"


def replay_content_dir() -> Path:
    """The non-local replay-content tables and the fits made from them."""
    return processed_data_dir() / "replay_content"


def rate_series_root() -> Path:
    """Where the rate series runner writes its run folders, one per run id and
    response (``scripts/replay_models/rate/fit_rate_series.py``)."""
    return replay_content_dir() / "models_rate_series"


def content_series_root() -> Path:
    """Where the content series runner writes its run folders, one per run id
    and response (``scripts/replay_models/content/fit_content_series.py``)."""
    return replay_content_dir() / "models_content_series"


def mpfc_series_root() -> Path:
    """Where the mPFC series runner writes its run folders, one per run id
    and response (``scripts/replay_models/mpfc/fit_mpfc_series.py``)."""
    return replay_content_dir() / "models_mpfc_series"


def rate_series_run_dir() -> Path:
    """The pinned rate series run's folder (:data:`pinned_runs.RATE_SERIES_RUN` under
    :func:`rate_series_root`)."""
    return rate_series_root() / pinned_runs.RATE_SERIES_RUN


def content_series_run_dir() -> Path:
    """The pinned content series run's folder (:data:`pinned_runs.CONTENT_SERIES_RUN`
    under :func:`content_series_root`)."""
    return content_series_root() / pinned_runs.CONTENT_SERIES_RUN


def mpfc_series_run_dir() -> Path:
    """The pinned mPFC series run's folder (:data:`pinned_runs.MPFC_SERIES_RUN` under
    :func:`mpfc_series_root`)."""
    return mpfc_series_root() / pinned_runs.MPFC_SERIES_RUN


def series_heldout_dir(family: str) -> Path:
    """The pinned held-out stage's settings folder of a model series family
    (``"rate"``, ``"content"`` or ``"mpfc"``): ``<run>/heldout/<settings>``
    under the family's root, from its pin (:data:`pinned_runs.RATE_SERIES_HELDOUT`,
    :data:`pinned_runs.CONTENT_SERIES_HELDOUT`, :data:`pinned_runs.MPFC_SERIES_HELDOUT`). A run named
    on the command line has its one stage instead
    (``series_run_reader.only_heldout_dir``)."""
    run, settings = {
        "rate": pinned_runs.RATE_SERIES_HELDOUT,
        "content": pinned_runs.CONTENT_SERIES_HELDOUT,
        "mpfc": pinned_runs.MPFC_SERIES_HELDOUT,
    }[family]
    root = {
        "rate": rate_series_root,
        "content": content_series_root,
        "mpfc": mpfc_series_root,
    }[family]()
    return root / run / "heldout" / settings


def detection_comparison_dir() -> Path:
    """The event-detector runs (SWR, memoryless, Carey) and their comparison."""
    return processed_data_dir() / "replay_detection_comparison"


def swr_inventory_root() -> Path:
    """Where the SWR runner writes its run folders, one per run id."""
    return detection_comparison_dir() / "swr"


def memoryless_root() -> Path:
    """Where the memoryless runner writes its run folders (and its marks cache)."""
    return detection_comparison_dir() / "memoryless"


def carey_root() -> Path:
    """Where the Carey runner writes its run folders."""
    return detection_comparison_dir() / "carey"


def inventory_comparison_root() -> Path:
    """Where the inventory-comparison runner writes its run folders."""
    return detection_comparison_dir() / "inventory"


def event_features_root() -> Path:
    """Where the event-feature runner writes its run folders."""
    return detection_comparison_dir() / "event_features"


def artifact_intervals_root() -> Path:
    """Where artifact-interval run folders go, one per run id."""
    return processed_data_dir() / "artifact_intervals"


def analysis_only_intervals_root() -> Path:
    """Where the runs of analysis-only intervals go, one folder per run id
    (``event_definition.analysis_exclusions``)."""
    return processed_data_dir() / "analysis_only_intervals"


def event_spike_evidence_dir() -> Path:
    """The spike-evidence run that scores every event: one folder per epoch."""
    return processed_data_dir() / "event_spike_evidence"


# The events measurements' folders, under the processed-data root: each is
# written by its script and read by the events summary.
BRAIN_STATE_REFERENCE_DIR = "brain_state_reference"
"""Each epoch's running and quiet-rest levels
(``scripts/event_properties/measure_brain_state_reference.py``)."""
EVENT_GAMMA_DIR = "event_gamma"
"""The gamma pass over the events (``scripts/event_properties/measure_event_gamma.py``)."""
RIPPLE_CLASS_STRUCTURE_DIR = "ripple_class_structure"
"""The one-class-or-two tests
(``scripts/event_properties/measure_ripple_class_structure.py``)."""
NONLOCAL_BY_SIGNAL_DIR = "nonlocal_by_signal"
"""Each epoch's immobile time bins by ripple power, by MUA and by non-local
probability (``scripts/event_properties/measure_nonlocal_by_signal.py``)."""
STATE_BY_SIGNAL_DIR = "state_by_signal"
"""Each epoch's immobile time bins inside the well visits by ripple power and
by MUA and by decoder state class
(``scripts/event_properties/measure_state_by_signal.py``)."""
EXAMPLE_SESSION_DIR = "example_session"
"""The recording of a session a figure draws whole, beside its decode: one
folder per epoch, ``<epoch_id>/`` (``scripts/decoding/store_example_session.py``)."""
EVENT_GAMMA_TRIGGER_WINDOWS_DIR = "event_gamma_trigger_windows"
"""Slow and fast gamma around event starts, every window
(``scripts/event_properties/measure_gamma_trigger_windows.py``)."""

EVENT_TRIGGER_WINDOWS_DIR = "event_trigger_windows"
"""Each epoch's windows of the per-time-bin signals around its non-local events'
starts and its No-Spike periods' starts, Figure 2g's and its supplement's
(``scripts/event_properties/measure_trigger_windows.py``)."""
NONLOCAL_PROBABILITY_DIR = "nonlocal_probability"
"""Each epoch's immobile time bins inside the well visits by non-local
probability, in 50 equal bins
(``scripts/decoding/measure_nonlocal_probability.py``)."""
EVENT_RULE_SWEEP_DIR = "event_rule_sweep"
"""Each epoch's events, and those with no SWR, at other settings of the event
rule (``scripts/event_properties/sweep_event_rule.py``)."""
EVENT_START_REST_THETA_DIR = "event_start_rest_theta"
"""Each event's start distance and rest-theta share
(``scripts/event_properties/measure_event_start_and_rest_theta.py``)."""
EVENT_SPEED_DIR = "event_speed"
"""Each event's MAP line-fit speed and transport-slope speed
(``scripts/event_properties/measure_event_speed.py``)."""
CONTENT_ALONG_ARMS_DIR = "content_along_arms"
"""Each event time bin's arm and place along it
(``scripts/event_properties/measure_content_along_arms.py``)."""
CONTENT_MASS_ALONG_ARMS_DIR = "content_mass_along_arms"
"""Each event's posterior mass at each place along the arms
(``scripts/event_properties/measure_content_mass_along_arms.py``)."""
CONTENT_MAPS_DIR = "content_maps"
"""The content maps: their pages and the values drawn
(``scripts/replay_models/content/draw_content_maps.py``)."""
EVENT_PROPERTY_BOOTSTRAP_DIR = "event_property_bootstrap"
"""The event properties' bootstrap intervals
(``scripts/event_properties/bootstrap_event_properties.py``)."""
DECODER_QUALITY_DIR = "decoder_quality"
"""Each analyzed epoch's decoder quality
(``scripts/decoding/measure_decoder_quality.py``)."""
STATE_EVIDENCE_DIR = "state_evidence"
"""A held-out tetrode run's folder inside its run directory
(``scripts/event_evidence/run_state_evidence.py``); the detection summary reads it."""
STATE_CALIBRATION_IN_VISITS_DIR = "state_calibration_in_visits"
"""The held-out state calibration over the immobile windows inside the well
visits, summarized from the held-out tetrode run's stored windows
(``scripts/event_evidence/summarize_state_calibration_in_visits.py``)."""
NL_BOUTS_BY_SWR_STEM = "nl_bouts_by_swr"
"""The stem of the files the SWR split of a held-out tetrode run writes in the
run's folder (``scripts/event_evidence/split_state_evidence_by_swr.py``); the events
summary reads ``<stem>_stats.csv`` and ``<stem>.provenance.json``."""
EVENT_LIKELIHOOD_ADVANTAGE_DIR = "event_likelihood_advantage"
"""The spike likelihood at decoded and actual positions of the canonical
non-local events, under the processed-data root
(``scripts/event_evidence/score_event_likelihood_advantage.py``)."""
EVENT_TETRODE_HOLDOUT_DIR = "event_tetrode_holdout"
"""The held-out tetrode run, under the processed-data root
(``scripts/event_evidence/score_tetrode_holdout.py``, null seed 0): each
canonical non-local event's and its Local-rest control's held-out tetrode
score, with the 95 % HPD length, the shuffled-event reference, the rate and
mark parts and the place information (``tetrode_holdout.RUN_COLUMNS``)."""
EVENT_NONLOCAL_RESTRICTION_DIR = "event_nonlocal_restriction"
"""The restriction run, under the processed-data root
(``scripts/event_evidence/score_nonlocal_restriction.py``): the per-bin scores
of the four non-local restriction models (``none``, ``swr``, ``full`` and
``swr_allowed``) on every analyzed epoch, each fold scored under a decoder
whose place-field encodings were fit on the decode's training bins of the other
folds (more than 1 s from the fold) and whose discrete transitions and initial
conditions were fit by EM with the fold's bins missing; each epoch's record
holds every fold's fit."""
EVENT_NONLOCAL_RESTRICTION_WINDOWS_DIR = "event_nonlocal_restriction_windows"
"""The non-local restriction models' per-bin scores summed over each canonical
non-local event and its Local-rest control (the windows of the held-out tetrode
score), under the processed-data root
(``scripts/event_evidence/sum_nonlocal_restriction_windows.py``)."""
EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR = (
    "event_nonlocal_restriction_heldout_events"
)
"""The non-local events detected by the canonical rule from the restriction run's
held-out state probabilities, the restriction scores summed over each, which
events of it and of the canonical table share a bin, and each epoch's time sums
with those events' windows, under the processed-data root
(``scripts/event_evidence/detect_heldout_events.py``)."""
EVENT_BIN_FACTS_DIR = "event_bin_facts"
"""Each analyzed epoch's per-decode-bin facts, under the processed-data root: the
spikes of every tetrode in the bin and whether it is inside a well visit
(``scripts/event_evidence/measure_bin_facts.py``)."""
EVENT_PARTICIPATION_DIR = "event_participation"
"""The tetrode participation and spike rate of the canonical non-local events
and of Local-rest control windows, under the processed-data root
(``scripts/event_evidence/measure_event_participation.py``)."""

# The names of the per-epoch tables (and records) the event-evidence runs write
# in their folders: ``{epoch_id}_{name}.parquet`` (``runs.io.output_path``) and
# ``{epoch_id}_{name}.json`` (``runs.epoch_records.record_path``).
PARTICIPATION_NAME = "participation"
"""The participation run's tables and records, in ``EVENT_PARTICIPATION_DIR``."""
TETRODE_HOLDOUT_NAME = "tetrode_holdout"
"""The held-out tetrode run's tables and records, in
``EVENT_TETRODE_HOLDOUT_DIR``."""
NONLOCAL_RESTRICTION_NAME = "nonlocal_restriction"
"""The restriction run's per-category sums and records, in
``EVENT_NONLOCAL_RESTRICTION_DIR``."""
NONLOCAL_RESTRICTION_BINS_NAME = "nonlocal_restriction_bins"
"""The restriction run's per-bin tables, in ``EVENT_NONLOCAL_RESTRICTION_DIR``."""
NONLOCAL_RESTRICTION_WINDOWS_NAME = "nonlocal_restriction_windows"
"""The window run's tables and records, in
``EVENT_NONLOCAL_RESTRICTION_WINDOWS_DIR``."""
HELDOUT_EVENTS_NAME = "heldout_events"
"""The held-out event run's event tables and records, in
``EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR``."""
CANONICAL_EVENTS_FOUND_NAME = "canonical_events_found"
"""The held-out event run's tables of the canonical events it finds again, in
``EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR``."""
HELDOUT_TIME_SUMS_NAME = "heldout_time_sums"
"""The held-out event run's time sums, in
``EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR``."""
BIN_FACTS_NAME = "bin_facts"
"""The per-bin facts run's tables and records, in ``EVENT_BIN_FACTS_DIR``."""
EVENT_CONTENT_PLACE_RATE_DIR = "event_content_place_rate"
"""The rank, among the track's places, of the encoding model's summed ground
intensity at each canonical non-local event's decoded place, under the
processed-data root (``scripts/event_properties/measure_content_place_rate.py``)."""
CONTENT_PLACE_RATE_NAME = "content_place_rate"
"""The place-rate run's tables and records, in ``EVENT_CONTENT_PLACE_RATE_DIR``."""
EXPOSURE_IN_VISITS_DIR = "nonlocal_exposure_in_well_visits"
"""Each epoch's non-local detector exposure inside the well visits, under the
processed-data root (``scripts/detector_comparison/measure_exposure_in_well_visits.py``)."""


_LEGACY_ROOTS: dict[str, Callable[[], Path]] = {
    "REPLAY_CONTENT_DIR": replay_content_dir,
    "DETECTION_COMPARISON_DIR": detection_comparison_dir,
    "SWR_INVENTORY_ROOT": swr_inventory_root,
    "MEMORYLESS_ROOT": memoryless_root,
    "CAREY_ROOT": carey_root,
    "INVENTORY_COMPARISON_ROOT": inventory_comparison_root,
    "EVENT_FEATURES_ROOT": event_features_root,
    "ARTIFACT_INTERVALS_DIR": artifact_intervals_root,
}
"""The constants this module bound at import, by the function now behind each.

Kept for notebooks and exploratory scripts. ``paths.REPLAY_CONTENT_DIR`` is
resolved at each access; ``from ... import REPLAY_CONTENT_DIR`` binds the value
at that import, as the constant did. ``tests/test_paths.py`` keeps them out
of ``src/`` and the supported scripts."""


def __getattr__(name: str) -> Path:
    if name in _LEGACY_ROOTS:
        return _LEGACY_ROOTS[name]()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


CANONICAL_TABLES: tuple[str, ...] = (
    "event",
    "event_arm",
    "event_patch",
    "event_sequence",
    "stop",
    "qvals",
)
"""The canonical tables, by covariate-registry key, in the order every
freeze, manifest and parity sweep iterates them. The one list: the registry's
row keys (``tables.covariate_registry``) must name the same tables."""

BASENAME_TO_TABLE: dict[str, str] = {
    f"{table}_table": table for table in CANONICAL_TABLES
}
"""On-disk table basename -> the registry table key that owns its row key."""

CANONICAL_TABLE_BASENAMES: tuple[str, ...] = tuple(BASENAME_TO_TABLE)

STANDARDIZATION_REFERENCE = "standardization_reference.json"
"""The replay-content tables' ``_z`` standardization reference, beside them at
a replay-content root."""

QVALS_STANDARDIZATION_REFERENCE = "qvals_standardization_reference.json"
"""``qvals_table``'s ``_z`` standardization reference, beside it at the root."""


def table_path(name: str, root: Path | None = None) -> Path:
    """Return the file of canonical table `name` under `root`.

    Every canonical table sits at `root`, so a pipeline root (the canonical
    one, a staging one) and a frozen golden baseline share one flat layout.

    Parameters
    ----------
    name : str
        One of :data:`CANONICAL_TABLE_BASENAMES`.
    root : Path, optional
        The replay-content root; :func:`replay_content_dir` when None, resolved
        at the call.

    Returns
    -------
    Path

    Raises
    ------
    KeyError
        If `name` is not a canonical table.
    """
    if name not in BASENAME_TO_TABLE:
        raise KeyError(
            f"{name!r} is not a canonical table; expected one of "
            f"{CANONICAL_TABLE_BASENAMES}"
        )
    return (replay_content_dir() if root is None else root) / f"{name}.parquet"


@dataclass(frozen=True)
class EventsInputs:
    """The files the events summary reads."""

    event_table: Path
    event_features_run: Path
    spike_evidence_dir: Path
    heldout_by_swr: Path
    content_along_arms: Path
    content_mass_along_arms: Path
    brain_state_reference: Path
    event_gamma: Path
    class_structure: Path
    nonlocal_by_signal: Path
    nonlocal_probability: Path
    state_by_signal: Path
    event_rule_sweep: Path
    state_calibration_in_visits: Path
    event_start_rest_theta: Path
    event_speed: Path
    property_bootstrap: Path
    decoder_quality: Path
    event_participation: Path
    likelihood_advantage: Path
    tetrode_holdout: Path
    content_place_rate: Path
    nonlocal_restriction: Path
    nonlocal_restriction_windows: Path
    nonlocal_restriction_heldout_events: Path
    bin_facts: Path
    exposure_in_visits: Path
    trigger_windows: Path
    gamma_trigger_windows: Path


def default_inputs() -> EventsInputs:
    return EventsInputs(
        event_table=table_path("event_table", replay_content_dir()),
        event_features_run=event_features_root() / pinned_runs.EVENT_FEATURES_RUN,
        spike_evidence_dir=event_spike_evidence_dir(),
        heldout_by_swr=processed_data_dir()
        / pinned_runs.STATE_EVIDENCE_RUN
        / STATE_EVIDENCE_DIR
        / f"{NL_BOUTS_BY_SWR_STEM}_stats.csv",
        content_along_arms=processed_data_dir() / CONTENT_ALONG_ARMS_DIR,
        content_mass_along_arms=processed_data_dir() / CONTENT_MASS_ALONG_ARMS_DIR,
        brain_state_reference=processed_data_dir()
        / BRAIN_STATE_REFERENCE_DIR
        / "reference.parquet",
        event_gamma=processed_data_dir() / EVENT_GAMMA_DIR,
        class_structure=processed_data_dir() / RIPPLE_CLASS_STRUCTURE_DIR,
        nonlocal_by_signal=processed_data_dir() / NONLOCAL_BY_SIGNAL_DIR,
        nonlocal_probability=processed_data_dir() / NONLOCAL_PROBABILITY_DIR,
        state_by_signal=processed_data_dir() / STATE_BY_SIGNAL_DIR,
        event_rule_sweep=processed_data_dir() / EVENT_RULE_SWEEP_DIR,
        state_calibration_in_visits=processed_data_dir()
        / STATE_CALIBRATION_IN_VISITS_DIR,
        event_start_rest_theta=processed_data_dir() / EVENT_START_REST_THETA_DIR,
        event_speed=processed_data_dir() / EVENT_SPEED_DIR,
        property_bootstrap=processed_data_dir() / EVENT_PROPERTY_BOOTSTRAP_DIR,
        decoder_quality=processed_data_dir() / DECODER_QUALITY_DIR,
        event_participation=processed_data_dir() / EVENT_PARTICIPATION_DIR,
        likelihood_advantage=processed_data_dir() / EVENT_LIKELIHOOD_ADVANTAGE_DIR,
        tetrode_holdout=processed_data_dir() / EVENT_TETRODE_HOLDOUT_DIR,
        content_place_rate=processed_data_dir() / EVENT_CONTENT_PLACE_RATE_DIR,
        nonlocal_restriction=processed_data_dir() / EVENT_NONLOCAL_RESTRICTION_DIR,
        nonlocal_restriction_windows=processed_data_dir()
        / EVENT_NONLOCAL_RESTRICTION_WINDOWS_DIR,
        nonlocal_restriction_heldout_events=processed_data_dir()
        / EVENT_NONLOCAL_RESTRICTION_HELDOUT_EVENTS_DIR,
        bin_facts=processed_data_dir() / EVENT_BIN_FACTS_DIR,
        exposure_in_visits=processed_data_dir() / EXPOSURE_IN_VISITS_DIR,
        trigger_windows=processed_data_dir() / EVENT_TRIGGER_WINDOWS_DIR,
        gamma_trigger_windows=processed_data_dir() / EVENT_GAMMA_TRIGGER_WINDOWS_DIR,
    )
