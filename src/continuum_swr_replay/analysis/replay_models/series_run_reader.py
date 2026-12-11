"""The one reader of a model series run (rate, content and mPFC): the figures
(Figures 4 to 7, the supplements S4 and S5) and the summary builders
(``reported/behavior``, ``reported/mpfc``) read a run's stored tables through
it, so that a figure and the numbers it shows refuse the same runs.

Only a run read whole is read: :func:`read_summaries` refuses a table marked
partial or missing a planned animal (:func:`check_complete`). The held-out
comparison is read from the scores of a run's held-out stage
(:func:`read_heldout_scores`, the rate family's, turned into gains by
``rate.comparison.heldout_tables`` in
``rate.comparison.read_rate_heldout``), refused when that run's fits
are not those of the run the other panels read (:func:`check_same_fits`), or
from the stored gains of the stage (:func:`read_heldout`, the content
family's). The family-specific readers are in the family's package, which may
import this module (a top-level module of ``replay_models`` imports none of
them). The pinned held-out stage of each family is
``paths.series_heldout_dir``; a run named on the command line has its one
stage (:func:`only_heldout_dir`; :func:`series_run` gives a figure both).

The files a figure read, for its record (``figure_utilities.figure_record``),
are :func:`summary_paths` and :func:`heldout_paths`. Nothing here draws: the figures' standards are
``visualization/series_figure_standards.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.constants import VISIT_TIME_CAP_S
from continuum_swr_replay.analysis.event_definition import (
    analysis_exclusions,
    analysis_rules,
)
from continuum_swr_replay.analysis.replay_models import series_io
from continuum_swr_replay.analysis.replay_models.series_comparison import FIT_PLAN
from continuum_swr_replay.analysis.replay_models.series_form import ARRIVAL, CLOCK_BASES
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.paths import (
    content_series_run_dir,
    rate_series_run_dir,
    series_heldout_dir,
)
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.series_pieces import COHORT_HEADER, FIT_HEADER
from continuum_swr_replay.runs.stored_pieces import read_stored_header

__all__ = [
    "BY_ANIMAL",
    "COMPLETENESS",
    "HELDOUT_GAINS",
    "HELDOUT_SUMMARY",
    "SUMMARIES",
    "VERIFIED_FITS",
    "check_complete",
    "check_same_fits",
    "heldout_paths",
    "only_heldout_dir",
    "read_heldout",
    "read_heldout_scores",
    "read_summaries",
    "series_run",
    "series_run_staleness",
    "stored_fit_files",
    "summary_paths",
    "verified_fits_staleness",
    "visit_rules_staleness",
]


SUMMARIES = "summaries"
"""The folder of a run that holds the summary tables."""


BY_ANIMAL = "animal"
"""The unit of the fit the figures draw: one fit per animal."""


COMPLETENESS = ("partial", "animals_planned", "animals_read")
"""The columns every summary table of a run carries that say whether the run
was read whole (``series_runner.completeness``): ``partial`` is True when a
planned piece was not read, and ``animals_read`` lists the animals all of
whose planned pieces were read, beside ``animals_planned``."""


def read_summaries(
    run_dir: Path, names: Iterable[str], optional: Iterable[str] = ()
) -> dict[str, pd.DataFrame]:
    """Read the summary tables ``names`` of the run ``run_dir``, and those of
    ``optional`` it holds.

    Parameters
    ----------
    run_dir : Path
        The run's folder (``paths.rate_series_run_dir()`` and the others).
    names : iterable of str
        The tables, by the stem of their file in ``summaries/``.
    optional : iterable of str
        Tables read when the run holds them (a run made before they were
        added has not).

    Returns
    -------
    dict[str, pd.DataFrame]
        Each table by its name.

    Raises
    ------
    FileNotFoundError
        If the run has no summaries folder, or naming every table of
        ``names`` it lacks.
    ValueError
        If a table was not made from the whole run (:func:`check_complete`).
    """
    folder = Path(run_dir) / SUMMARIES
    run = f"{Path(run_dir).parent.name}/{Path(run_dir).name}"
    if not folder.is_dir():
        raise FileNotFoundError(
            f"The series run {run!r} has no summaries ({folder}); the pins "
            "paths.*_SERIES_RUN name the runs the figures read."
        )
    names = list(names)
    missing = [name for name in names if not (folder / f"{name}.parquet").is_file()]
    if missing:
        raise FileNotFoundError(
            f"The series run {run!r} lacks the summary tables {missing} in {folder}."
        )
    names += [name for name in optional if (folder / f"{name}.parquet").is_file()]
    tables = {name: pd.read_parquet(folder / f"{name}.parquet") for name in names}
    for name, table in tables.items():
        check_complete(table, name)
    return tables


def read_heldout_scores(heldout_dir: Path) -> pd.DataFrame:
    """Read the held-out scores of a run's held-out stage.

    Parameters
    ----------
    heldout_dir : Path
        The stage's settings folder, ``<run>/heldout/<settings>``
        (``pinned_runs.RATE_SERIES_HELDOUT``); its scores are
        ``summary/scores.parquet`` (``assess_rate_series.py heldout_summary``).

    Returns
    -------
    pd.DataFrame
        ``series_comparison.heldout_scores``' rows of every piece.

    Raises
    ------
    FileNotFoundError
        If the folder has no scores.
    ValueError
        If the scores were not made from the whole run (:func:`check_complete`).
    """
    path = Path(heldout_dir) / "summary" / "scores.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            f"The held-out stage {Path(heldout_dir).name!r} has no held-out scores "
            f"({path}); pinned_runs.RATE_SERIES_HELDOUT names the stage the figure reads."
        )
    scores = pd.read_parquet(path)
    check_complete(scores, "scores")
    return scores


def _fits(run_dir: Path) -> dict:
    """What defines a run's fits (:data:`FIT_PLAN`), from its ``run.json``."""
    plan = json.loads((Path(run_dir) / "run.json").read_text())
    missing = [key for key in (*FIT_PLAN, "inputs") if key not in plan]
    if missing:
        raise ValueError(
            f"The plan of the run {Path(run_dir).name!r} lacks {missing}: "
            "what defines its fits cannot be compared."
        )
    fits = {key: plan[key] for key in FIT_PLAN}
    fits["inputs"] = {name: entry["sha256"] for name, entry in plan["inputs"].items()}
    return fits


def check_same_fits(run_dir: Path, other_dir: Path) -> None:
    """Refuse two runs whose fits differ: in sessions, kinds, models, fit
    settings, units of the fit, response or input tables (:data:`FIT_PLAN`).

    Parameters
    ----------
    run_dir, other_dir : Path
        The two runs' folders, each with its ``run.json``.

    Raises
    ------
    ValueError
        Naming each key that differs, or a key a plan lacks.
    """
    fits, other = _fits(run_dir), _fits(other_dir)
    differ = [key for key in fits if fits[key] != other[key]]
    if differ:
        raise ValueError(
            f"The runs {Path(run_dir).name!r} and {Path(other_dir).name!r} differ "
            f"in {', '.join(differ)}: they are not the same fits."
        )


def check_complete(table: pd.DataFrame, name: str) -> None:
    """Refuse a summary table that was not made from the whole run.

    Parameters
    ----------
    table : pd.DataFrame
        A summary table, with the columns :data:`COMPLETENESS`.
    name : str
        Its name, for the message.

    Raises
    ------
    ValueError
        If the table lacks a column of :data:`COMPLETENESS`, a row is marked
        ``partial``, or a row's animals read are not its animals planned
        (naming the animals not read).
    """
    require_columns(table, COMPLETENESS, f"The summary table {name!r}")
    if table["partial"].astype(bool).any():
        raise ValueError(
            f"The summary table {name!r} is partial: a planned piece of the run "
            "was not read, so its summaries are not over the whole run."
        )
    for planned, read in (
        table[["animals_planned", "animals_read"]]
        .drop_duplicates()
        .itertuples(index=False)
    ):
        not_read = sorted(set(planned.split(",")) - set(read.split(",")))
        if not_read or planned != read:
            raise ValueError(
                f"The summary table {name!r} is over the animals {read}, not "
                f"every planned animal ({planned}; not read: {not_read})."
            )


def summary_paths(
    folder: Path, names: Sequence[str], require_provenance: bool = False
) -> list[Path]:
    """The summary tables ``names`` of ``folder``
    (``<folder>/summaries/<name>.parquet``), for a figure's record
    (``figure_utilities.figure_record``, which records each one's sha256 and
    the commit its summary step ran at).

    Raises
    ------
    FileNotFoundError
        If ``require_provenance`` and a table has no provenance sidecar: a
        run's own summary table is written by a stage, with one.
    """
    paths = [Path(folder) / SUMMARIES / f"{name}.parquet" for name in names]
    if require_provenance:
        _require_sidecars(paths)
    return paths


def _require_sidecars(paths: Sequence[Path]) -> None:
    """Refuse a table without its provenance sidecar."""
    for path in paths:
        if not fit_provenance_path(path).exists():
            raise FileNotFoundError(
                f"{path} has no provenance sidecar ({fit_provenance_path(path).name})"
            )


#: The tables of the held-out gains (``rate.comparison.heldout_tables``,
#: :func:`read_heldout`).
HELDOUT_GAINS, HELDOUT_SUMMARY = "heldout_gains", "heldout_gain_summary"


def heldout_paths(
    heldout: Path, names: Sequence[str], require_provenance: bool = False
) -> list[Path]:
    """The held-out stage ``heldout``'s summary files ``names``
    (``<heldout>/summary/<name>.parquet``: ``scores`` for the rate family,
    ``gains`` and ``gain_summary`` for the content family), for a figure's
    record; with ``require_provenance`` each must have its sidecar."""
    paths = [Path(heldout) / "summary" / f"{name}.parquet" for name in names]
    if require_provenance:
        _require_sidecars(paths)
    return paths


def read_heldout(heldout: Path) -> dict[str, pd.DataFrame]:
    """The held-out gains and their summary of the held-out stage ``heldout``
    (``<run>/heldout/<settings>``: ``paths.series_heldout_dir("content")``, or
    :func:`only_heldout_dir` of a run named on the command line),
    as stored; a partial stage is read, and its figures say so."""
    folder = Path(heldout) / "summary"
    return {
        HELDOUT_GAINS: pd.read_parquet(folder / "gains.parquet"),
        HELDOUT_SUMMARY: pd.read_parquet(folder / "gain_summary.parquet"),
    }


def only_heldout_dir(run_dir: Path) -> Path:
    """The run's one held-out settings folder (``heldout/<settings>``), for a
    figure drawn from a run named on the command line and for the reported
    values (rate and content).

    Raises
    ------
    FileNotFoundError
        If the run has no held-out stage, or more than one setting.
    """
    folders = sorted(p for p in (Path(run_dir) / "heldout").glob("*") if p.is_dir())
    if len(folders) != 1:
        raise FileNotFoundError(
            f"The run {Path(run_dir).name!r} has {len(folders)} held-out settings "
            f"({[p.name for p in folders]}); one is read."
        )
    return folders[0]


def series_run(family: str, run_dir: Path | None = None) -> tuple[Path, Path]:
    """A figure's run folder of a family (``"rate"`` or ``"content"``) and the
    held-out stage it reads: a run named on the command line (``run_dir``)
    with its one stage (:func:`only_heldout_dir`), or, when ``run_dir`` is
    None, the pinned run (``paths.rate_series_run_dir()``,
    ``paths.content_series_run_dir()``) with the pinned stage
    (``paths.series_heldout_dir(family)``)."""
    if run_dir is not None:
        return run_dir, only_heldout_dir(run_dir)
    pinned = {"rate": rate_series_run_dir, "content": content_series_run_dir}
    return pinned[family](), series_heldout_dir(family)


#: The advice of every reason :func:`visit_rules_staleness` gives.
_REFIT = "refit before citing"


def visit_rules_staleness(
    run_dir: Path,
    plan: Mapping,
    *,
    cohort_format: int | str = series_io.COHORT_FORMAT,
    fit_format: int | str = series_io.FIT_FORMAT,
) -> str | None:
    """Why a finished rate or content series run is stale for the rules of
    the visits, or None: the rules its store recorded against the code's
    current ones. Read from one cohort header (``visit_rules``: the visit's
    end and the pinned run of analysis-only intervals) and one fit header
    (its settings: the active analysis exclusions, the cap on the time
    since arrival and the arrival clock's range), not from every fit.

    The stored visit end against ``session_cache.VISIT_END``; the stored
    analysis-only intervals run against
    ``pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN``; the stored active exclusions
    against the plan's setting resolved now (``analysis_exclusions.active_reasons``:
    for the default, the default set of the code now); the stored cap against
    ``analysis.constants.VISIT_TIME_CAP_S`` and the stored arrival range
    against the end of the arrival clock's basis
    (``series_form.CLOCK_BASES``; a run made with another cap or range, a
    sensitivity run, reads stale here: it is not the run the paper reports).
    A pinned analysis-only intervals run whose recorded settings are not the
    code's makes the run stale too
    (``analysis_rules.intervals_run_staleness``): its intervals were made
    by other rules.
    A run whose store predates these records (no cohort or fit header, a
    header of another format, or one without the field) is stale, to be
    refitted, as a fit without a provenance record is
    (``reported.behavior.inputs.fit_staleness``).

    Parameters
    ----------
    run_dir : Path
        The run's folder.
    plan : mapping
        The run's ``run.json``.
    cohort_format, fit_format : int or str
        The ``format`` of the family's cohort and fit headers: the rate and
        content series' by default (``series_io.COHORT_FORMAT``,
        ``series_io.FIT_FORMAT``); the mPFC series passes its own
        (``mpfc.family.COHORT_FORMAT``, ``mpfc.io.FIT_FORMAT``), whose
        headers hold the same ``visit_rules`` and ``settings``.
    """
    run_dir = Path(run_dir)
    name = run_dir.name
    if not _stores_headers(run_dir):
        return (
            f"the series run {name!r} stores no cohort or fit header (written "
            f"before the store recorded the visit rules); {_REFIT}"
        )
    cohorts = sorted((run_dir / "cohorts").glob(f"*{COHORT_HEADER}"))
    fits = sorted((run_dir / "fits").glob(f"*{FIT_HEADER}"))
    try:
        cohort = read_stored_header(cohorts[0], cohort_format, "cohort")
        fit = read_stored_header(fits[0], fit_format, "fit")
        rules = series_io.check_visit_rules(cohort, cohorts[0])
        settings = fit["settings"]
        stored_set, stored_cap, stored_range = (
            settings["analysis_exclusions"],
            settings["visit_time_cap_s"],
            settings["arrival_range_s"],
        )
    except (KeyError, TypeError, ValueError) as error:
        return (
            f"the series run {name!r} has a store from before its visit rules "
            f"were recorded ({error}); {_REFIT}"
        )
    notes = []
    if rules["visit_end"] != session_cache.VISIT_END:
        notes.append(
            f"the series run {name!r} was fitted with the visit ending at "
            f"{rules['visit_end']}; the setting is {session_cache.VISIT_END} "
            "(session_cache.VISIT_END)"
        )
    pinned = pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN
    if rules["analysis_exclusions_run"] != pinned:
        notes.append(
            f"the series run {name!r} was fitted with the analysis-only intervals "
            f"run {rules['analysis_exclusions_run']}; the pin is {pinned} "
            "(pinned_runs.ANALYSIS_ONLY_INTERVALS_RUN)"
        )
    current = list(
        analysis_exclusions.active_reasons(
            plan.get("settings", {}).get("analysis_exclusions")
        )
    )
    if stored_set is None or list(stored_set) != current:
        notes.append(
            f"the series run {name!r} was fitted with the analysis exclusions "
            f"{stored_set}; the setting gives {current} now"
        )
    if stored_cap != VISIT_TIME_CAP_S:
        notes.append(
            f"the series run {name!r} was fitted with the cap {stored_cap} s on the "
            f"time since arrival; the cap is {VISIT_TIME_CAP_S} s "
            "(analysis.constants.VISIT_TIME_CAP_S)"
        )
    arrival_range = CLOCK_BASES[ARRIVAL][1]
    if stored_range != arrival_range:
        notes.append(
            f"the series run {name!r} was fitted with the arrival clock's basis "
            f"ending at {stored_range} s; the basis ends at {arrival_range} s "
            "(series_form.CLOCK_BASES)"
        )
    if (note := analysis_rules.intervals_run_staleness()) is not None:
        notes.append(note)
    return f"{'; '.join(notes)}; {_REFIT}" if notes else None


def _stores_headers(run_dir: Path) -> bool:
    """Whether a run stores a cohort header and a fit header (a pickled draft
    run stores neither)."""
    return any((run_dir / "cohorts").glob(f"*{COHORT_HEADER}")) and any(
        (run_dir / "fits").glob(f"*{FIT_HEADER}")
    )


#: The record of the verify step of a run (``series_runner.verify_fits``,
#: ``scripts/replay_models/verify_series_fits.py``), in the run folder.
VERIFIED_FITS = "verified_fits.json"

#: The advice of every reason :func:`verified_fits_staleness` gives.
_VERIFY = "run scripts/replay_models/verify_series_fits.py before citing"


def stored_fit_files(run_dir: Path) -> list[Path]:
    """Every stored fit of a run of a series, by its
    header: ``fits/`` and each held-out settings' ``full_fits/``, sorted."""
    run_dir = Path(run_dir)
    return sorted(
        [
            *run_dir.glob(f"fits/*{FIT_HEADER}"),
            *run_dir.glob(f"heldout/*/full_fits/*{FIT_HEADER}"),
        ]
    )


def verified_fits_staleness(run_dir: Path) -> str | None:
    """Why a run's fits are not known to pass the full design check, or None:
    None only when :data:`VERIFIED_FITS` lists every stored fit of the run
    (:func:`stored_fit_files`) with the sha256 its header has now, and every
    one passed. The record is the same for every family (rate, content,
    mPFC).

    Parameters
    ----------
    run_dir : Path
        The run's folder.
    """
    run_dir = Path(run_dir)
    record_path = run_dir / VERIFIED_FITS
    if not record_path.is_file():
        return (
            f"the run's fits were not verified (the series run {run_dir.name!r} "
            f"has no {VERIFIED_FITS}); {_VERIFY}"
        )
    try:
        recorded = json.loads(record_path.read_text())["fits"]
        hashes = {name: entry["sha256"] for name, entry in recorded.items()}
        failed = sorted(name for name, entry in recorded.items() if not entry["passed"])
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        return (
            f"the run's fits were not verified ({record_path} cannot be read: "
            f"{error!r}); {_VERIFY}"
        )
    now = {
        str(path.relative_to(run_dir)): sha256_file(path)
        for path in stored_fit_files(run_dir)
    }
    notes = []
    not_listed = sorted(set(now) - set(hashes))
    if not_listed:
        notes.append(
            f"the run's fits were not verified: {VERIFIED_FITS} does not list "
            f"the fits {not_listed}"
        )
    if failed:
        notes.append(
            f"the run's fits were not verified: the fits {failed} failed the full check"
        )
    changed = sorted(
        name for name in hashes if name in now and now[name] != hashes[name]
    ) + sorted(set(hashes) - set(now))
    for name in changed:
        notes.append(f"the run's fits were verified before fit {name} changed")
    return f"{'; '.join(notes)}; {_VERIFY}" if notes else None


def series_run_staleness(
    run_dir: Path,
    plan: Mapping,
    *,
    cohort_format: int | str = series_io.COHORT_FORMAT,
    fit_format: int | str = series_io.FIT_FORMAT,
) -> str | None:
    """Why a finished series run's values are pending, or None: the run's
    visit rules (:func:`visit_rules_staleness`) and the verify record of its
    fits (:func:`verified_fits_staleness`). A run that stores no cohort or
    fit header (a pickled draft) has one reason, that it is to be refitted:
    its fits cannot be verified, so no second reason is added.

    Parameters
    ----------
    run_dir : Path
        The run's folder.
    plan : mapping
        The run's ``run.json``.
    cohort_format, fit_format : int or str
        As :func:`visit_rules_staleness`.
    """
    rules = visit_rules_staleness(
        run_dir, plan, cohort_format=cohort_format, fit_format=fit_format
    )
    if not _stores_headers(Path(run_dir)):
        return rules
    notes = [n for n in (rules, verified_fits_staleness(run_dir)) if n is not None]
    return "; ".join(notes) if notes else None
