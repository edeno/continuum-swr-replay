"""The one reader of an mPFC series run and the held-out stage of its
cross-validation: Figure 7 (``scripts/figures/generate_figure07.py``) and the
mpfc summary (``reported/mpfc/series.py``) read through it, so that the
figure and the numbers it shows read a run the same way.

It owns, once:

- the folders a reading is made of: the fit run and the held-out stage's
  settings folder (``<cross-validation run>/heldout/<settings>``), by default
  the pins :data:`pinned_runs.MPFC_SERIES_RUN` and
  :data:`pinned_runs.MPFC_SERIES_HELDOUT` (:func:`pinned_folders`);
- the names of the tables a reading may hold: the run's summary tables
  (:data:`SUMMARY_TABLES`) and the held-out summary's (:data:`HELDOUT_TABLES`,
  ``io.HELDOUT_TABLES``). A caller asks for the summary tables it reads as
  :class:`Table` requests (a file of the catalog, the models and terms of its
  rows);
- the checks (:func:`read_run`): every file needed present, one error naming
  every missing file; each table read whole over the planned animals
  (``series_run_reader.check_complete``); the held-out stage's run made on
  the same fits as the run (``series_run_reader.check_same_fits``), and a held-out
  summary made at the animal unit (``io.heldout_summary``);
- the record of what was read (:class:`RunReading`: ``files`` and
  :meth:`RunReading.record`).

Figure 7 also reads each day of the run (:func:`read_days`: the cohort
files, one day at a time, and the checks' ``cells`` tables; each kind's
events and each unit's events and rate) and the days of the units it draws
(:func:`read_examples`: the checks' ``residuals``, each unit's example made by
``event_rasters.make_example``), each with the files it read
(:class:`DaysReading`).

The two callers differ in one setting, an argument of :func:`read_run`:
``heldout`` (``"required"``: a stage without its summary is refused, the
summary's case; ``"optional"``: no stage, or a stage without
``gain_summary``, reads as no held-out summary, the figure's placeholders).
A held-out stage that is given is always checked against the run's fits.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from continuum_swr_replay import paths
from continuum_swr_replay.analysis.replay_models.series_run_reader import (
    SUMMARIES,
    check_complete,
    check_same_fits,
)

from . import design as mpfc_design
from . import event_rasters as er
from . import example_cells as ex
from . import family as msf
from . import io as msio
from . import summaries as mss

__all__ = [
    "CELLS",
    "CHECKED_MODELS",
    "HELDOUT_MODES",
    "HELDOUT_TABLES",
    "KERNEL_CURVES",
    "KERNEL_CURVES_OVER_ANIMALS",
    "KERNEL_CURVES_SPREAD",
    "KERNEL_DIFFERENCE_CURVES",
    "PEAK_TIMES",
    "SHARES_OVER_ANIMALS",
    "SHARES_SPREAD",
    "SUMMARY_TABLES",
    "DaysReading",
    "RunReading",
    "Table",
    "load_day",
    "pinned_folders",
    "read_days",
    "read_examples",
    "read_heldout",
    "read_run",
]

#: The run's summary tables a reading may hold, by the stem of their file in
#: ``<run>/summaries/``.
CELLS = "cells"
KERNEL_CURVES = "kernel_curves"
KERNEL_DIFFERENCE_CURVES = "kernel_difference_curves"
PEAK_TIMES = "peak_times"
KERNEL_CURVES_OVER_ANIMALS = "kernel_curves__over_animals"
KERNEL_CURVES_SPREAD = "kernel_curves__spread_over_days"
SHARES_OVER_ANIMALS = "responding_share__over_animals"
SHARES_SPREAD = "responding_share__spread_over_days"
SUMMARY_TABLES = (
    CELLS,
    KERNEL_CURVES,
    KERNEL_DIFFERENCE_CURVES,
    PEAK_TIMES,
    KERNEL_CURVES_OVER_ANIMALS,
    KERNEL_CURVES_SPREAD,
    SHARES_OVER_ANIMALS,
    SHARES_SPREAD,
)
#: The held-out summary's tables, in ``<stage>/summary/``.
HELDOUT_TABLES = msio.HELDOUT_TABLES
#: How a reading treats the held-out stage (:func:`read_run`).
HELDOUT_MODES = ("required", "optional")

#: The folder of a held-out stage that holds its summary.
_HELDOUT_SUMMARY = "summary"


@dataclass(frozen=True)
class Table:
    """One summary table a caller reads.

    Attributes
    ----------
    file : str
        The table's file, a name of :data:`SUMMARY_TABLES`.
    models, terms : sequence of str or None
        The models and the terms of the rows read (None: every one).
    """

    file: str
    models: Sequence[str] | None = None
    terms: Sequence[str] | None = None

    def __post_init__(self) -> None:
        if self.file not in SUMMARY_TABLES:
            raise ValueError(
                f"{self.file!r} is not a summary table of an mPFC series run "
                f"({', '.join(SUMMARY_TABLES)})."
            )


def pinned_folders() -> tuple[Path, Path]:
    """The pinned run's folder and its held-out stage's settings folder
    (``paths.mpfc_series_run_dir()``, ``paths.series_heldout_dir("mpfc")``)."""
    return paths.mpfc_series_run_dir(), paths.series_heldout_dir("mpfc")


@dataclass(frozen=True)
class RunReading:
    """What was read of an mPFC series run and its held-out stage.

    Attributes
    ----------
    run_dir : Path
        The run's folder.
    heldout_dir : Path or None
        The held-out stage's settings folder whose summary was read (None:
        no summary was read, ``heldout="optional"``).
    tables : dict of str to pd.DataFrame
        The summary tables, by the caller's name of each request.
    heldout : dict of str to pd.DataFrame or None
        The held-out summary's tables (:data:`HELDOUT_TABLES`), as stored, or
        None as ``heldout_dir``.
    files : tuple of Path
        Every file read, once each, in the order read: the plans
        (``run.json``) where the fits were compared, the summary tables, the
        held-out tables.
    """

    run_dir: Path
    heldout_dir: Path | None
    tables: dict[str, pd.DataFrame]
    heldout: dict[str, pd.DataFrame] | None
    files: tuple[Path, ...]

    @property
    def summaries_dir(self) -> Path:
        """The run's folder of summary tables."""
        return self.run_dir / SUMMARIES

    @property
    def heldout_summary_dir(self) -> Path | None:
        """The held-out stage's summary folder (None where none was read)."""
        if self.heldout_dir is None:
            return None
        return self.heldout_dir / _HELDOUT_SUMMARY

    def record(self) -> dict:
        """What was read, to save beside a figure or a summary: the run's
        folder name, the held-out stage (``<run>/heldout/<settings>``, None
        where none was read) and every file read, relative to the folder that
        holds the run."""
        root = self.run_dir.parent
        return {
            "mpfc_series_run": self.run_dir.name,
            "heldout_stage": None
            if self.heldout_dir is None
            else str(self.heldout_dir.relative_to(self.heldout_dir.parents[2])),
            "files": [_shown(path, root) for path in self.files],
        }


def _check_mode(heldout: str, heldout_dir: Path | None) -> None:
    """Refuse an unknown held-out mode, or a required stage not named."""
    if heldout not in HELDOUT_MODES:
        raise ValueError(f"heldout is one of {HELDOUT_MODES}, not {heldout!r}.")
    if heldout == "required" and heldout_dir is None:
        raise ValueError("The held-out stage is required, and none was named.")


def _has_summary(heldout_dir: Path | None) -> bool:
    """Whether the stage ``heldout_dir`` has a held-out summary (its
    ``gain_summary``; Figure 7 draws placeholders without one)."""
    return (
        heldout_dir is not None
        and (Path(heldout_dir) / _HELDOUT_SUMMARY / "gain_summary.parquet").exists()
    )


def _shown(path: Path, root: Path) -> str:
    """``path`` relative to ``root`` where under it, else as given."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def read_heldout(
    heldout_dir: Path | None, heldout: str = "required"
) -> dict[str, pd.DataFrame] | None:
    """The held-out summary of the stage ``heldout_dir``
    (``<run>/heldout/<settings>``; ``io.heldout_summary``: ``gain_summary``
    and ``animal_gains``), each table checked whole (``check_complete``).

    Parameters
    ----------
    heldout_dir : Path or None
    heldout : {"required", "optional"}
        With ``"optional"``, None when ``heldout_dir`` is None or has no
        ``gain_summary``.

    Raises
    ------
    FileNotFoundError
        If required and the stage has no ``gain_summary``.
    ValueError
        If the summary has no ``animal_gains`` (made before the animal unit,
        2026-12-04) or a table is not whole.
    """
    _check_mode(heldout, heldout_dir)
    if heldout == "optional" and not _has_summary(heldout_dir):
        return None
    tables = msio.heldout_summary(Path(heldout_dir))
    for name, table in tables.items():
        check_complete(table, name)
    return tables


def read_run(
    run_dir: Path,
    heldout_dir: Path | None,
    tables: Mapping[str, Table],
    *,
    heldout: str = "required",
) -> RunReading:
    """Read the summary tables ``tables`` of the mPFC series run ``run_dir``
    and the held-out summary of the stage ``heldout_dir``.

    Parameters
    ----------
    run_dir : Path
        The run's folder (``paths.mpfc_series_run_dir()``).
    heldout_dir : Path or None
        The held-out stage's settings folder
        (``paths.series_heldout_dir("mpfc")``).
    tables : mapping of str to Table
        The summary tables to read, each by the caller's name for it (one
        file may be read for several requests, each of its own rows).
    heldout : {"required", "optional"}
        ``"required"``: the stage's summary is needed, and a missing table of
        it is named with the run's (the summary builder). ``"optional"``: no
        stage, or one without ``gain_summary``, reads as no held-out summary
        (Figure 7's placeholders); see :func:`read_heldout`.
    Returns
    -------
    RunReading

    Raises
    ------
    FileNotFoundError
        Naming every file needed that is missing.
    ValueError
        If a table is partial or not over every planned animal, the held-out
        stage's run has other fits, or the held-out summary has no
        ``animal_gains``.
    """
    _check_mode(heldout, heldout_dir)
    run_dir = Path(run_dir)
    stage = Path(heldout_dir) if _has_summary(heldout_dir) else None
    if heldout == "required":
        stage = Path(heldout_dir)
    summaries = run_dir / SUMMARIES
    files = list(
        dict.fromkeys(summaries / f"{t.file}.parquet" for t in tables.values())
    )
    heldout_files = (
        []
        if stage is None
        else [stage / _HELDOUT_SUMMARY / f"{name}.parquet" for name in HELDOUT_TABLES]
    )
    plans = (
        [run_dir / "run.json", stage.parents[1] / "run.json"]
        if stage is not None
        else []
    )
    needed = [*plans, *files, *(heldout_files if heldout == "required" else [])]
    missing = [str(p) for p in needed if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            f"The mPFC series run {run_dir.name!r} or its held-out stage lacks "
            f"{', '.join(missing)}."
        )
    if plans:
        check_same_fits(run_dir, stage.parents[1])
    read = {}
    for name, table in tables.items():
        filters = [("model", "in", list(table.models))] if table.models else []
        if table.terms is not None:
            filters.append(("term", "in", list(table.terms)))
        read[name] = pd.read_parquet(
            summaries / f"{table.file}.parquet", filters=filters or None
        )
    for name, table in read.items():
        check_complete(table, name)
    held = None if stage is None else read_heldout(stage, heldout)
    return RunReading(
        run_dir=run_dir,
        heldout_dir=stage,
        tables=read,
        heldout=held,
        files=(*plans, *files, *heldout_files),
    )


# --- Each day of a run, for Figure 7 --------------------------------------------------

#: The models whose checks Figure 7 reads per day: the kinds' (the units'
#: rates, the examples' observed rates) and every term's (the ripple-only
#: examples').
CHECKED_MODELS = (mss.KINDS_MODEL, mss.JOINT)


@dataclass(frozen=True)
class DaysReading:
    """What Figure 7 reads of each day of a run (:func:`read_days`).

    Attributes
    ----------
    days : list of tuple
        Every day of the cells' table, ``(animal, date)``, sorted.
    with_checks : list of tuple
        The days with the ``Q-kinds`` checks (its ``residuals``).
    events_by_kind : dict of str to int
        Each kind's events (``event_rasters.RIPPLE_SETS``) that reach a row
        of a day, over every day.
    event_counts : pd.DataFrame
        Of the days with checks, each cell's events of each kind that reach
        a row of its fit (``example_cells.cell_event_counts``), with
        ``animal`` and ``session_date``.
    rates : pd.DataFrame
        Of the days with checks, each cell's mean rate over the rows of its
        fit for each model of :data:`CHECKED_MODELS` (the checks' ``cells``:
        ``n_spikes`` over ``seconds``): ``cell_id``, ``n_spikes``,
        ``seconds``, ``animal``, ``session_date``, ``model``, ``rate_hz``.
    files : tuple of Path
        Every file read, once each, in the order read: each day's cohort
        file, then the checks tables read for it.
    """

    days: list[tuple[str, str]]
    with_checks: list[tuple[str, str]]
    events_by_kind: dict[str, int]
    event_counts: pd.DataFrame
    rates: pd.DataFrame
    files: tuple[Path, ...]

    def record(self) -> dict:
        """The days read, to save beside the figure."""
        return {
            "days": [f"{a}/{d}" for a, d in self.days],
            "days_with_checks": [f"{a}/{d}" for a, d in self.with_checks],
            "days_without_checks": [
                f"{a}/{d}" for a, d in self.days if (a, d) not in self.with_checks
            ],
        }


def _noted(files: list[Path], path: Path) -> Path:
    """``path``, added to ``files`` when not there yet."""
    if path not in files:
        files.append(path)
    return path


def load_day(run_dir: Path, animal: str, date: str) -> mpfc_design.PreparedDay:
    """A day's cohort file (the runner's ``cohort_path`` and ``cohort_file``,
    which refuses a file of another format), made ready as its models were
    (the support rule on the epochs' baselines, ``design.prepare_day``)."""
    stored = msf.cohort_file(msf.cohort_path(run_dir, animal, date))
    return mpfc_design.prepare_day(stored["day"])


def read_days(run_dir: Path, cells: pd.DataFrame) -> DaysReading:
    """Read each day of the run's cells' table ``cells`` (the ``Q-kinds``
    ``cells`` summary) for Figure 7: its cohort file, one day at a time
    (:func:`load_day`), and on a day with checks the checks' ``cells`` table of
    each model of :data:`CHECKED_MODELS` (``family.checks_dir``).

    Returns
    -------
    DaysReading
    """
    files: list[Path] = []
    days = cells[["animal", "session_date"]].drop_duplicates()
    days = sorted(map(tuple, days.to_numpy()))
    with_checks = [
        d
        for d in days
        if (msf.checks_dir(run_dir, *d, mss.KINDS_MODEL) / "residuals.parquet").exists()
    ]
    events_by_kind = dict.fromkeys(er.RIPPLE_SETS, 0)
    counts, rates = [], []
    for animal, date in days:
        _noted(files, msf.cohort_path(run_dir, animal, date))
        day = load_day(run_dir, animal, date)
        by_epoch = er.kinds_reaching_by_epoch(day)
        for kind, reaching in by_epoch.items():
            events_by_kind[kind] += int(reaching.sum())
        if (animal, date) in with_checks:
            mine = cells[(cells["animal"] == animal) & (cells["session_date"] == date)]
            counts.append(
                ex.cell_event_counts(by_epoch, mine).assign(
                    animal=animal, session_date=date
                )
            )
            for model in CHECKED_MODELS:
                folder = msf.checks_dir(run_dir, animal, date, model)
                checked = pd.read_parquet(
                    _noted(files, folder / "cells.parquet"),
                    columns=["cell_id", "n_spikes", "seconds"],
                )
                rates.append(
                    checked.assign(
                        animal=animal, session_date=date, model=model,
                        rate_hz=checked["n_spikes"] / checked["seconds"],
                    )
                )  # fmt: skip
        del day
    return DaysReading(
        days=days,
        with_checks=with_checks,
        events_by_kind=events_by_kind,
        event_counts=pd.concat(counts, ignore_index=True),
        rates=pd.concat(rates, ignore_index=True),
        files=tuple(files),
    )


def read_examples(
    run_dir: Path, wanted: pd.DataFrame, summaries: Mapping[str, pd.DataFrame]
) -> tuple[dict[tuple, er.Example], tuple[Path, ...]]:
    """Read the days of the units ``wanted`` and make each one's example
    (``event_rasters.make_example``): each day's cohort file and the checks'
    ``residuals`` of the event sets drawn, of ``Q-kinds``, or of ``joint``
    for a ripple-only example.

    Parameters
    ----------
    run_dir : Path
    wanted : pd.DataFrame
        One row per example: ``animal``, ``session_date``, ``cell_id``,
        ``pattern`` and ``_ripple`` (whether a ripple-only example)
        (``example_cells.ExampleSelection.wanted``).
    summaries : mapping of str to pd.DataFrame
        The run's summary tables, by Figure 7's names.

    Returns
    -------
    examples : dict
        ``(ripple, animal, date, cell_id)`` -> ``event_rasters.Example``.
    files : tuple of Path
        Every file read, once each, in the order read.
    """
    files: list[Path] = []
    examples = {}
    for (animal, date), part in wanted.groupby(["animal", "session_date"], sort=True):
        _noted(files, msf.cohort_path(run_dir, animal, date))
        day = load_day(run_dir, animal, date)
        for ripple, rows in part.groupby("_ripple"):
            model = mss.JOINT if ripple else mss.KINDS_MODEL
            sets = er.RIPPLE_SETS if ripple else er.EVENT_SETS
            folder = msf.checks_dir(run_dir, animal, date, model)
            residuals = pd.read_parquet(
                _noted(files, folder / "residuals.parquet"),
                filters=[("axis", "in", [f"lag_{s}" for s in sets.values()])],
            )
            for _, row in rows.iterrows():
                examples[(bool(ripple), animal, date, int(row["cell_id"]))] = (
                    er.make_example(day, row, summaries, residuals, ripple=bool(ripple))
                )
        del day
    return examples, tuple(files)
