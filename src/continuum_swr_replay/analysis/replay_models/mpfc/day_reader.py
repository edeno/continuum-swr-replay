"""What Figure 7 reads of each day of an mPFC series run, beside the run's
summary tables (``run_reader.read_run``): each day's cohort file, one day at
a time, and the checks' ``cells`` tables, with each kind's events and each
unit's events and rate (:func:`read_days`); and the days of the units it
draws, with the checks' ``residuals`` and each unit's example made by
``event_rasters.make_example`` (:func:`read_examples`). Each gives the files
it read (:class:`DaysReading`), for the figure's record.

It is apart from ``run_reader`` because it reads the cohort files through the
family and makes the days ready as the fits did: the summary builder reads
through ``run_reader`` alone and does not import those.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import design as mpfc_design
from . import event_rasters as er
from . import example_cells as ex
from . import family as msf
from . import summaries as mss

__all__ = ["CHECKED_MODELS", "DaysReading", "load_day", "read_days", "read_examples"]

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
    """A day's stored cohort (the runner's ``cohort_path`` and
    ``cohort_file``, which refuses a cohort of another format or of the
    store of pickles), made ready as its models were (the support rule on
    the epochs' baselines, ``design.prepare_day``), with the cohort's stored
    settings and visit rules."""
    stored = msf.cohort_file(msf.cohort_path(run_dir, animal, date))
    return mpfc_design.prepare_day(
        stored["day"], stored["settings"], stored["visit_rules"]
    )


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
