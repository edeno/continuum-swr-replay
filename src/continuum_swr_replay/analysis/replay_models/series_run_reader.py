"""The one reader of a model series run (rate, content and mPFC): the figures
(Figures 3 to 7, the supplements S4 and S5) and the summary builders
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

What a figure read is recorded beside it (:func:`figure_record`,
:func:`summaries_record`, :func:`rates_record`, :func:`heldout_record`,
:func:`heldout_files_record`). Nothing here draws: the figures' standards are
``visualization/series_figure_standards.py``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from continuum_swr_replay.analysis.replay_models.series_comparison import FIT_PLAN
from continuum_swr_replay.columns import require_columns
from continuum_swr_replay.paths import (
    content_series_run_dir,
    rate_series_run_dir,
    series_heldout_dir,
)
from continuum_swr_replay.runs.fit_provenance import fit_provenance_path
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.provenance import described_commit

__all__ = [
    "BY_ANIMAL",
    "COMPLETENESS",
    "HELDOUT_GAINS",
    "HELDOUT_SUMMARY",
    "SUMMARIES",
    "check_complete",
    "check_same_fits",
    "figure_record",
    "heldout_files_record",
    "heldout_record",
    "only_heldout_dir",
    "rates_record",
    "read_heldout",
    "read_heldout_scores",
    "read_summaries",
    "series_run",
    "summaries_record",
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


def figure_record(
    run_dir: Path,
    names: Iterable[str],
    produced_by: str,
    run_key: str = "rate_series_run",
) -> dict:
    """What a figure read, to save beside it: the script, the commit it ran
    at, the run and, for each summary table, its sha256 and the commit its
    summary step ran at (:func:`summaries_record`).

    Parameters
    ----------
    run_dir : Path
    names : iterable of str
        The tables :func:`read_summaries` read.
    produced_by : str
        The script (``runs.provenance.produced_by``).
    run_key : str
        The key of the run folder's name (``content_series_run`` for a
        content series run).

    Returns
    -------
    dict
        ``produced_by``, ``git_commit``, ``run_key`` (the run folder's name)
        and ``tables``.
    """
    return {
        "produced_by": produced_by,
        "git_commit": described_commit(),
        run_key: Path(run_dir).name,
        "tables": summaries_record(run_dir, tuple(names), require_provenance=True),
    }


def summaries_record(
    folder: Path, names: Sequence[str], require_provenance: bool = False
) -> dict:
    """Each summary table's sha256 (``<folder>/summaries/<name>.parquet``),
    and the commit its summary step ran at where it has a provenance sidecar
    (None where it has none: tables made outside a run's stages).

    Raises
    ------
    FileNotFoundError
        If ``require_provenance`` and a table has no sidecar: a run's own
        summary table is written by a stage, with one.
    """
    out = {}
    for name in names:
        path = Path(folder) / SUMMARIES / f"{name}.parquet"
        sidecar = fit_provenance_path(path)
        out[name] = {
            "sha256": sha256_file(path),
            "git_hash": json.loads(sidecar.read_text())["git_hash"]
            if require_provenance or sidecar.exists()
            else None,
        }
    return out


def rates_record(rates_dir: Path | None, run_dir: Path, names: Sequence[str]) -> dict:
    """What a figure read of a ``rates`` stage: its folder (``rates_dir``
    as given, or the run folder's name where it is None: the run's own
    stage) and its tables (:func:`summaries_record`)."""
    folder = rates_dir or run_dir
    return {
        "folder": str(rates_dir) if rates_dir else Path(run_dir).name,
        "tables": summaries_record(folder, names),
    }


#: The tables of the held-out gains (``rate.comparison.heldout_tables``,
#: :func:`read_heldout`).
HELDOUT_GAINS, HELDOUT_SUMMARY = "heldout_gains", "heldout_gain_summary"


def heldout_record(heldout: Path) -> dict:
    """What a figure read of a held-out stage: its run, its settings and its
    scores' sha256 and commit."""
    scores = Path(heldout) / "summary" / "scores.parquet"
    return {
        "run": Path(heldout).parents[1].name,
        "settings": Path(heldout).name,
        "scores": {
            "sha256": sha256_file(scores),
            "git_hash": json.loads(fit_provenance_path(scores).read_text())["git_hash"],
        },
    }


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


def heldout_files_record(heldout: Path) -> dict:
    """What a figure read of the held-out stage ``heldout``
    (:func:`read_heldout`): its settings folder and its two summary files'
    sha256."""
    folder = Path(heldout)
    return {
        "settings": folder.name,
        **{
            name: sha256_file(folder / "summary" / f"{name}.parquet")
            for name in ("gains", "gain_summary")
        },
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
