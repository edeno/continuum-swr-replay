"""The epochs a per-epoch measurement makes, and the end of a complete run.

The runners that write one file per epoch from the canonical event table
(in ``scripts/event_properties/``: ``measure_event_speed.py``, ``measure_content_along_arms.py``,
``measure_content_mass_along_arms.py``, ``measure_event_start_and_rest_theta.py``,
``measure_ripple_class_structure.py``'s criterion) take their epochs from the
epoch register (:func:`epochs_to_measure`), each with the decode the event
features run recorded for it, and at the end of a complete run remove the files
of epochs outside the cohort (``runs.io.remove_unanalyzed_epoch_files``), so
their folders hold the analyzed epochs' files and nothing else
(``epoch_register.analyzed_epoch_files``, the readers' one check).

Every per-epoch runner follows one rule for a failed epoch: an epoch that
raises does not stop the run (:func:`attempt` records it), the other epochs
run and the run's manifest is written with the failed epochs' records, and the
run then exits with an error naming them (:func:`exit_if_failed`). A run with a
failed epoch is not complete: it removes no file.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from continuum_swr_replay import pinned_runs
from continuum_swr_replay.data_loaders.epoch_register import require_analyzed_epochs
from continuum_swr_replay.paths import event_features_root
from continuum_swr_replay.runs.batch import lost_epoch_record
from continuum_swr_replay.runs.io import analyzed_decodes


def epochs_to_measure(
    held: Iterable[str], source: str, requested: Sequence[str] | None = None
) -> list[tuple[str, str]]:
    """The epochs to measure, each with the SHA-256 of the decode frame the
    event features run (``pinned_runs.STATE_SPACE_FEATURES_RUN``) recorded for it:
    the epoch register's analyzed epochs, or the ``requested`` ones of them.

    Parameters
    ----------
    held : iterable of str
        The epochs of the rows the measurement reads (``swr_source.event_epoch_ids``).
    source : str
        Those rows' table, for the message.
    requested : sequence of str, optional
        A partial run's epochs (``--epochs``); all analyzed epochs by default.

    Raises
    ------
    ValueError
        If the rows do not hold the analyzed epochs, no more and no fewer
        (``epoch_register.require_analyzed_epochs``); a requested epoch is not
        analyzed; or the event features run does not mark an epoch ok
        (``runs.io.analyzed_decodes``).
    """
    require_analyzed_epochs(held, source)
    return analyzed_decodes(
        event_features_root() / pinned_runs.STATE_SPACE_FEATURES_RUN, requested
    )


def attempt(measure: Callable[[Any], Any], job: Any) -> tuple[Any, dict | None]:
    """``measure(job)``, or the record of its failure: an epoch that raises
    does not stop the run.

    A module-level function, so a pool's workers can run
    ``functools.partial(attempt, measure)``.

    Returns
    -------
    result : object
        What ``measure`` returned; None when it raised.
    failure : dict or None
        None, or the failed epoch's record (``runs.batch.lost_epoch_record``:
        ``status`` ``"failed"``, the error and its traceback).
    """
    try:
        return measure(job), None
    except Exception as error:  # recorded per epoch, and the run exits with it
        return None, lost_epoch_record(error)


def sort_attempts(
    identifiers: Sequence[str], attempts: Iterable[tuple[Any, dict | None]]
) -> tuple[list[tuple[str, Any]], dict[str, dict]]:
    r"""The epochs' :func:`attempt`\ s split: the measured ones and the failed
    ones, each failure printed. When every epoch failed, there is nothing to
    write: the run exits (:func:`exit_if_failed`).

    Parameters
    ----------
    identifiers : sequence of str
        The epochs, in the order of ``attempts``.
    attempts : iterable of (object, dict or None)

    Returns
    -------
    measured : list of (str, object)
        Each measured epoch's id and result, in order.
    failed : dict
        The failed epochs' records, by epoch id.
    """
    measured, failed = [], {}
    for identifier, (result, failure) in zip(identifiers, attempts, strict=True):
        if failure is None:
            measured.append((identifier, result))
        else:
            failed[identifier] = failure
            print(f"{identifier}: failed: {failure['error']}", flush=True)
    if not measured:
        exit_if_failed(failed)
    return measured, failed


def write_measured(
    jobs: Sequence[Sequence[Any]],
    results: Iterable[tuple[Any, dict | None]],
    write: Callable[[Any, Path], None],
    folder: Path,
    describe: Callable[[Any], str],
) -> dict[str, dict]:
    """Write each epoch's table to ``folder / "<epoch_id>.parquet"`` as it
    arrives, printing ``<epoch_id>: describe(table)``; a failed epoch is
    printed and written nowhere.

    Parameters
    ----------
    jobs : sequence of sequences
        The epochs' jobs, each starting with its epoch id, in the order of
        ``results``.
    results : iterable of (object, dict or None)
        Each job's :func:`attempt`.
    write : Callable
        Writes a table to a path.
    folder : Path
    describe : Callable
        A table's printed summary.

    Returns
    -------
    dict
        The failed epochs' records, by epoch id.
    """
    failed = {}
    for (identifier, *_), (table, failure) in zip(jobs, results, strict=True):
        if failure is not None:
            failed[identifier] = failure
            print(f"{identifier}: failed: {failure['error']}", flush=True)
            continue
        write(table, folder / f"{identifier}.parquet")
        print(f"{identifier}: {describe(table)}", flush=True)
    return failed


def exit_if_failed(failed: Mapping[str, Any]) -> None:
    """Exit with an error naming the failed epochs, if any: the end of every
    per-epoch run, after its manifest is written."""
    if failed:
        raise SystemExit(f"{len(failed)} epochs failed: {', '.join(sorted(failed))}")
