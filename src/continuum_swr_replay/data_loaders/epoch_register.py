"""The epoch register: which run epochs are analyzed, and why every other one is not.

The rule:

    An epoch is analyzed if and only if it is a run epoch (`^[0-9]+_r[0-9]+$`) of
    a regular spatial-bandit session in Spyglass that is not the animal's
    first-exposure session, with parsed trials (`noPrePostTrialTimes`), and every
    decode input resolves to exactly one row: position map, position info and
    linearization, ripple band, CA1 ripple times, HPC marks; and the artifact run
    finds no S block in the epoch. Every other run epoch of a project session is
    excluded with exactly one enumerated reason code and its evidence, in one
    register that every stage reads and the audit checks.

The register is ``epoch_register.csv`` beside this module, one row per
``(nwb_file_name, epoch)``: its ``status`` (:class:`Status`), its ``reason``
(:class:`Reason`, empty for an analyzed epoch), its ``evidence`` and whether it
is the animal's first-exposure session (``first_exposure``, read by
:func:`first_exposure_epochs`). An
``epoch`` of ``*`` covers every epoch of a session none of whose run epochs is
known (no NWB file, or no run epoch in it). The register was generated once, on
2026-10-05, from the exclusion audit (553 run epochs and 4 sessions with none,
557 rows) and the populate plan; it is hand-maintained from then on. ``docs/epoch_register.md`` is generated from
it (``scripts/checks/write_epoch_register_doc.py``), and a unit test holds the two
together.

An animal's first-exposure session is its first spatial-bandit run session:
p(R) of 1 at all six ports for 100 trials, then 0.5 at all six for the next 100
(Comrie et al. 2024, bioRxiv, doi:10.1101/2024.09.23.613567, Methods). The
register flags it on one epoch per animal, and that epoch is excluded for
``FIRST_EXPOSURE``: the task has no bandit structure there, and the paper analyzes
one cohort throughout (project lead, 2026-12-01). The flag stays a fact about the
epoch; a flagged epoch has the reason ``FIRST_EXPOSURE`` and no other, and
``FIRST_EXPOSURE`` is the reason of a flagged epoch only.

When several reasons hold for one epoch, the register records the first in the
rule's order: no data (``NO_NWB``, ``NO_RUN_EPOCH``), then the task
(``DEPLETION_TASK``, ``FIRST_EXPOSURE``), then Spyglass (``NOT_INGESTED``, ``NO_TRIAL_INTERVALS``),
then the decode inputs (``PENDING_POPULATE``, ``MISSING_INPUT``), then the
artifact run (``SUSTAINED_NOISE``). The evidence names the others: peanut's
first-exposure epoch, ``peanut20201124_.nwb 02_r1``, has no parsed trials either,
and is ``FIRST_EXPOSURE``. An epoch the
artifact run has read is populated, so ``PENDING_POPULATE`` no longer holds for
it.

The cohort is pinned here, not in Spyglass. A populate that makes a pending
epoch decodable lists it in ``get_epoch_info``, but it is analyzed only once its
decodes exist and its entry is changed to ``analyzed``. Every stage that
enumerates epochs from Spyglass reads :func:`analyzed_epochs` (the decoders, the
SWR runner, the Widloski runner, the table builders, the PFC runner), and every
reader of a decode folder reads :func:`analyzed_decode_files` instead of a glob.
``get_epoch_info`` listing an epoch the register does not, or not listing one
the register analyzes, stops them: the cohort never changes silently.

The incremental update of the pending epochs: after their populates, decode them
alone with ``--pending-only`` (:func:`pending_epochs`) into a staging
``--save_dir``, and run the SWR and Widloski runners with ``--pending-only``
(the Widloski runner with ``--root`` at that staging folder). Then promote the
staged decodes into the canonical folder in the same change that flips their
entries to ``analyzed`` and regenerates the doc. The canonical folder only ever
holds analyzed epochs' decodes, which the audit checks (``decode_folder``).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable
from enum import StrEnum
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from ..decoding.identifiers import (
    RUN_EPOCH_PATTERN,
    format_epoch_identifier,
    parse_nwb_filename,
)
from .utils import get_epoch_info

REGISTER_PATH = Path(__file__).with_name("epoch_register.csv")
"""The committed register, one row per (nwb_file_name, epoch)."""

COLUMNS = ("nwb_file_name", "epoch", "status", "reason", "evidence", "first_exposure")
SESSION_WIDE = "*"
"""The ``epoch`` of an entry that covers every epoch of its session."""

RULE = (
    "An epoch is analyzed if and only if it is a run epoch (`^[0-9]+_r[0-9]+$`) "
    "of a regular spatial-bandit session in Spyglass that is not the animal's "
    "first-exposure session, with parsed trials (`noPrePostTrialTimes`), and "
    "every decode input resolves to exactly one row: position map, position info "
    "and linearization, ripple band, CA1 ripple times, HPC marks; and the artifact "
    "run finds no S block in the epoch. Every other run epoch of a project session "
    "is excluded with exactly one enumerated reason code and its evidence, in one "
    "register that every stage reads and the audit checks."
)
"""The project lead's exclusion rule (2026-10-05), with the S-block clause added
on 2026-10-10 and the first-exposure clause on 2026-12-01."""

_FLAGS = {"True": True, "False": False}
"""How ``first_exposure`` is written in the CSV, and what it reads as."""


class Status(StrEnum):
    """Whether the stages analyze an epoch."""

    ANALYZED = "analyzed"
    """In the cohort: every stage processes it."""
    PENDING = "pending"
    """Not yet analyzed: its reason is ``PENDING_POPULATE``. Only a
    ``--pending-only`` run of the decoders, the SWR runner or the Widloski runner
    processes it."""
    EXCLUDED = "excluded"
    """Never analyzed, for its reason."""


class Reason(StrEnum):
    """Why an epoch is not analyzed. Exactly one per unanalyzed entry."""

    NO_NWB = "NO_NWB"
    NO_RUN_EPOCH = "NO_RUN_EPOCH"
    DEPLETION_TASK = "DEPLETION_TASK"
    FIRST_EXPOSURE = "FIRST_EXPOSURE"
    NOT_INGESTED = "NOT_INGESTED"
    NO_TRIAL_INTERVALS = "NO_TRIAL_INTERVALS"
    PENDING_POPULATE = "PENDING_POPULATE"
    MISSING_INPUT = "MISSING_INPUT"
    SUSTAINED_NOISE = "SUSTAINED_NOISE"


REASON_DEFINITIONS: dict[Reason, str] = {
    Reason.NO_NWB: (
        "No NWB file in either raw store and no Spyglass entry: there are no data."
    ),
    Reason.NO_RUN_EPOCH: "The session's NWB file holds no run epoch.",
    Reason.DEPLETION_TASK: (
        "A depletion session: a decaying reward schedule, a task variant, not the "
        "regular spatial bandit."
    ),
    Reason.FIRST_EXPOSURE: (
        "The animal's first-exposure session: every port pays with certainty for "
        "100 trials, then with probability 0.5 for 100, so the task has no bandit "
        "structure; left out of the paper's cohort (project lead, 2026-12-01)."
    ),
    Reason.NOT_INGESTED: "The session is not (fully) ingested in Spyglass.",
    Reason.NO_TRIAL_INTERVALS: (
        "Trial parsing failed: the epoch has no `noPrePostTrialTimes` interval."
    ),
    Reason.PENDING_POPULATE: (
        "A decode input is missing from Spyglass and a planned populate adds it; "
        "analyzed once its decodes exist and its entry is updated."
    ),
    Reason.MISSING_INPUT: (
        "A decode input is missing from Spyglass and no fix is planned."
    ),
    Reason.SUSTAINED_NOISE: (
        "The artifact run finds an S block (sustained ripple-band noise) in the "
        "epoch. That noise's effect on the decode outside the mask could not be "
        "bounded, so the whole epoch is left out (project lead, 2026-10-10)."
    ),
}
"""One line per reason code."""


def reason_status(reason: Reason) -> Status:
    """The status an entry with this reason has: pending only for a populate."""
    return Status.PENDING if reason is Reason.PENDING_POPULATE else Status.EXCLUDED


class RegisterEntry(NamedTuple):
    """One register entry: an epoch's status, its reason and the evidence."""

    status: Status
    reason: Reason | None
    evidence: str


class EpochRegisterError(LookupError):
    """An epoch the register does not list, or a cohort Spyglass does not hold."""


def _problems(frame: pd.DataFrame) -> list[str]:
    """Every way `frame`'s rows break the register's contract."""
    problems = []
    keys = frame["nwb_file_name"] + " " + frame["epoch"]
    for key in sorted(set(keys[keys.duplicated()])):
        problems.append(f"{key} is registered more than once")
    session_wide = frame["epoch"] == SESSION_WIDE
    overlap = set(frame.loc[session_wide, "nwb_file_name"]) & set(
        frame.loc[~session_wide, "nwb_file_name"]
    )
    for name in sorted(overlap):
        problems.append(f"{name} has a session-wide '*' entry and epoch entries")
    flagged = frame.loc[frame["first_exposure"] == "True", "nwb_file_name"]
    animals = flagged.map(lambda name: parse_nwb_filename(name)[0])
    for animal in sorted(set(animals[animals.duplicated()])):
        problems.append(f"{animal} has more than one first-exposure epoch")
    for row in frame.itertuples(index=False):
        key = f"{row.nwb_file_name} {row.epoch}"
        if row.epoch != SESSION_WIDE and not RUN_EPOCH_PATTERN.match(row.epoch):
            problems.append(f"{key}: epoch is neither '*' nor a run epoch name")
        if row.first_exposure not in _FLAGS:
            problems.append(
                f"{key}: first_exposure is True or False, not {row.first_exposure!r}"
            )
        elif row.first_exposure == "True" and row.epoch == SESSION_WIDE:
            problems.append(f"{key}: a session-wide '*' entry is not first exposure")
        elif row.first_exposure == "True" and row.reason != Reason.FIRST_EXPOSURE:
            problems.append(
                f"{key}: a first-exposure epoch is excluded for FIRST_EXPOSURE, not "
                f"{row.status} {row.reason!r}"
            )
        elif row.first_exposure == "False" and row.reason == Reason.FIRST_EXPOSURE:
            problems.append(
                f"{key}: FIRST_EXPOSURE is the reason of a first-exposure epoch only"
            )
        if row.status not in set(Status):
            problems.append(
                f"{key}: status {row.status!r} is not one of "
                f"{', '.join(status.value for status in Status)}"
            )
            continue
        if row.status == Status.ANALYZED:
            if row.reason:
                problems.append(
                    f"{key}: an analyzed entry has no reason, not {row.reason!r}"
                )
            if row.epoch == SESSION_WIDE:
                problems.append(f"{key}: a session-wide '*' entry must be excluded")
            continue
        if row.reason not in set(Reason):
            problems.append(f"{key}: reason {row.reason!r} is not a Reason code")
            continue
        expected = reason_status(Reason(row.reason))
        if row.status != expected:
            problems.append(
                f"{key}: PENDING_POPULATE is the reason of a pending entry, not of "
                "an excluded one"
                if row.reason == Reason.PENDING_POPULATE
                else f"{key}: a pending entry's reason is PENDING_POPULATE, not "
                f"{row.reason}"
            )
        if row.epoch == SESSION_WIDE and row.status != Status.EXCLUDED:
            problems.append(
                f"{key}: a session-wide '*' entry must be excluded, not {row.status}"
            )
        if not row.evidence.strip():
            problems.append(f"{key}: an unanalyzed entry needs its evidence")
    return problems


def read_register(path: Path | None = None) -> pd.DataFrame:
    """Read and check an epoch register.

    Parameters
    ----------
    path : Path, optional
        A register CSV; ``REGISTER_PATH``, the committed one, by default.

    Returns
    -------
    pd.DataFrame
        Indexed by ``(nwb_file_name, epoch)``, with columns ``status``,
        ``reason`` (``""`` for an analyzed epoch), ``evidence`` and
        ``first_exposure`` (bool).

    Raises
    ------
    ValueError
        If the file breaks the register's contract: an epoch registered twice,
        a session-wide entry beside epoch entries, an unknown status or reason,
        a reason that does not match the status, an unanalyzed entry with no
        evidence, a ``first_exposure`` other than ``True`` or ``False`` (or set
        on a session-wide entry), an animal with two first-exposure epochs, a
        first-exposure epoch not excluded for ``FIRST_EXPOSURE``, or that reason on
        an epoch not flagged.
    """
    if path is None:
        path = REGISTER_PATH
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(frame.columns) != COLUMNS:
        raise ValueError(f"{path}: columns {list(frame.columns)}, not {list(COLUMNS)}")
    problems = _problems(frame)
    if problems:
        raise ValueError(
            f"{path} is not a valid epoch register: " + "; ".join(problems[:10])
        )
    frame["first_exposure"] = frame["first_exposure"].map(_FLAGS)
    return frame.set_index(["nwb_file_name", "epoch"]).sort_index()


def register_entry(
    nwb_file_name: str, epoch: str, register: pd.DataFrame | None = None
) -> RegisterEntry:
    """The register's entry for an epoch: its own, or its session's ``*`` entry.

    Parameters
    ----------
    nwb_file_name, epoch : str
        Such as ``"chimi20200212_.nwb"`` and ``"02_r1"``.
    register : pd.DataFrame, optional
        ``read_register``'s frame; the committed register by default.

    Raises
    ------
    EpochRegisterError
        If the register has no entry for the epoch.
    """
    if register is None:
        register = read_register()
    for key in ((nwb_file_name, epoch), (nwb_file_name, SESSION_WIDE)):
        if key in register.index:
            row = register.loc[key]
            return RegisterEntry(
                Status(row["status"]),
                Reason(row["reason"]) if row["reason"] else None,
                row["evidence"],
            )
    raise EpochRegisterError(
        f"{nwb_file_name} {epoch} is not in the epoch register ({REGISTER_PATH.name})"
    )


def register_reason(nwb_file_name: str, epoch: str) -> Reason | None:
    """Why the register does not analyze an epoch; None if it does.

    Raises
    ------
    EpochRegisterError
        If the register has no entry for the epoch.
    """
    return register_entry(nwb_file_name, epoch).reason


def select_epochs(
    epoch_info: pd.DataFrame,
    statuses: set[Status],
    register: pd.DataFrame,
    reasons: Collection[Reason] = (),
) -> pd.DataFrame:
    """``epoch_info``'s rows whose register status is one of `statuses`, or
    whose reason is one of `reasons`.

    Parameters
    ----------
    epoch_info : pd.DataFrame
        ``get_epoch_info``'s frame, indexed by ``(nwb_file_name,
        interval_list_name)``.
    statuses : set of Status
    register : pd.DataFrame
        ``read_register``'s frame.
    reasons : collection of Reason, optional
        Unanalyzed entries also selected, such as ``SUSTAINED_NOISE`` for the
        artifact runner.

    Raises
    ------
    EpochRegisterError
        If `epoch_info` lists an epoch the register does not, or lacks an epoch
        the register gives one of `statuses` or `reasons`.
    """
    keys = list(epoch_info.index)
    unregistered, absent = registration_gaps(keys, register, statuses, reasons)
    if unregistered:
        raise EpochRegisterError(
            f"get_epoch_info lists {len(unregistered)} epoch(s) the epoch register "
            "does not; register each with its status, reason and evidence: "
            + ", ".join(f"{name} {epoch}" for name, epoch in unregistered)
        )
    if len(absent):
        by_status = ", ".join(
            f"{len(group)} {status} epoch(s)"
            for status, group in absent.groupby("status", sort=True)
        )
        raise EpochRegisterError(
            f"{by_status} of the register are not in get_epoch_info, so Spyglass "
            "cannot serve them (a pending one needs its populate first): "
            + ", ".join(f"{name} {epoch}" for name, epoch in absent.index)
        )
    entries = [register_entry(name, epoch, register) for name, epoch in keys]
    keep = [entry.status in statuses or entry.reason in reasons for entry in entries]
    return epoch_info[keep]


def registration_gaps(
    keys: list[tuple[str, str]],
    register: pd.DataFrame,
    statuses: set[Status],
    reasons: Collection[Reason] = (),
) -> tuple[list[tuple[str, str]], pd.DataFrame]:
    """The listed epochs the register lacks, and its epochs of `statuses` (or
    `reasons`) not listed.

    Parameters
    ----------
    keys : list of (str, str)
        ``(nwb_file_name, epoch)`` of the epochs ``get_epoch_info`` lists.
    register : pd.DataFrame
        ``read_register``'s frame.
    statuses : set of Status
    reasons : collection of Reason, optional

    Returns
    -------
    unregistered : list of (str, str)
        Listed keys with no entry, theirs or their session's.
    absent : pd.DataFrame
        The register's epoch entries with one of `statuses` or `reasons` that
        `keys` lacks.
    """
    unregistered = [
        (name, epoch)
        for name, epoch in keys
        if (name, epoch) not in register.index
        and (name, SESSION_WIDE) not in register.index
    ]
    wanted = register[
        register["status"].isin(statuses) | register["reason"].isin(reasons)
    ]
    absent = wanted[~wanted.index.isin(keys)]
    return unregistered, absent


def analyzed_epochs(
    include_pending: bool = False, include_sustained_noise: bool = False
) -> pd.DataFrame:
    """``get_epoch_info``'s epochs that the register analyzes: the cohort.

    Parameters
    ----------
    include_pending : bool, optional
        Also the pending epochs. The artifact runner asks for both at once
        (``--include-pending``: runbook R9 runs the analyzed and the pending
        epochs together). The incremental update of the decoders, the SWR runner
        and the Widloski runner takes :func:`pending_epochs` alone.
    include_sustained_noise : bool, optional
        Also the epochs excluded for ``SUSTAINED_NOISE``. Only the artifact
        runner asks for them, so that a new artifact run re-tests them; the
        audit's ``sustained_noise`` check needs their cores.

    Returns
    -------
    pd.DataFrame
        ``get_epoch_info``'s rows and columns for those epochs, in its order.

    Raises
    ------
    EpochRegisterError
        If ``get_epoch_info`` lists an epoch the register does not, or does not
        list an epoch the register analyzes (or, with `include_pending`, one it
        holds pending, or with `include_sustained_noise`, one it excludes for
        ``SUSTAINED_NOISE``): the cohort would otherwise change without a
        register edit.
    """
    statuses = {Status.ANALYZED}
    if include_pending:
        statuses.add(Status.PENDING)
    reasons = {Reason.SUSTAINED_NOISE} if include_sustained_noise else set()
    return select_epochs(get_epoch_info(), statuses, read_register(), reasons)


def pending_epochs() -> pd.DataFrame:
    """``get_epoch_info``'s epochs that the register holds pending, and no other.

    For an incremental run over the pending epochs alone (``--pending-only``),
    after their populates.

    Returns
    -------
    pd.DataFrame
        ``get_epoch_info``'s rows and columns for those epochs, in its order.

    Raises
    ------
    EpochRegisterError
        If the register holds no pending epoch, so there is nothing to run; if
        ``get_epoch_info`` does not list one of them, so its populate has not
        happened; or if it lists an epoch the register does not.
    """
    register = read_register()
    if not (register["status"] == Status.PENDING).any():
        raise EpochRegisterError("the epoch register holds no pending epoch to run")
    return select_epochs(get_epoch_info(), {Status.PENDING}, register)


def epochs_to_run(pending_only: bool = False) -> pd.DataFrame:
    """The epochs a stage runs: the analyzed ones, or with `pending_only` the
    pending ones alone (:func:`analyzed_epochs`, :func:`pending_epochs`)."""
    return pending_epochs() if pending_only else analyzed_epochs()


def analyzed_epoch_ids(register: pd.DataFrame | None = None) -> list[str]:
    """``{stem}_{epoch}_HPC`` of every analyzed epoch, sorted.

    The name every HPC decode file of the epoch starts with. Read from the
    register alone, not from Spyglass, so a reader of decode files needs no
    database.
    """
    if register is None:
        register = read_register()
    analyzed = register.index[register["status"] == Status.ANALYZED]
    return sorted(
        format_epoch_identifier(name, epoch, "HPC") for name, epoch in analyzed
    )


SHOWN_EPOCHS = 3
"""How many epochs a coverage message names, of each kind."""


def _some(epoch_ids: list[str]) -> str:
    """The first :data:`SHOWN_EPOCHS` of ``epoch_ids``, joined, with ``...``
    when there are more."""
    more = ", ..." if len(epoch_ids) > SHOWN_EPOCHS else ""
    return ", ".join(epoch_ids[:SHOWN_EPOCHS]) + more


def coverage_refusal(
    epoch_ids: Iterable[str],
    source: str,
    expected: Iterable[str] | None = None,
    *,
    ignore_outside: bool = False,
) -> str | None:
    """Why an input does not hold the analyzed epochs, or None: the one message
    every coverage check gives.

    Parameters
    ----------
    epoch_ids : iterable of str
        The epochs the input holds (``{stem}_{epoch}_HPC``), repeats allowed.
    source : str
        The input, for the message.
    expected : iterable of str, optional
        The analyzed epochs (:func:`analyzed_epoch_ids` by default).
    ignore_outside : bool, optional
        An epoch outside the cohort is not a reason (the reader takes the
        analyzed epochs' part only, as a figure's draft reading does); a
        missing one still is.

    Returns
    -------
    str or None
        ``"<source> holds <n> epochs, not the <m> analyzed ones: <k> analyzed
        epochs missing (<a few>); <j> epochs outside the cohort (<a few>)"``,
        with only the parts that apply.
    """
    held = set(epoch_ids)
    expected = set(analyzed_epoch_ids() if expected is None else expected)
    missing = sorted(expected - held)
    outside = [] if ignore_outside else sorted(held - expected)
    gaps = []
    if missing:
        gaps.append(f"{len(missing)} analyzed epochs missing ({_some(missing)})")
    if outside:
        gaps.append(f"{len(outside)} epochs outside the cohort ({_some(outside)})")
    if not gaps:
        return None
    return (
        f"{source} holds {len(held)} epochs, not the {len(expected)} analyzed ones: "
        + "; ".join(gaps)
    )


def require_analyzed_epochs(
    epoch_ids: Iterable[str], source: str, *, one_each: bool = False
) -> None:
    """Refuse an input that does not hold the analyzed epochs, no more and no fewer.

    The check of a table's rows; a folder of per-epoch files is checked by
    :func:`analyzed_epoch_files`, a run with a manifest by
    ``runs.io.read_complete_run``, all with :func:`coverage_refusal`'s message.

    Parameters
    ----------
    epoch_ids : iterable of str
        The epochs the input holds (``{stem}_{epoch}_HPC``), repeats allowed
        unless `one_each`.
    source : str
        The input, for the message.
    one_each : bool, optional
        The input has one row per epoch: an epoch held twice is refused too.

    Raises
    ------
    ValueError
        If the epochs are not :func:`analyzed_epoch_ids`' ones, or, with
        `one_each`, an epoch is held more than once.
    """
    epoch_ids = list(epoch_ids)
    reason = coverage_refusal(epoch_ids, source)
    if reason is not None:
        raise ValueError(reason)
    if one_each:
        counts = pd.Series(epoch_ids).value_counts()
        twice = sorted(counts.index[counts > 1])
        if twice:
            raise ValueError(f"{source} holds {_some(twice)} twice")


def files_by_epoch(folder: Path, pattern: str) -> dict[str, Path]:
    """Every file of `folder` that `pattern` matches, by the epoch id its name
    holds where the pattern's one ``*`` is, sorted; nothing checked
    (:func:`analyzed_epoch_files` checks)."""
    prefix, suffix = pattern.split("*")
    found = {}
    for path in sorted(folder.glob(pattern)):
        name = path.relative_to(folder).as_posix()
        found[name[len(prefix) : len(name) - len(suffix)]] = path
    return found


def analyzed_epoch_files(
    folder: Path, pattern: str = "*.parquet", *, draft: bool = False
) -> list[Path]:
    """The analyzed epochs' files of a per-epoch output, by epoch: the one way
    a reader takes a folder of per-epoch files.

    Parameters
    ----------
    folder : Path
        The output's folder.
    pattern : str, optional
        The files' glob under `folder`, whose one ``*`` is the epoch id:
        ``"*.parquet"`` (``<epoch id>.parquet``), ``"*_events.parquet"``,
        ``"*/metrics.parquet"`` (a folder per epoch).
    draft : bool, optional
        The draft reading: the files of epochs outside the cohort are left out
        instead of refused (a figure's ``--draft``, which marks what it makes).

    Returns
    -------
    list of Path
        Each analyzed epoch's file, in the order of :func:`analyzed_epoch_ids`.

    Raises
    ------
    ValueError
        If an analyzed epoch has no file, or, unless `draft`, a file the
        pattern matches is of an epoch outside the cohort (or of no epoch)
        (:func:`coverage_refusal`).
    """
    found = files_by_epoch(folder, pattern)
    expected = analyzed_epoch_ids()
    reason = coverage_refusal(
        found, f"{folder}/{pattern}", expected, ignore_outside=draft
    )
    if reason is not None:
        raise ValueError(reason)
    return [found[epoch_id] for epoch_id in expected]


def analyzed_animals(register: pd.DataFrame | None = None) -> tuple[str, ...]:
    """The animals with an analyzed epoch, in register order.

    Read from the register alone, like :func:`analyzed_epoch_ids`, so a script
    that lists the cohort's animals needs no database. The register is sorted
    by NWB file name, so the order is alphabetical:
    ``("chimi", "j16", "peanut", "senor", "wilbur")``.
    """
    if register is None:
        register = read_register()
    analyzed = register.index[register["status"] == Status.ANALYZED]
    animals = (parse_nwb_filename(name)[0] for name, _ in analyzed)
    return tuple(dict.fromkeys(animals))


def first_exposure_epochs(
    register: pd.DataFrame | None = None,
) -> list[tuple[str, str]]:
    """Each animal's first-exposure epoch (excluded for ``FIRST_EXPOSURE``).

    Read from the register's ``first_exposure`` column alone, like
    :func:`analyzed_epoch_ids`, so a reader needs no database.

    Parameters
    ----------
    register : pd.DataFrame, optional
        ``read_register``'s frame; the committed register by default.

    Returns
    -------
    list of (str, str)
        ``(nwb_file_name, epoch)``, sorted. The committed register gives one
        per animal, ``("peanut20201124_.nwb", "02_r1")`` among them.
    """
    if register is None:
        register = read_register()
    return list(register.index[register["first_exposure"].to_numpy()])


def analyzed_decode_files(
    directory: Path, suffix: str, *, require_all: bool = False
) -> list[Path]:
    """The analyzed epochs' decode files ``{epoch_id}{suffix}`` in `directory`.

    The register's replacement for globbing a decode folder: a file of an epoch
    the register does not analyze (pending, excluded or unregistered) is never
    returned, whatever else the folder holds.

    Parameters
    ----------
    directory : Path
        A decode folder, such as ``paths.processed_data_dir()``.
    suffix : str
        What follows the epoch id, such as ``"_80_data_over_time.pkl"`` or
        ``"_contfrag_data_over_time.pkl"``.
    require_all : bool, optional
        Raise if an analyzed epoch's file is missing, rather than leave it out.

    Returns
    -------
    list of Path
        Sorted by epoch id; only files that exist.

    Raises
    ------
    FileNotFoundError
        With `require_all`, if an analyzed epoch's file is not in `directory`.
    """
    analyzed = analyzed_epoch_ids()
    present = [
        epoch_id
        for epoch_id in analyzed
        if (directory / f"{epoch_id}{suffix}").exists()
    ]
    if require_all:
        # only the analyzed epochs are looked for: only a missing one counts
        reason = coverage_refusal(present, f"{directory}/*{suffix}", analyzed)
        if reason is not None:
            raise FileNotFoundError(reason)
    return [directory / f"{epoch_id}{suffix}" for epoch_id in present]
