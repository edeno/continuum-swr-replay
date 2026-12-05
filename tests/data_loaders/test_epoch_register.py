"""The epoch register: its contents, its rule and the selection every stage uses.

Nothing here reaches the Spyglass database: ``get_epoch_info`` is replaced by a
frame of the epochs a test names, and a test of ``get_epoch_info`` itself
replaces ``spyglass.common`` in ``sys.modules``.

The committed register is checked for its contract, and for covering every key
of the 2026-10-05 exclusion audit (``tests/support/data/epoch_register/
exclusions_table_keys.csv``: the 557 keys of ``exclusions_table.csv``, a blank
epoch for a session with no run epoch). No test pins an epoch's status there
that a register edit could change: which epochs are analyzed is the audit's to
check, live. The selections and lookups are tested on registers written under
``tmp_path``, which ``REGISTER_PATH`` is pointed at.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pandas as pd
import pytest

from continuum_swr_replay.data_loaders import epoch_register, utils
from continuum_swr_replay.data_loaders.constants import (
    FIRST_EXPOSURE_DESCRIPTIONS,
    NWB_FILES,
    REGULAR_SESSION_DESCRIPTION,
)
from continuum_swr_replay.data_loaders.epoch_register import (
    EpochRegisterError,
    Reason,
    Status,
    analyzed_animals,
    analyzed_decode_files,
    analyzed_epoch_files,
    analyzed_epoch_ids,
    analyzed_epochs,
    coverage_refusal,
    epochs_to_run,
    first_exposure_epochs,
    pending_epochs,
    read_register,
    reason_status,
    register_entry,
    register_reason,
    require_analyzed_epochs,
    select_epochs,
)
from continuum_swr_replay.decoding.identifiers import (
    format_epoch_identifier,
    parse_epoch_identifier,
    parse_nwb_filename,
)

AUDIT_KEYS = (
    Path(__file__).resolve().parents[1]
    / "support"
    / "data"
    / "epoch_register"
    / "exclusions_table_keys.csv"
)
COLUMNS = ["nwb_file_name", "epoch", "status", "reason", "evidence", "first_exposure"]

ROWS = [
    ["a20200101_.nwb", "02_r1", "analyzed", "", "", "False"],
    ["a20200101_.nwb", "04_r2", "analyzed", "", "", "False"],
    ["a20200101_.nwb", "06_r3", "pending", "PENDING_POPULATE", "no PIM row", "False"],
    ["b20200102_.nwb", "02_r1", "pending", "PENDING_POPULATE", "no LFPV1", "False"],
    ["b20200102_.nwb", "04_r2", "excluded", "DEPLETION_TASK", "decay 80", "False"],
    ["c20200103_.nwb", "*", "excluded", "NO_NWB", "no NWB file anywhere", "False"],
]
"""A small register: two analyzed, two pending, an excluded epoch, a
session-wide entry; no first-exposure epoch."""
ANALYZED = [("a20200101_.nwb", "02_r1"), ("a20200101_.nwb", "04_r2")]
PENDING = [("a20200101_.nwb", "06_r3"), ("b20200102_.nwb", "02_r1")]


def _epoch_info(keys: list[tuple[str, str]]) -> pd.DataFrame:
    """``get_epoch_info``'s frame for these (nwb_file_name, epoch) pairs."""
    animal_date = [parse_nwb_filename(nwb_file_name) for nwb_file_name, _ in keys]
    return pd.DataFrame(
        {
            "animal": [animal for animal, _ in animal_date],
            "date": [date for _, date in animal_date],
            "epoch": [int(epoch.split("_")[0]) for _, epoch in keys],
        },
        index=pd.MultiIndex.from_tuples(
            keys, names=["nwb_file_name", "interval_list_name"]
        ),
    )


def _write_register(path: Path, rows: list[list[str]]) -> Path:
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    return path


@pytest.fixture
def small_register(tmp_path, monkeypatch):
    """``REGISTER_PATH`` pointed at a register of `ROWS`."""
    path = _write_register(tmp_path / "epoch_register.csv", ROWS)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)
    return path


def _listing(monkeypatch, keys: list[tuple[str, str]]) -> None:
    """``get_epoch_info`` lists exactly `keys`."""
    monkeypatch.setattr(epoch_register, "get_epoch_info", lambda: _epoch_info(keys))


# --------------------------------------------------------------------------
# The committed register
# --------------------------------------------------------------------------


def test_the_register_covers_every_key_of_the_audit():
    audit = pd.read_csv(AUDIT_KEYS, dtype=str, keep_default_na=False)
    audited = set(
        zip(audit["nwb_file_name"], audit["epoch"].replace("", "*"), strict=True)
    )

    assert len(audit) == 557
    assert audited <= set(read_register().index)


def test_no_epoch_has_two_statuses():
    frame = pd.read_csv(epoch_register.REGISTER_PATH, dtype=str, keep_default_na=False)
    assert list(frame.columns) == COLUMNS
    assert not frame.duplicated(["nwb_file_name", "epoch"]).any()
    session_wide = set(frame.loc[frame["epoch"] == "*", "nwb_file_name"])
    with_epochs = set(frame.loc[frame["epoch"] != "*", "nwb_file_name"])
    assert session_wide.isdisjoint(with_epochs)


def test_every_unanalyzed_entry_has_one_reason_and_its_evidence():
    register = read_register()
    analyzed = register["status"] == Status.ANALYZED

    assert (register.loc[analyzed, "reason"] == "").all()
    others = register[~analyzed]
    assert others["reason"].map(lambda reason: reason in set(Reason)).all()
    assert (others["evidence"].str.strip() != "").all()
    pending = others["status"] == Status.PENDING
    assert (others.loc[pending, "reason"] == Reason.PENDING_POPULATE).all()
    assert (others.loc[~pending, "reason"] != Reason.PENDING_POPULATE).all()


def test_the_two_uningested_wilbur_sessions_are_not_ingested_not_depletion():
    """wilbur20210401 is partly ingested and blocked; wilbur20210416, "regular -
    after depletion", was never ingested. Neither is a depletion session."""
    register = read_register()
    for name, n_epochs in (("wilbur20210401_.nwb", 8), ("wilbur20210416_.nwb", 7)):
        rows = register.loc[name]
        assert len(rows) == n_epochs
        assert (rows["reason"] == Reason.NOT_INGESTED).all()
    assert (register.loc["wilbur20210416_.nwb", "evidence"].str.startswith(
        "Never ingested"
    )).all()  # fmt: skip
    assert (register.loc["wilbur20210404_.nwb", "reason"] == "DEPLETION_TASK").all()


def test_every_reason_has_a_one_line_definition():
    assert set(epoch_register.REASON_DEFINITIONS) == set(Reason)
    for definition in epoch_register.REASON_DEFINITIONS.values():
        assert definition.strip() and "\n" not in definition


def test_the_rule_is_stated_in_the_module_docstring():
    docstring = " ".join((epoch_register.__doc__ or "").split())
    assert " ".join(epoch_register.RULE.split()) in docstring


def test_the_committed_cohort_is_whatever_the_register_analyzes(monkeypatch):
    """With Spyglass listing every analyzed and pending epoch, as after the
    populates, the cohort is exactly the register's analyzed entries."""
    register = read_register()
    keys = [key for key in register.index if key[1] != "*"]
    status = dict(zip(register.index, register["status"], strict=True))
    listed = [key for key in keys if status[key] != Status.EXCLUDED]
    _listing(monkeypatch, listed)

    assert set(analyzed_epochs().index) == {
        key for key in listed if status[key] == Status.ANALYZED
    }
    pending = {key for key in listed if status[key] == Status.PENDING}
    if pending:
        assert set(pending_epochs().index) == pending
    else:
        with pytest.raises(EpochRegisterError, match="no pending epoch"):
            pending_epochs()


# --------------------------------------------------------------------------
# Reading a register by hand edits
# --------------------------------------------------------------------------


GOOD_ROWS = [
    [
        "a20200101_.nwb",
        "02_r1",
        "excluded",
        "FIRST_EXPOSURE",
        "p(R) 1 then 0.5",
        "True",
    ],
    ["a20200101_.nwb", "04_r2", "pending", "PENDING_POPULATE", "no PIM row", "False"],
    ["b20200101_.nwb", "*", "excluded", "NO_NWB", "no NWB file anywhere", "False"],
]


def test_a_well_formed_register_is_read_by_epoch(tmp_path):
    register = read_register(_write_register(tmp_path / "r.csv", GOOD_ROWS))

    assert list(register.index.names) == ["nwb_file_name", "epoch"]
    assert register.loc[("a20200101_.nwb", "04_r2"), "status"] == "pending"
    assert register["first_exposure"].tolist() == [True, False, False]


@pytest.mark.parametrize(
    ("bad_row", "message"),
    [
        (
            ["a20200101_.nwb", "02_r1", "excluded", "NO_NWB", "x", "False"],
            "more than once",
        ),
        (["b20200101_.nwb", "02_r1", "analyzed", "", "", "False"], "session-wide"),
        (["c20200101_.nwb", "02_r1", "kept", "", "", "False"], "status"),
        (
            ["c20200101_.nwb", "02_r1", "excluded", "NO_REASON", "x", "False"],
            "reason",
        ),
        (["c20200101_.nwb", "02_r1", "excluded", "NO_NWB", " ", "False"], "evidence"),
        (["c20200101_.nwb", "02_r1", "analyzed", "NO_NWB", "x", "False"], "reason"),
        (
            ["c20200101_.nwb", "02_r1", "pending", "NO_NWB", "x", "False"],
            "PENDING_POPULATE",
        ),
        (
            ["c20200101_.nwb", "02_r1", "pending", "SUSTAINED_NOISE", "x", "False"],
            "PENDING_POPULATE",
        ),
        (
            ["c20200101_.nwb", "02_r1", "excluded", "PENDING_POPULATE", "x", "False"],
            "pending",
        ),
        (["c20200101_.nwb", "2_s1", "excluded", "NO_NWB", "x", "False"], "run epoch"),
        (
            ["c20200101_.nwb", "*", "pending", "PENDING_POPULATE", "x", "False"],
            "session-wide",
        ),
        (["c20200101_.nwb", "02_r1", "analyzed", "", "", "true"], "first_exposure"),
        (["c20200101_.nwb", "02_r1", "analyzed", "", "", ""], "first_exposure"),
        (
            ["c20200101_.nwb", "*", "excluded", "NO_NWB", "x", "True"],
            "not first exposure",
        ),
        (
            ["a20200105_.nwb", "02_r1", "excluded", "FIRST_EXPOSURE", "x", "True"],
            "a has more than one first-exposure epoch",
        ),
        (
            ["c20200101_.nwb", "02_r1", "analyzed", "", "", "True"],
            "a first-exposure epoch is excluded for FIRST_EXPOSURE",
        ),
        (
            ["c20200101_.nwb", "02_r1", "excluded", "NO_TRIAL_INTERVALS", "x", "True"],
            "a first-exposure epoch is excluded for FIRST_EXPOSURE",
        ),
        (
            ["c20200101_.nwb", "02_r1", "excluded", "FIRST_EXPOSURE", "x", "False"],
            "FIRST_EXPOSURE is the reason of a first-exposure epoch only",
        ),
    ],
    ids=[
        "duplicate",
        "star-and-epoch",
        "unknown-status",
        "unknown-reason",
        "blank-evidence",
        "analyzed-with-reason",
        "pending-other-reason",
        "pending-sustained-noise",
        "excluded-pending-reason",
        "not-a-run-epoch",
        "star-not-excluded",
        "first-exposure-not-a-flag",
        "first-exposure-blank",
        "star-first-exposure",
        "two-first-exposures-of-one-animal",
        "first-exposure-analyzed",
        "first-exposure-other-reason",
        "first-exposure-reason-unflagged",
    ],
)
def test_a_malformed_register_is_refused(tmp_path, bad_row, message):
    path = _write_register(tmp_path / "r.csv", [*GOOD_ROWS, bad_row])

    with pytest.raises(ValueError, match=message):
        read_register(path)


# --------------------------------------------------------------------------
# Lookups
# --------------------------------------------------------------------------


def test_register_reason(small_register):
    assert register_reason("a20200101_.nwb", "02_r1") is None
    assert register_reason("a20200101_.nwb", "06_r3") is Reason.PENDING_POPULATE
    assert register_reason("b20200102_.nwb", "04_r2") is Reason.DEPLETION_TASK
    # a session-wide entry covers any epoch of its session
    assert register_reason("c20200103_.nwb", "08_r4") is Reason.NO_NWB


def test_an_unregistered_epoch_has_no_reason_but_an_error(small_register):
    with pytest.raises(EpochRegisterError, match="testrat20990101_.nwb 02_r1"):
        register_reason("testrat20990101_.nwb", "02_r1")
    with pytest.raises(EpochRegisterError):
        register_entry("a20200101_.nwb", "99_r9")


def test_register_entry_carries_status_reason_and_evidence(small_register):
    entry = register_entry("b20200102_.nwb", "02_r1")

    assert entry.status is Status.PENDING
    assert entry.reason is Reason.PENDING_POPULATE
    assert entry.evidence == "no LFPV1"


# --------------------------------------------------------------------------
# analyzed_epochs, pending_epochs, epochs_to_run
# --------------------------------------------------------------------------


def test_analyzed_epochs_keep_get_epoch_infos_rows_the_register_analyzes(
    small_register, monkeypatch
):
    """Spyglass also lists pending epochs; the cohort is still the analyzed."""
    listed = [PENDING[0], ANALYZED[1], ANALYZED[0], PENDING[1]]
    _listing(monkeypatch, listed)

    selected = analyzed_epochs()

    assert list(selected.index) == [ANALYZED[1], ANALYZED[0]]  # its order
    assert list(selected.columns) == ["animal", "date", "epoch"]
    assert sorted(analyzed_epochs(include_pending=True).index) == sorted(
        ANALYZED + PENDING
    )


def test_analyzed_epochs_raise_on_an_unregistered_epoch(small_register, monkeypatch):
    _listing(monkeypatch, [*ANALYZED, ("testrat20990101_.nwb", "02_r1")])

    with pytest.raises(EpochRegisterError, match="testrat20990101_.nwb 02_r1"):
        analyzed_epochs()


def test_analyzed_epochs_raise_when_an_analyzed_epoch_is_not_listed(
    small_register, monkeypatch
):
    _listing(monkeypatch, ANALYZED[1:])

    with pytest.raises(EpochRegisterError, match="1 analyzed epoch"):
        analyzed_epochs()


def test_pending_epochs_are_exactly_the_pending_ones(small_register, monkeypatch):
    _listing(monkeypatch, [*ANALYZED, *PENDING])

    assert list(pending_epochs().index) == PENDING
    assert list(epochs_to_run(pending_only=True).index) == PENDING
    assert list(epochs_to_run().index) == ANALYZED


def test_pending_epochs_must_be_listed_by_spyglass(small_register, monkeypatch):
    """A pending epoch whose populate has not happened is not listed."""
    _listing(monkeypatch, [*ANALYZED, PENDING[0]])

    with pytest.raises(EpochRegisterError, match="1 pending epoch"):
        pending_epochs()


def test_pending_epochs_refuse_a_register_with_none(tmp_path, monkeypatch):
    rows = [row for row in ROWS if row[2] != "pending"]
    path = _write_register(tmp_path / "epoch_register.csv", rows)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)
    _listing(monkeypatch, ANALYZED)

    with pytest.raises(EpochRegisterError, match="no pending epoch"):
        pending_epochs()


# --------------------------------------------------------------------------
# SUSTAINED_NOISE: an epoch with an S block is left out whole
# --------------------------------------------------------------------------


NOISY = ("a20200101_.nwb", "08_r4")
NOISY_ROW = [*NOISY, "excluded", "SUSTAINED_NOISE", "S block 84.0-112.0 s", "False"]


def test_a_sustained_noise_entry_is_excluded():
    assert reason_status(Reason.SUSTAINED_NOISE) is Status.EXCLUDED


def test_read_register_accepts_a_sustained_noise_entry(tmp_path):
    register = read_register(
        _write_register(tmp_path / "r.csv", [*GOOD_ROWS, NOISY_ROW])
    )

    assert register.loc[NOISY, "status"] == Status.EXCLUDED
    assert register.loc[NOISY, "reason"] == Reason.SUSTAINED_NOISE


def test_select_epochs_drops_a_listed_sustained_noise_epoch_without_raising(
    tmp_path,
):
    """Spyglass lists the epoch (it was populated and decoded), and the register
    leaves it out of every selection without an error."""
    register = read_register(_write_register(tmp_path / "r.csv", [*ROWS, NOISY_ROW]))
    listed = [ANALYZED[0], NOISY, *PENDING, ANALYZED[1]]
    epoch_info = _epoch_info(listed)

    analyzed = select_epochs(epoch_info, {Status.ANALYZED}, register)
    both = select_epochs(epoch_info, {Status.ANALYZED, Status.PENDING}, register)

    assert list(analyzed.index) == ANALYZED
    assert list(both.index) == [ANALYZED[0], *PENDING, ANALYZED[1]]


def test_analyzed_epochs_add_the_sustained_noise_epochs_on_request(
    tmp_path, monkeypatch
):
    """The artifact runner re-tests the S epochs, read through get_epoch_info
    like the others."""
    path = _write_register(tmp_path / "epoch_register.csv", [*ROWS, NOISY_ROW])
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)
    _listing(monkeypatch, [ANALYZED[0], NOISY, *PENDING, ANALYZED[1]])

    assert list(analyzed_epochs().index) == ANALYZED
    assert list(analyzed_epochs(include_sustained_noise=True).index) == [
        ANALYZED[0],
        NOISY,
        ANALYZED[1],
    ]
    assert list(
        analyzed_epochs(include_pending=True, include_sustained_noise=True).index
    ) == [ANALYZED[0], NOISY, *PENDING, ANALYZED[1]]


def test_a_requested_sustained_noise_epoch_spyglass_does_not_list_raises(
    tmp_path, monkeypatch
):
    path = _write_register(tmp_path / "epoch_register.csv", [*ROWS, NOISY_ROW])
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)
    _listing(monkeypatch, ANALYZED)

    with pytest.raises(EpochRegisterError, match="1 excluded epoch"):
        analyzed_epochs(include_sustained_noise=True)
    # unrequested, its absence is no concern
    assert list(analyzed_epochs().index) == ANALYZED


# --------------------------------------------------------------------------
# analyzed_decode_files, the register's replacement for globbing a folder
# --------------------------------------------------------------------------


def test_analyzed_epoch_ids_name_the_decodes(small_register):
    assert analyzed_epoch_ids() == ["a20200101_02_r1_HPC", "a20200101_04_r2_HPC"]


def test_a_decode_folder_yields_only_analyzed_epochs_files(small_register, tmp_path):
    folder = tmp_path / "decodes"
    folder.mkdir()
    for name in [
        "a20200101_02_r1_HPC_80_data_over_time.pkl",  # analyzed
        "a20200101_06_r3_HPC_80_data_over_time.pkl",  # pending
        "b20200102_04_r2_HPC_80_data_over_time.pkl",  # excluded
        "z20990101_02_r1_HPC_80_data_over_time.pkl",  # unregistered
    ]:
        (folder / name).touch()

    found = analyzed_decode_files(folder, "_80_data_over_time.pkl")

    # a20200101 04_r2 is analyzed but has no file: left out, not raised
    assert found == [folder / "a20200101_02_r1_HPC_80_data_over_time.pkl"]
    with pytest.raises(
        FileNotFoundError, match=r"1 analyzed epochs missing \(a20200101_04_r2_HPC\)"
    ):
        analyzed_decode_files(folder, "_80_data_over_time.pkl", require_all=True)


# --------------------------------------------------------------------------
# get_epoch_info's first-exposure allowlist
# --------------------------------------------------------------------------


def test_the_first_exposure_allowlist_admits_wilbur20210326_and_nothing_else():
    regular = [
        {"nwb_file_name": name, "session_description": REGULAR_SESSION_DESCRIPTION}
        for name in NWB_FILES
    ]
    restriction = utils.session_restriction()

    assert restriction[: len(regular)] == regular
    assert restriction[len(regular) :] == [
        {
            "nwb_file_name": "wilbur20210326_.nwb",
            "session_description": (
                "Spatial bandit task (regular) - exploration session"
            ),
        }
    ]
    assert set(FIRST_EXPOSURE_DESCRIPTIONS) <= set(NWB_FILES)


def test_get_epoch_info_restricts_session_to_the_admitted_descriptions(monkeypatch):
    """``get_epoch_info`` hands ``Session`` exactly ``session_restriction()``."""
    seen = []

    class _Stop(Exception):
        pass

    class _Session:
        def __and__(self, restriction):
            seen.append(restriction)
            raise _Stop

    common = types.ModuleType("spyglass.common")
    common.Session = _Session()
    common.IntervalList = object()
    common.PositionIntervalMap = object()
    monkeypatch.setitem(sys.modules, "spyglass", types.ModuleType("spyglass"))
    monkeypatch.setitem(sys.modules, "spyglass.common", common)
    utils.get_epoch_info.cache_clear()
    try:
        with pytest.raises(_Stop):
            utils.get_epoch_info()
    finally:
        utils.get_epoch_info.cache_clear()

    assert seen == [utils.session_restriction()]


# --------------------------------------------------------------------------
# analyzed_animals, format_epoch_identifier over the committed cohort
# --------------------------------------------------------------------------


def test_the_analyzed_animals_are_the_cohorts_in_register_order():
    """The five animals, alphabetical because the register sorts by file name."""
    assert analyzed_animals() == ("chimi", "j16", "peanut", "senor", "wilbur")


def test_an_animal_with_no_analyzed_epoch_is_not_listed(small_register):
    """``b`` has only pending and excluded epochs, ``c`` a session-wide exclusion."""
    assert analyzed_animals() == ("a",)


# --------------------------------------------------------------------------
# first_exposure_epochs
# --------------------------------------------------------------------------


def test_first_exposure_epochs_are_the_flagged_ones_whatever_their_status(
    tmp_path, monkeypatch
):
    """Every flagged epoch, and an animal may have none."""
    rows = [
        ["b20200102_.nwb", "02_r1", "excluded", "FIRST_EXPOSURE", "x", "True"],
        ["b20200103_.nwb", "02_r1", "analyzed", "", "", "False"],
        ["a20200101_.nwb", "04_r2", "excluded", "FIRST_EXPOSURE", "x", "True"],
        ["a20200101_.nwb", "02_r1", "analyzed", "", "", "False"],
        ["c20200101_.nwb", "02_r1", "analyzed", "", "", "False"],
    ]
    path = _write_register(tmp_path / "epoch_register.csv", rows)
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)

    assert first_exposure_epochs() == [
        ("a20200101_.nwb", "04_r2"),
        ("b20200102_.nwb", "02_r1"),
    ]
    assert first_exposure_epochs(read_register(path)) == first_exposure_epochs()


def test_a_first_exposure_entry_is_excluded():
    assert reason_status(Reason.FIRST_EXPOSURE) is Status.EXCLUDED


def test_analyzed_epochs_leave_a_listed_first_exposure_epoch_out(tmp_path, monkeypatch):
    """Spyglass lists the first-exposure epoch (it was decoded); the cohort
    leaves it out for every consumer without an error (project lead,
    2026-12-01)."""
    first = ("a20200101_.nwb", "08_r4")
    row = [*first, "excluded", "FIRST_EXPOSURE", "p(R) 1 then 0.5", "True"]
    path = _write_register(tmp_path / "epoch_register.csv", [*ROWS, row])
    monkeypatch.setattr(epoch_register, "REGISTER_PATH", path)
    _listing(monkeypatch, [ANALYZED[0], first, *PENDING, ANALYZED[1]])

    assert list(analyzed_epochs().index) == ANALYZED
    assert first not in analyzed_epoch_ids()
    assert first_exposure_epochs() == [first]


def test_the_committed_first_exposure_epochs_are_excluded_for_it():
    """peanut's too, though its trials were not parsed either: the task comes
    before Spyglass in the rule's order, and its evidence names both."""
    register = read_register()
    flagged = register[register["first_exposure"]]

    assert len(flagged) == 5
    assert (flagged["status"] == Status.EXCLUDED).all()
    assert (flagged["reason"] == Reason.FIRST_EXPOSURE).all()
    assert (
        "noPrePostTrialTimes"
        in flagged.loc[("peanut20201124_.nwb", "02_r1"), "evidence"]
    )


def test_the_committed_register_flags_one_first_exposure_epoch_per_animal():
    epochs = first_exposure_epochs()
    animals = [parse_nwb_filename(name)[0] for name, _ in epochs]

    assert sorted(animals) == sorted(analyzed_animals())


@pytest.mark.parametrize("brain_area", ["HPC", "mPFC", "OFC"])
@pytest.mark.parametrize(
    "suffix",
    ["", "_contfrag", "_non_stationary", "_contfrag_non_stationary"],
)
def test_every_analyzed_epoch_id_round_trips_through_the_parser(
    monkeypatch, brain_area, suffix
):
    """format_epoch_identifier is the parser's inverse on every analyzed epoch,
    and gives the string the inline ``.replace('_.nwb', '')`` formatters did."""
    register = read_register()
    keys = [key for key in register.index if key[1] != "*"]
    _listing(monkeypatch, keys)
    epochs = list(analyzed_epochs().index)
    assert len(epochs) == (register["status"] == Status.ANALYZED).sum()

    for nwb_file_name, epoch in epochs:
        epoch_id = format_epoch_identifier(nwb_file_name, epoch, brain_area, suffix)
        key = parse_epoch_identifier(epoch_id)

        assert epoch_id == (
            f"{nwb_file_name.replace('_.nwb', '')}_{epoch}_{brain_area}{suffix}"
        )
        assert (key.nwb_file_name, key.epoch_name, key.brain_area) == (
            nwb_file_name,
            epoch,
            brain_area,
        )
        assert key.contfrag == suffix.startswith("_contfrag")
        assert key.non_stationary == suffix.endswith("_non_stationary")


# --------------------------------------------------------------------------
# analyzed_epoch_files and require_analyzed_epochs: one coverage rule, one
# message form, for every reader of a per-epoch output
# --------------------------------------------------------------------------


def _per_epoch_folder(folder: Path, names: list[str]) -> Path:
    folder.mkdir()
    for name in names:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    return folder


def test_a_folder_of_the_analyzed_epochs_gives_their_files_by_epoch(
    small_register, tmp_path
):
    folder = _per_epoch_folder(
        tmp_path / "out",
        ["a20200101_04_r2_HPC.parquet", "a20200101_02_r1_HPC.parquet", "manifest.json"],
    )

    found = analyzed_epoch_files(folder)

    assert found == {
        "a20200101_02_r1_HPC": folder / "a20200101_02_r1_HPC.parquet",
        "a20200101_04_r2_HPC": folder / "a20200101_04_r2_HPC.parquet",
    }
    assert list(found) == sorted(found)


def test_a_folder_missing_an_analyzed_epoch_is_refused_even_in_a_draft(
    small_register, tmp_path
):
    folder = _per_epoch_folder(tmp_path / "out", ["a20200101_02_r1_HPC.parquet"])

    for draft in (False, True):
        with pytest.raises(
            ValueError,
            match=r"holds 1 epochs, not the 2 analyzed ones: 1 analyzed epochs "
            r"missing \(a20200101_04_r2_HPC\)",
        ):
            analyzed_epoch_files(folder, draft=draft)


def test_a_folder_with_an_epoch_outside_the_cohort_is_refused_unless_drafted(
    small_register, tmp_path
):
    folder = _per_epoch_folder(
        tmp_path / "out",
        [
            "a20200101_02_r1_HPC.parquet",
            "a20200101_04_r2_HPC.parquet",
            "a20200101_06_r3_HPC.parquet",  # pending
            "b20200102_04_r2_HPC.parquet",  # excluded
        ],
    )

    with pytest.raises(
        ValueError,
        match=r"out/\*\.parquet holds 4 epochs, not the 2 analyzed ones: 2 epochs "
        r"outside the cohort \(a20200101_06_r3_HPC, b20200102_04_r2_HPC\)",
    ):
        analyzed_epoch_files(folder)
    # the draft reading: the analyzed epochs' files only
    assert analyzed_epoch_files(folder, draft=True) == {
        "a20200101_02_r1_HPC": folder / "a20200101_02_r1_HPC.parquet",
        "a20200101_04_r2_HPC": folder / "a20200101_04_r2_HPC.parquet",
    }


def test_the_pattern_says_where_the_epoch_id_is_in_a_file_name(
    small_register, tmp_path
):
    """The ``*`` of the pattern is the epoch id: a suffix, or a folder per epoch."""
    gamma = _per_epoch_folder(
        tmp_path / "gamma",
        [
            "a20200101_02_r1_HPC_events.parquet",
            "a20200101_02_r1_HPC_gamma_z.parquet",
            "a20200101_04_r2_HPC_events.parquet",
            "a20200101_04_r2_HPC_gamma_z.parquet",
            "reference.parquet",
        ],
    )
    evidence = _per_epoch_folder(
        tmp_path / "evidence",
        ["a20200101_02_r1_HPC/metrics.parquet", "a20200101_04_r2_HPC/metrics.parquet"],
    )

    assert list(analyzed_epoch_files(gamma, "*_events.parquet").values()) == [
        gamma / "a20200101_02_r1_HPC_events.parquet",
        gamma / "a20200101_04_r2_HPC_events.parquet",
    ]
    assert list(analyzed_epoch_files(evidence, "*/metrics.parquet").values()) == [
        evidence / "a20200101_02_r1_HPC" / "metrics.parquet",
        evidence / "a20200101_04_r2_HPC" / "metrics.parquet",
    ]
    # a file the pattern matches that is no epoch's counts as outside the cohort
    plain = _per_epoch_folder(
        tmp_path / "plain",
        [
            "a20200101_02_r1_HPC.parquet",
            "a20200101_04_r2_HPC.parquet",
            "reference.parquet",
        ],
    )
    with pytest.raises(ValueError, match=r"1 epochs outside the cohort \(reference\)"):
        analyzed_epoch_files(plain)


def test_a_table_holding_other_epochs_is_refused_in_the_same_form(small_register):
    ids = ["a20200101_02_r1_HPC", "a20200101_04_r2_HPC"]
    require_analyzed_epochs([*ids, ids[0]], "table")  # repeats allowed
    with pytest.raises(
        ValueError,
        match=r"table holds 3 epochs, not the 2 analyzed ones: 1 epochs outside the "
        r"cohort \(b20200102_04_r2_HPC\)",
    ):
        require_analyzed_epochs([*ids, "b20200102_04_r2_HPC"], "table")
    with pytest.raises(ValueError, match=r"1 analyzed epochs missing"):
        require_analyzed_epochs(ids[:1], "table")
    with pytest.raises(ValueError, match="table holds a20200101_02_r1_HPC twice"):
        require_analyzed_epochs([*ids, ids[0]], "table", one_each=True)


def test_a_long_list_of_epochs_is_cut_in_the_message():
    message = coverage_refusal([f"x{i}" for i in range(10)], "out", expected=["x0"])
    assert message == (
        "out holds 10 epochs, not the 1 analyzed ones: 9 epochs outside the cohort "
        "(x1, x2, x3, ...)"
    )
