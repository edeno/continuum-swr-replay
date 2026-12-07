"""The digest of a file and of a set of files, and the record of each (``runs.io``)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from continuum_swr_replay.paths import repository_root
from continuum_swr_replay.runs.io import (
    DATA_ROOT_MARK,
    file_record,
    files_record,
    files_sha256,
    rel,
    sha256_file,
)


def _write(folder: Path, name: str, data: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(data)
    return path


def test_the_digest_is_each_file_s_name_then_its_sha256_in_sorted_order(tmp_path):
    first = _write(tmp_path / "epoch_a", "metrics.parquet", b"1")
    second = _write(tmp_path / "epoch_b", "metrics.parquet", b"22")
    by_hand = hashlib.sha256(
        b"metrics.parquet"
        + hashlib.sha256(b"1").digest()
        + b"metrics.parquet"
        + hashlib.sha256(b"22").digest()
    ).hexdigest()

    assert files_sha256([first, second]) == by_hand
    # the order given does not matter; the sorted path order does
    assert files_sha256([second, first]) == by_hand
    assert files_sha256(iter([str(second), first])) == by_hand


def test_the_digest_changes_with_a_file_s_bytes_its_name_and_the_set(tmp_path):
    first = _write(tmp_path / "a", "x.csv", b"1")
    second = _write(tmp_path / "b", "y.csv", b"2")
    digest = files_sha256([first, second])

    assert files_sha256([first]) != digest
    assert files_sha256([first, _write(tmp_path / "b", "z.csv", b"2")]) != digest
    second.write_bytes(b"3")
    assert files_sha256([first, second]) != digest


def test_one_file_s_digest_is_not_its_own_sha256(tmp_path):
    # the name enters the digest, so a set of one is told from the file itself
    path = _write(tmp_path, "x.csv", b"1")
    assert files_sha256([path]) != sha256_file(path)
    assert files_sha256([]) == hashlib.sha256().hexdigest()


def test_a_file_record_is_the_path_under_the_root_and_the_content_s_digest(tmp_path):
    table = tmp_path / "data" / "table.csv"
    table.parent.mkdir()
    table.write_bytes(b"a\n1\n")

    assert file_record(table, tmp_path) == {
        "path": "data/table.csv",
        "sha256": hashlib.sha256(b"a\n1\n").hexdigest(),
    }


def test_a_file_set_s_digest_changes_with_any_file_s_content(tmp_path):
    for epoch, content in (("a", b"1"), ("b", b"2")):
        (tmp_path / epoch).mkdir()
        (tmp_path / epoch / "metrics.parquet").write_bytes(content)
    paths = sorted(tmp_path.glob("*/metrics.parquet"))

    record = files_record("metrics.parquet", paths, tmp_path)
    assert record["n_files"] == 2

    (tmp_path / "b" / "metrics.parquet").write_bytes(b"3")
    changed = files_record("metrics.parquet", paths, tmp_path)
    assert changed["sha256"] != record["sha256"]
    assert changed["path"] == record["path"]


def test_a_path_is_shown_from_the_repository_else_from_the_data_root_never_absolute(
    processed_data_root,
):
    """``rel``: relative to the repository when under it; under the data root
    (here outside the repository), after the mark that names that root; a
    path under neither stays as given."""
    table = _write(processed_data_root / "replay_content", "event_table.parquet", b"1")
    assert rel(repository_root() / "paper" / "x.json") == "paper/x.json"
    assert rel(table) == f"{DATA_ROOT_MARK}/replay_content/event_table.parquet"
    assert DATA_ROOT_MARK == "$CSR_PROCESSED_DATA_DIR"
    assert rel(processed_data_root) == DATA_ROOT_MARK
    assert file_record(table, repository_root())["path"] == rel(table)
    elsewhere = processed_data_root.parent / "elsewhere.csv"
    assert rel(elsewhere) == str(elsewhere)
