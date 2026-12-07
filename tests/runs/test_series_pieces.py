"""The bookkeeping of a model series' run (``runs/series_pieces.py``)."""

from __future__ import annotations

from continuum_swr_replay.runs.series_pieces import spread_sessions


def test_sessions_spread_over_each_animal() -> None:
    keys = [("a", f"{d}", "02_r1") for d in range(10)] + [("b", "1", "02_r1")]
    picked = spread_sessions(keys, 3)
    assert picked == [
        ("a", "0", "02_r1"),
        ("a", "4", "02_r1"),
        ("a", "9", "02_r1"),
        ("b", "1", "02_r1"),
    ]


def _header(folder, name, parts, **more):
    import json

    path = folder / name
    path.write_text(json.dumps({"format": 1, "parts": parts, **more}))
    return path


def test_remove_outputs_removes_a_headers_parts_and_nothing_else(tmp_path) -> None:
    """The owned files of a header are the header, every file its ``parts``
    names (whatever the names) and its provenance sidecar."""
    from continuum_swr_replay.runs import series_pieces as sp

    names = ["a.fit.json", "a.extra.bin", "a.index.json", "a.set1.nc", "a.set2.nc"]
    parts = {
        "extra": {"file": "a.extra.bin", "sha256": "0"},
        "index": {"file": "a.index.json", "sha256": "0"},
        "set1.nc": {"file": "a.set1.nc", "sha256": "0"},
        "set2.nc": {"file": "a.set2.nc", "sha256": "0"},
    }
    header = _header(tmp_path, "a.fit.json", parts)
    for name in names[1:]:
        (tmp_path / name).write_text("x")
    sidecar = sp.fit_provenance_path(header)
    sidecar.write_text("{}")
    keep = tmp_path / "a.other.nc"  # beside the stem, but not named by the header
    keep.write_text("x")
    other = tmp_path / "b.fit.json"
    other.write_text("{}")

    removed = sp.remove_outputs({"outputs": [{"path": str(header)}]})

    assert len(removed) == 6
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.other.nc", "b.fit.json"]


def test_remove_outputs_of_an_unreadable_header_removes_it_and_its_sidecar(
    tmp_path,
) -> None:
    from continuum_swr_replay.runs import series_pieces as sp

    header = tmp_path / "a.cohort.json"
    header.write_text("not json")
    sp.fit_provenance_path(header).write_text("{}")
    (tmp_path / "a.rows.parquet").write_text("x")
    sp.remove_outputs({"outputs": [str(header)]})
    assert [p.name for p in tmp_path.iterdir()] == ["a.rows.parquet"]
