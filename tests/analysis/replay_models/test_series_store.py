"""The rate and content series' store without pickles (``series_io``,
``rate.io``, ``content.family``): a small simulated cohort is fitted,
written and read back, every record field, array and table equal, every
rebuilt design checked; a rotated recomputed constraint changes no reading;
a changed support entry, column sum or part file is refused."""

from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.regression import design as regression_design
from continuum_swr_replay.analysis.regression.stored_design import (
    RebuiltDesignMismatch,
)
from continuum_swr_replay.analysis.replay_models import series_io
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models.content import family as cfam
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate.readings import probe
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import sha256_file
from tests.analysis.replay_models.test_stored_designs import (
    _content_fit,
    _rate_fit,
)

ADVICE = "read it with the code of its commit (its provenance), or fit it again"


def same(a, b) -> bool:
    """Equal values, a NaN equal to a NaN, the types of containers kept."""
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and list(a) == list(b)
            and all(same(a[k], b[k]) for k in a)
        )
    if isinstance(a, list | tuple):
        return (
            type(a) is type(b)
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b, strict=True))
        )
    return a == b


def _records_equal(stored, read) -> None:
    assert len(stored) == len(read)
    for a, b in zip(stored, read, strict=True):
        for field in dataclasses.fields(a):
            assert same(getattr(a, field.name), getattr(b, field.name)), field.name


def _fits_equal(fit, back) -> None:
    """Two fits the same: model, kind, settings, records; each unit's design
    (names, bases, standardizations, penalties); the animal fit too."""
    assert back.spec == fit.spec and back.kind == fit.kind
    assert back.settings == fit.settings
    _records_equal(fit.records, back.records)
    for record in fit.records:
        a, b = fit.design_of(record), back.design_of(record)
        assert (a is None) == (b is None)
        if a is not None:
            assert b.coef_names == a.coef_names
            assert b.basis_record() == a.basis_record()
            assert b.standardization_record() == a.standardization_record()
            assert b.log_penalty_record() == a.log_penalty_record()
    assert (fit.animal_fit is None) == (back.animal_fit is None)
    if fit.animal_fit is not None:
        _fits_equal(fit.animal_fit, back.animal_fit)


def _rooms(cohort) -> dict:
    return {
        key: pd.DataFrame(
            {
                "room_start_s": rows.rows["bin_start_s"].to_numpy() - 0.5,
                "room_end_s": rows.rows["bin_end_s"].to_numpy() + 0.5,
            }
        )
        for key, rows in cohort.items()
    }


def _durations(cohort) -> dict:
    rng = np.random.default_rng(7)
    return {
        key: rng.uniform(0.02, 0.3, size=0 if i == 1 else 5 + i)
        for i, key in enumerate(cohort)
    }


@pytest.fixture(scope="module")
def rate_store(tmp_path_factory):
    cohort, fit = _rate_fit("day")
    folder = tmp_path_factory.mktemp("rate_store")
    run = folder / "run"
    cohort_file = sp.cohort_path(run, "rat", "swr")
    rooms, durations = _rooms(cohort), _durations(cohort)
    rate_io.save_cohort(cohort_file, cohort, rooms, durations)
    day = sp.fit_path(run, "rat", "swr", "B3", "day")
    day.parent.mkdir(parents=True)
    rate_io.save_fit(fit.animal_fit, sp.animal_fit_path(day, "day"))
    rate_io.save_fit(fit, day)
    return cohort, rooms, durations, fit, cohort_file, day


@pytest.fixture(scope="module")
def content_store(tmp_path_factory):
    sessions, fit = _content_fit("day")
    run = tmp_path_factory.mktemp("content_store") / "run"
    cohort_file = sp.cohort_path(run, "a1", "no_swr")
    stored = {
        "cohort": sessions,
        "counts": {"visit_context": {"in_visit": {"n": 3, "kept": True}}},
        "reference_log_duration": -2.75,
        "events_not_at_risk_left_out": {
            "/".join(k): {"events": 0, "by_reason": {}} for k in sessions
        },
        "sessions_without_events": [],
    }
    cfam.save_content_cohort(cohort_file, stored)
    day = sp.fit_path(run, "a1", "no_swr", "C4", "day")
    day.parent.mkdir(parents=True)
    cfam.save_content_fit(fit.animal_fit, sp.animal_fit_path(day, "day"))
    cfam.save_content_fit(fit, day)
    return stored, fit, cohort_file, day


# --- The round trip ------------------------------------------------------------------


def test_a_rate_cohort_reads_back_equal(rate_store):
    """Rows, counts, kind, rooms and durations (an empty session among
    them), to the bit; the parts named beside the header."""
    cohort, rooms, durations, _, path, _ = rate_store
    back = rate_io.read_cohort(path)
    assert list(back["cohort"]) == list(cohort)
    for key, rows in cohort.items():
        got = back["cohort"][key]
        assert got.kind == rows.kind and got.design_rows is None
        assert same(got.counts, rows.counts)
        pd.testing.assert_frame_equal(got.rows, rows.rows, check_exact=True)
        pd.testing.assert_frame_equal(back["rooms"][key], rooms[key], check_exact=True)
        np.testing.assert_array_equal(back["durations"][key], durations[key])
        assert back["durations"][key].dtype == np.float64
    assert sorted(p.name for p in path.parent.iterdir()) == [
        "rat__swr.arrays.nc",
        "rat__swr.cohort.json",
        "rat__swr.rooms.parquet",
        "rat__swr.rows.parquet",
    ]


def test_a_kind_cohort_stores_its_design_rows(tmp_path, rate_store):
    """The kind model's rows keep their design rows (the rate rows again)."""
    cohort = rate_store[0]
    kind = {
        key: rate_io.kind_cohort_from(
            rows, rows.__class__("No SWR", rows.rows, rows.counts)
        )
        for key, rows in cohort.items()
    }
    path = sp.cohort_path(tmp_path, "rat", "kind")
    rate_io.save_cohort(path, kind)
    back = rate_io.read_cohort(path)
    assert set(back) == {"cohort"}
    for key, rows in kind.items():
        got = back["cohort"][key]
        assert got.kind == rows.kind and same(got.counts, rows.counts)
        pd.testing.assert_frame_equal(got.rows, rows.rows, check_exact=True)
        pd.testing.assert_frame_equal(
            got.design_rows, rows.design_rows, check_exact=True
        )


def test_a_rate_fit_reads_back_equal(rate_store):
    """A day fit and the animal fit its header names: every record field
    and array equal, every design rebuilt and checked, a curve read to the
    bit; the header names the animal fit by its file and sha256."""
    cohort, _, _, fit, _, day = rate_store
    back = rate_io.load_fit(day, cohort)
    _fits_equal(fit, back)
    assert back.family is fit.family
    header = series_io.fit_header(day)
    animal = sp.animal_fit_path(day, "day")
    assert header["animal_fit"] == {"file": animal.name, "sha256": sha256_file(animal)}
    assert header["format"] == series_io.FIT_FORMAT == 3
    assert "Fit" not in json.dumps(header)  # no class is named
    record = fit.records[0]
    term = next(t.name for t in fit.design_of(record).terms if t.kind == "smooth")
    beta = np.nan_to_num(np.asarray(record.coef))
    x = np.linspace(-2.0, 3.0, 25)
    curves = [
        np.array(
            [
                d.contrast_on(row, record.coef_names, record.left_out) @ beta
                for row in sr.curve_rows(d, term, probe)(x)
            ]
        )
        for d in (fit.design_of(record), back.design_of(record))
    ]
    np.testing.assert_array_equal(curves[0], curves[1])


def test_a_content_cohort_and_fit_read_back_equal(content_store):
    stored, fit, cohort_file, day = content_store
    back = cfam.read_content_cohort(cohort_file)
    assert list(back) == ["cohort", *cfam.CONTENT_COHORT_FIELDS]
    for name in cfam.CONTENT_COHORT_FIELDS:
        assert same(back[name], stored[name])
    for key, rows in stored["cohort"].items():
        pd.testing.assert_frame_equal(back["cohort"][key], rows, check_exact=True)
    _fits_equal(fit, cfam.load_content_fit(day, back["cohort"]))


def test_the_arrays_are_padded_float64_with_their_lengths(rate_store):
    """``arrays.nc``: coef and vcov float64, padded with NaN past each unit's
    ``n_coef``, the names empty there."""
    _, _, _, fit, _, day = rate_store
    arrays = series_io.read_netcdf(sp.part_path(day, "arrays.nc"))
    widths = [len(r.coef_names) for r in fit.records]
    assert arrays["n_coef"].values.tolist() == widths
    assert arrays["coef"].dtype == arrays["vcov"].dtype == np.float64
    for i, n in enumerate(widths):
        assert np.isnan(arrays["coef"].values[i, n:]).all()
        assert (arrays["coef_name"].values[i, n:] == "").all()


def test_a_rotated_recomputed_constraint_changes_no_reading(rate_store, monkeypatch):
    """The reader passes the stored constraints to the builder: a machine
    whose complete QR gives another basis of the same space reads the fit
    as it was made."""
    cohort, _, _, fit, _, day = rate_store
    original = regression_design.sum_to_zero_constraint

    def rotated(B):
        Z = original(B)
        Q, _ = np.linalg.qr(np.random.default_rng(3).normal(size=(Z.shape[1],) * 2))
        return Z @ Q

    monkeypatch.setattr(regression_design, "sum_to_zero_constraint", rotated)
    _fits_equal(fit, rate_io.load_fit(day, cohort))


# --- Refusals ------------------------------------------------------------------------


def _edit_record(path: Path, edit) -> None:
    """Change the first record's line of a fit and its digest in the header,
    so that only the design check can refuse it."""
    records = sp.part_path(path, "records.jsonl")
    lines = records.read_text().splitlines()
    first = json.loads(lines[0])
    edit(first)
    lines[0] = json.dumps(first)
    records.write_text("\n".join(lines) + "\n")
    header = json.loads(path.read_text())
    header["parts"]["records"]["sha256"] = sha256_file(records)
    path.write_text(json.dumps(header))


def _copy_fit(day: Path, to: Path) -> Path:
    """The fit at ``day`` and its animal fit, copied into ``to``."""
    to.mkdir()
    for path in day.parent.iterdir():
        (to / path.name).write_bytes(path.read_bytes())
    return to / day.name


def _changed_support(record, fit):
    term = next(iter(fit.records[0].support))
    record["support"][term]["n_low"] += 1
    return f"support '{term}'"


def _changed_sum(record, fit):
    name = next(iter(fit.records[0].column_sums))
    record["column_sums"][name]["sum"] += 1.0
    return f"column sum '{name}'"


@pytest.mark.parametrize("change", [_changed_support, _changed_sum])
def test_a_changed_support_or_column_sum_is_refused_by_the_full_check_only(
    rate_store, tmp_path, change
):
    """The support and the column sums need the matrix of the rows: a read
    (``load_fit``) does not compare them; the full check
    (``load_checked_fit``) refuses a change, naming the fit, the unit and
    the value."""
    cohort, _, _, fit, _, day = rate_store
    path = _copy_fit(day, tmp_path / "fits")
    what = []
    _edit_record(path, lambda record: what.append(change(record, fit)))
    read = rate_io.load_fit(path, cohort)
    assert read.records[0].support != fit.records[0].support or (
        read.records[0].column_sums != fit.records[0].column_sums
    )
    with pytest.raises(RebuiltDesignMismatch, match=re.escape(what[0])) as raised:
        rate_io.load_checked_fit(path, cohort)
    message = str(raised.value)
    assert message.startswith(f"{path}, unit {'/'.join(fit.records[0].unit_key)}")
    assert message.endswith(ADVICE)


def _changed_name(record, fit):
    record["coef_names"][-1] = "another"
    return "coefficient"


def _changed_knot(record, fit):
    curve = next(iter(fit.records[0].basis))
    record["basis"][curve]["knots"][-1] += 1.0
    return f"basis '{curve}'"


@pytest.mark.parametrize("change", [_changed_name, _changed_knot])
def test_a_changed_name_or_knot_is_refused_by_a_read(rate_store, tmp_path, change):
    """The names and the bases need no matrix: a read refuses a change."""
    cohort, _, _, fit, _, day = rate_store
    path = _copy_fit(day, tmp_path / "fits")
    what = []

    def edit(record):
        what.append(change(record, fit))

    _edit_record(path, edit)
    if what[0] == "coefficient":
        # the names in the arrays must follow, else the store refuses first
        import xarray as xr

        arrays = sp.part_path(path, "arrays.nc")
        with xr.open_dataset(arrays, engine="h5netcdf") as opened:
            data = opened.load()
        names = data["coef_name"].values.astype(object)
        names[0, len(fit.records[0].coef_names) - 1] = "another"
        data["coef_name"] = (("unit", "column"), names)
        arrays.unlink()
        data.to_netcdf(arrays, engine="h5netcdf")
        header = json.loads(path.read_text())
        header["parts"]["arrays"]["sha256"] = sha256_file(arrays)
        path.write_text(json.dumps(header))
    with pytest.raises(RebuiltDesignMismatch, match=re.escape(what[0])) as raised:
        rate_io.load_fit(path, cohort)
    assert str(raised.value).endswith(ADVICE)


def test_a_wrong_basis_size_is_refused_by_a_read(rate_store, tmp_path):
    """A stored basis of another size (a knot more, so one more basis
    function) is refused by a read, naming the fit, the unit and the term."""
    cohort, _, _, fit, _, day = rate_store
    path = _copy_fit(day, tmp_path / "fits")
    curve = next(iter(fit.records[0].basis))

    def add_a_knot(record):
        knots = record["basis"][curve]["knots"]
        knots.append(knots[-1] + 1.0)

    _edit_record(path, add_a_knot)
    with pytest.raises(RebuiltDesignMismatch) as raised:
        rate_io.load_fit(path, cohort)
    message = str(raised.value)
    assert message.startswith(f"{path}, unit {'/'.join(fit.records[0].unit_key)}")
    assert f"basis '{curve}'" in message


def test_a_changed_part_file_is_refused(rate_store, tmp_path):
    """A part whose bytes are not those its header recorded (sha256), and
    an animal fit changed since the day fit named it."""
    cohort, _, _, _, _, day = rate_store
    path = _copy_fit(day, tmp_path / "fits")
    units = sp.part_path(path, "units.parquet")
    units.write_bytes(units.read_bytes() + b"\0")
    with pytest.raises(ValueError, match=r"its part .*units\.parquet has changed"):
        rate_io.load_fit(path, cohort)
    path = _copy_fit(day, tmp_path / "again")
    animal = sp.animal_fit_path(path, "day")
    animal.write_text(animal.read_text() + " ")
    with pytest.raises(ValueError, match=r"its part .*__animal\.fit\.json has changed"):
        rate_io.load_fit(path, cohort)


def test_a_changed_cohort_part_is_refused(rate_store, tmp_path):
    _, _, _, _, cohort_file, _ = rate_store
    to = tmp_path / "cohorts"
    to.mkdir()
    for path in cohort_file.parent.iterdir():
        (to / path.name).write_bytes(path.read_bytes())
    rows = to / "rat__swr.rows.parquet"
    rows.write_bytes(rows.read_bytes()[:-1])
    with pytest.raises(ValueError, match=r"rows\.parquet has changed"):
        rate_io.read_cohort(to / cohort_file.name)


def test_a_day_fit_needs_its_animal_fit_stored_first(tmp_path, rate_store):
    fit = rate_store[3]
    day = sp.fit_path(tmp_path, "rat", "swr", "B3", "day")
    day.parent.mkdir(parents=True)
    with pytest.raises(ValueError, match="animal fit must be stored first"):
        rate_io.save_fit(fit, day)


def test_another_family_digest_is_refused(rate_store, tmp_path):
    cohort, _, _, _, _, day = rate_store
    path = _copy_fit(day, tmp_path / "fits")
    header = json.loads(path.read_text())
    header["family_digest"] = "0" * 64
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="defined otherwise in the code now"):
        rate_io.load_fit(path, cohort)


# --- What an outside reader sees -----------------------------------------------------


def test_the_arrays_are_datasets_a_plain_hdf5_reader_finds(rate_store):
    """``coef`` and ``vcov`` are datasets of their own names, on the
    dimensions ``unit``, ``column`` and ``column_2`` (no variable is named
    after a dimension, which netCDF would store under an internal name)."""
    import h5py

    _, _, _, fit, _, day = rate_store
    p = max(len(r.coef_names) for r in fit.records)
    with h5py.File(sp.part_path(day, "arrays.nc"), "r") as file:
        assert {"coef", "vcov", "coef_name", "n_coef"} <= set(file)
        assert not any(name.startswith("_nc4_") for name in file)
        assert file["coef"].shape == (len(fit.records), p)
        assert file["vcov"].shape == (len(fit.records), p, p)
        np.testing.assert_array_equal(
            file["coef"][0, : len(fit.records[0].coef)], fit.records[0].coef
        )
    arrays = series_io.read_netcdf(sp.part_path(day, "arrays.nc"))
    assert {"coef", "vcov", "coef_name", "n_coef"} <= set(arrays.data_vars)
    assert arrays["coef"].dims == ("unit", "column")
    assert arrays["vcov"].dims == ("unit", "column", "column_2")


def _json_parts(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.name.endswith((".json", ".jsonl")))


def test_every_json_part_is_standard_json(rate_store, content_store):
    """No ``NaN`` or ``Infinity`` token in any header or records file."""

    def strict(token: str):
        raise ValueError(f"a non-standard token {token}")

    for store in (rate_store[-1], content_store[-1]):
        folder = store.parent.parent
        files = _json_parts(folder)
        assert any(p.name.endswith(".records.jsonl") for p in files)
        for path in files:
            if path.suffix == ".jsonl":
                for line in path.read_text().splitlines():
                    json.loads(line, parse_constant=strict)
            else:
                json.loads(path.read_text(), parse_constant=strict)


def test_nan_and_both_infinities_read_back_as_written(rate_store, tmp_path):
    """A record holding NaN, inf and -inf in nested fields is written as
    standard JSON (the strings ``"NaN"``, ``"Infinity"``, ``"-Infinity"``)
    and read back as the same floats, each distinct; a field holding one of
    those strings as a string is refused at writing."""
    cohort, _, _, fit, _, _ = rate_store
    animal = fit.animal_fit
    record = animal.records[0]
    values = {"a": math.nan, "b": math.inf, "c": -math.inf, "d": [math.nan, -math.inf]}
    changed = dataclasses.replace(
        record, cohort_counts={**record.cohort_counts, "non_finite": values}
    )
    path = sp.fit_path(tmp_path, "rat", "swr", "B3", "animal")
    path.parent.mkdir(parents=True)
    rate_io.save_fit(animal._replace(records=[changed]), path)
    line = sp.part_path(path, "records.jsonl").read_text().splitlines()[0]
    assert json.loads(line)["cohort_counts"]["non_finite"] == {
        "a": "NaN",
        "b": "Infinity",
        "c": "-Infinity",
        "d": ["NaN", "-Infinity"],
    }
    (back,) = series_io.read_fit(path, rate_io.rate_fit_family(animal.family)).records
    got = back.cohort_counts["non_finite"]
    assert math.isnan(got["a"]) and got["b"] == math.inf and got["c"] == -math.inf
    assert math.isnan(got["d"][0]) and got["d"][1] == -math.inf
    assert same(back.cohort_counts, changed.cohort_counts)
    bad = dataclasses.replace(record, cohort_counts={"label": "Infinity"})
    with pytest.raises(ValueError, match="holds the string 'Infinity'"):
        rate_io.save_fit(animal._replace(records=[bad]), tmp_path / "bad.fit.json")


# --- write_netcdf: integers and chunks ---------------------------------------------


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_an_integer_array_is_compressed_chunked_and_round_trips(tmp_path, dtype):
    import h5py
    import xarray as xr

    rng = np.random.default_rng(0)
    counts = np.zeros((20000, 6), dtype=dtype)
    counts[rng.integers(0, 20000, 30), rng.integers(0, 6, 30)] = 1
    dataset = xr.Dataset({"counts": (("row", "cell"), counts)})
    packed = tmp_path / "packed.nc"
    series_io.write_netcdf(packed, dataset, chunks={"counts": (20000, 1)})
    plain = tmp_path / "plain.nc"
    dataset.to_netcdf(plain, engine="h5netcdf")
    assert packed.stat().st_size < plain.stat().st_size
    with h5py.File(packed, "r") as file:
        assert file["counts"].chunks == (20000, 1)
        assert file["counts"].compression == "gzip"
        np.testing.assert_array_equal(file["counts"][:, 3], counts[:, 3])
    back = series_io.read_netcdf(packed)["counts"]
    assert back.dtype == dtype
    np.testing.assert_array_equal(back.values, counts)


def test_a_chunk_shape_that_does_not_fit_is_refused(tmp_path):
    import xarray as xr

    dataset = xr.Dataset({"a": (("x", "y"), np.zeros((4, 3), dtype=np.uint8))})
    with pytest.raises(ValueError, match="does not fit"):
        series_io.write_netcdf(tmp_path / "a.nc", dataset, chunks={"a": (5, 1)})
    with pytest.raises(ValueError, match="does not hold"):
        series_io.write_netcdf(tmp_path / "a.nc", dataset, chunks={"b": (1, 1)})
