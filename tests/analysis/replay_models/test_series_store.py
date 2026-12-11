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

from continuum_swr_replay import pinned_runs, session_cache
from continuum_swr_replay.analysis.event_definition import analysis_exclusions as ax
from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.event_definition.swr_source import (
    swr_epoch_id_of_session,
)
from continuum_swr_replay.analysis.regression import design as regression_design
from continuum_swr_replay.analysis.regression.stored_design import (
    RebuiltDesignMismatch,
)
from continuum_swr_replay.analysis.replay_models import content_cohort, series_io
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models import visit_cohort as vc
from continuum_swr_replay.analysis.replay_models.content import family as cfam
from continuum_swr_replay.analysis.replay_models.content import (
    fit as content_fit_module,
)
from continuum_swr_replay.analysis.replay_models.rate import fit as rate_fit
from continuum_swr_replay.analysis.replay_models.rate import io as rate_io
from continuum_swr_replay.analysis.replay_models.rate.readings import probe
from continuum_swr_replay.analysis.replay_models.series_form import VisitRateSettings
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.io import sha256_file
from continuum_swr_replay.runs.stored_pieces import (
    dumps_standard_json,
    loads_standard_json,
    read_netcdf,
)
from tests.analysis.replay_models.test_stored_designs import (
    _content_fit,
    _rate_fit,
)
from tests.support._event_history_simulation import simulate_session
from tests.support._swr_inventory_fixtures import (
    use_analysis_only_run,
    write_analysis_only_run,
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


def _as_stored(settings: VisitRateSettings) -> VisitRateSettings:
    """``settings`` as a stored fit holds them: the analysis exclusions
    resolved (the default set as the list of its reasons)."""
    return dataclasses.replace(
        settings,
        analysis_exclusions=ax.active_reasons(settings.analysis_exclusions),
    )


def _records_equal(stored, read) -> None:
    assert len(stored) == len(read)
    for a, b in zip(stored, read, strict=True):
        for field in dataclasses.fields(a):
            assert same(getattr(a, field.name), getattr(b, field.name)), field.name


def _fits_equal(fit, back) -> None:
    """Two fits the same: model, kind, settings, records; each unit's design
    (names, bases, standardizations, penalties); the animal fit too."""
    assert back.spec == fit.spec and back.kind == fit.kind
    assert back.settings == _as_stored(fit.settings)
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
    rate_io.save_cohort(cohort_file, cohort, rooms, durations, rules=analysis_rules())
    day = sp.fit_path(run, "rat", "swr", "B3", "day")
    day.parent.mkdir(parents=True)
    rate_io.save_fit(fit.animal_fit, sp.animal_fit_path(day, "day"), cohort)
    rate_io.save_fit(fit, day, cohort)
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
    cfam.save_content_cohort(cohort_file, analysis_rules(), stored)
    day = sp.fit_path(run, "a1", "no_swr", "C4", "day")
    day.parent.mkdir(parents=True)
    cfam.save_content_fit(fit.animal_fit, sp.animal_fit_path(day, "day"), sessions)
    cfam.save_content_fit(fit, day, sessions)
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
    rate_io.save_cohort(path, kind, rules=analysis_rules())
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
    arrays = read_netcdf(sp.part_path(day, "arrays.nc"))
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
        rate_io.save_fit(fit, day, rate_store[0])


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
    arrays = read_netcdf(sp.part_path(day, "arrays.nc"))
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
    rate_io.save_fit(animal._replace(records=[changed]), path, cohort)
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
        rate_io.save_fit(
            animal._replace(records=[bad]), tmp_path / "bad.fit.json", cohort
        )


def test_a_fit_header_records_its_cohorts_rules(rate_store, tmp_path):
    """The header's record of the rules is that of the cohort the fit was
    made from (a stored cohort's), not the code's now; a stage refuses to
    continue a run whose cohort has other rules than the run's."""
    cohort, _, _, fit, _, _ = rate_store
    other = analysis_rules(visit_end=session_cache.VISIT_END_FINAL_BEAM_BREAK)
    path = sp.fit_path(tmp_path, "rat", "swr", "B3", "animal")
    path.parent.mkdir(parents=True)
    rate_io.save_fit(fit.animal_fit, path, series_io.StoredRows(cohort, other))
    assert series_io.fit_header(path)["rules"] == other
    with pytest.raises(
        ValueError,
        match=r"the cohort was made under other rules than its run's: visit_end: "
        r"'final_beam_break', now 'last_nose_poke' \(session_cache.VISIT_END\); a "
        "run is not continued under other rules than its own",
    ):
        series_io.require_current_rules(
            series_io.StoredRows(cohort, other), path, fit.settings
        )
    with pytest.raises(ValueError, match="made before the rules were recorded"):
        series_io.require_current_rules(
            series_io.StoredRows(cohort, None), path, fit.settings
        )
    series_io.require_current_rules(cohort, path, fit.settings)
    capped = {"visit_time_cap_s": 20.0, "arrival_range_s": 20.0}
    run = series_io.StoredRows(cohort, analysis_rules(capped))
    series_io.require_current_rules(run, path, capped)  # its run's own rules


def test_a_header_whose_rules_disagree_with_its_settings_is_refused(
    rate_store, tmp_path
):
    """A fit header holds the cap, the arrival range and the active
    exclusions twice, in its settings and its rules: the store refuses to
    write or read one whose two disagree (series_io.check_rules_selection)."""
    cohort, _, _, fit, _, day = rate_store
    path = sp.fit_path(tmp_path, "rat", "swr", "B3", "animal")
    path.parent.mkdir(parents=True)
    other = analysis_rules({"visit_time_cap_s": 20.0})
    with pytest.raises(
        ValueError,
        match=r"does not agree with its settings: selection.visit_time_cap_s: 20.0, "
        r"its settings' visit_time_cap_s give 60.0",
    ):
        rate_io.save_fit(fit.animal_fit, path, series_io.StoredRows(cohort, other))
    copy = _copy_fit(day, tmp_path / "copy")
    header = json.loads(copy.read_text())
    header["rules"]["selection"]["arrival_range_s"] = 20.0
    copy.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="selection.arrival_range_s: 20.0"):
        series_io.read_fit(copy, rate_io.rate_fit_family(fit.family))
    del header["rules"]
    copy.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="made before the rules were recorded"):
        series_io.read_fit(copy, rate_io.rate_fit_family(fit.family))


# --- The settings and cohort fields of the visit rules ----------------------------

#: A cap, an arrival range and a set of active analysis exclusions, each not
#: the default (the simulated visits last a few seconds).
CAP_S, RANGE_S = 4.0, 5.0
ACTIVE = ("lost_tracking_moved",)
NOT_ACTIVE = "camera_gap"


@pytest.mark.parametrize(
    "settings",
    [
        VisitRateSettings(),
        VisitRateSettings(visit_time_cap_s=None, arrival_range_s=20.0),
        VisitRateSettings(
            visit_time_cap_s=20.0, arrival_range_s=20.0, analysis_exclusions=()
        ),
        VisitRateSettings(
            fit_by="day",
            visit_time_cap_s=CAP_S,
            arrival_range_s=RANGE_S,
            analysis_exclusions=("time_away", "camera_gap"),
        ),
    ],
)
def test_every_setting_reads_back_as_it_was(settings):
    """Each field of the settings (the cap, the arrival range and the active
    analysis exclusions among them) is stored and read back with its value
    and type, through standard JSON."""
    entry = series_io.settings_entry(settings)
    assert set(entry) == {f.name for f in dataclasses.fields(VisitRateSettings)}
    text = dumps_standard_json(entry)
    back = series_io.settings_from_entry(loads_standard_json(text))
    assert back == _as_stored(settings)
    assert isinstance(entry["analysis_exclusions"], list)
    for f in dataclasses.fields(VisitRateSettings):
        assert type(getattr(back, f.name)) is type(
            getattr(_as_stored(settings), f.name)
        )


@pytest.mark.parametrize(
    "missing", [f.name for f in dataclasses.fields(VisitRateSettings)]
)
def test_settings_stored_without_a_field_are_refused(missing):
    """An entry stored before a field existed is refused, naming the field,
    not read with the class default."""
    entry = series_io.settings_entry(VisitRateSettings())
    del entry[missing]
    with pytest.raises(ValueError, match=re.escape(f"['{missing}']")) as raised:
        series_io.settings_from_entry(entry)
    assert str(raised.value).endswith(ADVICE)


def test_a_header_holds_the_rules(rate_store, content_store):
    """A cohort's and a fit's header hold the record of the rules they were
    made under."""
    _, _, _, _, cohort_file, day = rate_store
    for path in (cohort_file, day, content_store[2], content_store[3]):
        assert json.loads(path.read_text())["rules"] == analysis_rules()


def test_a_cohort_without_its_rules_is_read_and_refused_by_a_stage(
    content_store, tmp_path
):
    stored, _, cohort_file, _ = content_store
    cohort = tmp_path / "cohort" / cohort_file.name
    cohort.parent.mkdir()
    for part in cohort_file.parent.glob(cohort_file.name.split(".")[0] + ".*"):
        (cohort.parent / part.name).write_bytes(part.read_bytes())
    header = json.loads(cohort.read_text())
    del header["rules"]
    cohort.write_text(json.dumps(header))
    rows = cfam.read_content_cohort(cohort)["cohort"]
    assert rows.rules is None
    with pytest.raises(ValueError, match="made before the rules were recorded"):
        series_io.require_current_rules(rows, cohort, VisitRateSettings())


def _labeled_sessions(root: Path, monkeypatch):
    """Two simulated sessions, a pinned run of analysis exclusions with one
    interval of an active reason and one of a reason not active in each, and
    the events labeled as the table build labels them."""
    keys = [("rat", "20200101", "02_r1"), ("rat", "20200102", "02_r1")]
    sessions = [
        simulate_session(key, n_visits=30, seed=i) for i, key in enumerate(keys)
    ]
    intervals = {}
    for s in sessions:
        events = s.events.sort_values("event_start_s").reset_index(drop=True)
        inside = events[(events["visit_context"] == "in_visit") & ~events["is_swr"]]
        active, other = inside.iloc[len(inside) // 3], inside.iloc[2 * len(inside) // 3]
        intervals[swr_epoch_id_of_session(*s.key)] = [
            (float(active.event_start_s), float(active.event_end_s), ACTIVE[0]),
            (float(other.event_start_s), float(other.event_end_s), NOT_ACTIVE),
        ]
    use_analysis_only_run(monkeypatch, write_analysis_only_run(root, intervals))
    labeled = []
    for s in sessions:
        epoch = swr_epoch_id_of_session(*s.key)
        events = ax.with_exclusion_labels(
            s.events,
            "event_start_s",
            "event_end_s",
            {epoch: ax.epoch_exclusions(epoch)},
            [epoch] * len(s.events),
        )
        labeled.append((s, events))
    return labeled


def _capped_cohort(labeled, cap_s, exclusions) -> dict:
    return {
        s.key: vc.cohort_rows(
            s.stop_table,
            events,
            s.port_experiences,
            kind="No SWR",
            excluded_intervals=s.excluded_intervals,
            visit_time_cap_s=cap_s,
            active_exclusions=exclusions,
        )
        for s, events in labeled
    }


def test_a_capped_and_excluded_rate_fit_reads_back_and_passes_the_full_check(
    tmp_path, monkeypatch
):
    """The rate cohort made with a cap, an arrival range and a set of active
    exclusions that are not the defaults (its counts of the capped bins and
    of the labeled events among them) reads back equal; its fit, written and
    read back, rebuilds each design with the stored settings and passes the
    full check. A cohort made with the default cap in the reader's hands is
    refused; a header whose arrival range is changed is refused at a read
    (its stored constraints are not of the default range's basis)."""
    settings = VisitRateSettings(
        fit_by="day",
        visit_time_cap_s=CAP_S,
        arrival_range_s=RANGE_S,
        analysis_exclusions=ACTIVE,
    )
    labeled = _labeled_sessions(tmp_path / "data", monkeypatch)
    cohort = _capped_cohort(labeled, CAP_S, ACTIVE)
    for rows in cohort.values():
        assert rows.counts["bins_after_visit_time_cap"] > 0
        assert rows.counts["events_in_analysis_exclusion"] == 1
    run = tmp_path / "run"
    cohort_file = sp.cohort_path(run, "rat", "no_swr")
    rate_io.save_cohort(cohort_file, cohort, rules=analysis_rules(settings))
    back = rate_io.read_cohort(cohort_file)["cohort"]
    for key, rows in cohort.items():
        assert same(back[key].counts, rows.counts)
        pd.testing.assert_frame_equal(back[key].rows, rows.rows, check_exact=True)

    fit = rate_fit.fit_visit_rate(
        cohort, model="B1", kind="No SWR", settings=settings, collinearity=False
    )
    day = sp.fit_path(run, "rat", "no_swr", "B1", "day")
    day.parent.mkdir(parents=True)
    rate_io.save_fit(fit.animal_fit, sp.animal_fit_path(day, "day"), back)
    rate_io.save_fit(fit, day, back)
    read = rate_io.load_checked_fit(day, back)
    _fits_equal(fit, read)
    assert (
        read.settings == settings
        and read.animal_fit.settings.analysis_exclusions == ACTIVE
    )
    assert json.loads(day.read_text())["rules"] == analysis_rules(settings)

    # the reader's cohort made with the default cap: refused by the full check
    default = _capped_cohort(labeled, VisitRateSettings().visit_time_cap_s, ACTIVE)
    with pytest.raises(RebuiltDesignMismatch):
        rate_io.load_checked_fit(day, default)

    # the stored settings are the ones the designs are rebuilt with: another
    # arrival range in the header gives another basis, refused at a read
    other = _copy_fit(day, tmp_path / "other")
    header = json.loads(other.read_text())
    header["settings"]["arrival_range_s"] = VisitRateSettings().arrival_range_s
    # its rules say the same (the store refuses a header whose two disagree)
    header["rules"]["selection"]["arrival_range_s"] = (
        VisitRateSettings().arrival_range_s
    )
    other.write_text(json.dumps(header))
    # read with the cohort it was made from: refused for its rules, before
    # the basis is rebuilt
    with pytest.raises(ValueError, match="other rules than the cohort it is read"):
        rate_io.load_fit(other, back)


def test_a_capped_and_excluded_content_fit_reads_back_and_passes_the_full_check(
    tmp_path,
):
    """The content cohort with its events after the cap and its labeled
    events left out (``leave_out_not_at_risk``, by reason) and its fit with
    the same settings read back equal; the fit passes the full check."""
    settings = VisitRateSettings(
        fit_by="day",
        visit_time_cap_s=CAP_S,
        arrival_range_s=RANGE_S,
        analysis_exclusions=ACTIVE,
    )
    sessions = _content_fit("day")[0]
    starts = {}
    for key, rows in sessions.items():
        events = rows.drop_duplicates(content_cohort.EVENT_START)
        late = events[events[content_cohort.ARRIVAL] > CAP_S]
        labeled = events[events[content_cohort.ARRIVAL] <= CAP_S].iloc[[0]]
        starts[key] = pd.DataFrame(
            {
                "event_start_s": np.concatenate(
                    [
                        late[content_cohort.EVENT_START],
                        labeled[content_cohort.EVENT_START],
                    ]
                ),
                "reason": [vc.AFTER_VISIT_TIME_CAP] * len(late)
                + [vc.IN_ANALYSIS_EXCLUSION],
                "in_default_set": True,
            }
        )
        assert len(late) > 0
    kept, left_out = content_cohort.leave_out_not_at_risk(sessions, starts)
    for counts in left_out.values():
        assert counts["by_reason"][vc.IN_ANALYSIS_EXCLUSION] == 1
        assert counts["by_reason"][vc.AFTER_VISIT_TIME_CAP] > 0
    stored = {
        "cohort": kept,
        "counts": {"visit_context": {"in_visit": {"n": 3, "kept": True}}},
        "reference_log_duration": -2.75,
        content_cohort.NOT_AT_RISK_LEFT_OUT: left_out,
        "sessions_without_events": [],
    }
    run = tmp_path / "run"
    cohort_file = sp.cohort_path(run, "a1", "no_swr")
    cfam.save_content_cohort(cohort_file, analysis_rules(settings), stored)
    back = cfam.read_content_cohort(cohort_file)
    for name in cfam.CONTENT_COHORT_FIELDS:
        assert same(back[name], stored[name])
    fit = content_fit_module.fit_content_series(
        kept, model="C4", kind="No SWR", settings=settings
    )
    day = sp.fit_path(run, "a1", "no_swr", "C4", "day")
    day.parent.mkdir(parents=True)
    cfam.save_content_fit(fit.animal_fit, sp.animal_fit_path(day, "day"), kept)
    cfam.save_content_fit(fit, day, kept)
    read = cfam.load_checked_content_fit(day, back["cohort"])
    _fits_equal(fit, read)
    assert read.settings == settings


def test_settings_naming_the_default_exclusions_are_refused():
    """A stored null for the analysis exclusions points at a default that can
    move, not at the reasons the fit used: refused."""
    entry = series_io.settings_entry(VisitRateSettings())
    assert entry["analysis_exclusions"] == list(ax.DEFAULT_ACTIVE_REASONS)
    assert (
        series_io.settings_entry(VisitRateSettings(analysis_exclusions=()))[
            "analysis_exclusions"
        ]
        == []
    )
    assert (
        series_io.settings_entry(VisitRateSettings(visit_time_cap_s=None))[
            "visit_time_cap_s"
        ]
        is None
    )  # no cap: a value
    entry["analysis_exclusions"] = None
    with pytest.raises(ValueError, match="default analysis exclusions") as raised:
        series_io.settings_from_entry(entry)
    assert str(raised.value).endswith(ADVICE)


def test_a_fit_of_the_default_set_keeps_its_reasons_when_the_default_moves(
    rate_store, content_store, monkeypatch
):
    """A fit made with the default set stores its reasons; read after the
    default set has changed, it has the stored reasons and passes the full
    check on its own cohort."""
    used = ax.active_reasons(None)
    _, _, _, _, rate_cohort, rate_day = rate_store
    _, _, content_cohort_file, content_day = content_store
    for day in (rate_day, content_day):
        header = json.loads(day.read_text())
        assert header["settings"]["analysis_exclusions"] == list(used)
    monkeypatch.setattr(ax, "DEFAULT_ACTIVE_REASONS", ("time_away",))
    assert ax.active_reasons(None) != used
    rate = rate_io.load_checked_fit(
        rate_day, rate_io.read_cohort(rate_cohort)["cohort"]
    )
    content = cfam.load_checked_content_fit(
        content_day, cfam.read_content_cohort(content_cohort_file)["cohort"]
    )
    for fit in (rate, content, rate.animal_fit, content.animal_fit):
        assert fit.settings.analysis_exclusions == used


@pytest.mark.parametrize(
    ("leaf", "other"),
    [
        ("visit_end", session_cache.VISIT_END_FINAL_BEAM_BREAK),
        ("intervals_run", "another_run"),
    ],
)
def test_a_fit_read_with_a_cohort_of_other_rules_is_refused(
    rate_store, tmp_path, monkeypatch, leaf, other
):
    """The fit's and the cohort's rules must be one run's: a stored cohort,
    or a cohort made now, under another visit end or another run of analysis
    exclusions is refused. Read with its own cohort under code whose setting
    has moved, the fit reads (a staleness, not a read error)."""
    _, _, _, _, cohort_file, day = rate_store
    copy = tmp_path / "cohort" / cohort_file.name
    copy.parent.mkdir()
    for part in cohort_file.parent.glob(cohort_file.name.split(".")[0] + ".*"):
        (copy.parent / part.name).write_bytes(part.read_bytes())
    header = json.loads(copy.read_text())
    header["rules"][leaf] = other
    copy.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="not one run's"):
        rate_io.load_fit(day, rate_io.read_cohort(copy)["cohort"])

    own = rate_io.read_cohort(cohort_file)["cohort"]
    made_now = dict(own)  # a cohort made in this process has the code's rules
    if leaf == "visit_end":
        monkeypatch.setattr(session_cache, "VISIT_END", other)
    else:
        monkeypatch.setattr(pinned_runs, "ANALYSIS_ONLY_INTERVALS_RUN", other)
    with pytest.raises(ValueError, match="not one run's"):
        rate_io.load_fit(day, made_now)
    rate_io.load_fit(day, own)
