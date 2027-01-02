"""The mPFC series' store of a day fit without pickles (``mpfc.io``:
``save_day_fit``, ``load_day_fit``, ``load_checked_day_fit``;
``docs/design/2026-12-06-stored-fits-without-pickles.md``).

A fit written and read back equals the fit made, field by field, with its
design built again on the day with the stored transforms; a design built in
another basis is read back in that basis; a changed or missing part, another
format, another cohort and a stored transform that does not belong are
refused."""

from __future__ import annotations

import dataclasses
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from continuum_swr_replay.analysis.event_definition.analysis_rules import (
    analysis_rules,
)
from continuum_swr_replay.analysis.regression.stored_design import (
    RebuiltDesignMismatch,
)
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import series_io as sio
from continuum_swr_replay.analysis.replay_models.mpfc import design as mpfc_design
from continuum_swr_replay.analysis.replay_models.mpfc import fit as mpfc_fit
from continuum_swr_replay.analysis.replay_models.mpfc import io as mio
from continuum_swr_replay.analysis.replay_models.mpfc import models as mpfc_models
from continuum_swr_replay.analysis.replay_models.mpfc import readings as mpfc_readings
from continuum_swr_replay.analysis.replay_models.mpfc import rows as mr
from continuum_swr_replay.analysis.replay_models.mpfc import summaries as mpfc_summaries
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    mgcv_comparison,
)
from continuum_swr_replay.analysis.replay_models.mpfc.validation import (
    synthetic_days as md,
)
from continuum_swr_replay.runs.series_pieces import part_path
from tests.support._mpfc_fit_equality import assert_same_fit

BASELINE = float(np.log(20.0 * md.STEP))


@pytest.fixture(scope="module")
def prepared() -> mpfc_design.PreparedDay:
    day = md.with_counts(md.day_rows(0), lambda b: BASELINE, 3, seed=4)
    return mpfc_design.prepare_day(day)


@pytest.fixture(scope="module")
def left_out_and_silent() -> mpfc_design.PreparedDay:
    """A day where well 5 has too few visits (its column is left out of the
    design: the well term is left out) and cell 0 is silent in the first
    epoch (its rows and baseline are out of that cell's fit)."""
    day = md.day_rows(3, n_visits=20, visit_s=1.0, events_per_visit=2)
    rows = day.rows.copy()
    lone = (rows["epoch"] == md.EPOCHS[0]) & (rows[sf.UNIT] == 5)
    rows.loc[(rows[sf.WELL] == 5) & ~lone, sf.WELL] = 4
    day = md.with_counts(
        dataclasses.replace(day, rows=rows),
        lambda b: np.full(1, np.log(20.0 * md.STEP)),
        3,
        seed=3,
    )
    counts = np.asarray(day.counts).copy()
    counts[(day.rows["epoch"] == md.EPOCHS[0]).to_numpy(), 0] = 0
    return mpfc_design.prepare_day(dataclasses.replace(day, counts=counts))


def _path(tmp_path, model: str):
    return tmp_path / "fits" / f"a1__20200101__{model.replace(' ', '_')}.fit.json"


def _round_trip(fit, prepared, tmp_path):
    path = mio.save_day_fit(fit, _path(tmp_path, fit.model.name), prepared)
    read = mio.load_day_fit(path, prepared)
    checked = mio.load_checked_day_fit(path, prepared)
    return path, read, checked


@pytest.mark.parametrize("name", ["B6", "joint", "Q-kinds on B0"])
def test_a_fit_reads_back_equal_with_its_design_built_again(prepared, tmp_path, name):
    fit = mpfc_fit.fit_day(name, prepared)
    path, read, checked = _round_trip(fit, prepared, tmp_path)
    assert_same_fit(fit, read)
    assert_same_fit(fit, checked)
    # the parts beside the header, and no pickle
    assert sorted(p.name for p in path.parent.iterdir()) == sorted(
        [path.name, *(part_path(path, part).name for part in mio.FIT_PARTS)]
    )
    header = json.loads(path.read_text())
    assert header["format"] == mio.FIT_FORMAT
    assert header["kind"] == mpfc_models.KIND
    assert header["n_units"] == fit.cell_ids.size


def test_a_fit_with_a_term_left_out_and_a_silent_epoch_reads_back_equal(
    left_out_and_silent, tmp_path
):
    prepared = left_out_and_silent
    fit = mpfc_fit.fit_day("B6", prepared)
    assert fit.design.terms_left_out.keys() == {mpfc_models.WELL_KEY}
    assert list(fit.silent_epochs) == [0]
    _, read, checked = _round_trip(fit, prepared, tmp_path)
    assert_same_fit(fit, read)
    assert_same_fit(fit, checked)
    # the cell's own columns' sums are over the rows of its fit only (its
    # columns are zero on its silent epoch's rows too: no spike there)
    arrays = xr.load_dataset(
        part_path(_path(tmp_path, "B6"), "arrays.nc"), engine="h5netcdf"
    )
    own = np.asarray(prepared.own_history(fit.design.own_constraint).columns(0))
    first = prepared.session_index == 0
    np.testing.assert_allclose(
        arrays["own_sum"].values[0], own[~first].sum(axis=0), rtol=1e-12
    )


def _orthogonal(n: int, seed: int) -> np.ndarray:
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(n, n)))
    return Q


def test_a_fit_in_another_basis_is_read_back_in_its_basis(prepared, tmp_path):
    """A fit whose design was built with transforms rotated within their
    spaces (the kernel constraint rotated, a curve's and the own
    constraint's signs flipped), its coefficients and covariance in that
    basis, is read back in that basis: the same transforms, the same
    coefficients and the same fitted values as the fit in the default basis."""
    fit = mpfc_fit.fit_day("joint", prepared)
    d = fit.design
    t = mpfc_design.design_transforms(d)
    R_kernel = _orthogonal(t.kernel.shape[1], seed=1)
    curve = sorted(t.curves)[0]
    V, eigenvalues = t.curves[curve]
    flip = np.ones(V.shape[1])
    flip[1] = -1.0
    R_own = np.diag(np.where(np.arange(d.n_own) % 2, -1.0, 1.0))
    given = mpfc_design.DayTransforms(
        base=t.base,
        kernel=t.kernel @ R_kernel,
        curves={**t.curves, curve: (V * flip, eigenvalues)},
        own=(t.own[0] @ R_own, t.own[1]),
    )
    rotated = mpfc_design.build_day_design("joint", prepared, transforms=given)
    M = np.eye(d.n_columns)
    for key in [k for k in rotated.term_columns if k.startswith("s(lag, by = E")]:
        cols = rotated.term_columns[key]
        M[np.ix_(cols, cols)] = R_kernel
    cols = d.rotations[curve][0]
    M[cols, cols] = flip
    M[d.n_shared :, d.n_shared :] = R_own
    other = dataclasses.replace(
        fit,
        design=rotated,
        beta=fit.beta @ M,
        covariance=np.einsum("ji,bjk,kl->bil", M, fit.covariance, M),
    )
    path = mio.save_day_fit(other, _path(tmp_path, "joint"), prepared)
    back = mio.load_checked_day_fit(path, prepared)
    assert_same_fit(other, back)
    np.testing.assert_array_equal(back.design.kernel_constraint, t.kernel @ R_kernel)
    np.testing.assert_array_equal(back.design.rotations[curve][1], V * flip)
    np.testing.assert_array_equal(back.design.own_constraint, t.own[0] @ R_own)
    np.testing.assert_allclose(
        mgcv_comparison.linear_predictor(back, prepared),
        mgcv_comparison.linear_predictor(fit, prepared),
        rtol=0,
        atol=1e-10,
    )
    # the readings map the coefficients through the design's stored
    # constraints, so the curves are the default-basis fit's
    for curves in (mpfc_readings.kernel_curves, mpfc_readings.own_history_curves):
        ours, theirs = curves(back), curves(fit)
        assert len(ours) == len(theirs) > 0
        for column in ("estimate", "se"):
            np.testing.assert_allclose(
                ours[column], theirs[column], rtol=0, atol=1e-9, equal_nan=True
            )
    peaks, default_peaks = (
        mpfc_summaries.peak_times(f, n_draws=20) for f in (back, fit)
    )
    np.testing.assert_array_equal(peaks["peak_lag_s"], default_peaks["peak_lag_s"])
    np.testing.assert_allclose(
        peaks["peak_value"],
        default_peaks["peak_value"],
        rtol=0,
        atol=1e-9,
        equal_nan=True,
    )


def test_a_fit_of_other_cells_than_the_cohort_s_is_refused(prepared, tmp_path):
    """A fit is read with the day of its own cells, in their order: a model
    without the own history has no column that depends on the cells, so
    nothing else would tell two days of the same rows apart."""
    fit = mpfc_fit.fit_day("B0", prepared)
    path = mio.save_day_fit(fit, _path(tmp_path, "B0"), prepared)
    mio.load_checked_day_fit(path, prepared)
    for cells in (
        prepared.cells.assign(**{mr.CELL: prepared.cells[mr.CELL] + 100}),
        prepared.cells.iloc[::-1].reset_index(drop=True),
    ):
        other = dataclasses.replace(prepared, cells=cells)
        for load in (mio.load_day_fit, mio.load_checked_day_fit):
            with pytest.raises(RebuiltDesignMismatch, match="are not the cohort's"):
                load(path, other)


def test_a_fit_records_the_rules_of_its_cohort(prepared, tmp_path):
    """The fit's rows are the cohort's, so the header holds the cohort's
    record of the rules, not the code's now."""
    assert prepared.rules == analysis_rules(prepared.settings)
    rules = {**prepared.rules, "visit_end": "final_beam_break"}
    assert rules != prepared.rules
    other = dataclasses.replace(prepared, rules=rules)
    fit = mpfc_fit.fit_day("B0", other)
    path = mio.save_day_fit(fit, _path(tmp_path, "B0"), other)
    assert json.loads(path.read_text())["rules"] == rules
    mio.load_day_fit(path, other)


@pytest.fixture
def stored(prepared, tmp_path):
    fit = mpfc_fit.fit_day("joint", prepared)
    return mio.save_day_fit(fit, _path(tmp_path, "joint"), prepared), fit


def test_a_changed_or_missing_part_is_refused(prepared, stored):
    path, _ = stored
    part = part_path(path, "search.json")
    text = part.read_text()
    part.write_text(text.replace('"n_rows"', '"n_rows" '))
    with pytest.raises(ValueError, match="has changed since it was written"):
        mio.load_day_fit(path, prepared)
    part.write_text(text)
    mio.load_day_fit(path, prepared)
    part.unlink()
    with pytest.raises(ValueError, match="search.json is missing"):
        mio.load_day_fit(path, prepared)


def test_another_format_and_a_pickle_are_refused(prepared, stored, tmp_path):
    path, _ = stored
    header = json.loads(path.read_text())
    path.write_text(json.dumps({**header, "format": "mpfc_day_fit_4"}))
    with pytest.raises(
        ValueError, match=f"not a stored mPFC day fit of format {mio.FIT_FORMAT}"
    ):
        mio.load_day_fit(path, prepared)
    path.write_text(json.dumps({**header, "family_digest": "0"}))
    with pytest.raises(ValueError, match="digest differs"):
        mio.load_day_fit(path, prepared)
    # the store of pickles: a .pkl given, or a header missing beside one
    old = tmp_path / "old" / "a1__20200101__joint.pkl"
    old.parent.mkdir()
    old.write_bytes(pickle.dumps({"format": "mpfc_day_fit_4"}))
    for given in (old, old.with_name("a1__20200101__joint.fit.json")):
        with pytest.raises(ValueError, match="store of pickles.*fit it again"):
            mio.load_day_fit(given, prepared)


def test_a_cohort_that_is_not_the_fit_s_is_refused(prepared, stored):
    """Other rows of the same day: a read refuses what changes the day's
    epochs, its row count or a base's knots or range (no sum over the rows is
    taken); the full check refuses the rest by the column sums."""
    path, _ = stored
    # one row's covariate changed: same rows, names and bases (the value is
    # inside the curve's range), other column sums
    rows = prepared.rows.copy()
    column = sf.LOG_CLOCK[next(iter(sf.LOG_CLOCK))]
    values = rows[column].to_numpy()
    j = int(np.argsort(values)[len(values) // 2])
    rows.loc[j, column] = float(np.median(values[values != values[j]][:50]))
    other = dataclasses.replace(
        prepared, rows=rows, cache=mpfc_design.DesignCache(), kernels={}, own=None
    )
    mio.load_day_fit(path, other)  # the read level does not see it
    with pytest.raises(RebuiltDesignMismatch, match="column sum"):
        mio.load_checked_day_fit(path, other)
    # fewer rows: refused at a read
    keep = np.ones(len(prepared.rows), dtype=bool)
    keep[-1] = False
    fewer = dataclasses.replace(
        prepared,
        rows=prepared.rows.loc[keep].reset_index(drop=True),
        counts=prepared.counts[keep],
        session_index=prepared.session_index[keep],
        unit=prepared.unit[keep],
        offset=prepared.offset[keep],
        cache=mpfc_design.DesignCache(),
        kernels={},
        own=None,
    )
    with pytest.raises(RebuiltDesignMismatch, match="the rows"):
        mio.load_day_fit(path, fewer)


def test_a_stored_transform_that_does_not_belong_is_refused(prepared, stored):
    path, _ = stored
    arrays_path = part_path(path, "arrays.nc")
    arrays = xr.load_dataset(arrays_path, engine="h5netcdf")
    arrays["kernel_constraint"] = arrays["kernel_constraint"] * 2.0
    arrays.to_netcdf(arrays_path, engine="h5netcdf")
    header = json.loads(path.read_text())
    from continuum_swr_replay.runs.io import sha256_file

    header["parts"]["arrays.nc"]["sha256"] = sha256_file(arrays_path)
    path.write_text(json.dumps(header))
    with pytest.raises(RebuiltDesignMismatch, match="not orthonormal"):
        mio.load_day_fit(path, prepared)


def test_a_fit_s_support_or_sum_that_differs_is_refused(prepared, stored):
    path, fit = stored
    from continuum_swr_replay.runs.io import sha256_file

    search_path = part_path(path, "search.json")
    search = json.loads(search_path.read_text())
    name = next(iter(search["support"]))
    changed = {**search, "support": {**search["support"], name: {"changed": 1}}}
    search_path.write_text(json.dumps(changed))
    header = json.loads(path.read_text())
    header["parts"]["search.json"]["sha256"] = sha256_file(search_path)
    path.write_text(json.dumps(header))
    mio.load_day_fit(path, prepared)
    with pytest.raises(RebuiltDesignMismatch, match=re.escape(f"support {name!r}")):
        mio.load_checked_day_fit(path, prepared)


def test_the_full_check_takes_the_shared_readers_memo(prepared, stored):
    """``series_runner.verify_fits`` gives every family's reader a memo; a
    day's fit reads no other fit, so it stays empty."""
    path, fit = stored
    memo: dict = {}
    assert_same_fit(mio.load_checked_day_fit(path, prepared, memo=memo), fit)
    assert memo == {}


# --- The cohort --------------------------------------------------------------------


def _assert_same_cohort(a: dict, b: dict) -> None:
    import pandas.testing as pdt

    assert a.keys() == b.keys()
    for key in a:
        if key != "day":
            assert a[key] == b[key], key
    x, y = a["day"], b["day"]
    for name in ("cells", "rows", "lead_in"):
        pdt.assert_frame_equal(getattr(x, name), getattr(y, name), check_exact=True)
    assert (x.dropped_windows is None) == (y.dropped_windows is None)
    if x.dropped_windows is not None:
        pdt.assert_frame_equal(x.dropped_windows, y.dropped_windows, check_exact=True)
    assert list(x.events) == list(y.events)
    for name in x.events:
        pdt.assert_frame_equal(x.events[name], y.events[name], check_exact=True)
    for name in ("counts", "lead_in_counts"):
        p, q = np.asarray(getattr(x, name)), np.asarray(getattr(y, name))
        assert p.dtype == q.dtype and np.array_equal(p, q), name
    assert x.left_out == y.left_out
    assert x.event_counts == y.event_counts


def _cohort_dir(tmp_path):
    return tmp_path / "run"


def test_a_cohort_reads_back_equal(tmp_path):
    from continuum_swr_replay.analysis.replay_models.mpfc import family as msf
    from continuum_swr_replay.analysis.replay_models.mpfc import io as mio_

    day = md.with_counts(md.day_rows(1), lambda b: BASELINE, 3, seed=2)
    epoch = tuple(day.rows[["animal", "session_date", "epoch"]].iloc[0])
    day = dataclasses.replace(
        day,
        lead_in_counts=np.asarray(day.lead_in_counts).astype(np.uint16),
        left_out={epoch: {"n_rows": 3, "outside_stop": 1}},
        event_counts={epoch: {"n_E_swr": 2}},
        dropped_windows=day.rows[["animal", "session_date", "epoch"]]
        .iloc[:2]
        .assign(start_time=[1.0, 2.0], end_time=[1.5, 2.5]),
    )
    stored = {
        "day": day,
        "settings": mpfc_models.default_settings().resolved(),
        "cell_choice": mio_.choose_cells(day, 2, seed=0).record,
        "read": {"n_units": 3, "seconds": {"tables": 1.5}},
        "counts": "real",
        "dropped_reach": {"x": {"n": 1}},
    }
    path = msf.cohort_path(_cohort_dir(tmp_path), "a1", "20200101")
    msf.save_cohort(path, stored)
    back = msf.cohort_file(path)
    assert back["format"] == msf.COHORT_FORMAT
    _assert_same_cohort(
        {
            "format": msf.COHORT_FORMAT,
            **stored,
            "rules": analysis_rules(stored["settings"]),
        },
        back,
    )
    assert path.name == "a1__20200101.cohort.json"
    # every part beside the header, the event sets by index
    names = sorted(p.name for p in path.parent.iterdir())
    assert names == sorted(
        [
            path.name,
            *(f"a1__20200101.{t}.parquet" for t in msf.COHORT_TABLES),
            *(f"a1__20200101.event_set_{i}.parquet" for i in range(len(day.events))),
            "a1__20200101.arrays.nc",
        ]
    )
    header = json.loads(path.read_text())
    assert [e["name"] for e in header["event_sets"]] == list(day.events)
    # every file the header owns is under parts, each with its sha256
    assert sorted(e["file"] for e in header["parts"].values()) == [
        n for n in names if n != path.name
    ]
    assert all(len(e["sha256"]) == 64 for e in header["parts"].values())
    assert {e["part"] for e in header["event_sets"]} | set(
        header["tables"].values()
    ) | {header["arrays"]} == set(header["parts"])


def test_a_drawn_cohort_reads_back_equal_and_an_old_one_is_refused(tmp_path):
    from continuum_swr_replay.analysis.replay_models.mpfc import family as msf
    from continuum_swr_replay.analysis.replay_models.mpfc import simulation as sim

    day = md.day_rows(2, n_cells=5)
    drawn = sim.draw_response(day, "every_effect", seed=3)
    stored = {
        "day": drawn.day,
        "settings": mpfc_models.default_settings().resolved(),
        "cell_choice": {"rule": "every cell"},
        "read": {},
        "counts": "drawn",
        "nuisance": "author",
        "n_at_max_count": int(drawn.n_at_max_count),
    }
    path = msf.cohort_path(_cohort_dir(tmp_path), "a1", "20200102")
    msf.save_cohort(path, stored)
    _assert_same_cohort(
        {
            "format": msf.COHORT_FORMAT,
            **stored,
            "rules": analysis_rules(stored["settings"]),
        },
        msf.cohort_file(path),
    )
    # the store of pickles is refused, with the advice
    old = path.with_name("a1__20200103.pkl")
    old.write_bytes(pickle.dumps({"format": "mpfc_cohort_2"}))
    with pytest.raises(ValueError, match="store of pickles.*cohort stage again"):
        msf.cohort_file(path.with_name("a1__20200103.cohort.json"))
    header = json.loads(path.read_text())
    path.write_text(json.dumps({**header, "format": "mpfc_cohort_2"}))
    with pytest.raises(ValueError, match=f"of format {msf.COHORT_FORMAT}"):
        msf.cohort_file(path)


# --- The settings and the record of the rules (the shared store's rules) ----------------------


def _stored_cohort(tmp_path, day, settings, name="a1__20200101"):
    from continuum_swr_replay.analysis.replay_models.mpfc import family as msf

    path = _cohort_dir(tmp_path) / "cohorts" / f"{name}.cohort.json"
    msf.save_cohort(
        path,
        {
            "day": day,
            "settings": settings,
            "cell_choice": {"rule": "every cell"},
            "read": {},
            "counts": "real",
        },
    )
    return path


def _with_cap(header: dict, cap: float) -> dict:
    """A header whose record of the rules holds another cap than its settings."""
    rules = header["rules"]
    selection = {**rules["selection"], "visit_time_cap_s": cap}
    return {**header, "rules": {**rules, "selection": selection}}


def test_a_day_is_not_made_without_the_record_of_its_rules(prepared):
    """``rules`` has no default, so a day cannot pass a check of its rules by
    lacking them; ``series_io.cohort_rules`` reads the day's, not the code's."""
    given = {
        f.name: getattr(prepared, f.name)
        for f in dataclasses.fields(prepared)
        if f.name != "rules"
    }
    with pytest.raises(TypeError, match="rules"):
        type(prepared)(**given)
    other = {**prepared.rules, "visit_end": "final_beam_break"}
    day = dataclasses.replace(prepared, rules=other)
    assert sio.cohort_rules(day, day.settings) == other
    with pytest.raises(ValueError, match="visit_end"):
        sio.require_current_rules(day, Path("a.cohort.json"), day.settings)


def test_a_cohort_and_a_fit_without_their_rules_are_refused(prepared, tmp_path):
    """A header written before the rules were recorded is refused, the
    cohort's and the fit's, and so is one whose record disagrees with its own
    settings (``series_io.check_rules_selection``); a cohort without its
    settings too."""
    from continuum_swr_replay.analysis.replay_models.mpfc import family as msf

    day = md.with_counts(md.day_rows(0, n_visits=8), lambda b: BASELINE, 2, seed=1)
    path = _stored_cohort(tmp_path, day, mpfc_models.default_settings())
    header = json.loads(path.read_text())
    for drop, message in (
        ("rules", "before the rules were recorded"),
        ("settings", "no settings"),
    ):
        path.write_text(
            json.dumps({k: v for k, v in header.items() if k != drop}, indent=1)
        )
        with pytest.raises(ValueError, match=message):
            msf.cohort_file(path)
    path.write_text(json.dumps(_with_cap(header, 20.0), indent=1))
    with pytest.raises(ValueError, match="does not agree with its settings"):
        msf.cohort_file(path)
    fit = mpfc_fit.fit_day("B0", prepared)
    fit_path = mio.save_day_fit(fit, _path(tmp_path, "B0"), prepared)
    header = json.loads(fit_path.read_text())
    assert header["rules"] == analysis_rules(prepared.settings)
    fit_path.write_text(json.dumps(_with_cap(header, 20.0), indent=1))
    with pytest.raises(ValueError, match="does not agree with its settings"):
        mio.load_day_fit(fit_path, prepared)
    del header["rules"]
    fit_path.write_text(json.dumps(header, indent=1))
    with pytest.raises(ValueError, match="before the rules were recorded"):
        mio.load_day_fit(fit_path, prepared)


def test_a_fit_read_with_a_cohort_of_other_rules_is_refused(prepared, stored):
    path, _ = stored
    other = dataclasses.replace(
        prepared, rules={**prepared.rules, "visit_end": "final_beam_break"}
    )
    with pytest.raises(ValueError, match="not one run's"):
        mio.load_day_fit(path, other)
    # the stored cohort's rules, equal to the fit's, read
    same = dataclasses.replace(prepared, rules=analysis_rules(prepared.settings))
    mio.load_day_fit(path, same)


def test_a_stored_fit_reads_back_with_its_own_settings(tmp_path, monkeypatch):
    """A cohort and its fit made at an arrival range of 20 s (43 basis
    functions) and no cap read back with those settings when the code's
    defaults are others (60 s, 51 functions, the cap at 60 s): the day is
    made ready with the cohort's stored settings, the fit's design built
    with the fit's (``family.prepared_day``, ``io.load_day_fit``)."""
    from continuum_swr_replay.analysis.replay_models.mpfc import family as msf

    day = md.with_counts(md.day_rows(0, n_visits=8), lambda b: BASELINE, 2, seed=1)
    settings = dataclasses.replace(
        mpfc_models.default_settings(), visit_time_cap_s=None, arrival_range_s=20.0
    )
    path = _stored_cohort(tmp_path, day, settings)
    prepared = msf.prepared_day(path)
    assert prepared.settings == settings.resolved()
    fit = mpfc_fit.fit_day("B1", prepared)
    fit_path = mio.save_day_fit(fit, _path(tmp_path, "B1"), prepared)
    # the code's defaults moved: a read takes the stored settings only
    moved = dataclasses.replace(
        mpfc_models.default_settings(), arrival_range_s=30.0, visit_time_cap_s=30.0
    )
    monkeypatch.setattr(mpfc_models, "default_settings", lambda: moved)
    msf._PREPARED.clear()
    again = msf.prepared_day(path)
    back = mio.load_checked_day_fit(fit_path, again)
    assert back.settings == settings.resolved()
    assert back.settings.arrival_range_s == 20.0
    assert back.settings.visit_time_cap_s is None
    assert_same_fit(fit, back)
    arrival = mpfc_models.ARRIVAL_KEY
    assert (
        back.design.term_columns[arrival].size == fit.design.term_columns[arrival].size
    )


def test_a_run_of_days_of_another_format_says_so(tmp_path):
    """``cohort_format_staleness``: the days of a run stored in the format
    now, or none stored, give no reason; one of another format gives it."""
    import json

    from continuum_swr_replay.analysis.replay_models.mpfc import family as msf

    folder = tmp_path / "cohorts"
    folder.mkdir()
    assert msf.cohort_format_staleness(tmp_path) is None
    day = folder / "a1__20200101.cohort.json"
    day.write_text(json.dumps({"format": msf.COHORT_FORMAT}))
    assert msf.cohort_format_staleness(tmp_path) is None
    other = folder / "a1__20200102.cohort.json"
    other.write_text(json.dumps({"format": "mpfc_cohort_1"}))
    assert "mpfc_cohort_1" in msf.cohort_format_staleness(tmp_path)
