"""The generic helpers of any stored piece (``runs/stored_pieces.py``): the
standard JSON and the netCDF arrays. The header and the parts are tested with
the series' stores (``tests/analysis/replay_models/test_series_store.py``)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from continuum_swr_replay.runs.stored_pieces import (
    dumps_standard_json,
    loads_standard_json,
    read_netcdf,
    write_netcdf,
)


@pytest.mark.parametrize(
    ("value", "named"),
    [
        ({"by_well": {0: 3}}, r"\['by_well'\] has the key 0 of type int"),
        ({"a": [{True: 1}]}, r"\['a'\]\[0\] has the key True of type bool"),
        ({None: 2}, "the top has the key None of type NoneType"),
        ({"n": {np.int64(4): 1}}, r"\['n'\] has the key np.int64\(4\) of type int64"),
        ({"t": {(1, 2): 1}}, r"has the key \(1, 2\) of type tuple"),
    ],
)
def test_a_dict_key_that_is_not_a_str_is_refused(value, named):
    """``json.dumps`` writes an int, bool or None key as a string that reads
    back as another key, and refuses a numpy key without saying where: every
    key that is not a str is refused, named with the path to it."""
    with pytest.raises(TypeError, match=named):
        dumps_standard_json(value)


def test_str_keys_and_nested_values_read_back_as_written():
    """The keys check refuses nothing it should keep."""
    value = {"a": {"b": [1, {"c": math.nan}]}, "d": (1.5, None, True)}
    back = loads_standard_json(dumps_standard_json(value))
    assert back["a"]["b"][0] == 1 and math.isnan(back["a"]["b"][1]["c"])
    assert back["d"] == [1.5, None, True]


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
    write_netcdf(packed, dataset, chunks={"counts": (20000, 1)})
    plain = tmp_path / "plain.nc"
    dataset.to_netcdf(plain, engine="h5netcdf")
    assert packed.stat().st_size < plain.stat().st_size
    with h5py.File(packed, "r") as file:
        assert file["counts"].chunks == (20000, 1)
        assert file["counts"].compression == "gzip"
        np.testing.assert_array_equal(file["counts"][:, 3], counts[:, 3])
    back = read_netcdf(packed)["counts"]
    assert back.dtype == dtype
    np.testing.assert_array_equal(back.values, counts)
    # read without HDF5's lock, the dataset is the one a plain open gives
    xr.testing.assert_identical(
        read_netcdf(packed), xr.load_dataset(packed, engine="h5netcdf")
    )


def test_a_chunk_shape_that_does_not_fit_is_refused(tmp_path):
    import xarray as xr

    dataset = xr.Dataset({"a": (("x", "y"), np.zeros((4, 3), dtype=np.uint8))})
    with pytest.raises(ValueError, match="does not fit"):
        write_netcdf(tmp_path / "a.nc", dataset, chunks={"a": (5, 1)})
    with pytest.raises(ValueError, match="does not hold"):
        write_netcdf(tmp_path / "a.nc", dataset, chunks={"b": (1, 1)})
