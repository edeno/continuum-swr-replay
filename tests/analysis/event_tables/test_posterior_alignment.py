"""The posterior and the decode frame must share their times
(``_common.align_posterior_to_dot``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from continuum_swr_replay.analysis.event_tables._common import align_posterior_to_dot

_TIMES = np.array([10.0, 10.002, 10.004])
_POSTERIOR = np.array([[0.2, 0.8], [0.5, 0.5], [1.0, 0.0]])


def _posterior(times: np.ndarray) -> xr.DataArray:
    return xr.DataArray(
        _POSTERIOR, dims=("time", "position"), coords={"time": np.asarray(times)}
    )


def _dot(times: np.ndarray = _TIMES) -> pd.DataFrame:
    return pd.DataFrame(index=pd.Index(times, name="time"))


def test_a_posterior_on_the_frames_times_is_returned_unchanged():
    np.testing.assert_array_equal(
        align_posterior_to_dot(_posterior(_TIMES), _dot()), _POSTERIOR
    )


def test_a_shifted_posterior_is_refused():
    with pytest.raises(ValueError, match="time axis drifts"):
        align_posterior_to_dot(_posterior(_TIMES + 5.0), _dot())


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_posterior_with_a_non_finite_time_is_refused(bad):
    """One missing time must not hide the shift of the other times."""
    times = _TIMES + 5.0
    times[1] = bad
    with pytest.raises(ValueError, match="time axis drifts"):
        align_posterior_to_dot(_posterior(times), _dot())


def test_a_frame_with_a_missing_time_is_refused():
    with pytest.raises(ValueError, match="time axis drifts"):
        align_posterior_to_dot(
            _posterior(_TIMES), _dot(np.array([10.0, np.nan, 10.004]))
        )


def test_a_posterior_of_another_length_is_refused():
    with pytest.raises(ValueError, match="1-to-1"):
        align_posterior_to_dot(_posterior(_TIMES), _dot(_TIMES[:2]))
