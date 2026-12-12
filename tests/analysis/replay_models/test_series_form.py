"""The form and the readings both behavior model series share
(``series_form``, ``series_readings``): what the rate and the content
families import from one place."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models import series_readings as sr
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from continuum_swr_replay.analysis.replay_models.rate import (
    summaries as vs,
)


def test_both_families_read_one_settings_one_grid_and_one_reader():
    assert rate_models.VisitRateSettings is sf.VisitRateSettings
    assert rate_models.clock_grid is sf.clock_grid and rate_models.LAGS is sf.LAGS
    assert vs.curve_over_animals is sr.curve_over_animals
    assert vs.unit_curve_rows is sr.unit_curve_rows
    assert issubclass(rate_models.SeriesModel, sf.BaseSeriesModel)
    assert issubclass(content_models.ContentModel, sf.BaseSeriesModel)


@pytest.mark.parametrize(
    ("model", "terms", "message"),
    [
        (rate_models.SeriesModel, ("session", "nothing"), "terms not in the series"),
        (rate_models.SeriesModel, ("s(t_arr)", "session"), "first term"),
        (
            content_models.ContentModel,
            (content_models.ARM_SESSION_KEY, "s(trial)"),
            "terms not in",
        ),
        (content_models.ContentModel, (content_models.PLACE_KEY,), "first term"),
        (
            content_models.ContentModel,
            (content_models.ARM_SESSION_KEY, content_models.PLACE_KEY) * 2,
            "repeated",
        ),
    ],
)
def test_each_family_refuses_a_model_of_terms_it_does_not_have(model, terms, message):
    with pytest.raises(ValueError, match=message):
        model("m", "question", "?", terms, None)


def test_a_model_of_another_layer_is_refused():
    with pytest.raises(ValueError, match="layer"):
        content_models.ContentModel(
            "m", "other", "?", (content_models.ARM_SESSION_KEY,), None
        )


def test_the_content_counts_are_summed_over_the_units():
    curves = pd.DataFrame(
        {
            "animal": ["a1", "a2"] * 2,
            "session_date": "",
            "epoch": "",
            "fit_by": "animal",
            "kind": "SWR",
            "model": "m",
            "settings": "s",
            "term": "t",
            "point": [1.0, 1.0, 2.0, 2.0],
            "estimate": [0.1, 0.3, 0.2, 0.4],
            "why_no_value": "",
            "events": [3, 4, 5, 6],
            "rows": [27, 36, 45, 54],
        }
    )
    over = sr.curve_over_animals(curves, n_draws=20, seed=0)
    np.testing.assert_array_equal(over["events"], [7, 11])
    np.testing.assert_array_equal(over["rows"], [63, 99])
    np.testing.assert_allclose(over["estimate"], [0.2, 0.3])


def test_grid_cells_put_each_value_in_its_cell_and_extra_cells_after():
    x = np.array([0.0, 1.5, 9.0, np.nan, np.nan])
    edges = np.array([0.0, 1.0, 2.0])
    missing = np.array([False, False, False, True, False])
    codes, labels = sf.grid_cells(x, edges, np.array([0.5, 1.5]), {"missing": missing})
    assert codes.tolist() == [0, 1, 1, 2, -1]  # beyond: the last cell
    assert labels[0] == (0, 0.0, 1.0, 0.5)
    assert labels[2][0] == "missing"
    with pytest.raises(ValueError, match="below its first cell"):
        sf.grid_cells(np.array([-1.0]), edges, None, {})


def test_category_cells_code_values_and_mark_others_as_none():
    codes, labels = sf.category_cells(np.array(["b", "a", "z"]), ["a", "b"])
    assert codes.tolist() == [1, 0, -1]
    assert [label[0] for label in labels] == ["a", "b"]


def test_the_drawn_range_of_a_visit_clock_by_its_column_or_name():
    """The drawn ranges' ends (8 s after arrival, 3 s before leaving) by the
    clock's column or name; a point is inside from 0 to the end, both
    included."""
    assert sf.drawn_clock_end_s(sf.ARRIVAL) == sf.drawn_clock_end_s("arrival") == 8.0
    assert sf.drawn_clock_end_s(sf.LEAVING) == sf.drawn_clock_end_s("leaving") == 3.0
    with pytest.raises(ValueError, match="not a visit clock"):
        sf.drawn_clock_end_s(sf.TRIAL)
    inside = sf.in_drawn_range([0.0, 0.007, 7.513, 8.0, 8.598, 56.1], 8.0)
    assert inside.tolist() == [True, True, True, True, False, False]
