"""Each coded place against a far well over the visit
(``content.summaries.place_clock_curves``): the place's level plus its clock
curve, one contrast of the fit; read here on the current arm's place.

Every fitted number here is a simulation number."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from continuum_swr_replay.analysis.replay_models import content_cohort as cc
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import fit as content_fit
from continuum_swr_replay.analysis.replay_models.content import (
    readings,
)
from continuum_swr_replay.analysis.replay_models.content import (
    simulation as sim,
)
from continuum_swr_replay.analysis.replay_models.content import (
    summaries as css,
)
from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
from tests.support._content_series_tables import draw_shares, synthetic_sessions

#: Two recording days of one animal: the place levels have a copy per day.
KEYS = (("a1", "20200101", "02_r1"), ("a1", "20200102", "02_r1"))
ANIMAL = rate_models.VisitRateSettings(fit_by="animal")
DAY = rate_models.VisitRateSettings(fit_by="day")
ARM_EFFECTS = np.array([0.0, 0.2, -0.1, 0.3, -0.2, 0.1, -0.5, -0.3, -0.4])
#: The planted level of the current arm against a far well.
LEVEL = 1.2


CURRENT = "current"
LEVEL_ID = css.PLACE_LEVELS[CURRENT]
LEAVING_CONTRAST = f"{css.LEAVING_CONTRAST}:{CURRENT}"


def _reading(fit, seed=0) -> pd.DataFrame:
    table = css.place_clock_curves(fit, seed=seed)
    return table[table["place"] == CURRENT].reset_index(drop=True)


def _clock(fit, seed=0) -> pd.DataFrame:
    table = css.clock_curves(fit, seed=seed)
    return table[table["place"] == CURRENT].reset_index(drop=True)


def _rows(design, clock, grid, settings):
    return css.place_clock_rows(design, clock, CURRENT, grid, settings)


def _curve(t: np.ndarray) -> np.ndarray:
    """The planted arrival curve (on the log axis), before its centering."""
    return 1.5 * np.tanh(ANIMAL.axis(np.asarray(t, dtype=float)))


@pytest.fixture(scope="module")
def sessions() -> dict:
    """No SWR events with one draw each under the arm effects, the current
    arm's level and the arrival curve centered over the current-arm rows."""
    table, pe, visits = synthetic_sessions(KEYS, n_visits=150, swr_share=0.0, seed=4)
    rows = pd.concat(
        list(
            cc.content_rows(
                table,
                pe,
                visits,
                reference_log_duration=cc.reference_log_duration(table),
            )
            .kind_rows("No SWR")
            .values()
        ),
        ignore_index=True,
    )
    cur = rows[cc.CUR].to_numpy()
    raw = _curve(rows[cc.ARRIVAL].to_numpy())
    eta = ARM_EFFECTS[rows[cc.ARM].to_numpy()] + cur * (
        LEVEL + raw - raw[cur == 1].mean()
    )
    return cc.session_rows(draw_shares(rows, eta, n_bins=1, seed=4))


@pytest.fixture(scope="module")
def fits(sessions) -> dict:
    animal = content_fit.fit_content_series(
        sessions, model="C5", kind="No SWR", settings=ANIMAL
    )
    day = content_fit.fit_content_series(
        sessions, model="C5", kind="No SWR", settings=DAY, animal_fit=animal
    )
    c2 = content_fit.fit_content_series(
        sessions, model="C2", kind="No SWR", settings=ANIMAL
    )
    return {"animal": animal, "day": day, "C2": c2}


def test_the_reading_recovers_a_planted_level_and_arrival_curve(sessions, fits):
    fit = fits["C2"]
    table = _reading(fit)
    assert set(table["axis"]) == {cc.ARRIVAL}  # C2 has no leaving curve
    rows = pd.concat(list(sessions.values()), ignore_index=True)
    current = rows[rows[cc.CUR] == 1]
    truth = (
        LEVEL + _curve(table["point"]) - _curve(current[cc.ARRIVAL].to_numpy()).mean()
    )
    # where the visits have data (they last 3 to 8 s)
    on = (table["point"] <= 7.0).to_numpy()
    assert (table["why_no_value"] == "").all()
    inside = (table["low"] <= truth) & (truth <= table["high"])
    assert inside[on].all()
    # the band is not empty of information: it excludes the level alone early
    assert ((table["high"] < LEVEL) & on).any()
    # the counts of each point's cell on the current arm's rows
    assert table.loc[on, "events"].sum() > 0


@pytest.mark.parametrize("unit", ["animal", "day"])
def test_the_reading_is_the_level_plus_the_curve_as_each_is_read(fits, unit):
    """The day copies' combination is the current place's level's: at an animal fit of two
    days the level is the mean of the day copies, at a day fit the day's;
    the reading less the curve alone is the level at every point, and its
    variance is that of the one contrast (with the covariance of the two)."""
    fit = fits[unit]
    reading = _reading(fit)
    curve = _clock(fit)
    level = css.unit_estimands(fit, LEVEL_ID)
    keys = ["animal", "session_date", "epoch", "fit_by", "axis", "point", "place"]
    joined = reading.merge(curve, on=keys, suffixes=("", "_curve")).merge(
        level[["animal", "session_date", "epoch", "fit_by", "estimate", "se"]],
        on=["animal", "session_date", "epoch", "fit_by"],
        suffixes=("", "_level"),
    )
    assert len(joined) == len(reading) == len(curve)
    np.testing.assert_allclose(
        joined["estimate"] - joined["estimate_curve"],
        joined["estimate_level"],
        atol=1e-12,
    )
    for record in fit.records:
        design = fit.design_of(record)
        for clock in (cc.ARRIVAL, cc.LEAVING):
            grid = sf.clock_grid(clock, fit.settings)
            C = _rows(design, clock, grid, fit.settings)
            on_fit = np.stack(
                [design.contrast_on(c, record.coef_names, record.left_out) for c in C]
            )
            se = np.sqrt(np.einsum("ij,jk,ik->i", on_fit, record.vcov, on_fit))
            mine = reading[
                (reading["axis"] == clock)
                & (reading["session_date"] == record.session_date)
            ]
            np.testing.assert_allclose(mine["se"], se, rtol=1e-10)
    # not the two bands added: the covariance of the level and the curve counts
    assert not np.allclose(
        joined["se"] ** 2, joined["se_curve"] ** 2 + joined["se_level"] ** 2
    )


def test_the_level_is_the_readings_mean_over_the_units_events(sessions, fits):
    """the current place's level alone is the mean of the reading over the unit's
    current-arm rows (each event once), on each clock: each clock curve sums
    to zero over those rows."""
    fit = fits["animal"]
    (record,) = fit.records
    design = fit.design_of(record)
    rows, _ = content_design.unit_rows(sessions, "C5", ANIMAL)
    current = pd.concat(list(rows.values()), ignore_index=True)
    current = current[current[cc.CUR] == 1]
    (level,) = css.unit_estimands(fit, LEVEL_ID)["estimate"]
    for clock in (cc.ARRIVAL, cc.LEAVING):
        C = _rows(design, clock, current[clock].to_numpy(), ANIMAL)
        on_fit = np.stack(
            [design.contrast_on(c, record.coef_names, record.left_out) for c in C]
        )
        at_events = on_fit @ np.asarray(record.coef, dtype=float)
        assert at_events.mean() == pytest.approx(level, abs=1e-12)
        if clock == cc.ARRIVAL:  # the planted curve: not flat over the events
            assert np.ptp(at_events) > 0.5


def test_the_read_stage_has_the_table_for_a_model_with_a_clock_curve(sessions, fits):
    tables = readings.reading_tables(fits["animal"], 0, sessions)
    table = tables[css.PLACE_CLOCK_CURVES]
    assert set(table["axis"]) == {cc.ARRIVAL, cc.LEAVING}
    assert set(table["place"]) == set(css.PLACE_LEVELS)
    assert {
        "term",
        "point",
        "estimate",
        "low",
        "pointwise_high",
        "why_no_value",
    } <= set(table.columns)
    c1 = content_fit.fit_content_series(
        sessions, model="C1", kind="No SWR", settings=ANIMAL
    )
    assert css.PLACE_CLOCK_CURVES not in readings.reading_tables(c1, 0, sessions)


def test_the_truth_is_the_level_truth_plus_the_curve_truth(sessions):
    truth = sim.truth_table(sessions, "every_effect", seed=1, settings=ANIMAL)
    keys = ["animal", "session_date", "epoch", "fit_by", "place"]
    level = truth[truth["reading"] == "values"]
    level = level[level["scale"] == css.SCALES[0]]
    # the current patch's wells at a typical visit, the trunk at its level
    levels = css.PLACE_LEVELS | css.PLACE_TYPICAL
    level = level[level["name"].isin(levels.values())].assign(
        place=lambda d: d["name"].map({v: k for k, v in levels.items()})
    )[[*keys, "truth"]]
    curve = truth[truth["reading"] == "clock_curves"]
    reading = truth[truth["reading"] == css.PLACE_CLOCK_CURVES]
    assert set(reading["place"]) == set(css.PLACE_LEVELS)
    joined = reading.merge(
        curve, on=[*keys, "name", "point"], suffixes=("", "_curve")
    ).merge(level, on=keys, suffixes=("", "_level"))
    assert len(joined) == len(reading) > 0
    np.testing.assert_allclose(
        joined["truth"], joined["truth_level"] + joined["truth_curve"]
    )


# --- the leaving contrast: the last 0.25 s against 2 s before leaving ----------


def test_the_leaving_contrast_is_the_leaving_curve_at_two_times(fits):
    """``leaving_quarter_s_vs_2_s``: the current arm's odds against another
    well arm at 0.25 s before leaving over the same odds at 2 s (the two
    times named once, :data:`css.LEAVING_CONTRAST_TIMES_S`): the leaving curve's
    contrast at the two times, the level canceling, with the fit's
    covariance; the same on both scales."""
    assert css.LEAVING_CONTRAST_TIMES_S == (0.25, 2.0)
    for unit in ("animal", "day"):
        fit = fits[unit]
        table = css.unit_estimands(fit, LEAVING_CONTRAST)
        raw = css.unit_estimands(fit, LEAVING_CONTRAST, scale="per_raw_unit")
        np.testing.assert_allclose(table["estimate"], raw["estimate"])
        assert (table["estimand_id"] == LEAVING_CONTRAST).all()
        for record, (_, row) in zip(fit.records, table.iterrows(), strict=True):
            design = fit.design_of(record)
            late, early = _rows(
                design, cc.LEAVING, np.array(css.LEAVING_CONTRAST_TIMES_S), ANIMAL
            )
            c = design.contrast_on(late - early, record.coef_names, record.left_out)
            assert row["estimate"] == pytest.approx(c @ np.asarray(record.coef))
            assert row["se"] == pytest.approx(np.sqrt(c @ record.vcov @ c))
            assert row["why_no_value"] == ""
    with pytest.raises(ValueError, match="no coefficient"):
        css.unit_estimands(fits["C2"], LEAVING_CONTRAST)  # no leaving curve


def test_the_read_stage_stores_the_leaving_contrast_with_the_values(sessions, fits):
    values = readings.reading_tables(fits["animal"], 0, sessions)["values"]
    for place in cc.EFFECT_PLACES:
        mine = values[values["estimand_id"] == f"{css.LEAVING_CONTRAST}:{place}"]
        assert set(mine["scale"]) == set(css.SCALES)
    c2 = readings.reading_tables(fits["C2"], 0, sessions)["values"]
    assert LEAVING_CONTRAST not in set(c2["estimand_id"])


def test_the_clock_readings_are_banded_over_the_drawn_ranges(fits):
    """Each clock reading's band is simultaneous over the clock's drawn range
    only (0 to 8 s after arrival, 0 to 3 s before leaving): its critical
    value is the one fit's band's over those grid points, and the tables
    carry the range's end."""
    from continuum_swr_replay.analysis.regression.bands import simultaneous_band

    fit = fits["animal"]
    reading = _reading(fit)
    for clock, end in ((cc.ARRIVAL, 8.0), (cc.LEAVING, 3.0)):
        assert (reading.loc[reading["axis"] == clock, "drawn_end_s"] == end).all()
    assert set(css.clock_curves(fit, seed=0)["drawn_end_s"]) == {8.0, 3.0}
    record = next(r for r in fit.records if r.kept)
    design = fit.design_of(record)
    grid = sf.clock_grid(cc.ARRIVAL, fit.settings)
    inside = grid <= 8.0
    assert 0 < inside.sum() < grid.size
    C = _rows(design, cc.ARRIVAL, grid, fit.settings)
    on_fit = np.stack(
        [design.contrast_on(c, record.coef_names, record.left_out) for c in C]
    )
    drawn = simultaneous_band(
        on_fit[inside], np.asarray(record.coef), np.asarray(record.vcov), seed=0
    )
    mine = reading[
        (reading["axis"] == cc.ARRIVAL) & (reading["animal"] == record.animal)
    ]
    assert (mine["critical"] == drawn.critical).all()
