"""Coverage of the animal-balanced interval, and of the across-session band, in
simulation.

The estimate the convention reports is the mean over animals of each animal's
mean over its recording days of each day's mean over its session values, with
the t-corrected 95 % interval of ``shared_statistics.bootstrap_interval``.
:func:`simulate` measures how often that interval covers the truth when its
draws come from each of :data:`SCHEMES` (:func:`intervals`): animals then
sessions (the convention's rule, ``shared_statistics.animal_balanced_bootstrap``),
animals then days then sessions (the rejected third level), or animals only.
The cohort has the shape of the real one (:func:`cohort`); a session's value is
``animal effect + day effect + session noise`` at the standard deviations of
each of :data:`SETTINGS`.

:func:`simulate_band` measures the across-session band
(``regression.bands.across_session_band``) on the same cohort, each session's
curve on a grid over [0, 1] being ``animal curve + day curve + session noise``
(:data:`BAND_SETTINGS`, where the band is checked to hold the whole curve, and
:data:`BAND_HARD_SETTINGS`, where it is weak).

:func:`simulate_penalized_band` measures one fit's band
(``regression.bands.simultaneous_band``) when REML chooses the curve's penalty,
as in the rate and content series: a Poisson fit of one P-spline curve by
those series' fitter (``regression.sessions.fit_units``), with no true effect
(how often the band excludes no change somewhere) and with a true bump of
three widths (how often the band holds the whole true curve)
(:data:`PENALIZED_BAND_SETTINGS`). The mPFC series' kernels are fitted
otherwise (``regression.response_search``) and are not tested here.

``scripts/checks/simulate_interval_coverage.py`` runs the three and writes the
tables.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.regression.bands import (
    across_session_band,
    simultaneous_band,
)
from continuum_swr_replay.analysis.regression.design import build_design
from continuum_swr_replay.analysis.regression.likelihoods import Poisson
from continuum_swr_replay.analysis.regression.sessions import fit_units
from continuum_swr_replay.analysis.regression.terms import Offset, Smooth
from continuum_swr_replay.analysis.shared_statistics import (
    animal_balanced_bootstrap,
    animal_day_session_values,
    bootstrap_interval,
    nested_bootstrap_draws,
    nested_codes,
)

DAYS_PER_ANIMAL = (6, 8, 9, 10, 12)


SESSIONS_PER_DAY = (4, 7)  # inclusive range


STRUCTURE_SEED = 0


SCHEMES = ("animals_sessions", "animals_days_sessions", "animals")


@dataclass(frozen=True)
class Setting:
    """One simulated setting: the effects' SDs (animal, day, session)."""

    sds: tuple[float, float, float]
    seed: int
    missing: float = 0.0
    paired: bool = False

    @property
    def name(self) -> str:
        label = "sd {:g}/{:g}/{:g}".format(*self.sds)
        if self.paired:
            label += ", paired difference"
        if self.missing:
            label += f", {self.missing:.0%} missing"
        return label


SETTINGS = (
    Setting((1.0, 0.0, 1.0), 101),
    Setting((1.0, 0.5, 1.0), 102),
    Setting((1.0, 1.0, 1.0), 103),
    Setting((0.3, 1.0, 1.0), 104),
    Setting((0.0, 1.0, 1.0), 105),
    Setting((0.0, 0.0, 1.0), 106),
    Setting((1.0, 1.0, 0.3), 107),
    Setting((1.0, 1.0, 1.0), 108, missing=0.15),
    Setting((1.0, 0.5, 1.0), 201, paired=True),
    Setting((0.0, 1.0, 1.0), 202, paired=True),
)


def cohort() -> tuple[np.ndarray, np.ndarray]:
    """Each session's animal and (cohort-wide) day code, shape (n_sessions,)."""
    rng = np.random.default_rng(STRUCTURE_SEED)
    animal, day, first_day = [], [], 0
    for a, n_days in enumerate(DAYS_PER_ANIMAL):
        for d in range(n_days):
            n = int(rng.integers(SESSIONS_PER_DAY[0], SESSIONS_PER_DAY[1] + 1))
            animal += [a] * n
            day += [first_day + d] * n
        first_day += n_days
    return np.array(animal), np.array(day)


def _animal_day_session_weights(
    animal: np.ndarray, day: np.ndarray, rng: np.random.Generator, n_draws: int
) -> np.ndarray:
    """Weights of the mean of means when animals, days and sessions are all
    resampled, shape (n_draws, n_sessions)."""
    draws = nested_bootstrap_draws(animal, day, rng, n_draws)
    n_animals, n_days = draws.animals.shape[1], draws.sessions.shape[1]
    day_animal = np.zeros(n_days, dtype=np.int64)
    day_animal[day] = animal
    day_total = np.stack([np.bincount(day, r, n_days) for r in draws.rows])
    animal_total = np.stack(
        [np.bincount(day_animal, d, n_animals) for d in draws.sessions]
    )
    within_day = np.divide(
        draws.rows,
        day_total[:, day],
        out=np.zeros(draws.rows.shape),
        where=draws.rows > 0,
    )
    within_animal = np.divide(
        draws.sessions,
        animal_total[:, day_animal],
        out=np.zeros(draws.sessions.shape),
        where=draws.sessions > 0,
    )
    return draws.animals[:, animal] / n_animals * within_animal[:, day] * within_day


def intervals(
    values: np.ndarray,
    animal: np.ndarray,
    day: np.ndarray,
    rng: np.random.Generator,
    n_draws: int,
) -> dict[str, tuple[float, float]]:
    """The 95 % interval of each scheme for one data set."""
    keep = np.isfinite(values)
    values, animal, day = values[keep], animal[keep], day[keep]
    animal, day = nested_codes(animal, np.unique(day, return_inverse=True)[1])
    n_animals = int(animal.max()) + 1
    convention = animal_balanced_bootstrap(
        values, animal, day, n_draws=n_draws, seed=int(rng.integers(2**31))
    )
    estimate = float(convention.estimate)
    third_level = _animal_day_session_weights(animal, day, rng, n_draws) @ values
    animal_draws = rng.multinomial(
        n_animals, np.full(n_animals, 1 / n_animals), n_draws
    )
    per_animal = animal_day_session_values(
        pd.Series(values),
        pd.Series(animal),
        pd.Series(day),
        pd.Series(np.arange(values.size)),
    )
    by_animal = animal_draws @ per_animal.to_numpy() / n_animals
    out = {}
    for scheme, draws in zip(
        SCHEMES, (convention.draws, third_level, by_animal), strict=True
    ):
        interval = bootstrap_interval(estimate, draws, n_animals)
        out[scheme] = (interval.low, interval.high)
    return out


def simulate(setting: Setting, n_sets: int, n_draws: int) -> pd.DataFrame:
    """Coverage and mean width of each scheme over ``n_sets`` data sets."""
    animal, day = cohort()
    n_animals, n_days = animal.max() + 1, day.max() + 1
    sd_animal, sd_day, sd_session = setting.sds
    rng = np.random.default_rng(setting.seed)
    covered = {s: [] for s in SCHEMES}
    width = {s: [] for s in SCHEMES}
    shared = np.array([[1.0, 0.5], [0.5, 1.0]])
    for _ in range(n_sets):
        if setting.paired:
            kinds = (
                rng.multivariate_normal([0, 0], shared, n_animals)[animal] * sd_animal
                + rng.multivariate_normal([0, 0], shared, n_days)[day] * sd_day
                + rng.normal(0.0, sd_session, (animal.size, 2))
            )
            values = kinds[:, 0] - kinds[:, 1]
        else:
            values = (
                rng.normal(0.0, sd_animal, n_animals)[animal]
                + rng.normal(0.0, sd_day, n_days)[day]
                + rng.normal(0.0, sd_session, animal.size)
            )
        if setting.missing:
            values[rng.random(animal.size) < setting.missing] = np.nan
        for scheme, (low, high) in intervals(values, animal, day, rng, n_draws).items():
            covered[scheme].append(low <= 0.0 <= high)
            width[scheme].append(high - low)
    rows = []
    for scheme in SCHEMES:
        coverage = float(np.mean(covered[scheme]))
        rows.append(
            {
                "setting": setting.name,
                "scheme": scheme,
                "coverage": coverage,
                "mean_width": float(np.mean(width[scheme])),
                "coverage_se": float(np.sqrt(coverage * (1 - coverage) / n_sets)),
                "n_sets": n_sets,
                "n_draws": n_draws,
            }
        )
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class BandSetting:
    """One simulated band setting.

    Attributes
    ----------
    sds : tuple of float
        The SDs of the animal curve, the day curve and the session noise.
    seed : int
    n_points : int
        Grid points over [0, 1].
    length : float
        The correlation length of the animal and day curves (squared
        exponential); 0 for white noise, independent at every point.
    n_animals : int
        The cohort's first ``n_animals`` animals.
    """

    sds: tuple[float, float, float]
    seed: int
    n_points: int = 20
    length: float = 0.2
    n_animals: int = 5

    @property
    def name(self) -> str:
        label = "sd {:g}/{:g}/{:g}".format(*self.sds)
        if self.n_points != 20:
            label += f", {self.n_points} points"
        if self.length == 0:
            label += ", white noise"
        elif self.length != 0.2:
            label += f", length {self.length:g}"
        if self.n_animals != 5:
            label += f", {self.n_animals} animals"
        return label


BAND_SETTINGS = (
    BandSetting((1.0, 0.5, 1.0), 301),
    BandSetting((0.3, 1.0, 1.0), 302),
    BandSetting((1.0, 0.0, 0.3), 303),
)
"""Settings in which the band is checked to hold the whole curve."""


BAND_HARD_SETTINGS = (
    BandSetting((1.0, 0.0, 0.02), 304, n_points=100, length=0.05),
    BandSetting((1.0, 0.0, 0.02), 305, n_points=100, length=0.02),
    BandSetting((1.0, 0.0, 0.02), 306, n_points=100, length=0.0),
    BandSetting((1.0, 0.5, 1.0), 307, n_points=100, length=0.1, n_animals=3),
)
"""Settings that record where the band is weak: the animals carry almost all
the variance and the curve is rough for its grid, or there are three animals."""


def simulate_band(setting: BandSetting, n_sets: int, n_draws: int) -> pd.DataFrame:
    """Whole-curve and one-point coverage of the across-session band."""
    animal, day = cohort()
    keep = animal < setting.n_animals
    animal, day = animal[keep], day[keep]
    n_animals, n_days = animal.max() + 1, day.max() + 1
    n_points = setting.n_points
    if setting.length == 0:
        root = np.eye(n_points)
    else:
        x = np.linspace(0.0, 1.0, n_points)
        kernel = np.exp(-((x[:, None] - x[None]) ** 2) / (2 * setting.length**2))
        root = np.linalg.cholesky(kernel + 1e-8 * np.eye(n_points))
    sd_animal, sd_day, sd_session = setting.sds
    rng = np.random.default_rng(setting.seed)
    whole, point, width, critical = [], [], [], []
    for i in range(n_sets):
        curves = (
            (rng.standard_normal((n_animals, n_points)) @ root.T)[animal] * sd_animal
            + (rng.standard_normal((n_days, n_points)) @ root.T)[day] * sd_day
            + rng.normal(0.0, sd_session, (animal.size, n_points))
        )
        band = across_session_band(curves, animal, day, n_draws=n_draws, seed=i)
        inside = (band.low <= 0.0) & (band.high >= 0.0)
        whole.append(inside.all())
        point.append(inside[0])
        width.append(np.mean(band.high - band.low))
        critical.append(band.critical)
    coverage = float(np.mean(whole))
    return pd.DataFrame(
        [
            {
                "setting": setting.name,
                "whole_curve_coverage": coverage,
                "point_coverage": float(np.mean(point)),
                "mean_width": float(np.mean(width)),
                "mean_critical": float(np.mean(critical)),
                "coverage_se": float(np.sqrt(coverage * (1 - coverage) / n_sets)),
                "n_sets": n_sets,
                "n_draws": n_draws,
                "n_points": n_points,
                "n_animals": int(n_animals),
                "checked": setting in BAND_SETTINGS,
            }
        ]
    )


@dataclass(frozen=True)
class PenalizedBandSetting:
    """One simulated setting of one fit's band under a REML-chosen penalty.

    Attributes
    ----------
    width : float or None
        The SD of the true bump, ``0.6 exp(-(x - 0.05)^2 / (2 width^2))`` on
        the log scale, for x in [-0.25, 0.25]; None for no true effect.
    seed : int
    n_rows : int
        Rows of the fit, each with 0.02 s of exposure at 10 events per second
        away from the bump (600 events expected in 3,000 rows).
    """

    width: float | None
    seed: int
    n_rows: int = 3000

    @property
    def name(self) -> str:
        if self.width is None:
            return "no effect"
        return f"bump, width {self.width:g}"


PENALIZED_BAND_SETTINGS = (
    PenalizedBandSetting(None, 401),
    PenalizedBandSetting(0.12, 402),
    PenalizedBandSetting(0.08, 403),
    PenalizedBandSetting(0.04, 404),
)
"""No true effect, and a true bump from wide to sharp. The 12-function basis
represents the two wider bumps to within 0.001 on the log scale and the
sharpest to within 0.035."""

_PENALIZED_RANGE = (-0.25, 0.25)
_PENALIZED_EXPOSURE_S = 0.02
_PENALIZED_RATE_HZ = 10.0


def _bump(x: np.ndarray, width: float | None) -> np.ndarray:
    """The true curve on the log scale, before centering."""
    if width is None:
        return np.zeros_like(x)
    return 0.6 * np.exp(-0.5 * (x - 0.05) ** 2 / width**2)


def simulate_penalized_band(setting: PenalizedBandSetting, n_fits: int) -> pd.DataFrame:
    """How one fit's band behaves when REML chooses the penalty.

    Each data set is one session's rows with ``x`` uniform on [-0.25, 0.25]
    and a Poisson count at the true curve; the fit is an intercept, the
    exposure offset and ``s(x)`` (12 basis functions) with its penalty chosen
    by REML. The band is over 51 grid points; the true curve is centered over
    the rows, as the fitted smooth is.

    Parameters
    ----------
    setting : PenalizedBandSetting
    n_fits : int
        Simulated data sets.

    Returns
    -------
    pd.DataFrame
        One row: ``setting``, ``excludes_zero`` (the share of fits whose band
        excludes no change at some point), ``whole_curve_coverage`` (the share
        whose band holds the whole true curve), ``coverage_se`` (its binomial
        standard error), ``median_critical``, ``median_edf`` (the smooth's
        effective degrees of freedom), ``at_boundary`` (the share of fits whose
        penalty is at its bound), ``n_fits`` and ``n_rows``.
    """
    low_x, high_x = _PENALIZED_RANGE
    grid = np.linspace(low_x, high_x, 51)
    terms = [Smooth("x", low_x, high_x, 12, 6.0), Offset("exposure")]
    rng = np.random.default_rng(setting.seed)
    excludes, whole, critical, edf, bound = [], [], [], [], []
    for i in range(n_fits):
        x = rng.uniform(low_x, high_x, setting.n_rows)
        exposure = np.full(setting.n_rows, _PENALIZED_EXPOSURE_S)
        mean = exposure * _PENALIZED_RATE_HZ * np.exp(_bump(x, setting.width))
        rows = pd.DataFrame(
            {
                "animal": "a",
                "session_date": "20260101",
                "epoch": "02_r1",
                "unit": np.arange(setting.n_rows) // 20,
                "x": x,
                "exposure": exposure,
                "y": rng.poisson(mean).astype(float),
            }
        )
        (fit,) = fit_units(
            lambda own: build_design(terms, pd.concat(own.values()), intercept=True),
            {("a", "20260101", "02_r1"): rows},
            Poisson(),
            model="penalized band",
            kind="simulated",
            response="y",
            unit="unit",
            table_sha256={"simulated": "0" * 64},
            fit_by="session",
            reml_terms=["s(x)"],
            collinearity=False,
        )
        record, design = fit.record, fit.design
        X = design.build(pd.DataFrame({"x": grid, "exposure": 1.0})).X
        columns = design.by_name["s(x)"].columns
        C = np.zeros_like(X)
        C[:, columns] = X[:, columns]
        band = simultaneous_band(
            C, np.asarray(record.coef), np.asarray(record.vcov), seed=i
        )
        truth = _bump(grid, setting.width) - np.mean(_bump(x, setting.width))
        excludes.append(bool(np.any((band.low > 0) | (band.high < 0))))
        whole.append(bool(np.all((band.low <= truth) & (truth <= band.high))))
        critical.append(band.critical)
        edf.append(record.edf["s(x)"])
        bound.append(bool(record.log_penalty["s(x)"]["at_boundary"]))
    coverage = float(np.mean(whole))
    return pd.DataFrame(
        [
            {
                "setting": setting.name,
                "excludes_zero": float(np.mean(excludes)),
                "whole_curve_coverage": coverage,
                "coverage_se": float(np.sqrt(coverage * (1 - coverage) / n_fits)),
                "median_critical": float(np.median(critical)),
                "median_edf": float(np.median(edf)),
                "at_boundary": float(np.mean(bound)),
                "n_fits": n_fits,
                "n_rows": setting.n_rows,
            }
        ]
    )
