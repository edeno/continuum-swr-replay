"""Small made-up summary tables of a rate series run, in the columns the
figures read (``visualization/rate_series_panels.py``,
``series_figure_standards.py``, ``analysis/replay_models/series_run_reader.py``),
for the tests of Figure 4 and its supplement. No real data.

Each animal's curve and value differs from the others and from the summary
over the animals, so a test can tell which row a drawn line comes from. Every
unit table also holds day fits and another model, which the figures must not
draw.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import series_form as sf

ANIMALS = ("a1", "a2", "a3")
SETTINGS = "s0"
DAY_SETTINGS = "s1"
OTHER_MODEL = "B1"
KINDS = ("SWR", "No SWR", "SWR given an event")


def _curve_tables(
    name: str, point: str, points: np.ndarray, groups: list[dict]
) -> dict[str, pd.DataFrame]:
    """A curve table and its summary over the animals. Each group is the
    identity of one curve (``kind``, ``model``, and ``term`` or
    ``past_kind``); group ``g``'s animal ``i`` has the log ratio
    ``0.1 (g + 1) (i + 1) log(1 + x)`` at point ``x``."""
    units, over = [], []
    for g, group in enumerate(groups):
        group = {"term": "t", **group}
        curves = []
        for i, animal in enumerate(ANIMALS):
            estimate = 0.1 * (g + 1) * (i + 1) * np.log1p(points)
            curves.append(estimate)
            for fit_by, settings, shift in (
                ("animal", SETTINGS, 0.0),
                ("day", DAY_SETTINGS, 3.0),
            ):
                units.append(
                    pd.DataFrame(
                        {
                            **group,
                            "animal": animal,
                            "fit_by": fit_by,
                            "settings": settings,
                            point: points,
                            "estimate": estimate + shift,
                        }
                    )
                )
        mean = np.mean(curves, axis=0)
        over.append(
            pd.DataFrame(
                {
                    **group,
                    "settings": SETTINGS,
                    point: points,
                    "estimate": mean,
                    "low": mean - 0.2,
                    "high": mean + 0.3,
                    "n_animals": len(ANIMALS),
                }
            )
        )
    return {
        name: pd.concat(units, ignore_index=True),
        f"{name}__over_animals__animal": pd.concat(over, ignore_index=True),
    }


def _values(estimands: list[tuple[str, str, str]]) -> dict[str, pd.DataFrame]:
    """Each animal's value of each (estimand, scale, model) and kind, and the
    summaries over the animals by model. Animal ``i`` of estimand ``e`` and
    kind ``k`` has ``0.05 (e + 1) (i + 1) (k + 1) - 0.1 k`` with SE ``0.02``.
    The summary of a kind is the mean of its animals' values, and of the
    difference the mean of each animal's SWR value less its No SWR value, as
    ``summarize_estimands`` forms them; its interval is -0.1 to +0.15 about
    it."""
    units, over = [], {}
    for e, (estimand, scale, model) in enumerate(estimands):
        by_kind = {}
        for k, kind in enumerate(KINDS):
            by_kind[kind] = 0.05 * (e + 1) * (np.arange(len(ANIMALS)) + 1) * (k + 1)
            by_kind[kind] -= 0.1 * k
            for i, animal in enumerate(ANIMALS):
                for fit_by, settings, shift in (
                    ("animal", SETTINGS, 0.0),
                    ("day", DAY_SETTINGS, 2.0),
                ):
                    units.append(
                        {
                            "animal": animal,
                            "fit_by": fit_by,
                            "settings": settings,
                            "kind": kind,
                            "model": model,
                            "estimand_id": estimand,
                            "scale": scale,
                            "estimate": by_kind[kind][i] + shift,
                            "se": 0.02,
                        }
                    )
        means = {
            "SWR": by_kind["SWR"].mean(),
            "No SWR": by_kind["No SWR"].mean(),
            "SWR minus No SWR": (by_kind["SWR"] - by_kind["No SWR"]).mean(),
        }
        for tested, mean in means.items():
            over.setdefault(model, []).append(
                {
                    "estimand_id": estimand,
                    "scale": scale,
                    "tested": tested,
                    "estimate": mean,
                    "low": mean - 0.1,
                    "high": mean + 0.15,
                    "n_animals": len(ANIMALS),
                }
            )
    tables = {"values": pd.DataFrame(units)}
    for model, rows in over.items():
        tables[f"values__over_animals__animal__{model}"] = pd.DataFrame(rows)
    return tables


def _plain_rates() -> pd.DataFrame:
    """Events of each kind by unit: animal ``i`` has ``100 (i + 1)`` SWR and
    ``10 (i + 1)`` No SWR events (600 and 60 in all); the day units count
    the same events again."""
    rows = [
        {"animal": animal, "fit_by": fit_by, "kind": kind, "events": n * (i + 1)}
        for i, animal in enumerate(ANIMALS)
        for fit_by in ("animal", "day")
        for kind, n in (("SWR", 100), ("No SWR", 10))
    ]
    return pd.DataFrame(rows)


def _drops(points: np.ndarray) -> pd.DataFrame:
    """Animal ``i``'s centered drop of kind ``k`` is ``-(i + 1)(k + 1) x``
    (``x`` the point); the uncentered drops and a day unit are far off."""
    rows = []
    for k, kind in enumerate(("SWR", "No SWR")):
        for i, animal in enumerate(ANIMALS):
            for fit_by in ("animal", "day"):
                for centered in (True, False):
                    rows.append(
                        pd.DataFrame(
                            {
                                "animal": animal,
                                "fit_by": fit_by,
                                "kind": kind,
                                "centered": centered,
                                "point": points,
                                "log_rate_drop": -(i + 1) * (k + 1) * points
                                + 4.0 * (fit_by == "day" or not centered),
                            }
                        )
                    )
    return pd.concat(rows, ignore_index=True)


#: The reward effect's grid: the arrival clock's points (the model's,
#: ``series_form.clock_cells``: 48 since the basis runs to 60 s, 40 before),
#: with the counts ``mark_support`` reads.
N_ARRIVAL_POINTS = sf.CLOCK_GRID_POINTS[sf.ARRIVAL]

#: The arrival grid's points (by index) where each kind's reward effect has
#: events of that kind in both reward states in every animal, by the event
#: counts :func:`_reward_event_counts` makes.
SUPPORTED_POINTS = {
    "SWR": (3, 4, 6, 7, *range(8, N_ARRIVAL_POINTS)),
    "No SWR": (1, 2, 3, 4, 5, 6, *range(8, N_ARRIVAL_POINTS)),
}

#: Animal ``i``'s at-risk seconds of every state at every point, but
#: :data:`SHORT_OMISSION_S` for a1's omissions at points 0 and 1.
AT_RISK_S = (100.0, 110.0, 120.0)
SHORT_OMISSION_S = 10.0

_COUNT_PREFIXES = {"SWR": "swr_events", "No SWR": "no_swr_events"}
_STATES = ("omission", "rewarded_before_pump", "rewarded_after_pump")


def _reward_event_counts(table: pd.DataFrame, point: str) -> pd.DataFrame:
    """Add the event counts of each reward state to the kind model's rows of
    the reward effect curves, NaN on the other rows (as the real table).

    Every cell holds 2 events, but: a1 has no rewarded SWR event at points 0
    to 2; a2 has no unrewarded SWR event at point 5; a3 has no omission SWR
    event at point 6 but one before the pump, which counts as unrewarded (the
    model's ``rew`` 0); no animal has an unrewarded No SWR event at point 0;
    a3 has no rewarded No SWR event at point 7. So SWR is supported at
    points 3, 4, 6 and 7 and No SWR at 1 to 6, and both from point 8 on
    (:data:`SUPPORTED_POINTS`).

    The at-risk seconds of each state are on the SWR and No SWR rows, the
    same on both, NaN on the kind model's: animal ``i`` has
    ``AT_RISK_S[i]`` at every point and state, but a1 has
    :data:`SHORT_OMISSION_S` of omission at points 0 and 1.
    """
    points = np.sort(table[point].unique())
    index = np.searchsorted(points, table[point])
    rows = table["kind"] == "SWR given an event"
    seconds = table["animal"].map(dict(zip(ANIMALS, AT_RISK_S, strict=True)))
    for state in _STATES:
        table[f"at_risk_s_{state}"] = np.where(rows, np.nan, seconds)
    table.loc[~rows & (table["animal"] == "a1") & (index < 2), "at_risk_s_omission"] = (
        SHORT_OMISSION_S
    )
    for prefix in _COUNT_PREFIXES.values():
        for state in _STATES:
            table[f"{prefix}_{state}"] = np.where(rows, 2.0, np.nan)
    for animal, at, column, value in [
        *[("a1", j, "swr_events_rewarded_after_pump", 0.0) for j in (0, 1, 2)],
        ("a2", 5, "swr_events_omission", 0.0),
        ("a2", 5, "swr_events_rewarded_before_pump", 0.0),
        ("a3", 6, "swr_events_omission", 0.0),
        ("a3", 6, "swr_events_rewarded_before_pump", 1.0),
        *[(a, 0, "no_swr_events_omission", 0.0) for a in ANIMALS],
        *[(a, 0, "no_swr_events_rewarded_before_pump", 0.0) for a in ANIMALS],
        ("a3", 7, "no_swr_events_rewarded_after_pump", 0.0),
    ]:
        table.loc[rows & (table["animal"] == animal) & (index == at), column] = value
    return table


def _observed_rates() -> pd.DataFrame:
    """The ``rates`` stage's observed rates (``plain_rates.observed_rates``
    on both clocks, ``fit_by`` animal), made up: every animal has at-risk
    time in every cell of every state, but a1 has none of omission in the
    first two arrival cells; a rate rises along the arrival clock, rewarded
    twice unrewarded, SWR above No SWR, animal ``i`` shifted by ``i``."""
    from continuum_swr_replay.analysis.replay_models import observed_cells
    from continuum_swr_replay.analysis.replay_models import series_form as sf
    from continuum_swr_replay.analysis.replay_models.rate import plain_rates as pr

    rows = []
    for axis, clock in observed_cells.AXES.items():
        points, edges = sf.observed_cells(clock)
        for i, animal in enumerate(ANIMALS):
            for kind, scale in (("No SWR", 1.0), ("SWR", 2.0)):
                for state, factor in (
                    ("rewarded", 2.0),
                    ("unrewarded", 1.0),
                    ("rewarded before the pump", 1.0),
                    (pr.ALL_VISITS, 1.5),
                ):
                    for cell, point in enumerate(points):
                        at_risk = 50.0
                        if (animal, state, axis) == ("a1", "unrewarded", "arrival"):
                            at_risk = 0.0 if cell < 2 else at_risk
                        open_ended = not np.isfinite(edges[cell + 1])
                        why = (
                            observed_cells.OPEN_ENDED_CELL
                            if open_ended
                            else (
                                ""
                                if at_risk > 0
                                else observed_cells.NO_AT_RISK_TIME_IN_CELL
                            )
                        )
                        rate = (
                            scale * factor * (0.05 + 0.01 * cell) * (1 + 0.1 * i)
                            if why == ""
                            else np.nan
                        )
                        rows.append(
                            {
                                "animal": animal,
                                "kind": kind,
                                "axis": axis,
                                "state": state,
                                "cell": cell,
                                "point": point,
                                "cell_start_s": edges[cell],
                                "cell_end_s": edges[cell + 1],
                                "at_risk_s": at_risk,
                                "visits": 5,
                                "events": 0.0 if why else rate * at_risk,
                                "rate": rate,
                                "why_no_rate": why,
                            }
                        )
    return pd.DataFrame(rows).assign(fit_by="animal")


def _observed_count_rates() -> pd.DataFrame:
    """The ``rates`` stage's observed rates by the visits since and until a
    patch switch (``plain_rates.observed_count_rates``, ``fit_by`` animal),
    made up: counts 0 to 30, animal ``i`` with counts to ``30 - 5 i``; the
    rate falls with the count since the switch, SWR above No SWR."""
    from continuum_swr_replay.analysis.replay_models.rate import plain_rates as pr

    rows = []
    for count in pr.PATCH_COUNTS:
        for i, animal in enumerate(ANIMALS):
            for kind, scale in (("No SWR", 1.0), ("SWR", 2.0)):
                for n in range(0, 31 - 5 * i):
                    rate = scale * (0.3 - 0.005 * n) * (1 + 0.1 * i)
                    rows.append(
                        {
                            "animal": animal, "kind": kind, "count": count,
                            "n": float(n), "at_risk_s": 40.0, "visits": 8,
                            "events": rate * 40.0, "rate": rate, "why_no_rate": "",
                        }
                    )  # fmt: skip
    return pd.DataFrame(rows).assign(fit_by="animal")


def _raster_tables() -> dict[str, pd.DataFrame]:
    """The event rasters' tables (``event_rasters.visit_events`` of made-up
    rows, two sessions of each animal; and ``pool_density`` on both
    clocks): rewarded visits of 2 to 9 s with starts from 1.5 s, unrewarded
    visits of 0.5 to 3 s with a start at 0.3 s."""
    from continuum_swr_replay.analysis.replay_models.rate import event_rasters as er
    from continuum_swr_replay.analysis.replay_models.rate import models as rate_models

    rng = np.random.default_rng(0)
    visits, events = [], []
    for kind in ("SWR", "No SWR"):
        cohort = {}
        for animal in ANIMALS:
            for day in ("20200101", "20200102"):
                rows = []
                for v in range(12):
                    rewarded = v % 2 == 0
                    length = (
                        2 + 7 * rng.random() if rewarded else 0.5 + 2.5 * rng.random()
                    )
                    for t in np.arange(0, length, 0.25):
                        rew = int(rewarded and t >= 0.2)
                        starts = int(
                            (rewarded and t >= 1.5 and rng.random() < 0.15)
                            or (not rewarded and abs(t - 0.25) < 1e-9)
                        )
                        rows.append((v, t, length - t, rew, int(rewarded), starts))
                columns = [
                    rate_models.UNIT, rate_models.ARRIVAL, rate_models.LEAVING, rate_models.REWARD, rate_models.VISIT_REWARDED,
                    rate_models.RESPONSE,
                ]  # fmt: skip
                cohort[(animal, day, "02_r1")] = rate_models.CohortRows(
                    kind, pd.DataFrame(rows, columns=columns), {}
                )
        v, e = er.visit_events(cohort)
        visits.append(v)
        events.append(e)
    visits = pd.concat(visits, ignore_index=True).assign(fit_by="animal")
    events = pd.concat(events, ignore_index=True).assign(fit_by="animal")
    unique = visits.drop_duplicates(["animal", "session_date", "epoch", "visit"])
    return {
        "raster_visits": visits,
        "raster_events": events,
        **{
            f"raster_density__{clock}": er.pool_density(unique, events, clock, n_rows=8)
            for clock in er.CLOCKS
        },
    }


def summary_tables() -> dict[str, pd.DataFrame]:
    """Every summary table that Figure 4 and its supplement read."""
    from continuum_swr_replay.analysis.replay_models import series_form as sf
    from continuum_swr_replay.analysis.replay_models.rate import models as rate_models
    from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
        summarize_observed_count_rates,
        summarize_observed_rates,
    )

    def kinds(model: str = "joint", **identity) -> list[dict]:
        groups = [
            {"kind": kind, "model": model, **identity} for kind in ("SWR", "No SWR")
        ]
        return groups + [{"kind": "SWR", "model": OTHER_MODEL, **identity}]

    arrival = np.geomspace(0.1, 20, 8)
    leaving = np.geomspace(0.01, 3, 8)
    lag_s = np.geomspace(0.004, 5, 8)
    tables = {
        **_curve_tables(
            "clock_curves",
            "point",
            arrival,
            kinds(term=rate_models.ARRIVAL_TERM),
        ),
        **_curve_tables("lag_curves", "lag", np.arange(1, 11), kinds()),
        **_curve_tables("drift_curves", "point", np.linspace(0, 200, 6), kinds()),
        **_curve_tables(
            "history_curves",
            "lag_s",
            lag_s,
            kinds(past_kind="same")
            + kinds(past_kind="other")
            + [
                {"kind": "SWR given an event", "model": "joint", "past_kind": past}
                for past in ("SWR", "No SWR")
            ],
        ),
        **_curve_tables(
            "reward_effect_curves",
            "time_since_arrival_s",
            sf.clock_cells(rate_models.ARRIVAL, rate_models.VisitRateSettings())[0],
            kinds() + [{"kind": "SWR given an event", "model": "joint"}],
        ),
        **_curve_tables(
            "count_effect_curves_trials_since_block_change",
            "trials_since_block_change",
            np.arange(0, 65, 8.0),
            kinds(),
        ),
        **_curve_tables(
            "count_effect_curves_visits_since_patch_entry",
            "visits_since_patch_entry",
            np.arange(0, 65, 8.0),
            kinds(),
        ),
        **_values(
            [
                (rate_models.VALUE, "per_visit_sd", "Q-value"),
                (rate_models.UNCERTAINTY, "per_visit_sd", "joint"),
                ("rew_at_event_times", "per_raw_unit", "joint"),
                *[(f"well_level_{w}", "per_raw_unit", "joint") for w in range(6)],
                # the joint model with the uncertainty slope (rate.models.VARIANTS)
                (rate_models.UNCERTAINTY, "per_visit_sd", "joint:unc"),
                # the joint model with the step on the first visit after a
                # patch switch (Figure 4e)
                (
                    rate_models.FIRST_VISIT,
                    "per_raw_unit",
                    rate_models.FIRST_VISIT_MODEL,
                ),
            ]
        ),
        "event_rule_drop": _drops(leaving),
        "plain_rates": _plain_rates(),
        "observed_rates": _observed_rates(),
        "observed_count_rates": _observed_count_rates(),
    }
    tables["observed_rates__over_animals__animal"] = summarize_observed_rates(
        tables["observed_rates"]
    )
    tables["observed_count_rates__over_animals__animal"] = (
        summarize_observed_count_rates(tables["observed_count_rates"])
    )
    tables |= _raster_tables()
    _reward_event_counts(tables["reward_effect_curves"], "time_since_arrival_s")
    # The leaving clock's curves, in the same table as the arrival clock's.
    leaving_tables = _curve_tables(
        "clock_curves", "point", leaving, kinds(term=rate_models.LEAVING_TERM)
    )
    for name, table in leaving_tables.items():
        tables[name] = pd.concat([tables[name], table], ignore_index=True)
    # Every table of a run read whole: not partial, every planned animal read;
    # every summary over the animals with a value from each unit.
    for name, table in tables.items():
        table["partial"] = False
        table["animals_planned"] = table["animals_read"] = ",".join(ANIMALS)
        if "__over_animals__" in name:
            table["n_units_without_value"] = 0
    return tables


def write_run(run_dir: Path, tables: dict[str, pd.DataFrame]) -> Path:
    """Write ``tables`` as a run's summaries, each with a provenance sidecar
    that records a ``git_hash``; return the run folder."""
    folder = run_dir / "summaries"
    folder.mkdir(parents=True)
    for name, table in tables.items():
        table.to_parquet(folder / f"{name}.parquet")
        (folder / f"{name}.provenance.json").write_text(
            json.dumps({"git_hash": f"commit-of-{name}"})
        )
    return run_dir


# --- What a drawn panel holds ---------------------------------------------------


def artist(ax, gid: str):
    """The one line or band of ``ax`` with ``gid``."""
    (found,) = [a for a in [*ax.lines, *ax.collections] if a.get_gid() == gid]
    return found


def assert_curve(ax, tables, name, point, kind, model="joint", **where) -> None:
    """``ax`` draws ``kind``'s curve of the table ``name``: each animal fit's
    line at ``exp(estimate)``, the band from ``exp(low)`` to ``exp(high)``
    and the summary's line at ``exp(estimate)``, at the tables' points. Each
    animal has one line (``artist``), so no day fit or other model is drawn
    beside it."""
    units = tables[name]
    keep = (
        (units["kind"] == kind)
        & (units["model"] == model)
        & (units["fit_by"] == "animal")
    )
    for column, value in where.items():
        keep &= units[column] == value
    for animal in ANIMALS:
        rows = units[keep & (units["animal"] == animal)].sort_values(point)
        line = artist(ax, f"{kind}|{animal}")
        np.testing.assert_allclose(line.get_xdata(), rows[point])
        np.testing.assert_allclose(line.get_ydata(), np.exp(rows["estimate"]))
    over = tables[f"{name}__over_animals__animal"]
    keep = (over["kind"] == kind) & (over["model"] == model)
    for column, value in where.items():
        keep &= over[column] == value
    rows = over[keep].sort_values(point)
    line = artist(ax, f"{kind}|over animals")
    np.testing.assert_allclose(line.get_xdata(), rows[point])
    np.testing.assert_allclose(line.get_ydata(), np.exp(rows["estimate"]))
    vertices = artist(ax, f"{kind}|band").get_paths()[0].vertices
    for x, low, high in zip(
        rows[point], np.exp(rows["low"]), np.exp(rows["high"]), strict=True
    ):
        for y in (low, high):
            assert np.isclose(vertices, [x, y]).all(axis=1).any(), (kind, x, y)


def errorbar(ax, gid: str) -> tuple[float, float, float]:
    """The point of the error bar ``gid`` of ``ax`` and its bar's ends:
    ``(y, low, high)``."""
    (container,) = [c for c in ax.containers if c.lines[0].get_gid() == gid]
    y = float(np.asarray(container.lines[0].get_ydata(), dtype=float)[0])
    ((_, low), (_, high)) = container.lines[2][0].get_segments()[0]
    return y, float(low), float(high)


def dots(ax, gid: str) -> np.ndarray:
    """The y of the dots ``gid`` of ``ax``."""
    (collection,) = [c for c in ax.collections if c.get_gid() == gid]
    return np.asarray(collection.get_offsets(), dtype=float)[:, 1]


def assert_values(ax, tables, estimand, scale, model) -> None:
    """``ax`` draws, for No SWR, SWR and their difference, a dot per animal at
    ``exp`` of its value (of the difference, its SWR value less its No SWR
    value) and the summary at ``exp(estimate)`` from ``exp(low)`` to
    ``exp(high)``; and the summary is the mean of the dots on the log scale,
    so the dots and the summary are one estimand."""
    values = tables["values"]
    over = tables[f"values__over_animals__animal__{model}"]

    def animals(kind):
        rows = values[
            (values["kind"] == kind)
            & (values["model"] == model)
            & (values["fit_by"] == "animal")
            & (values["estimand_id"] == estimand)
            & (values["scale"] == scale)
        ]
        return rows.set_index("animal")["estimate"].sort_index().to_numpy()

    expected = {
        "No SWR": animals("No SWR"),
        "SWR": animals("SWR"),
        "SWR minus No SWR": animals("SWR") - animals("No SWR"),
    }
    for tested, logs in expected.items():
        drawn = dots(ax, f"{tested}|animals")
        np.testing.assert_allclose(np.sort(drawn), np.sort(np.exp(logs)))
        (row,) = over[
            (over["estimand_id"] == estimand)
            & (over["scale"] == scale)
            & (over["tested"] == tested)
        ].itertuples()
        y, low, high = errorbar(ax, f"{tested}|over animals")
        np.testing.assert_allclose(
            [y, low, high], np.exp([row.estimate, row.low, row.high])
        )
        np.testing.assert_allclose(np.log(drawn).mean(), np.log(y), atol=1e-12)


def assert_support(ax, tables, point: str = "time_since_arrival_s") -> None:
    """``ax`` marks, for each kind, the points of :data:`SUPPORTED_POINTS`
    within the axis' x limits and no other: each grid point there lies inside
    a mark of the kind (a line with ``gid`` ``"<kind>|support"``, from its
    first x to its last) exactly when it is supported (the marks are cut at
    the axis' limits)."""
    points = np.sort(tables["reward_effect_curves"][point].unique())
    left, right = sorted(ax.get_xlim())
    for kind, supported in SUPPORTED_POINTS.items():
        spans = [
            (min(line.get_xdata()), max(line.get_xdata()))
            for line in ax.lines
            if line.get_gid() == f"{kind}|support"
        ]
        assert spans, kind
        marked = [
            j
            for j, x in enumerate(points)
            if any(low <= x <= high for low, high in spans)
        ]
        within = [j for j in supported if left <= points[j] <= right]
        assert marked == within, (kind, marked)
        assert all(left <= x <= right for span in spans for x in span), kind


def assert_wells(ax, tables, model: str = "joint") -> None:
    """``ax`` draws one line per animal and kind (``"<kind>|<animal>"``)
    with a point per well at ``exp`` of its level, in well order."""
    values = tables["values"]
    for kind in ("No SWR", "SWR"):
        for animal in ANIMALS:
            rows = values[
                (values["kind"] == kind)
                & (values["model"] == model)
                & (values["fit_by"] == "animal")
                & (values["animal"] == animal)
                & (values["scale"] == "per_raw_unit")
                & values["estimand_id"].str.startswith("well_level_")
            ]
            levels = rows.set_index("estimand_id")["estimate"]
            expected = [levels[f"well_level_{w}"] for w in range(6)]
            line = artist(ax, f"{kind}|{animal}")
            np.testing.assert_allclose(line.get_ydata(), np.exp(expected))
            x = np.asarray(line.get_xdata())
            np.testing.assert_allclose(x - x[0], np.arange(6))
    assert {line.get_gid().split("|")[0] for line in ax.lines if line.get_gid()} == {
        "No SWR",
        "SWR",
    }


# --- A made-up held-out stage ------------------------------------------------------

#: The plan of a made-up run (its ``run.json``): what defines its fits.
RUN_PLAN = {
    "sessions": {a: [[a, "20200101", "02_r1"]] for a in ANIMALS},
    "kinds": ["swr", "no_swr", "kind"],
    "models": ["B0", "B1", "joint"],
    "settings": {"weak_prior_sd": 2.0},
    "fit_bys": ["animal", "day"],
    "response": "real",
    "inputs": {"event_table": {"sha256": "abc", "hashed_at": "then"}},
    "n_draws": 0,
    "seed": 0,
}

HELDOUT_SETTINGS = "folds5_block5_held_modelsx"
"""The settings folder of the made-up held-out stage."""


def heldout_scores() -> pd.DataFrame:
    """Held-out scores of every compared model (``rate.comparison``)
    at the animal unit, in the columns ``heldout_scores`` writes: one session,
    5 folds of 10 held-out events each. A model with ``n`` terms has the
    log likelihood ``-100 + 0.01 n (i + 1) (k + 1)`` in each fold, for animal
    ``i`` and kind ``k`` (No SWR 0, SWR 1), so every gain of a nested pair is
    positive and differs by animal and kind. Every unit also has a day
    fit, which the figure must not draw."""
    from continuum_swr_replay.analysis.replay_models.rate import (
        comparison as rsc,
    )

    rows = []
    for spec in rsc.compared_models():
        for k, kind in enumerate(("No SWR", "SWR")):
            for i, animal in enumerate(ANIMALS):
                for fit_by, unit in (
                    ("animal", animal),
                    ("day", f"{animal}/20200101"),
                ):
                    for fold in range(5):
                        rows.append(
                            {
                                "fit_by": fit_by,
                                "kind": kind,
                                "unit": unit,
                                "animal": animal,
                                "session_date": "20200101",
                                "epoch": "02_r1",
                                "fold": fold,
                                "model": spec.name,
                                "model_terms": json.dumps(list(spec.terms)),
                                "n_folds": 5,
                                "block_visits": 5,
                                "penalties": "held",
                                "terms_left_out": "{}",
                                "scored": True,
                                "reason": "",
                                "log_likelihood": -100
                                + 0.01 * len(spec.terms) * (i + 1) * (k + 1),
                                "n_bins": 50,
                                "n_events": 10.0,
                                "at_risk_s": 20.0,
                                "n_visits": 5,
                                "n_bins_not_common": 0,
                                "n_train_bins_not_common": 0,
                            }
                        )
    scores = pd.DataFrame(rows)
    scores["partial"] = False
    scores["animals_planned"] = scores["animals_read"] = ",".join(ANIMALS)
    return scores


def write_plan(run_dir: Path, plan: dict | None = None) -> Path:
    """Write a run's ``run.json`` (:data:`RUN_PLAN` by default)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run.json").write_text(json.dumps(plan or RUN_PLAN))
    return run_dir


def write_heldout(run_dir: Path, scores: pd.DataFrame) -> Path:
    """Write ``scores`` as the held-out stage :data:`HELDOUT_SETTINGS` of the
    run ``run_dir``, with a provenance sidecar; return the settings folder."""
    folder = run_dir / "heldout" / HELDOUT_SETTINGS
    (folder / "summary").mkdir(parents=True)
    scores.to_parquet(folder / "summary" / "scores.parquet")
    (folder / "summary" / "scores.provenance.json").write_text(
        json.dumps({"git_hash": "commit-of-scores"})
    )
    return folder
