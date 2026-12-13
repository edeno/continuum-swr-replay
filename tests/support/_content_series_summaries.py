"""Small made-up summary tables of a content series run, in the columns
Figure 5 and the second page of its supplement read
(``visualization/content_series_panels.py``, ``series_figure_standards.py``), for
their tests. No real data.

The curve and value tables are made as Figure 4's tests make theirs
(``_rate_series_summaries``); the ``rates`` stage's tables are made per
animal and read over the animals by the stage's own summaries
(``plain_shares.summarize_observed_shares``,
``content_weighted_rates.summarize_content_weighted_rates``), so a drawn mean
is a row those functions made.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models import content_cohort, observed_cells
from continuum_swr_replay.analysis.replay_models import series_form as sf
from continuum_swr_replay.analysis.replay_models.content import (
    checks,
)
from continuum_swr_replay.analysis.replay_models.content import (
    content_weighted_rates as cwr,
)
from continuum_swr_replay.analysis.replay_models.content import design as content_design
from continuum_swr_replay.analysis.replay_models.content import models as content_models
from continuum_swr_replay.analysis.replay_models.content import plain_shares as ps
from continuum_swr_replay.analysis.replay_models.declared_tests import DIFFERENCE
from tests.support._rate_series_summaries import (
    ANIMALS,
    SETTINGS,
    _curve_tables,
    _values,
)

KINDS = ("No SWR", "SWR")
#: Each kind's events in its animal fits of ``joint``, summed (the legend).
EVENTS = {"No SWR": 60, "SWR": 600}


def _units() -> pd.DataFrame:
    rows = []
    for kind in KINDS:
        for i, animal in enumerate(ANIMALS):
            for model, fit_by in (
                ("joint", "animal"),
                ("joint", "day"),
                ("C1", "animal"),
            ):
                rows.append(
                    {
                        "animal": animal,
                        "kind": kind,
                        "model": model,
                        "fit_by": fit_by,
                        "settings": SETTINGS,
                        # the animals' events sum to EVENTS[kind]
                        "n_events": EVENTS[kind] * (i + 1) / 6,
                    }
                )
    return pd.DataFrame(rows)


#: The animal, state and cell (in cells of 1 s) with no share in
#: ``observed_shares_by_second``: a gap in that animal's line.
GAP = ("a1", "unrewarded", 2)


#: Each class's arms in the made-up shares (the per-arm share is the share
#: over them): the four well arms of the other patches, so that a panel
#: that reads the summed share in place of the per-arm one shows.
ARMS = {c: 4.0 if c == "far_well" else 1.0 for c in ps.ARM_CLASSES}
ARMS["far_trunk"] = 2.0


def _observed_shares(axes=(*ps.AXES, ps.LENGTH), width=None) -> pd.DataFrame:
    """Each animal's observed shares: animal ``i``'s share on class ``c`` in
    cell ``j`` is ``0.02 (c + 1) + 0.01 i + 0.01 j``, its share per arm that
    over :data:`ARMS`; every cell of every axis has 30 events with every
    class but the first cell (5 events). With ``width`` (cells of that
    width), :data:`GAP` has no event."""
    rows = []
    for axis in axes:
        points, edges, labels = ps.share_cells(axis, width)
        for kind in KINDS:
            for state in ps.STATES:
                for i, animal in enumerate(ANIMALS):
                    for j, label in enumerate(labels):
                        n = 5 if j == 0 else 30
                        if width is not None and (animal, state, j) == GAP:
                            n = 0
                        rows.append(
                            {
                                "animal": animal, "kind": kind, "state": state,
                                "axis": axis, "cell": label, "point": points[j],
                                "cell_start_s": edges[j], "cell_end_s": edges[j + 1],
                                "events": n, "visits": n,
                                **{
                                    f"share_{c}": 0.02 * (k + 1) + 0.01 * (i + j)
                                    if n >= ps.MIN_EVENTS else np.nan
                                    for k, c in enumerate(ps.ARM_CLASSES)
                                },
                                **{
                                    f"share_per_arm_{c}":
                                    (0.02 * (k + 1) + 0.01 * (i + j)) / ARMS[c]
                                    if n >= ps.MIN_EVENTS else np.nan
                                    for k, c in enumerate(ps.ARM_CLASSES)
                                },
                                **{
                                    f"arms_{c}": ARMS[c] if n >= ps.MIN_EVENTS
                                    else np.nan
                                    for c in ps.ARM_CLASSES
                                },
                                **{f"events_with_{c}": n for c in ps.ARM_CLASSES},
                                **{f"events_without_{c}": 0 for c in ps.ARM_CLASSES},
                                "why_no_value": "" if n >= ps.MIN_EVENTS else "few",
                                "events_without_clock": 0,
                            }
                        )  # fmt: skip
    return pd.DataFrame(rows).assign(fit_by="animal")


def _previous_ratio() -> pd.DataFrame:
    """The previous-arm ratio of each animal: ``0.3 + 0.1 j`` in cell ``j``
    of 1 s, times ``1 + 0.1 i`` for animal ``i``, SWR at half; a1's first SWR
    cell 0.01 (below the panel's floor); the open cell has no ratio."""
    points, edges, labels = ps.share_cells("arrival", ps.PREVIOUS_RATIO_CELL_S)
    rows = []
    for kind, scale in (("No SWR", 1.0), ("SWR", 0.5)):
        for i, animal in enumerate(ANIMALS):
            for j, label in enumerate(labels):
                ratio = scale * (0.3 + 0.1 * j) * (1 + 0.1 * i)
                if (kind, animal, j) == ("SWR", "a1", 0):
                    ratio = 0.01
                open_cell = not np.isfinite(points[j])
                rows.append(
                    {
                        "animal": animal, "kind": kind, "cell": label,
                        "point": points[j], "cell_start_s": edges[j],
                        "cell_end_s": edges[j + 1], "events": 20,
                        "share_previous": 0.1, "share_other_per_arm": 0.1 / ratio,
                        "ratio": np.nan if open_cell else ratio,
                        "why_no_value": "open" if open_cell else "",
                    }
                )  # fmt: skip
    return pd.DataFrame(rows).assign(fit_by="animal")


def _successive() -> pd.DataFrame:
    """The successive overlap of each animal: No SWR above chance (0.05 less
    0.01 per cell), SWR below (-0.03), animal ``i`` shifted by 0.005 i."""
    points, edges = sf.even_cells(*checks.SUCCESSIVE_CELLS)
    rows = []
    for kind in ("No SWR", "SWR"):
        for i, animal in enumerate(ANIMALS):
            for c, point in enumerate(points):
                difference = (
                    0.05 - 0.01 * c if kind == "No SWR" else -0.03
                ) + 0.005 * i
                rows.append(
                    {
                        "animal": animal, "kind": kind, "cell": c, "point": point,
                        "cell_start_s": edges[c], "cell_end_s": edges[c + 1],
                        "n_pairs": 30, "n_visits": 10, "overlap": 0.2 + difference,
                        "reference": 0.2, "n_reference_pairs": 400,
                        "difference": difference,
                    }
                )  # fmt: skip
    return pd.DataFrame(rows).assign(fit_by="animal")


def _content_rates() -> pd.DataFrame:
    """Each animal's content-weighted rates on both clocks: in cell ``j``,
    animal ``i`` has ``j + 1`` events per at-risk second, split as 0.3 on the
    current arm and 0.7 elsewhere, the classes' shares of the rest even; the
    last, open-ended cell has no rate."""
    rows = []
    others = [c for c in ps.ARM_CLASSES if c != "current"]
    shares = {
        "two_way": {"current": 0.3, "remote": 0.7},
        "classes": {"current": 0.3, **{c: 0.7 / len(others) for c in others}},
    }
    for axis in observed_cells.AXES:
        points, edges = observed_cells.axis_cells(axis)
        for kind in KINDS:
            for state in ("rewarded", "unrewarded", "rewarded before the pump"):
                for i, animal in enumerate(ANIMALS):
                    for j, point in enumerate(points):
                        open_ended = j == len(points) - 1
                        event_rate = np.nan if open_ended else (j + 1) * (1 + 0.1 * i)
                        for grouping, split in shares.items():
                            for content, share in split.items():
                                rows.append(
                                    {
                                        "animal": animal, "kind": kind, "axis": axis,
                                        "state": state, "cell": j, "point": point,
                                        "cell_start_s": edges[j],
                                        "cell_end_s": edges[j + 1],
                                        "grouping": grouping, "content": content,
                                        "at_risk_s": 10.0, "visits": 3,
                                        "events": 10.0 * (j + 1),
                                        "content_events": 10.0 * (j + 1) * share,
                                        "event_rate": event_rate,
                                        "rate": share * event_rate,
                                        "why_no_rate": "open" if open_ended else "",
                                    }
                                )  # fmt: skip
    return pd.DataFrame(rows).assign(fit_by="animal")


def _recency() -> pd.DataFrame:
    """Each animal's share on a visited other well arm by the trials since
    its last visit: animal ``i`` has ``0.05 + 0.01 (i + j)`` in cell ``j``,
    with 30 rows, but 5 in the first cell (no value)."""
    points, edges = ps.recency_cells()
    rows = []
    for kind in KINDS:
        for i, animal in enumerate(ANIMALS):
            for j, point in enumerate(points):
                n = 5 if j == 0 else 30
                rows.append(
                    {
                        "animal": animal, "kind": kind,
                        "axis": "trials_since_last_visit", "cell": j,
                        "point": point, "cell_start": edges[j],
                        "cell_end": edges[j + 1], "rows": n, "events": n,
                        "visits": n,
                        "share": 0.05 + 0.01 * (i + j) if n >= 20 else np.nan,
                        "why_no_value": "" if n >= 20 else "few",
                        "rows_never_visited": 0,
                    }
                )  # fmt: skip
    return pd.DataFrame(rows).assign(fit_by="animal")


def _count_shares() -> pd.DataFrame:
    """Each animal's observed shares by the visits around a patch switch
    (``plain_shares.observed_count_shares``): animal ``i``'s share on class
    ``c`` at count ``n`` is ``0.02 (c + 1) + 0.01 i + 0.005 n``, with 30
    events at every value from 0 to 30 of each count."""
    rows = []
    for count in ps.PATCH_COUNTS:
        for kind in KINDS:
            for i, animal in enumerate(ANIMALS):
                for n in range(31):
                    rows.append(
                        {
                            "animal": animal, "kind": kind, "count": count,
                            "n": float(n), "events": 30, "visits": 10,
                            **{
                                f"share_{c}": 0.02 * (k + 1) + 0.01 * i + 0.005 * n
                                for k, c in enumerate(ps.ARM_CLASSES)
                            },
                            **{f"events_with_{c}": 30 for c in ps.ARM_CLASSES},
                            **{f"events_without_{c}": 0 for c in ps.ARM_CLASSES},
                            "why_no_value": "", "events_count_not_applied": 4,
                        }
                    )  # fmt: skip
    return pd.DataFrame(rows).assign(fit_by="animal")


#: The made-up model's fitted share: the observed share times this factor.
FITTED_FACTOR = 0.8


def _fitted(name: str, shares: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """A made-up fitted-shares table of the observed one's form (the ``read``
    stage's ``fitted_shares``): each share column times :data:`FITTED_FACTOR`,
    and its summary over the animals."""
    columns = [c for c in shares if c.startswith("share_")]
    fitted = shares.assign(**{c: shares[c] * FITTED_FACTOR for c in columns})
    return {
        name: fitted,
        f"{name}__over_animals__animal": ps.summarize_observed_shares(fitted),
    }


def _fitted_recency(recency: pd.DataFrame) -> pd.DataFrame:
    """A made-up ``fitted_recency_shares`` of the observed recency shares'
    form: the share times :data:`FITTED_FACTOR`."""
    return recency.assign(share=recency["share"] * FITTED_FACTOR)


#: The place the panels draw of each curve table that is by place, and the
#: other place each table holds too (its curves differ: a panel that reads
#: every place, or the wrong one, shows). The models by place label each curve
#: by its place (``content_cohort.PLACES``; the lead, 2026-12-11).
DRAWN_PLACES = {
    "clock_curves": ("current", "near_well"),
    "place_clock_curves": ("current", "near_well"),
    "reward_effect_curves": ("current", "near_trunk"),
    "drift_curves": ("current", "far_trunk"),
    "count_effect_curves_trials_since_block_change": ("current", "near_well"),
    "count_effect_curves_visits_since_patch_entry": (
        content_cohort.LEFT_PATCH,
        "current",
    ),
}


def summary_tables() -> dict[str, pd.DataFrame]:
    """Every summary table Figure 5 and the second page of S5 read (the
    ``rates`` stage's among them), each of a run read whole."""

    def kinds(model: str = "joint", **identity) -> list[dict]:
        groups = [{"kind": kind, "model": model, **identity} for kind in KINDS]
        return groups + [{"kind": "SWR", "model": "C1", **identity}]

    def by_place(name: str, point: str, grid: np.ndarray, **identity) -> dict:
        """A curve table of both places of :data:`DRAWN_PLACES`, the drawn
        one's curves first (as the table of one place had them)."""
        return _curve_tables(
            name,
            point,
            grid,
            [
                group
                for place in DRAWN_PLACES[name]
                for group in kinds(place=place, **identity)
            ],
        )

    def by_clock(name: str) -> dict:
        """A curve table of both visit clocks, each named in ``axis``."""
        tables = by_place(name, "point", arrival, axis=content_cohort.ARRIVAL)
        for table_name, table in by_place(
            name, "point", leaving, axis=content_cohort.LEAVING
        ).items():
            tables[table_name] = pd.concat(
                [tables[table_name], table], ignore_index=True
            )
        return tables

    arrival = np.geomspace(0.1, 20, 8)
    leaving = np.geomspace(0.01, 3, 8)
    shares, rates, recency = _observed_shares(), _content_rates(), _recency()
    counts = _count_shares()
    # the first-visit steps of Figure 5f, by place, from their own model (made
    # apart from the other values, so that they stay on 5f's odds axis)
    first_visit = _values(
        [
            (estimand, "per_raw_unit", content_models.FIRST_VISIT_MODEL)
            for estimand in content_models.FIRST_VISIT_KEYS.values()
        ]
    )
    by_second = _observed_shares(("arrival",), ps.WIDE_ARRIVAL_CELL_S)
    ratio, overlap = _previous_ratio(), _successive()
    far_well = content_cohort.REFERENCE_PLACE
    tables = {
        "units": _units(),
        # the clocks' curves, and a place's odds by a visit clock
        # (``place_clock_curves``: the level plus the clock's curve)
        **by_clock("clock_curves"),
        **by_clock("place_clock_curves"),
        **by_place("reward_effect_curves", "time_since_arrival_s", arrival),
        **_curve_tables("lag_curves", "lag", np.arange(1, 11), kinds(place=far_well)),
        **_curve_tables(
            "familiarity_curves", "lag", np.arange(1, 11), kinds(place=far_well)
        ),
        **by_place("drift_curves", "point", np.linspace(0, 200, 6)),
        **{
            name: table
            for count in ("trials_since_block_change", "visits_since_patch_entry")
            for name, table in by_place(
                f"count_effect_curves_{count}", count, np.arange(0, 65, 8.0)
            ).items()
        },
        **_values(
            [
                ("place_current", "per_raw_unit", "joint"),
                ("place_near_well", "per_raw_unit", "joint"),
                ("place_near_trunk", "per_raw_unit", "joint"),
                ("rew_at_event_times:current", "per_raw_unit", "joint"),
                (content_models.PREV_SELF, "per_raw_unit", "joint:prev"),
                (content_models.PREV_OTHER, "per_raw_unit", "joint:prev"),
                ("leaving_quarter_s_vs_2_s:current", "per_raw_unit", "joint"),
                ("value_arm", "per_raw_unit", "joint"),
                ("value_arm", "per_raw_unit", "Q-value"),
            ]
        ),
        "observed_shares": shares,
        "observed_count_shares": counts,
        "observed_count_shares__over_animals__animal": (
            ps.summarize_observed_count_shares(counts)
        ),
        **_fitted("fitted_shares", shares),
        **_fitted("fitted_shares_by_second", by_second),
        "observed_shares__over_animals__animal": ps.summarize_observed_shares(shares),
        "observed_shares_by_second": by_second,
        "previous_arm_ratio": ratio,
        "previous_arm_ratio__over_animals__animal": ps.summarize_previous_arm_ratio(
            ratio
        ),
        "successive_overlap": overlap,
        "successive_overlap__over_animals__animal": (
            checks.summarize_successive_overlap(overlap)
        ),
        "observed_shares_by_second__over_animals__animal": (
            ps.summarize_observed_shares(by_second)
        ),
        "content_weighted_rates": rates,
        "observed_recency_shares": recency,
        "fitted_recency_shares": (fitted_recency := _fitted_recency(recency)),
        "fitted_recency_shares__over_animals__animal": (
            ps.summarize_observed_recency_shares(fitted_recency)
        ),
        **_curve_tables(
            "recency_curves",
            "point",
            np.asarray(content_design.RECENCY_GRID, dtype=float),
            kinds(axis="trials_since_last_visit", place=far_well),
        ),
        "observed_recency_shares__over_animals__animal": (
            ps.summarize_observed_recency_shares(recency)
        ),
        "content_weighted_rates__over_animals__animal": (
            cwr.summarize_content_weighted_rates(rates)
        ),
    }
    tables["values"] = pd.concat(
        [tables["values"], first_visit.pop("values")], ignore_index=True
    )
    tables.update(first_visit)
    # the recency curve's rows per point: none at 2 trials (only the previous
    # well's arm on the first visit after a patch switch is 2 trials since its
    # last visit, ``content.design.RECENCY_GRID``: an animal may have no row)
    recency_units = tables["recency_curves"]
    tables["recency_curves"] = recency_units.assign(
        rows=np.where(recency_units["point"] == 2, 0, 100)
    )
    # the curve of SWR minus No SWR over the animals, as curve_over_animals
    # adds it: the difference of the kinds' means (the made-up animals'
    # differences average to it), the band -0.2 to +0.3 about it
    for name in ("place_clock_curves", "reward_effect_curves", "recency_curves"):
        over = tables[f"{name}__over_animals__animal"]
        joint = over[over["model"] == "joint"]
        point = "point" if "point" in joint else "time_since_arrival_s"
        keys = [c for c in ("axis", "place", point) if c in joint]
        swr = joint[joint["kind"] == "SWR"].set_index(keys)
        no_swr = joint[joint["kind"] == "No SWR"].set_index(keys)
        difference = swr.assign(
            kind=DIFFERENCE, estimate=swr["estimate"] - no_swr["estimate"]
        ).reset_index()
        difference["low"] = difference["estimate"] - 0.2
        difference["high"] = difference["estimate"] + 0.3
        tables[f"{name}__over_animals__animal"] = pd.concat(
            [over, difference], ignore_index=True
        )
    for name, table in tables.items():
        table["partial"] = False
        table["animals_planned"] = table["animals_read"] = ",".join(ANIMALS)
        if "__over_animals__" in name and "n_units_without_value" not in table:
            table["n_units_without_value"] = 0
    return tables


def heldout_tables(terms) -> dict[str, pd.DataFrame]:
    """The held-out gains of each comparison of ``terms`` (label and its
    comparisons, each with its marker), each animal's ``0.002 (i + 1)`` nats
    per event, with the comparison's fields as stored (those
    ``series_comparison.kind_difference_gains`` pairs the kinds by), and
    their summary over the animals with the question the series declares for
    it (``content.comparison.COMPARISONS``), each comparison's row of SWR
    minus No SWR too (``declared_tests.DIFFERENCE``: 0, the kinds' gains
    being the same); the stage marked partial."""
    from continuum_swr_replay.analysis.replay_models.content import (
        comparison as csc,
    )
    from continuum_swr_replay.analysis.replay_models.declared_tests import (
        DIFFERENCE,
    )

    declared = {c.name: c for c in csc.COMPARISONS}
    gains, summary = [], []
    for comparison in [c for _, entry in terms for c, _ in entry]:
        of = declared[comparison]
        fields = {
            "comparison": comparison, "reading": of.reading,
            "question_model": of.question_model, "question": of.question,
            "model": of.model, "against": of.against, "fit_by": "animal",
            "n_folds": 5, "block_visits": 5, "penalties": "reml",
        }  # fmt: skip
        values = 0.002 * (np.arange(len(ANIMALS)) + 1)
        for kind in KINDS:
            for animal, value in zip(ANIMALS, values, strict=True):
                gains.append(
                    {
                        **fields, "kind": kind, "animal": animal,
                        "session_date": "", "epoch": "", "gain_per_event": value,
                        "why_no_gain": "", "n_events": 10,
                    }
                )  # fmt: skip
        estimates = {**dict.fromkeys(KINDS, values.mean()), DIFFERENCE: 0.0}
        for kind, estimate in estimates.items():
            summary.append(
                {
                    "comparison": comparison, "kind": kind, "fit_by": "animal",
                    "question": of.question, "estimate": estimate,
                    "low": estimate - 0.001, "high": estimate + 0.001,
                    "n_animals": len(ANIMALS), "n_units_without_value": 0,
                }
            )  # fmt: skip
    marks = {"partial": True, "animals_planned": ",".join(ANIMALS)}
    return {
        "heldout_gains": pd.DataFrame(gains).assign(**marks),
        "heldout_gain_summary": pd.DataFrame(summary).assign(**marks),
    }


def calibration() -> pd.DataFrame:
    """Each animal's observed share against the predicted one in five cells,
    of ``joint`` and of another model, the last cell without a value."""
    rows = []
    for kind in KINDS:
        for i, animal in enumerate(ANIMALS):
            for model in ("joint", "C6"):
                for j, predicted in enumerate((0.01, 0.03, 0.1, 0.3, 0.9)):
                    rows.append(
                        {
                            "animal": animal, "kind": kind, "model": model,
                            "fit_by": "animal", "rows": "all", "predicted": predicted,
                            "observed": predicted * (1 + 0.05 * i),
                            "why_no_value": "" if j < 4 else "no row in the cell",
                        }
                    )  # fmt: skip
    return pd.DataFrame(rows).assign(
        partial=False,
        animals_planned=",".join(ANIMALS),
        animals_read=",".join(ANIMALS),
    )
