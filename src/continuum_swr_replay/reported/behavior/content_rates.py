"""The observed rate of content by place: the rate series' and the content
series' observed tables read together (``analysis/replay_models/content_rates``).

The rate series says how often events of each kind start and the content
series where each event's content lies. The content on a place in a cell is
the summed shares on the place of the cell's events, and its rate that sum per
at-risk second, so the places' rates sum to the rate of events. Nothing is
modeled.

- :func:`content_rate_leaving_values`: before leaving, each animal's rate of
  content on each place in the last cell over its rate 2 s before, the cells of
  the events' own ratio (``rate_observed_leaving_ratio_*``).
- :func:`content_rate_first_visit_values`: on the first visit after a patch
  switch, each animal's rate of content on each place over its rate on the
  later visits of the stay in the patch; and the same ratio of the events
  themselves.

Each ratio of these is given as the lowest and the highest animal, with the
animals that have one and those below 1.

- :func:`well_replay_values`: how often a well of another patch is replayed
  by the visits since its last visit, against the well's own rate in the
  session (``content.well_replay_rates``), over the animals with the interval.

 :func:`content_rate_values` makes them all,
pending for the staleness of either run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.replay_models.content.plain_shares import (
    ARM_CLASSES,
)
from continuum_swr_replay.analysis.replay_models.content_rates import (
    PLACE,
    count_rate_ratios,
    observed_content_rates,
    observed_count_content_rates,
)
from continuum_swr_replay.analysis.replay_models.rate.plain_rates import (
    ALL_VISITS,
    cell_rate_ratios,
)
from continuum_swr_replay.analysis.replay_models.series_form import (
    SINCE_PATCH_SWITCH,
)
from continuum_swr_replay.reported.behavior.common import (
    KIND_WORDS,
    TAGS,
    TESTED,
    TESTED_TEXT,
)
from continuum_swr_replay.reported.behavior.content_series import (
    OBSERVED_COUNT_SHARES,
    OBSERVED_SHARES,
    WELL_REPLAY_RATES,
    WELL_REPLAY_SLOPES,
    ContentRun,
)
from continuum_swr_replay.reported.behavior.inputs import fit_staleness
from continuum_swr_replay.reported.behavior.rate import (
    LEAVING_CELL,
    LEAVING_REFERENCE,
    OBSERVED_COUNT_RATES,
    RateRun,
)
from continuum_swr_replay.reported.series_values import one_row
from continuum_swr_replay.reported.values import Value, pend, value_factory

__all__ = [
    "ALL_EVENTS",
    "FIRST_VISIT",
    "content_rate_first_visit_values",
    "content_rate_leaving_values",
    "content_rate_values",
    "well_replay_values",
]

OBSERVED_RATES = "observed_rates"

FIRST_VISIT = 0.0
"""The value of the visits since a patch switch on the first visit after it."""

ALL_EVENTS = "all_events"
"""The key word of the events themselves, beside the places."""

_PLACE_TEXT = {
    "current": "the arm of the current well",
    "near_well": "the arm of the other well of the current patch",
    "near_trunk": "the trunk arm of the current patch",
    "far_trunk": "the trunk arms of the other two patches",
    "far_well": "the four well arms of the other patches",
}

_CONTENT_TEXT = (
    "observed rate of content on {place} (the summed shares on the place of the "
    "events of each kind per at-risk second: the content series' observed shares "
    "times its events, over the rate series' at-risk seconds; every visit "
    "together; nothing modeled; the places' rates sum to the rate of events)"
)
_EVENTS_TEXT = (
    "observed rate (events per at-risk second, every visit together; nothing modeled)"
)

_LEAVING_TEXT = (
    "each animal's rate in the last cell before leaving "
    f"({LEAVING_CELL[0]:g} to {LEAVING_CELL[1]:g} s before the final poke-out) "
    "over its rate in the cell 2 s before leaving "
    f"({LEAVING_REFERENCE[1]:g} to {LEAVING_REFERENCE[0]:g} s before)"
)
_FIRST_VISIT_TEXT = (
    "each animal's rate on the first visit after a patch switch over its rate on "
    "the later visits of the stay in the patch (every other value of the visits "
    "since the switch, their amounts and at-risk seconds summed), over the visits "
    "the patch-switch curve is about"
)


def _source(rate_run: RateRun, content_run: ContentRun) -> str:
    return f"{rate_run.source} and {content_run.source}"


def _ratio_set(make, key: str, row: pd.Series, what: str) -> list[Value]:
    """The four values of one ratio over the animals: the lowest and the
    highest animal's, the animals with a ratio and those below 1."""
    return [
        make(
            f"{key}_lowest",
            row["lowest"],
            "quantity",
            "sig2",
            f"{what}: the lowest animal's ({row['lowest_animal']})",
            "ratio",
        ),
        make(
            f"{key}_highest",
            row["highest"],
            "quantity",
            "sig2",
            f"{what}: the highest animal's ({row['highest_animal']})",
            "ratio",
        ),
        make(
            f"{key}_animals",
            row["n_animals"],
            "count",
            "count",
            f"{what}: animals with a ratio (a rate in both, positive in the second)",
        ),
        make(
            f"{key}_animals_below_one",
            row["n_animals_below_one"],
            "count",
            "count",
            f"{what}: animals whose ratio is below 1",
        ),
    ]


def content_rate_leaving_values(
    rate_run: RateRun, content_run: ContentRun
) -> list[Value]:
    """Before leaving, by place: each animal's observed rate of content on the
    place in the last cell before the final poke-out over its rate in the cell
    2 s before, every visit together."""
    make = value_factory(
        content_rate_leaving_values,
        _source(rate_run, content_run),
        TAGS["content_rate_leaving"],
    )
    rates = observed_content_rates(
        rate_run.tables[OBSERVED_RATES],
        content_run.tables[OBSERVED_SHARES],
        ARM_CLASSES,
    )
    values = []
    for place in ARM_CLASSES:
        ratios = cell_rate_ratios(
            rates[rates[PLACE] == place],
            "leaving",
            ALL_VISITS,
            LEAVING_CELL,
            LEAVING_REFERENCE,
        ).set_index("kind")
        for word in KIND_WORDS:
            what = (
                f"{TESTED_TEXT[word]}: "
                f"{_CONTENT_TEXT.format(place=_PLACE_TEXT[place])}: {_LEAVING_TEXT}"
            )
            values += _ratio_set(
                make,
                f"content_rate_observed_leaving_ratio_{place}_{word}",
                ratios.loc[TESTED[word]],
                what,
            )
    return values


def content_rate_first_visit_values(
    rate_run: RateRun, content_run: ContentRun
) -> list[Value]:
    """On the first visit after a patch switch, by place and for the events
    themselves: each animal's observed rate over its rate on the later visits
    of the stay in the patch."""
    make = value_factory(
        content_rate_first_visit_values,
        _source(rate_run, content_run),
        TAGS["content_rate_first_visit"],
    )
    count_rates = rate_run.tables[OBSERVED_COUNT_RATES]
    by_place = count_rate_ratios(
        observed_count_content_rates(
            count_rates, content_run.tables[OBSERVED_COUNT_SHARES], ARM_CLASSES
        ),
        SINCE_PATCH_SWITCH,
        FIRST_VISIT,
    )
    events = count_rate_ratios(
        count_rates.assign(**{PLACE: ALL_EVENTS}),
        SINCE_PATCH_SWITCH,
        FIRST_VISIT,
        amount="events",
    )
    ratios = pd.concat([events, by_place]).set_index([PLACE, "kind"])
    values = []
    for place in (ALL_EVENTS, *ARM_CLASSES):
        amount = (
            _EVENTS_TEXT
            if place == ALL_EVENTS
            else _CONTENT_TEXT.format(place=_PLACE_TEXT[place])
        )
        for word in KIND_WORDS:
            values += _ratio_set(
                make,
                f"content_rate_observed_first_visit_ratio_{place}_{word}",
                ratios.loc[(place, TESTED[word])],
                f"{TESTED_TEXT[word]}: {amount}: {_FIRST_VISIT_TEXT}",
            )
    return values


#: The cells of the visits since a well's last visit that are reported (by
#: their first count, ``well_replay_rates.CELLS``) -> the key's word and text.
WELL_REPLAY_CELLS: dict[int, tuple[str, str]] = {
    1: ("one_visit_since", "1 visit after its last visit (the visit just before)"),
    21: ("twenty_one_to_forty_visits_since", "21 to 40 visits after its last visit"),
}

_WELL_REPLAY_TEXT = (
    "how often a well of another patch is replayed (the events' summed share on "
    "its arm per at-risk second at the visits; the content series' events over "
    "the rate series' at-risk seconds; nothing modeled)"
)


def well_replay_values(content_run: ContentRun) -> list[Value]:
    """The replay of a well of another patch by the visits since its last
    visit: over its own rate in the session at :data:`WELL_REPLAY_CELLS`, and
    its change per doubling of the visits since; each the mean over the animals
    (on the log scale) with its 95 % interval, for SWR, No SWR and SWR over
    No SWR."""
    make = value_factory(
        well_replay_values, content_run.source, TAGS["content_rate_recency"]
    )
    cells = content_run.tables[WELL_REPLAY_RATES]
    slopes = content_run.tables[WELL_REPLAY_SLOPES]
    read = [
        (
            word,
            cells[cells["first"] == first],
            f"{_WELL_REPLAY_TEXT}, {text}, over the well's own rate in the session",
        )
        for first, (word, text) in WELL_REPLAY_CELLS.items()
    ]
    read.append(
        (
            "per_doubling",
            slopes,
            f"{_WELL_REPLAY_TEXT}: the change per doubling of the visits since its "
            "last visit (a Poisson regression over the analyzed visits, each well "
            "of each session with its own level)",
        )
    )
    values = []
    for word, table, text in read:
        for kind_word, tested in TESTED.items():
            row = one_row(table, WELL_REPLAY_RATES, kind=tested)
            what = f"{TESTED_TEXT[kind_word]}: {text}"
            key = f"content_rate_well_replay_{word}_{kind_word}"
            for suffix, column, part in (
                ("", "log_ratio", "the mean over the animals"),
                ("_low", "log_ratio_low", "the low end of its 95 % interval"),
                ("_high", "log_ratio_high", "the high end of its 95 % interval"),
            ):
                values.append(
                    make(
                        f"{key}{suffix}",
                        float(np.exp(row[column])),
                        "quantity",
                        "sig2",
                        f"{what}: {part}",
                        "ratio",
                    )
                )
            for suffix, column, part in (
                ("_animals", "n_animals", "animals with a value"),
                ("_animals_above_one", "n_animals_above_zero", "animals above 1"),
            ):
                values.append(
                    make(
                        f"{key}{suffix}",
                        row[column],
                        "count",
                        "count",
                        f"{what}: {part}",
                    )
                )
    return values


def content_rate_values(rate_run: RateRun, content_run: ContentRun) -> list[Value]:
    """Every value of the observed rate of content by place, pending for the
    staleness of the tables read and of either run."""
    values = [
        *content_rate_leaving_values(rate_run, content_run),
        *content_rate_first_visit_values(rate_run, content_run),
        *well_replay_values(content_run),
    ]
    read = {
        WELL_REPLAY_RATES,
        WELL_REPLAY_SLOPES,
        OBSERVED_RATES,
        OBSERVED_COUNT_RATES,
        OBSERVED_SHARES,
        OBSERVED_COUNT_SHARES,
    }
    stale = fit_staleness(
        *(
            path
            for path in (*rate_run.paths, *content_run.paths)
            if path.suffix == ".parquet" and path.stem in read
        )
    )
    return pend(values, stale, rate_run.run_note, content_run.run_note)
