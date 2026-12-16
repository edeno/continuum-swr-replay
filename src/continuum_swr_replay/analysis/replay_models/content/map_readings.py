"""Readings of the content maps, animal by animal.

Each reading is a statement about the maps (``map_values.content_map_pages``)
made while looking at them, with the direction it states (``above`` or
``below``): the lab's working statements, not reported values (no summary in
``paper/reported`` holds them). :func:`readings_per_animal` gives every
animal's value of each under both weightings; :func:`summarize_readings` how
many animals with a value have the stated direction. A statement of no
difference is read as the direction it tests (its text says so). A value is
the mean of log2 over the segments of an arm or of half an arm (a "1" half is
the one toward the center on a trunk arm and toward the patch junction on a
well's arm; a "2" half the other), over the roles named; a page's column is
found by its title, from the step lists of ``map_values``.

:func:`across_switch_per_animal` reads the page across a patch switch in the
strict frame, where the patch left is at the bottom and the patch moved to at
the upper left in every column: each patch's share of content time over the
third patch's, log2. A patch's total share does not depend on where its wells
are drawn.

The values are stored unrounded, one row per reading and animal; rounding is
for display.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .map_frame import ROLES
from .map_values import (
    ACROSS_SWITCH,
    ALL_VISITS,
    FIRST_VISIT_TITLES,
    REWARD_TITLES,
    SINCE_ARRIVAL,
    SINCE_SWITCH,
    UNTIL_LEAVING,
    UNTIL_SWITCH,
    WEIGHTINGS,
    Step,
    even_share,
)

__all__ = [
    "ByAnimal",
    "across_switch_per_animal",
    "readings_per_animal",
    "summarize_readings",
]

#: ``map_values.by_animal_values`` of each (frame, weighting).
ByAnimal = Mapping[
    tuple[str, str], Mapping[str, tuple[list[str], np.ndarray, np.ndarray]]
]

_R = {role: r for r, role in enumerate(ROLES)}
_TRUNKS = ["trunk_current", "trunk_left", "trunk_third"]
_OTHER_TRUNKS = ["trunk_left", "trunk_third"]
_LEAVES = [role for role in ROLES if role.startswith("leaf")]
_LEFT, _THIRD = (
    ["leaf_left_near", "leaf_left_far"],
    ["leaf_third_near", "leaf_third_far"],
)
_OTHER_PATCHES = [r for r in ROLES if "left" in r or "third" in r]
_NO, _SWR, _DIFF = 0, 1, "SWR - No SWR"
_KIND_NAME = {_NO: "No SWR", _SWR: "SWR", _DIFF: "SWR over No SWR"}
_SIGN = {"above": 1, "below": -1}

Get = Callable[[str], np.ndarray]


def _title(steps: tuple[str, list[Step]], label: str) -> str:
    """The title of the one step of ``steps`` whose first line is ``label``."""
    titles = [title for _, _, title in steps[1] if title.split("\n")[0] == label]
    if len(titles) != 1:
        raise ValueError(f"{len(titles)} steps of {steps[0]} are {label!r}")
    return titles[0]


def _labels(steps: tuple[str, list[Step]]) -> list[str]:
    """The first line of each step's title, in the page's order."""
    return [title.split("\n")[0] for _, _, title in steps[1]]


_ALL_VISITS = ALL_VISITS[1][0][2]


def _value(
    stores: ByAnimal,
    frame: str,
    weighting: str,
    page: str,
    title: str,
    kind: int | str,
    roles: Sequence[str],
    half: int | None = None,
) -> np.ndarray:
    """Each animal's mean log2 over ``roles`` (and a half of each) in the
    column titled ``title``, shape (n_animals,)."""
    titles, values, _ = stores[frame, weighting][page]
    v = values[titles.index(title)]  # (2 kinds, n_animals, 9, n_segments)
    with np.errstate(invalid="ignore"):  # no content of either kind: no difference
        v = v[_SWR] - v[_NO] if kind == _DIFF else v[kind]
    v = np.where(np.isfinite(v), v, np.nan)[:, [_R[role] for role in roles]]
    h = v.shape[2] // 2
    v = v if half is None else v[:, :, :h] if half == 1 else v[:, :, h:]
    mean: np.ndarray = np.nanmean(v, axis=(1, 2))
    return mean


def readings_per_animal(stores: ByAnimal, animals: Sequence[str]) -> pd.DataFrame:
    """Every reading's value for each animal under both weightings.

    Parameters
    ----------
    stores : mapping
        ``map_values.by_animal_values`` of each (frame, weighting), the frames
        ``history`` and ``strict``.
    animals : sequence of str
        The animals, in the order of the stores' values.

    Returns
    -------
    pd.DataFrame
        One row per reading, weighting and animal: ``reading``, ``stated``
        (``above`` or ``below``, the direction the reading tests),
        ``weighting``, ``animal`` and ``value`` (float, unrounded; NaN for an
        animal with no value in the segments read).
    """
    rows: list[dict] = []

    def reading(text: str, sign: int, get: Get) -> None:
        for weighting in WEIGHTINGS:
            v = get(weighting)
            for animal, x in zip(animals, v, strict=True):
                rows.append({
                    "reading": text, "stated": "above" if sign > 0 else "below",
                    "weighting": weighting, "animal": animal, "value": float(x),
                })  # fmt: skip

    def V(
        page: str,
        title: str,
        kind: int | str,
        roles: Sequence[str],
        half: int | None = None,
        frame: str = "history",
    ) -> Get:
        return lambda w: _value(stores, frame, w, page, title, kind, roles, half)

    def minus(a: Get, b: Get) -> Get:
        return lambda w: a(w) - b(w)

    K = _KIND_NAME
    NO, SWR, DIFF = _NO, _SWR, _DIFF
    LEAVES, LEFT, THIRD = _LEAVES, _LEFT, _THIRD
    arrival = {label: _title(SINCE_ARRIVAL, label) for label in _labels(SINCE_ARRIVAL)}
    leaving = {label: _title(UNTIL_LEAVING, label) for label in _labels(UNTIL_LEAVING)}
    since_switch = {
        label: _title(SINCE_SWITCH, label) for label in _labels(SINCE_SWITCH)
    }
    until_switch = {
        label: _title(UNTIL_SWITCH, label) for label in _labels(UNTIL_SWITCH)
    }
    first_visit_change, reward_change = FIRST_VISIT_TITLES[2], REWARD_TITLES[2]
    # the steps the readings compare, named as in the pages' titles
    late, early = "under 0.5 s", "over 3 s"  # before leaving
    soon, long_after = "under 2 s", "over 5 s"  # after arrival
    first, one, many = "first visit", "1 visit", "6 or more visits"  # since a switch
    last = "last visit"  # until a switch
    with warnings.catch_warnings():
        # an animal with no value in every segment read is NaN
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        # all visits
        reading(
            "all visits, No SWR: well halves of the well arms above even",
            +1,
            V(
                "all_visits",
                _ALL_VISITS,
                NO,
                [r for r in LEAVES if r != "leaf_sibling"],
                2,
            ),
        )
        reading(
            "all visits, No SWR: trunk arms below even",
            -1,
            V("all_visits", _ALL_VISITS, NO, _TRUNKS),
        )
        reading(
            "all visits, SWR over No SWR: trunk arms above 1",
            +1,
            V("all_visits", _ALL_VISITS, DIFF, _TRUNKS),
        )
        reading(
            "all visits, SWR over No SWR: well halves of the well arms below 1",
            -1,
            V("all_visits", _ALL_VISITS, DIFF, LEAVES, 2),
        )
        reading(
            "all visits, SWR: other well's arm below even",
            -1,
            V("all_visits", _ALL_VISITS, SWR, ["leaf_sibling"]),
        )
        reading(
            "all visits, SWR: current trunk arm above even",
            +1,
            V("all_visits", _ALL_VISITS, SWR, ["trunk_current"]),
        )
        reading(
            "all visits, SWR: current arm, junction half above well half",
            +1,
            minus(
                V("all_visits", _ALL_VISITS, SWR, ["leaf_current"], 1),
                V("all_visits", _ALL_VISITS, SWR, ["leaf_current"], 2),
            ),
        )
        for k in (NO, SWR):
            reading(f"strict frame, all visits, {K[k]}: near well of the patch next to the current well above its mirror (well halves)", +1,
                    minus(V("all_visits", _ALL_VISITS, k, ["leaf_left_near"], 2, "strict"), V("all_visits", _ALL_VISITS, k, ["leaf_third_near"], 2, "strict")))  # fmt: skip
        # the two clocks
        for k in (NO, SWR):
            reading(
                f"time until leaving, {K[k]}: current arm higher {late} than {early} before leaving",
                +1,
                minus(
                    V("until_leaving", leaving[late], k, ["leaf_current"]),
                    V("until_leaving", leaving[early], k, ["leaf_current"]),
                ),
            )
            reading(
                f"time since arrival, {K[k]}: current arm lower {soon} than {long_after} after arrival",
                -1,
                minus(
                    V("since_arrival", arrival[soon], k, ["leaf_current"]),
                    V("since_arrival", arrival[long_after], k, ["leaf_current"]),
                ),
            )
        for step in _labels(SINCE_ARRIVAL):
            reading(
                f"time since arrival, {step}: SWR over No SWR above 1 on the trunk arms",
                +1,
                V("since_arrival", arrival[step], DIFF, _TRUNKS),
            )
        for step in _labels(UNTIL_LEAVING):
            reading(
                f"time until leaving, {step}: SWR over No SWR above 1 on the trunk arms",
                +1,
                V("until_leaving", leaving[step], DIFF, _TRUNKS),
            )
        # place, against the same arm in another patch
        for k in (NO, SWR):
            reading(
                f"place, {K[k]}: current arm above the same arm in another patch",
                +1,
                V("place", _ALL_VISITS, k, ["leaf_current"]),
            )
            reading(
                f"place, {K[k]}: current trunk arm above",
                +1,
                V("place", _ALL_VISITS, k, ["trunk_current"]),
            )
            reading(
                f"place, {K[k]}: other well's arm below",
                -1,
                V("place", _ALL_VISITS, k, ["leaf_sibling"]),
            )
            reading(
                f"place, {K[k]}: current arm's excess larger {late} than {early} before leaving",
                +1,
                minus(
                    V(
                        "place_until_leaving",
                        leaving[late],
                        k,
                        ["leaf_current"],
                    ),
                    V("place_until_leaving", leaving[early], k, ["leaf_current"]),
                ),
            )
        reading(
            "place: current arm's excess larger for No SWR than for SWR",
            -1,
            V("place", _ALL_VISITS, DIFF, ["leaf_current"]),
        )
        # the first visit in a new patch over the later visits there
        for k in (NO, SWR):
            reading(
                f"first visit, {K[k]}: other well's arm rises",
                +1,
                V("first_visit", first_visit_change, k, ["leaf_sibling"]),
            )
            reading(
                f"first visit, {K[k]}: current arm rises",
                +1,
                V("first_visit", first_visit_change, k, ["leaf_current"]),
            )
            reading(
                f"first visit, {K[k]}: well arms of the patch just left fall",
                -1,
                V("first_visit", first_visit_change, k, LEFT),
            )
            reading(
                f"first visit, {K[k]}: well arms of the third patch fall",
                -1,
                V("first_visit", first_visit_change, k, THIRD),
            )
            reading(
                f"first visit, {K[k]}: patch just left falls more than the third patch (well arms)",
                -1,
                minus(
                    V("first_visit", first_visit_change, k, LEFT),
                    V("first_visit", first_visit_change, k, THIRD),
                ),
            )
            reading(
                f"first visit, {K[k]}: trunk arms of the other patches fall",
                -1,
                V("first_visit", first_visit_change, k, _OTHER_TRUNKS),
            )
            # strict frame: the fall is on the patch just left, whichever side it is on
            reading(f"strict, came from the patch next to the current well, {K[k]}: that patch falls more than the other (well arms)", -1,
                    minus(V("first_visit_from_beside_well", first_visit_change, k, LEFT, frame="strict"), V("first_visit_from_beside_well", first_visit_change, k, THIRD, frame="strict")))  # fmt: skip
            reading(f"strict, came from the patch next to the other well, {K[k]}: that patch falls more than the other (well arms)", -1,
                    minus(V("first_visit_from_beside_other", first_visit_change, k, THIRD, frame="strict"), V("first_visit_from_beside_other", first_visit_change, k, LEFT, frame="strict")))  # fmt: skip
        reading(
            "first visit: current arm rises more for SWR",
            +1,
            V("first_visit", first_visit_change, DIFF, ["leaf_current"]),
        )
        reading(
            "first visit: patch just left falls more for SWR (well arms)",
            -1,
            V("first_visit", first_visit_change, DIFF, LEFT),
        )
        reading(
            "first visit: trunk arms of the other patches fall more for SWR",
            -1,
            V("first_visit", first_visit_change, DIFF, _OTHER_TRUNKS),
        )
        # the visits after a switch
        for k in (NO, SWR):
            reading(
                f"since a switch, {K[k]}: other well's arm higher on the {first} than one visit later",
                +1,
                minus(
                    V(
                        "since_patch_switch",
                        since_switch[first],
                        k,
                        ["leaf_sibling"],
                    ),
                    V(
                        "since_patch_switch",
                        since_switch[one],
                        k,
                        ["leaf_sibling"],
                    ),
                ),
            )
            reading(
                f"since a switch, {K[k]}: other well's arm one visit later no higher than {many} later (stated: no difference)",
                -1,
                minus(
                    V(
                        "since_patch_switch",
                        since_switch[one],
                        k,
                        ["leaf_sibling"],
                    ),
                    V(
                        "since_patch_switch",
                        since_switch[many],
                        k,
                        ["leaf_sibling"],
                    ),
                ),
            )
        for half in (1, 2):
            reading(
                f"until a switch, No SWR: current arm (half {half}) lower on the {last} than {many} before",
                -1,
                minus(
                    V(
                        "until_patch_switch",
                        until_switch[last],
                        NO,
                        ["leaf_current"],
                        half,
                    ),
                    V(
                        "until_patch_switch",
                        until_switch[many],
                        NO,
                        ["leaf_current"],
                        half,
                    ),
                ),
            )
        # rewarded over unrewarded visits
        for k in (NO, SWR):
            reading(
                f"reward, {K[k]}: current arm, well half, lower on rewarded visits",
                -1,
                V("reward", reward_change, k, ["leaf_current"], 2),
            )
            reading(
                f"reward, {K[k]}: current arm, junction half, lower on rewarded visits",
                -1,
                V("reward", reward_change, k, ["leaf_current"], 1),
            )
            reading(
                f"reward, {K[k]}: other well's arm lower on rewarded visits",
                -1,
                V("reward", reward_change, k, ["leaf_sibling"]),
            )
            reading(
                f"reward, {K[k]}: arms of the other patches higher on rewarded visits",
                +1,
                V("reward", reward_change, k, _OTHER_PATCHES),
            )
    return pd.DataFrame(rows)


def _patch_share(
    stores: ByAnimal, weighting: str, column: int, kind: int, roles: Sequence[str]
) -> np.ndarray:
    """Each animal's share of content time on ``roles`` together on the strict
    frame's page across a patch switch, shape (n_animals,)."""
    v = stores["strict", weighting]["across_switch"][1][column][kind]
    share = 2.0**v * even_share(v.shape[2])
    total: np.ndarray = share[:, [_R[role] for role in roles]].sum(axis=(1, 2))
    return total


def across_switch_per_animal(stores: ByAnimal, animals: Sequence[str]) -> pd.DataFrame:
    """Across a patch switch: log2 of a patch's share of content time over
    the third patch's, each animal, under both weightings.

    Parameters
    ----------
    stores : mapping
        ``map_values.by_animal_values`` of each (frame, weighting); the strict
        frame's page ``across_switch`` is read.
    animals : sequence of str
        The animals, in the order of the stores' animal axis
        (``map_values.MapEvents.animals``: sorted).

    Returns
    -------
    pd.DataFrame
        One row per column of the page, kind, patch, weighting and animal:
        ``column``, ``kind``, ``over the third patch`` (which patch),
        ``stated`` (``above``: the patch above the third),
        ``weighting``, ``animal`` and ``value`` (float, unrounded; -inf or inf
        where a patch has no content, NaN where the animal has no event).

    Raises
    ------
    ValueError
        If the page's columns are not :data:`map_values.ACROSS_SWITCH`'s.
    """
    titles = stores["strict", WEIGHTINGS[0]]["across_switch"][0]
    if list(titles) != [title for *_, title in ACROSS_SWITCH]:
        raise ValueError(f"the page across a switch has the columns {titles}")
    moved_to, third = ["trunk_left", *_LEFT], ["trunk_third", *_THIRD]
    patch_left = ["trunk_current", "leaf_current", "leaf_sibling"]
    rows = []
    for c, (column, *_, title) in enumerate(ACROSS_SWITCH):
        # the animal's patch is at the bottom before the move
        before = column == "visits_until_patch_switch"
        for k in (_NO, _SWR):
            for what, roles in (
                (
                    "patch moved to next"
                    if before
                    else "the animal's patch (moved to)",
                    moved_to,
                ),
                (
                    "the animal's patch (about to be left)"
                    if before
                    else "patch just left",
                    patch_left,
                ),
            ):
                for weighting in WEIGHTINGS:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        v = np.log2(
                            _patch_share(stores, weighting, c, k, roles)
                            / _patch_share(stores, weighting, c, k, third)
                        )
                    for animal, x in zip(animals, v, strict=True):
                        rows.append({
                            "column": title.replace("\n", " "), "kind": _KIND_NAME[k],
                            "over the third patch": what, "stated": "above",
                            "weighting": weighting, "animal": animal, "value": float(x),
                        })  # fmt: skip
    return pd.DataFrame(rows)


def summarize_readings(table: pd.DataFrame) -> pd.DataFrame:
    """Each reading's mean over the animals and how many have its stated
    direction, all counted over the same animals: those with a finite value.

    Parameters
    ----------
    table : pd.DataFrame
        :func:`readings_per_animal` or :func:`across_switch_per_animal`: one
        row per animal, with ``stated``, ``animal`` and ``value``; the other
        columns name the reading.

    Returns
    -------
    pd.DataFrame
        One row per reading (in the table's order): its naming columns,
        ``mean`` (over the animals with a finite value; NaN with none),
        ``n_animals`` (with a finite value) and ``n_agree`` (of those, with
        the stated direction: a value above 0 for ``above``, below 0 for
        ``below``).
    """
    keys = [c for c in table.columns if c not in ("animal", "value")]
    rows = []
    for key, group in table.groupby(keys, sort=False):
        v = group["value"].to_numpy(dtype=float)
        finite = v[np.isfinite(v)]
        rows.append({
            **dict(zip(keys, key, strict=True)),
            "mean": float(finite.mean()) if finite.size else np.nan,
            "n_animals": int(finite.size),
            "n_agree": int((np.sign(finite) == _SIGN[group["stated"].iloc[0]]).sum()),
        })  # fmt: skip
    return pd.DataFrame(rows)
