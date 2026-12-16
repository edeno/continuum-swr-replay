"""Readings of the content maps, animal by animal.

Each reading is a statement about the maps (``map_values.content_map_pages``)
with the sign it states; :func:`readings_per_animal` gives every animal's
value of it under both weightings and how many animals have the stated sign.
A value is the mean of log2 over the segments of an arm or of half an arm (a
"1" half is the one toward the center on a trunk arm and toward the patch
junction on a well's arm; a "2" half the other), over the roles named.

:func:`across_switch_per_animal` reads the page across a patch switch in the
strict frame, where the patch left is at the bottom and the patch moved to at
the upper left in every column: each patch's share of content time over the
third patch's, log2. A patch's total share does not depend on where its wells
are drawn.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd

from .map_frame import ROLES
from .map_values import WEIGHTINGS, even_share

__all__ = ["ByAnimal", "across_switch_per_animal", "readings_per_animal"]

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

Get = Callable[[str], np.ndarray]


def _value(
    stores: ByAnimal,
    frame: str,
    weighting: str,
    page: str,
    column: int,
    kind: int | str,
    roles: Sequence[str],
    half: int | None = None,
) -> np.ndarray:
    """Each animal's mean log2 over ``roles`` (and a half of each), shape
    (n_animals,)."""
    v = stores[frame, weighting][page][1][column]  # (2 kinds, n_animals, 9, n_segments)
    v = v[_SWR] - v[_NO] if kind == _DIFF else v[kind]
    v = np.where(np.isfinite(v), v, np.nan)[:, [_R[role] for role in roles]]
    h = v.shape[2] // 2
    v = v if half is None else v[:, :, :h] if half == 1 else v[:, :, h:]
    return np.nanmean(v, axis=(1, 2))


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
        One row per reading and weighting: ``reading``, ``stated`` (``above``
        or ``below``), ``weighting``, each animal's value and their ``mean``
        (rounded to 0.01), ``agree`` (``"<k> of <n>"``: the animals with the
        stated sign of those with a value).
    """
    rows: list[dict] = []

    def reading(text: str, sign: int, get: Get) -> None:
        for weighting in WEIGHTINGS:
            v = get(weighting)
            agree = int((np.sign(v) == sign).sum())
            rows.append({
                "reading": text, "stated": "above" if sign > 0 else "below", "weighting": weighting,
                **{a: round(float(x), 2) for a, x in zip(animals, v, strict=True)},
                "mean": round(float(np.nanmean(v)), 2), "agree": f"{agree} of {int(np.isfinite(v).sum())}",
            })  # fmt: skip

    def V(page, column, kind, roles, half=None, frame="history") -> Get:
        return lambda w: _value(stores, frame, w, page, column, kind, roles, half)

    def minus(a: Get, b: Get) -> Get:
        return lambda w: a(w) - b(w)

    K = _KIND_NAME
    NO, SWR, DIFF = _NO, _SWR, _DIFF
    LEAVES, LEFT, THIRD = _LEAVES, _LEFT, _THIRD
    with warnings.catch_warnings():
        # an animal with no value in every segment read is NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        # all visits
        reading(
            "all visits, No SWR: well halves of the well arms above even",
            +1,
            V("all_visits", 0, NO, [r for r in LEAVES if r != "leaf_sibling"], 2),
        )
        reading(
            "all visits, No SWR: trunk arms below even",
            -1,
            V("all_visits", 0, NO, _TRUNKS),
        )
        reading(
            "all visits, SWR over No SWR: trunk arms above 1",
            +1,
            V("all_visits", 0, DIFF, _TRUNKS),
        )
        reading(
            "all visits, SWR over No SWR: well halves of the well arms below 1",
            -1,
            V("all_visits", 0, DIFF, LEAVES, 2),
        )
        reading(
            "all visits, SWR: other well's arm below even",
            -1,
            V("all_visits", 0, SWR, ["leaf_sibling"]),
        )
        reading(
            "all visits, SWR: current trunk arm above even",
            +1,
            V("all_visits", 0, SWR, ["trunk_current"]),
        )
        reading(
            "all visits, SWR: current arm, junction half above well half",
            +1,
            minus(
                V("all_visits", 0, SWR, ["leaf_current"], 1),
                V("all_visits", 0, SWR, ["leaf_current"], 2),
            ),
        )
        for k in (NO, SWR):
            reading(f"strict frame, all visits, {K[k]}: near well of the patch next to the current well above its mirror (well halves)", +1,
                    minus(V("all_visits", 0, k, ["leaf_left_near"], 2, "strict"), V("all_visits", 0, k, ["leaf_third_near"], 2, "strict")))  # fmt: skip
        # the two clocks
        for k in (NO, SWR):
            reading(
                f"time until leaving, {K[k]}: current arm higher under 0.5 s than over 3 s before leaving",
                +1,
                minus(
                    V("until_leaving", 3, k, ["leaf_current"]),
                    V("until_leaving", 0, k, ["leaf_current"]),
                ),
            )
            reading(
                f"time since arrival, {K[k]}: current arm lower under 2 s than over 5 s after arrival",
                -1,
                minus(
                    V("since_arrival", 0, k, ["leaf_current"]),
                    V("since_arrival", 3, k, ["leaf_current"]),
                ),
            )
        for c, step in enumerate(("under 2 s", "2 to 3.5 s", "3.5 to 5 s", "over 5 s")):
            reading(
                f"time since arrival, {step}: SWR over No SWR above 1 on the trunk arms",
                +1,
                V("since_arrival", c, DIFF, _TRUNKS),
            )
        for c, step in enumerate(
            ("over 3 s", "1.5 to 3 s", "0.5 to 1.5 s", "under 0.5 s")
        ):
            reading(
                f"time until leaving, {step}: SWR over No SWR above 1 on the trunk arms",
                +1,
                V("until_leaving", c, DIFF, _TRUNKS),
            )
        # place, against the same arm in another patch
        for k in (NO, SWR):
            reading(
                f"place, {K[k]}: current arm above the same arm in another patch",
                +1,
                V("place", 0, k, ["leaf_current"]),
            )
            reading(
                f"place, {K[k]}: current trunk arm above",
                +1,
                V("place", 0, k, ["trunk_current"]),
            )
            reading(
                f"place, {K[k]}: other well's arm below",
                -1,
                V("place", 0, k, ["leaf_sibling"]),
            )
            reading(
                f"place, {K[k]}: current arm's excess larger under 0.5 s than over 3 s before leaving",
                +1,
                minus(
                    V("place_until_leaving", 3, k, ["leaf_current"]),
                    V("place_until_leaving", 0, k, ["leaf_current"]),
                ),
            )
        reading(
            "place: current arm's excess larger for No SWR than for SWR",
            -1,
            V("place", 0, DIFF, ["leaf_current"]),
        )
        # the first visit in a new patch over the later visits there
        for k in (NO, SWR):
            reading(
                f"first visit, {K[k]}: other well's arm rises",
                +1,
                V("first_visit", 2, k, ["leaf_sibling"]),
            )
            reading(
                f"first visit, {K[k]}: current arm rises",
                +1,
                V("first_visit", 2, k, ["leaf_current"]),
            )
            reading(
                f"first visit, {K[k]}: well arms of the patch just left fall",
                -1,
                V("first_visit", 2, k, LEFT),
            )
            reading(
                f"first visit, {K[k]}: well arms of the third patch fall",
                -1,
                V("first_visit", 2, k, THIRD),
            )
            reading(
                f"first visit, {K[k]}: patch just left falls more than the third patch (well arms)",
                -1,
                minus(V("first_visit", 2, k, LEFT), V("first_visit", 2, k, THIRD)),
            )
            reading(
                f"first visit, {K[k]}: trunk arms of the other patches fall",
                -1,
                V("first_visit", 2, k, _OTHER_TRUNKS),
            )
            # strict frame: the fall is on the patch just left, whichever side it is on
            reading(f"strict, came from the patch next to the current well, {K[k]}: that patch falls more than the other (well arms)", -1,
                    minus(V("first_visit_from_beside_well", 2, k, LEFT, frame="strict"), V("first_visit_from_beside_well", 2, k, THIRD, frame="strict")))  # fmt: skip
            reading(f"strict, came from the patch next to the other well, {K[k]}: that patch falls more than the other (well arms)", -1,
                    minus(V("first_visit_from_beside_other", 2, k, THIRD, frame="strict"), V("first_visit_from_beside_other", 2, k, LEFT, frame="strict")))  # fmt: skip
        reading(
            "first visit: current arm rises more for SWR",
            +1,
            V("first_visit", 2, DIFF, ["leaf_current"]),
        )
        reading(
            "first visit: patch just left falls more for SWR (well arms)",
            -1,
            V("first_visit", 2, DIFF, LEFT),
        )
        reading(
            "first visit: trunk arms of the other patches fall more for SWR",
            -1,
            V("first_visit", 2, DIFF, _OTHER_TRUNKS),
        )
        # the visits after a switch
        for k in (NO, SWR):
            reading(
                f"since a switch, {K[k]}: other well's arm higher on the first visit than one visit later",
                +1,
                minus(
                    V("since_patch_switch", 0, k, ["leaf_sibling"]),
                    V("since_patch_switch", 1, k, ["leaf_sibling"]),
                ),
            )
            reading(
                f"since a switch, {K[k]}: other well's arm one visit later no higher than 6 or more visits later (stated: no difference)",
                -1,
                minus(
                    V("since_patch_switch", 1, k, ["leaf_sibling"]),
                    V("since_patch_switch", 4, k, ["leaf_sibling"]),
                ),
            )
        for half in (1, 2):
            reading(
                f"until a switch, No SWR: current arm (half {half}) lower on the last visit than 6 or more visits before",
                -1,
                minus(
                    V("until_patch_switch", 4, NO, ["leaf_current"], half),
                    V("until_patch_switch", 0, NO, ["leaf_current"], half),
                ),
            )
        # rewarded over unrewarded visits
        for k in (NO, SWR):
            reading(
                f"reward, {K[k]}: current arm, well half, lower on rewarded visits",
                -1,
                V("reward", 2, k, ["leaf_current"], 2),
            )
            reading(
                f"reward, {K[k]}: current arm, junction half, lower on rewarded visits",
                -1,
                V("reward", 2, k, ["leaf_current"], 1),
            )
            reading(
                f"reward, {K[k]}: other well's arm lower on rewarded visits",
                -1,
                V("reward", 2, k, ["leaf_sibling"]),
            )
            reading(
                f"reward, {K[k]}: arms of the other patches higher on rewarded visits",
                +1,
                V("reward", 2, k, _OTHER_PATCHES),
            )
    return pd.DataFrame(rows)


def _patch_share(
    stores: ByAnimal, weighting: str, column: int, kind: int, roles: Sequence[str]
) -> np.ndarray:
    """Each animal's share of content time on ``roles`` together on the strict
    frame's page across a patch switch, shape (n_animals,)."""
    v = stores["strict", weighting]["across_switch"][1][column][kind]
    share = 2.0**v * even_share(v.shape[2])
    return share[:, [_R[role] for role in roles]].sum(axis=(1, 2))


def across_switch_per_animal(stores: ByAnimal) -> pd.DataFrame:
    """Across a patch switch: log2 of a patch's share of content time over
    the third patch's, each animal, under both weightings.

    Returns
    -------
    pd.DataFrame
        One row per column of the page, kind and patch: ``column``, ``kind``,
        ``over the third patch`` (which patch), and for each weighting the
        animals' values (``"<weighting>"``, signed to 0.01, space-separated),
        their mean (``"<weighting>: mean"``) and how many are above 0
        (``"<weighting>: above"``).
    """
    titles = stores["strict", WEIGHTINGS[0]]["across_switch"][0]
    moved_to, third = ["trunk_left", *_LEFT], ["trunk_third", *_THIRD]
    patch_left = ["trunk_current", "leaf_current", "leaf_sibling"]
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for c, title in enumerate(titles):
            for k in (_NO, _SWR):
                before = (
                    c < len(titles) // 2
                )  # the animal's patch is at the bottom before the move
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
                    row = {
                        "column": title.replace("\n", " "),
                        "kind": _KIND_NAME[k],
                        "over the third patch": what,
                    }
                    for weighting in WEIGHTINGS:
                        v = np.log2(
                            _patch_share(stores, weighting, c, k, roles)
                            / _patch_share(stores, weighting, c, k, third)
                        )
                        row[weighting] = " ".join(f"{x:+.2f}" for x in v)
                        row[f"{weighting}: mean"] = f"{np.nanmean(v):+.2f}"
                        row[f"{weighting}: above"] = (
                            f"{int((v > 0).sum())} of {int(np.isfinite(v).sum())}"
                        )
                    rows.append(row)
    return pd.DataFrame(rows)
