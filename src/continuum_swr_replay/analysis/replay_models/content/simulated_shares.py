"""A simulated response for the content series runner: shares drawn on real rows.

The runner's ``--response simulated:<scenario>:<seed>`` for the content series
(``scripts/replay_models/content/fit_content_series.py``). Only the response
is drawn: each event's shares over its nine arms are multinomial counts over
``n_bins`` equal bins divided by ``n_bins``, with the probabilities the
grouped softmax of a planted linear predictor gives (:func:`draw_shares`).
Every covariate, every role and every event is the real one.

The planted predictor (:class:`ShareScenario`) is the role levels alone: no arm
effect, no curve, no slope. It is the runner's check that the stages carry a
known value from the drawn rows to the summaries; the validation of the series'
terms is the content simulation's (``content_series_simulation``), not this.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import content_series as cs

__all__ = [
    "SCENARIOS",
    "ShareScenario",
    "draw_shares",
    "linear_predictor",
    "truth_table",
]


@dataclass(frozen=True)
class ShareScenario:
    """A planted truth of the shares.

    Attributes
    ----------
    description : str
    role_current, role_previous : float
        The log share ratio of the current and the previous arm against
        another leaf arm.
    n_bins : int
        The equal bins over which an event's shares are drawn.
    """

    description: str
    role_current: float = 0.0
    role_previous: float = 0.0
    n_bins: int = 20

    def __post_init__(self) -> None:
        if self.n_bins < 1:
            raise ValueError(f"n_bins must be at least 1: {self.n_bins}")


#: The runner's scenarios, by name.
SCENARIOS: dict[str, ShareScenario] = {
    "nothing_planted": ShareScenario("every arm equally likely in every event"),
    "role_planted": ShareScenario(
        "the current arm and the previous arm favored over another leaf arm",
        role_current=0.8,
        role_previous=0.4,
    ),
}


def linear_predictor(rows: pd.DataFrame, scenario: ShareScenario) -> np.ndarray:
    """The planted linear predictor at each row, shape ``(n_rows,)``."""
    role = rows[cs.ROLE].to_numpy()
    return scenario.role_current * (role == "current") + scenario.role_previous * (
        role == "previous"
    )


def draw_shares(
    rows: pd.DataFrame, scenario: ShareScenario, *, seed: int, key: Sequence[str]
) -> pd.DataFrame:
    """``rows`` (one session's, nine per event) with :data:`content_series.RESPONSE`
    drawn under the scenario; the draw is fixed by ``seed`` and the session's
    ``key``.

    Returns
    -------
    pd.DataFrame
        ``rows``, in their order, with the response replaced.
    """
    events = pd.factorize(rows[cs.UNIT])[0]
    order = np.argsort(events, kind="stable")
    eta = linear_predictor(rows, scenario)[order].reshape(-1, 9)
    p = np.exp(eta - eta.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    stream = zlib.crc32("/".join(key).encode())
    rng = np.random.default_rng([seed, stream])
    counts = rng.multinomial(scenario.n_bins, p).reshape(-1)
    share = np.empty(len(rows))
    share[order] = counts / scenario.n_bins
    return rows.assign(**{cs.RESPONSE: share})


def truth_table(
    scenario: ShareScenario, *, animal: str, fit_bys: Sequence[str]
) -> pd.DataFrame:
    """The planted value of each estimand the scenario sets, at each unit of
    the fit: ``animal``, ``fit_by``, ``estimand_id``, ``planted``."""
    planted = {
        "role_current": scenario.role_current,
        "role_previous": scenario.role_previous,
    }
    return pd.DataFrame(
        [
            {"animal": animal, "fit_by": f, "estimand_id": e, "planted": v}
            for f in fit_bys
            for e, v in planted.items()
        ]
    )
