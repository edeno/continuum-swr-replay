"""Not a script: the mPFC series' family of the series' runner
(``analysis/replay_models/series_runner.py``), registered in its
:data:`~continuum_swr_replay.analysis.replay_models.series_runner.FAMILIES`
here, beside the rate and content series' (``rate/rate_series_family.py``,
``content/content_series_family.py``, imported here so that a script that
imports this module knows every family).

It is here, not in its own package, because the mPFC series' pieces,
dependencies and truth files are its scripts'
(``scripts/replay_models/mpfc/_mpfc_run.py``). Every script of the three
series imports this module.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

# isort: off
# register the rate and the content family, in that order (FAMILIES keeps the
# order of registration, which series_runner.read_plan's message lists)
import continuum_swr_replay.analysis.replay_models.rate.rate_series_family  # noqa: F401
import continuum_swr_replay.analysis.replay_models.content.content_series_family  # noqa: F401

# isort: on
from continuum_swr_replay.analysis.replay_models.series_runner import (
    _SERIES_STAGES,
    FAMILIES,
    Family,
    Plan,
    lazy,
    stage_scripts,
)
from continuum_swr_replay.paths import mpfc_series_root
from continuum_swr_replay.runs.series_pieces import Piece


def _mpfc_models() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series as ms

    return ms.ALL_MODELS


def _mpfc_scenarios() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.mpfc import (
        mpfc_series_simulation,
    )

    return mpfc_series_simulation.SCENARIOS


def _mpfc_load_fit(path: Path) -> object:
    from continuum_swr_replay.analysis.replay_models.mpfc import mpfc_series_io

    return mpfc_series_io.load_day_fit(path)


def _mpfc_pieces(plan: Plan, stage: str, tag: str = "") -> list[Piece]:
    # a piece of the mPFC series is a recording day (and a model, or a fold of
    # the held-out comparison, whose folds and full-fit pieces the tag sets)
    from scripts.replay_models.mpfc import _mpfc_run

    return _mpfc_run.pieces(plan, stage, tag)


#: The mPFC series (the plan's ``family`` ``mpfc``).
FAMILIES["mpfc"] = Family(
    "mpfc",
    tuple(stage for stage in _SERIES_STAGES if stage != "rates"),
    (),
    _mpfc_models,
    _mpfc_scenarios,
    lambda: mpfc_series_root(),
    "mpfc_series",
    "mpfc_series_simulation.draw_response",
    "each cell's spikes drawn on the real rows of its day from a planted "
    "truth (mpfc_series_simulation)",
    (),
    kind_models=lambda kind: _mpfc_models(),
    plan_models=_mpfc_models,
    # the base and the model with every term, Q-kinds and joint on both bases
    check_models=("B6", "Q-kinds", "Q-kinds on B0", "joint", "joint on B0"),
    pins_model_terms=True,
    load_fit=_mpfc_load_fit,
    plan_script="fit_mpfc_series.py",
    # its stages are run by its own scripts' piece functions (a day's fit
    # holds every cell of the day), on this runner's pieces, claims,
    # status and provenance
    pieces=_mpfc_pieces,
    # a child model's fit piece waits for its parent's of the same day
    depends_on=lazy("scripts.replay_models.mpfc._mpfc_run", "depends_on"),
    # the three truth files of the piece's day
    truth_files=lazy("scripts.replay_models.mpfc._mpfc_run", "truth_files"),
    # a worker keeps the last day it made ready (_mpfc_run.prepared_day)
    affinity=lambda piece: (piece.animal, piece.fit_by),
    scripts=stage_scripts("mpfc", "mpfc"),
    compared_models=lazy(
        "continuum_swr_replay.analysis.replay_models.mpfc.mpfc_series_comparison",
        "compared_models",
    ),
)
