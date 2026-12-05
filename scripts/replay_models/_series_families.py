"""Not a script: the content and mPFC series' families of the series' runner
(``analysis/replay_models/series_runner.py``), registered in its
:data:`~continuum_swr_replay.analysis.replay_models.series_runner.FAMILIES`
here, beside the rate series' (``rate/rate_series_family.py``, imported here so
that a script that imports this module knows every family).

They are here, not in their own packages, because parts of them cannot be
there yet: the content series stores its fits with the rate package's
``series_io`` and summarizes its ``rates`` stage with the rate package's
``content_weighted_rates`` (``read_content_series.summaries``), and the
``analysis/replay_models/`` subpackages do not import one another; the mPFC
series' pieces, dependencies and truth files are its scripts'
(``scripts/replay_models/mpfc/_mpfc_run.py``). Every script of the three
series imports this module.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from pathlib import Path

# registers the rate family
import continuum_swr_replay.analysis.replay_models.rate.rate_series_family  # noqa: F401
from continuum_swr_replay.analysis.replay_models import (
    series_comparison as sc,
)
from continuum_swr_replay.analysis.replay_models.content import (
    content_series_readings,
)
from continuum_swr_replay.analysis.replay_models.rate import series_io
from continuum_swr_replay.analysis.replay_models.rate import (
    visit_rate as vr,
)
from continuum_swr_replay.analysis.replay_models.series_runner import (
    _SERIES_STAGES,
    FAMILIES,
    KINDS,
    RATE_KINDS,
    Family,
    Plan,
    fit_statuses,
    heldout_parents,
    lazy,
    stage_scripts,
)
from continuum_swr_replay.paths import (
    content_series_root,
    mpfc_series_root,
)
from continuum_swr_replay.runs.series_pieces import Piece


def _content_models() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    return cs.ALL_MODELS


def _content_heldout() -> sc.HeldoutFamily:
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series_comparison,
    )

    return content_series_comparison.CONTENT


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


def _content_scenarios() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series_simulation,
    )

    return content_series_simulation.SCENARIOS


def content_fit(
    cohort: Mapping,
    piece: Piece,
    settings: vr.VisitRateSettings,
    table_sha256: Mapping,
    animal_fit: object | None,
    collinearity: bool = True,
) -> object:
    """One content series model's fit of one kind at one unit
    (``content_series.fit_content_series``; the content family's
    :attr:`Family.fit`)."""
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    return cs.fit_content_series(
        cohort,
        model=piece.model,
        kind=KINDS[piece.kind],
        settings=settings,
        animal_fit=animal_fit,
        table_sha256=table_sha256,
        collinearity=collinearity,
    )


def content_fit_family() -> series_io.FitFamily:
    """The content series' fits as ``series_io`` stores them: the family
    ``content``, the digest of its table of models, ``ContentSeriesFit``."""
    from continuum_swr_replay.analysis.replay_models.content import (
        content_series as cs,
    )

    return series_io.FitFamily(
        "content",
        series_io.models_digest("content", cs.ALL_MODELS),
        cs.ContentSeriesFit,
    )


def save_content_fit(fit: object, path: Path) -> Path:
    """Store a content fit (``series_io.save_fit`` with its family)."""
    return series_io.save_fit(fit, path, content_fit_family())


def load_content_fit(path: Path) -> object:
    """A stored content fit (``series_io.load_fit`` with its family)."""
    return series_io.load_fit(path, content_fit_family())


#: The content series (the plan's ``family`` ``content``).
FAMILIES["content"] = Family(
    "content",
    _SERIES_STAGES,
    RATE_KINDS,
    _content_models,
    _content_scenarios,
    lambda: content_series_root(),
    "content_series",
    "content_series_simulation.draw_response",
    "each event's shares drawn on the real rows from a planted truth "
    "(content_series_simulation)",
    ("weak_prior_sd", "axis_constant_s"),
    kind_models=lambda kind: _content_models(),
    plan_models=_content_models,
    # the base and the model with every term
    check_models=("C6", "joint"),
    pins_model_terms=True,
    heldout=_content_heldout,
    load_fit=load_content_fit,
    plan_script="fit_content_series.py",
    scripts=stage_scripts("content", "content"),
    compared_models=lambda: _content_heldout().compared_models(),
    fit=content_fit,
    depends_on=heldout_parents,
    fit_record=fit_statuses,
    save_fit=save_content_fit,
    reading_tables=content_series_readings.reading_tables,
    summaries=lazy("scripts.replay_models.content.read_content_series", "summaries"),
    checks=lazy(
        "continuum_swr_replay.analysis.replay_models.content.content_series_checks",
        "content_checks",
    ),
    check_tables=lambda: importlib.import_module(
        "continuum_swr_replay.analysis.replay_models.content.content_series_checks"
    ).CHECK_TABLES,
)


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
