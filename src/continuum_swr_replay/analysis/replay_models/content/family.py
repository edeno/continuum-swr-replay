"""The content series' part of the series' runner (``series_runner``): its
family (:data:`series_runner.FAMILIES` ``["content"]``, registered here) and
its own stages, which its scripts (``scripts/replay_models/content/``) run.

- the plan (:func:`make_plan`) and the cohort stage (:func:`cohort_piece`):
  each animal's content rows of every kind, with the events the rate design
  does not count left out (``visit_cohort.not_at_risk_starts``); with a
  simulated response, the shares drawn on the real rows and the planted truth;
- the fit (:func:`content_fit`) and how a fit and a cohort are stored
  (:func:`content_fit_family`, :func:`save_content_fit`,
  :func:`load_content_fit`: ``series_io`` with the family's header, each
  unit's design built again and its terms checked at reading;
  :func:`load_checked_content_fit`, the full check;
  :func:`save_content_cohort`, :func:`read_content_cohort`);
- the ``rates`` stage (:func:`rates_piece`: the observed shares and the
  content-weighted rates on the rate design's bins, :func:`bins_source`,
  :func:`rate_tables`) and the readings over units (:func:`summaries`).

The scripts' docstrings say what each stage stores.
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from continuum_swr_replay.analysis.behavior.covariates.history import (
    prepare_port_experiences,
)
from continuum_swr_replay.paths import content_series_root
from continuum_swr_replay.runs import series_pieces as sp
from continuum_swr_replay.runs.series_pieces import Piece

from .. import content_cohort as cc
from .. import observed_cells, series_io, series_readings
from .. import series_comparison as sc
from .. import series_runner as rs
from .. import visit_cohort as vc
from .. import visit_tables as vt
from ..series_form import VisitRateSettings
from ..series_runner import (
    FAMILIES,
    KINDS,
    RATE_KINDS,
    SERIES_STAGES,
    Family,
    fit_statuses,
    heldout_parents,
    lazy,
    stage_scripts,
)
from ..visit_cohort import CohortRows
from . import checks
from . import content_weighted_rates as cwr
from . import design as content_design
from . import plain_shares as ps
from . import readings as content_readings
from . import simulation as sim
from . import well_replay_rates as wrr
from .readings import (
    CURVE_TABLES,
    RATES_FIT_BY,
    model_comparisons,
    share_tables,
)

FAMILY = "content"


def make_plan(argv: Sequence[str]) -> Path:
    """Write a content series run's plan; returns the run folder."""
    return rs.make_plan(argv, FAMILY, vt.load_content_tables)


def cohort_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path) -> list[Path]:
    """One animal's rows of every kind of the run (module docstring)."""
    tables = vt.load_content_tables()
    rs.check_inputs(plan, tables)
    # one reference event length for every run (the lead, 2026-12-08): over
    # every analyzed epoch of the event x arm table, not the plan's sessions
    reference = vt.register_reference_log_duration(
        pd.concat(list(tables.event_arms.values()), ignore_index=True)
    )
    keys = [k for k in plan.session_keys(piece.animal) if k in tables.event_arms]
    response = plan.parsed_response
    outputs, truths = [], []
    contexts = {}
    arrival_range_s = plan.visit_settings(plan.fit_bys[0]).arrival_range_s

    def draw(kind: str, rows: dict) -> dict:
        # every kind is drawn (each from its own random streams, so a kind's
        # draw does not depend on which kinds are planned): the previous
        # event's columns read both kinds' fitted shares; the draw's context,
        # of every event, is kept (the truth reads it below)
        contexts[kind] = sim.animal_context(
            rows, seed=response.seed, arrival_range_s=arrival_range_s
        )
        return sim.draw_response(
            rows,
            response.scenario,
            seed=response.seed,
            reference_log_duration=reference,
            arrival_range_s=arrival_range_s,
        )

    settings = plan.visit_settings(plan.fit_bys[0])
    cap, exclusions = settings.visit_time_cap_s, settings.analysis_exclusions
    fitted = content_design.fitted_cohort(
        pd.concat([tables.event_arms[k] for k in keys], ignore_index=True),
        {k: tables.experiences_of(k) for k in keys},
        pd.concat([tables.visits_of(k) for k in keys], ignore_index=True),
        lambda key, kind: tables.not_at_risk_of(key, kind, cap, exclusions),
        kinds=[rs.KINDS[kind] for kind in plan.kinds],
        reference_log_duration=reference,
        draw=draw if response.simulated else None,
    )
    cohort = fitted.cohort
    for kind in plan.kinds:
        rows = fitted.rows[rs.KINDS[kind]]
        left_out = fitted.left_out[rs.KINDS[kind]]
        without = [
            "/".join(k) for k in plan.session_keys(piece.animal) if k not in rows
        ]
        if rs.KINDS[kind] in contexts and rows:
            # the truth of the fitted rows, with the draw's context
            truths.append(
                sim.truth_table(
                    rows,
                    response.scenario,
                    seed=response.seed,
                    settings=plan.visit_settings(plan.fit_bys[0]),
                    fit_bys=plan.fit_bys,
                    context=contexts[rs.KINDS[kind]],
                )
            )
        path = rs.write_cohort(
            plan,
            piece,
            run_dir,
            kind,
            partial(
                save_content_cohort,
                stored={
                    "cohort": rows,
                    "counts": cohort.counts,
                    "reference_log_duration": reference,
                    cc.NOT_AT_RISK_LEFT_OUT: left_out,
                    "sessions_without_events": without,
                },
            ),
            {
                "n_sessions": len(rows),
                "n_rows": int(sum(len(r) for r in rows.values())),
                "reference_log_duration": reference,
                cc.NOT_AT_RISK_LEFT_OUT: int(
                    sum(c["events"] for c in left_out.values())
                ),
                "sessions_without_events": without,
                "n_sessions_without_events": len(without),
            },
        )
        outputs.append(path)
    if truths:
        path = sp.truth_path(run_dir, piece.animal)
        rs.write_parquet(
            path,
            pd.concat(truths, ignore_index=True).assign(
                scenario=response.scenario, seed=response.seed
            ),
            plan=plan,
        )
        rs.provenance(plan, piece, path)
        outputs.append(path)
    return outputs


def _content_models() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.content import (
        models as content_models,
    )

    return content_models.ALL_MODELS


def _content_heldout() -> sc.HeldoutFamily:
    from continuum_swr_replay.analysis.replay_models.content import (
        comparison as content_comparison,
    )

    return content_comparison.CONTENT


def _content_scenarios() -> Mapping:
    from continuum_swr_replay.analysis.replay_models.content import (
        simulation as content_simulation,
    )

    return content_simulation.SCENARIOS


def content_fit(
    cohort: Mapping,
    piece: Piece,
    settings: VisitRateSettings,
    table_sha256: Mapping,
    animal_fit: object | None,
    collinearity: bool = True,
) -> object:
    """One content series model's fit of one kind at one unit
    (``fit.fit_content_series``; the content family's
    :attr:`Family.fit`). A day whose fit ends at the step limit is recorded
    without a value."""
    from continuum_swr_replay.analysis.replay_models.content.fit import (
        fit_content_series,
    )

    return fit_content_series(
        cohort,
        model=piece.model,
        kind=KINDS[piece.kind],
        settings=settings,
        animal_fit=animal_fit,
        table_sha256=table_sha256,
        collinearity=collinearity,
        record_step_limit=True,
    )


def content_fit_family() -> series_io.FitFamily:
    """The content series' fits as ``series_io`` stores them: the family
    ``content`` and the digest of its table of models."""
    from continuum_swr_replay.analysis.replay_models.content import (
        models as content_models,
    )

    return series_io.FitFamily(
        "content", series_io.models_digest("content", content_models.ALL_MODELS)
    )


def save_content_fit(fit: object, path: Path, cohort: Mapping) -> Path:
    """Store a content fit (``series_io.save_fit`` with its family and the
    visit rules of ``cohort``, the cohort rows it was made from); a day fit's
    animal fit is stored first, beside it."""
    return series_io.save_fit(fit, path, content_fit_family(), cohort)


def _load_content(
    path: Path, cohort: Mapping, full: bool, memo: dict | None = None
) -> object:
    """:func:`load_content_fit` (``full`` False) or
    :func:`load_checked_content_fit` (``stored_designs.load_stored_fit``)."""
    from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
    from continuum_swr_replay.analysis.replay_models.content import fit as cf
    from continuum_swr_replay.analysis.replay_models.content.models import (
        ContentModel,
    )

    from .. import stored_designs as sd

    def rebuild(cohort: Mapping, *, kind: str, **given) -> dict:
        return cf.rebuild_designs(dict(cohort), **given)

    return sd.load_stored_fit(
        path,
        cohort,
        family=content_fit_family(),
        model_type=ContentModel,
        rebuild=rebuild,
        make_fit=cf.ContentSeriesFit,
        lik=GroupedSoftmax(),
        response=cc.RESPONSE,
        unit=cc.UNIT,
        full=full,
        memo=memo,
    )


def load_content_fit(path: Path, cohort: Mapping) -> object:
    """A stored content fit (``series_io.load_fit`` with its family) as a
    read takes it: each unit's design built again on ``cohort`` (the stored
    content rows of the fit's kind), its terms checked against its record
    (``fit.rebuild_designs``, ``stored_designs.rebuilt_designs``; no matrix
    of the rows, though the rebuild computes every term's columns on every
    row: about half the cost of the full check); a day fit with its animal
    fit."""
    return _load_content(path, cohort, full=False)


def load_checked_content_fit(
    path: Path, cohort: Mapping, memo: dict | None = None
) -> object:
    """As :func:`load_content_fit`, each unit's design fully checked
    (``stored_designs.checked_designs``): the reader of the checks and
    held-out stages and of the verify step. ``memo``: the fits checked before
    with the same cohort (``series_io.load_fit``)."""
    return _load_content(path, cohort, full=True, memo=memo)


#: The fields of a content cohort stored as JSON (every one but its rows).
CONTENT_COHORT_FIELDS = (
    "counts",
    "reference_log_duration",
    cc.NOT_AT_RISK_LEFT_OUT,
    "sessions_without_events",
)


def save_content_cohort(path: Path, rules: Mapping, stored: Mapping) -> Path:
    """Store one kind's content cohort (``series_io.save_cohort``): its rows
    (``cohort``, session key -> rows) as parquet and
    :data:`CONTENT_COHORT_FIELDS` as JSON, with the record of the rules it was
    made under (``rules``)."""
    return series_io.save_cohort(
        path,
        series_io.StoredCohort(
            {"rows": dict(stored["cohort"])},
            {},
            {name: stored[name] for name in CONTENT_COHORT_FIELDS},
        ),
        rules,
    )


def read_content_cohort(path: Path) -> dict:
    """A content cohort stored by :func:`save_content_cohort`: ``cohort``
    (session key -> rows, a ``series_io.StoredRows`` with the cohort's record
    of the rules, which :func:`load_content_fit` checks against the fit's) and
    :data:`CONTENT_COHORT_FIELDS`."""
    stored = series_io.load_cohort(path)
    rows = series_io.StoredRows(stored.tables.get("rows", {}), stored.rules)
    return {"cohort": rows, **stored.fields}


def event_shares(rows: pd.DataFrame) -> pd.DataFrame:
    """One session's events of one kind: ``event_id``, ``event_start_s`` and
    the share on each class of arm (``plain_shares.event_class_shares``), as
    ``content_weighted_rates`` reads them."""
    shares = ps.event_class_shares(rows)
    start = rows.groupby(cc.UNIT)[cc.EVENT_START].first()
    shares[cc.EVENT_START] = start.reindex(shares[cc.UNIT]).to_numpy()
    return shares


def rate_tables(
    cohort: dict[tuple, pd.DataFrame],
    bins: dict[tuple, CohortRows],
    other: Mapping[tuple, pd.DataFrame],
    ports: Mapping[tuple, np.ndarray],
) -> dict[str, pd.DataFrame]:
    """The ``rates`` stage's tables of one animal and kind (module docstring).

    Parameters
    ----------
    cohort : dict of (animal, session_date, epoch) to pd.DataFrame
        The content rows of one kind (the cohort stage's ``cohort``).
    bins : dict of (animal, session_date, epoch) to CohortRows
        The rate design's bins of the same sessions and kind.
    other : mapping of (animal, session_date, epoch) to pd.DataFrame
        The same animal's content rows of the other kind (empty when the run
        has not that kind): the past events of the other kind of
        ``successive_overlap``.
    ports : mapping of (animal, session_date, epoch) to np.ndarray
        The well of every visit of each session, in order.

    Returns
    -------
    dict of str to pd.DataFrame
        ``observed_shares`` (both clocks and the length) and
        ``content_weighted_rates`` (both clocks),
        ``observed_recency_shares``, ``observed_shares_by_second`` (the
        time since arrival in cells of ``plain_shares.WIDE_ARRIVAL_CELL_S``),
        ``successive_overlap`` (``checks.successive_overlap``: the overlap
        with the previous event of each kind) and
        ``observed_count_shares`` (``plain_shares.observed_count_shares``,
        by each count of ``series_form.PATCH_COUNTS``: Figure 5a, S5t),
        ``well_replay_rates`` and ``well_replay_slopes`` (how often a well of
        another patch is replayed by the visits since its last visit,
        ``content.well_replay_rates``), with ``fit_by`` ``"animal"``.
    """
    shares = {key: event_shares(rows) for key, rows in cohort.items()}
    observed = share_tables(cohort, cc.RESPONSE)
    return {
        "observed_shares": observed["shares"],
        "content_weighted_rates": pd.concat(
            [
                cwr.content_weighted_rates(bins, shares, ps.ARM_CLASSES, axis=axis)
                for axis in observed_cells.AXES
            ],
            ignore_index=True,
        ).assign(fit_by=RATES_FIT_BY),
        "observed_recency_shares": observed["recency_shares"],
        "observed_shares_by_second": observed["shares_by_second"],
        "successive_overlap": checks.successive_overlap(cohort, other).assign(
            fit_by=RATES_FIT_BY
        ),
        "observed_count_shares": pd.concat(
            [ps.observed_count_shares(cohort, count) for count in ps.PATCH_COUNTS],
            ignore_index=True,
        ).assign(fit_by=RATES_FIT_BY),
        "well_replay_rates": wrr.well_replay_rates(bins, cohort, ports).assign(
            fit_by=RATES_FIT_BY
        ),
        "well_replay_slopes": wrr.well_replay_slopes(bins, cohort, ports).assign(
            fit_by=RATES_FIT_BY
        ),
    }


def session_bins(
    tables: vt.Tables,
    key: tuple,
    kind: str,
    visit_time_cap_s: float | None,
    active_exclusions: tuple[str, ...] | None = None,
) -> CohortRows:
    """A session's bins of ``kind`` as the rate series' cohort step makes them
    (``visit_cohort.cohort_rows`` on its tables of the session, with the run's
    cap on the time since arrival and its analysis exclusions; the visits'
    value covariates are not read,
    as no bin's count or time depends on them)."""
    stops, events, experiences, excluded = tables.session(key)
    return vc.cohort_rows(
        stops,
        events,
        experiences,
        kind=kind,
        excluded_intervals=excluded,
        visit_time_cap_s=visit_time_cap_s,
        active_exclusions=active_exclusions,
    )


def bins_source(plan: rs.Plan):
    """(session key, kind) -> the rate design's bins (:func:`session_bins`)
    on the rate series' tables under the data root (read once per process),
    once the content series' tables are the bytes the plan recorded
    (``series_runner.check_inputs``, the tables only).

    Raises
    ------
    ValueError
        If a table is not the bytes the plan recorded.
    """
    rs.check_inputs(plan, vt.load_content_tables(), sources=False)
    tables = vt.load_tables()
    settings = plan.visit_settings(plan.fit_bys[0])
    cap, exclusions = settings.visit_time_cap_s, settings.analysis_exclusions
    return lambda key, kind: session_bins(tables, key, kind, cap, exclusions)


def session_ports(key: tuple) -> np.ndarray:
    """The well of every visit of a session, in order, from the content
    series' tables (read once per process; :func:`bins_source` checks them)."""
    experiences = prepare_port_experiences(vt.load_content_tables().experiences_of(key))
    return experiences["port"].to_numpy(dtype=np.int64)


def rates_piece(plan: rs.Plan, piece: sp.Piece, run_dir: Path, args) -> list[Path]:
    """One animal's and kind's ``rates`` tables (:func:`rate_tables`), from
    the animal's stored cohort of the kind and of the run's other rate kind
    (both made by its cohort piece, each refused unless that piece is ok and
    the file is the one it recorded)."""
    source = sp.Piece("cohort", piece.animal)

    def read(kind: str) -> dict:
        sp.require_source(run_dir, source, sp.cohort_path(run_dir, piece.animal, kind))
        return rs.read_cohort(plan, run_dir, piece.animal, kind)["cohort"]

    cohort = read(piece.kind)
    others = [k for k in plan.kinds if k in RATE_KINDS and k != piece.kind]
    other = read(others[0]) if others else {}
    bins_of = bins_source(plan)
    kind = rs.KINDS[piece.kind]
    bins = {key: bins_of(key, kind) for key in cohort}
    ports = {key: session_ports(key) for key in cohort}
    folder = Path(run_dir) / "readings" / piece.name
    tables = rate_tables(cohort, bins, other, ports)
    return rs.write_tables(plan, piece, folder, tables)


#: The ``rates`` stage's tables and the function that reads each over the
#: animals.
RATE_SUMMARIES = {
    "observed_shares": ps.summarize_observed_shares,
    "observed_shares_by_second": ps.summarize_observed_shares,
    "fitted_shares": ps.summarize_observed_shares,
    "fitted_shares_by_second": ps.summarize_observed_shares,
    "fitted_recency_shares": ps.summarize_observed_recency_shares,
    "successive_overlap": checks.summarize_successive_overlap,
    "content_weighted_rates": cwr.summarize_content_weighted_rates,
    "observed_recency_shares": ps.summarize_observed_recency_shares,
    "observed_count_shares": ps.summarize_observed_count_shares,
    "well_replay_rates": wrr.summarize_well_replay_rates,
    "well_replay_slopes": wrr.summarize_well_replay_slopes,
}


def rate_summaries(name: str, fit_by: str, part: pd.DataFrame, table) -> dict:
    """The ``rates`` stage's tables over the animals (``series_readings.summaries``'
    ``more``)."""
    if name not in RATE_SUMMARIES:
        return {}
    return {f"{name}__over_animals__{fit_by}": lambda: RATE_SUMMARIES[name](part)}


def summaries(tables: dict[str, pd.DataFrame], plan: rs.Plan) -> tuple[dict, dict]:
    """The readings over units (module docstring), and the errors by name
    (``series_readings.summaries`` with the content series' curve tables and
    the ``rates`` stage's summaries, then :func:`model_comparisons`)."""
    made, errors = series_readings.summaries(
        tables, CURVE_TABLES, rate_summaries, n_draws=plan.n_draws, seed=plan.seed
    )
    made.update(model_comparisons(made, errors))
    return made, errors


#: The content series (the plan's ``family`` ``content``).
FAMILIES["content"] = Family(
    "content",
    SERIES_STAGES,
    RATE_KINDS,
    _content_models,
    _content_scenarios,
    lambda: content_series_root(),
    "content_series",
    "content.simulation.draw_response",
    "each event's shares drawn on the real rows from a planted truth "
    "(content.simulation)",
    (
        "weak_prior_sd",
        "axis_constant_s",
        "visit_time_cap_s",
        "arrival_range_s",
        "analysis_exclusions",
    ),
    kind_models=lambda kind: _content_models(),
    plan_models=_content_models,
    # the base and the model with every term
    check_models=("C6", "joint"),
    pins_model_terms=True,
    heldout=_content_heldout,
    load_fit=load_content_fit,
    load_checked_fit=load_checked_content_fit,
    read_cohort=read_content_cohort,
    plan_script="fit_content_series.py",
    scripts=stage_scripts("content"),
    compared_models=lambda: _content_heldout().compared_models(),
    fit=content_fit,
    depends_on=heldout_parents,
    fit_record=fit_statuses,
    save_fit=save_content_fit,
    reading_tables=content_readings.reading_tables,
    summaries=summaries,
    checks=lazy(
        "continuum_swr_replay.analysis.replay_models.content.checks",
        "content_checks",
    ),
    check_tables=lambda: importlib.import_module(
        "continuum_swr_replay.analysis.replay_models.content.checks"
    ).CHECK_TABLES,
)
