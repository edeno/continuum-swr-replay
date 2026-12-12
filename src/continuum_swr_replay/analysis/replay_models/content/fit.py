"""The content series' fit: one model of one kind in every unit of the fit
(:func:`fit_content_series`, :class:`ContentSeriesFit`), by the shared fitter.
The models are ``models``; the rows, the unit step and the design ``design``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import pandas as pd

from continuum_swr_replay.analysis.regression.design import (
    Design,
    DesignCache,
)
from continuum_swr_replay.analysis.regression.likelihoods import GroupedSoftmax
from continuum_swr_replay.analysis.regression.record import FitRecord
from continuum_swr_replay.analysis.regression.sessions import (
    SessionKey,
    UnitDesign,
    fit_units,
)
from continuum_swr_replay.analysis.regression.terms import (
    term_reads,
)
from continuum_swr_replay.tables.session_keys import unit_key

from .. import declared_tests as dt
from .. import series_form as sf
from ..content_cohort import (
    KIND,
    PLACE,
    RESPONSE,
    REW_X_PLACE,
    UNIT,
)
from ..stored_designs import RebuiltUnit, rebuild_units
from .design import (
    AXIS_COUNTS,
    axis_counts,
    build_content_design,
    reference_arms,
    unit_rows,
)
from .models import (
    COUNT_CURVES,
    PER_DAY,
    REWARD_EFFECT_KEYS,
    ContentModel,
    model_spec,
    model_terms,
)

__all__ = [
    "ContentSeriesFit",
    "build_unit_design",
    "fit_content_series",
    "rebuild_designs",
]

# --- The fit -------------------------------------------------------------------


#: The rules by which a unit's design leaves a term out
#: (``series_form.unit_keys``): a count curve, or the reward-effect curve,
#: leaves a unit with no row where it applies (it can be centered on no row).
_UNIT_KEY_RULES: tuple[tuple[str, str, str], ...] = (
    *(
        (key, REW_X_PLACE[p], f"the unit has no row of rew:{p} 1")
        for p, key in REWARD_EFFECT_KEYS.items()
    ),
    *(
        (key, applies, "the unit has no row where the curve applies")
        for key, _, applies, _ in COUNT_CURVES
    ),
)


class ContentSeriesFit(NamedTuple):
    """One model's fit of one kind over a set of sessions, in the form of
    ``rate.fit.VisitRateFit`` (so that the rate series' readings over units
    read its tables).

    Attributes
    ----------
    spec : ContentModel
    kind : str
    settings : VisitRateSettings
    designs : dict of tuple to Design or None
        Each unit's design, by the unit's key; None for a unit not fitted.
    records : list of FitRecord
        One per unit, its ``model_settings`` naming the model, its terms, the
        terms left out, the penalty rule, the animal fit held from, the weak
        prior SD, the unit step's ``covariate_scale``, and whether the place
        levels are per day (:data:`PER_DAY`); its
        ``cohort_counts`` the unit step's ``neutral_filled``.
    animal_fit : ContentSeriesFit or None
        At a day or a session, the animal fit whose penalties the units hold.
    """

    spec: ContentModel
    kind: str
    settings: sf.VisitRateSettings
    designs: dict[tuple, Design | None]
    records: list[FitRecord]
    animal_fit: ContentSeriesFit | None = None

    @property
    def model(self) -> str:
        """The model's name."""
        return self.spec.name

    def design_of(self, record: FitRecord) -> Design | None:
        """The design of a record's unit (None for a unit not fitted)."""
        return self.designs[record.unit_key]


def _curve_names(spec: ContentModel, settings: sf.VisitRateSettings) -> tuple:
    return sf.curve_terms(model_terms(spec, settings))


def build_unit_design(
    own: Mapping[SessionKey, pd.DataFrame],
    *,
    spec: ContentModel,
    settings: sf.VisitRateSettings,
    built: dict[tuple, tuple[dict, dict]],
    count_axes: bool = True,
    cache: DesignCache | None = None,
    stored_basis: Mapping[str, Mapping] | None = None,
) -> UnitDesign:
    """One unit's rows prepared (:func:`unit_rows`) and its design built on
    them (:func:`build_content_design`), the builder
    :func:`fit_content_series` gives ``sessions.fit_units``; the unit step's
    record and the terms left out kept in ``built``.

    Parameters
    ----------
    own : mapping of (animal, session_date, epoch) to pd.DataFrame
        The unit's rows of each session, of one kind.
    spec : ContentModel
    settings : VisitRateSettings
    built : dict
        Unit key -> ``(the unit step's record, the terms left out)``,
        written here.
    count_axes : bool
        Whether the unit step's record carries :func:`axis_counts`.
    cache : DesignCache, optional
    stored_basis : mapping, optional
        The unit's stored basis record (``FitRecord.basis``): its curves'
        constraints are read from it, not computed (``design.build_design``).

    Returns
    -------
    UnitDesign
        The design (at the design's penalties) and the rows fitted.
    """
    plain = settings.plain()
    unit = unit_key(next(iter(own)), settings.fit_by)
    built[unit] = ({}, {})
    own, prepared = unit_rows(own, spec, settings)
    keys, left = sf.unit_keys(spec, list(own.values()), _UNIT_KEY_RULES)
    if count_axes:
        prepared[AXIS_COUNTS] = axis_counts(list(own.values()), spec, settings)
    built[unit] = (prepared, left)
    reduced = replace(spec, terms=keys)
    reads = [*term_reads(model_terms(reduced, plain)), UNIT]
    on = pd.concat([rows[reads] for rows in own.values()], ignore_index=True)
    references = reference_arms(own)
    return UnitDesign(
        build_content_design(reduced, on, plain, references, cache, stored_basis),
        own,
    )


def fit_content_series(
    sessions: Mapping[SessionKey, pd.DataFrame],
    *,
    model: str | ContentModel,
    kind: str,
    settings: sf.VisitRateSettings,
    animal_fit: ContentSeriesFit | None = None,
    table_sha256: Mapping[str, str] | None = None,
    collinearity: bool = True,
    count_axes: bool = True,
    record_step_limit: bool = False,
) -> ContentSeriesFit:
    """Fit one model of one kind in every unit of the sessions given.

    For each unit of ``settings.fit_by`` the rows are prepared
    (:func:`unit_rows`) and the design built on them
    (:func:`build_content_design`; a count curve with no row where it
    applies, and the reward-effect curve in a unit with no rewarded
    current-arm row (``rew:cur`` 1), is left out of the unit's design, with
    the reason). The loop over the
    units, each unit's fit (grouped softmax, one event per group) and the
    penalty rule are the shared fitter's (``sessions.fit_units``), each
    session with its own arm effects. At a day or a session the curves'
    penalties are held at the values the unit's animal fit chose
    (``animal_fit``, or fitted here first on the same sessions).

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        Each session's rows of ``kind`` (:meth:`content_cohort.ContentCohort.kind_rows`).
    model : str or ContentModel
    kind : {"SWR", "No SWR"}
    settings : VisitRateSettings
        The rate series' settings: the weak prior SD, the clocks' axis
        constant, the unit of the fit, held and start penalties.
    animal_fit : ContentSeriesFit, optional
    table_sha256 : mapping, optional
        Recorded.
    collinearity : bool
        As ``sessions.fit_units``.
    record_step_limit : bool
        As ``sessions.fit_units``: a day whose fit ends at the step limit has
        a record without a value. The full-data fits of a run are made so; a
        held-out fold fit is not (the held-out loop records the refusal).
    count_axes : bool
        Whether each unit's record carries :func:`axis_counts` (its
        ``cohort_counts``, :data:`AXIS_COUNTS`; an empty dict without). A fit
        whose curves' counts are not read may skip them.

    Returns
    -------
    ContentSeriesFit

    Raises
    ------
    ValueError
        If a session holds rows of another kind, or ``animal_fit`` is of
        another model, kind or settings.
    """
    spec = model_spec(model)
    if kind not in dt.KINDS:
        raise ValueError(f"kind must be one of {dt.KINDS}: {kind!r}")
    for key, rows in sessions.items():
        if not (rows[KIND] == kind).all():
            raise ValueError(f"session {'/'.join(key)} holds rows of another kind")
    animal_fit = sf.resolve_animal_fit(
        animal_fit,
        spec,
        kind,
        settings,
        lambda animal_settings: fit_content_series(
            sessions,
            model=spec,
            kind=kind,
            settings=animal_settings,
            table_sha256=table_sha256,
            collinearity=collinearity,
            count_axes=count_axes,
        ),
    )
    plain = settings.plain()
    # one cache for this call: the event-level check and each unit's fit read
    # each design column once
    cache = DesignCache()
    built: dict[tuple, tuple[dict, dict]] = {}

    unit_design = partial(
        build_unit_design,
        spec=spec,
        settings=settings,
        built=built,
        count_axes=count_axes,
        cache=cache,
    )

    fits = fit_units(
        unit_design,
        sessions,
        GroupedSoftmax(),
        model=spec.name,
        kind=kind,
        response=RESPONSE,
        unit=UNIT,
        table_sha256=dict(table_sha256 or {}),
        fit_by=settings.fit_by,
        reml_terms=_curve_names(spec, plain),
        held_log_penalties=settings.held_log_penalties,
        start_log_penalties=settings.start_log_penalties,
        penalties_from=None if animal_fit is None else animal_fit.records,
        cache=cache,
        collinearity=collinearity,
        record_step_limit=record_step_limit,
    )
    designs, records = {}, []
    for fit in fits:
        record = fit.record
        prepared, left = built.get(record.unit_key, ({}, {}))
        record = replace(
            record,
            cohort_counts={
                **record.cohort_counts,
                "neutral_filled": prepared.get("neutral_filled", {}),
                AXIS_COUNTS: prepared.get(AXIS_COUNTS, {}),
            },
            model_settings={
                **sf.model_settings(
                    spec,
                    settings,
                    left=left,
                    from_animal=fit.held_from,
                    start=fit.start,
                    covariate_scale=prepared.get("covariate_scale", {}),
                ),
                "place_levels_per_day": PLACE in PER_DAY,
            },
        )
        designs[record.unit_key] = fit.design
        records.append(record)
    return ContentSeriesFit(spec, kind, settings, designs, records, animal_fit)


def rebuild_designs(
    sessions: Mapping[SessionKey, pd.DataFrame],
    *,
    spec: ContentModel,
    settings: sf.VisitRateSettings,
    records: Sequence[FitRecord],
    fit: str = "the stored fit",
    cache: DesignCache | None = None,
) -> dict[tuple, RebuiltUnit | None]:
    """Every unit's design of a stored fit, built again: from the model's
    entry, the settings, the cohort rows and each record's stored
    constraints (``stored_designs.rebuild_units``, with
    :func:`build_unit_design`), at the penalties each unit was fitted with.
    ``stored_designs.check_unit`` checks each against its record.

    Parameters
    ----------
    sessions : mapping of (animal, session_date, epoch) to pd.DataFrame
        The stored cohort rows of the fit's kind, as the fit was given them.
    spec : ContentModel
        The model fitted (``ContentSeriesFit.spec``).
    settings : VisitRateSettings
        The fit's settings.
    records : sequence of FitRecord
        The stored fit's records.
    fit : str
        The stored fit's name in a refusal.
    cache : DesignCache, optional
        Given to each unit's build (``build_unit_design``).

    Returns
    -------
    dict of tuple to RebuiltUnit or None

    Raises
    ------
    RebuiltDesignMismatch
        If the units, or a unit's refusal, are not the stored fit's.
    """
    built: dict[tuple, tuple[dict, dict]] = {}

    def build(
        own: Mapping[SessionKey, pd.DataFrame], stored_basis: Mapping[str, Mapping]
    ) -> tuple[UnitDesign, dict, dict]:
        given = build_unit_design(
            own,
            spec=spec,
            settings=settings,
            built=built,
            count_axes=False,
            cache=cache,
            stored_basis=stored_basis,
        )
        prepared, left = built[unit_key(next(iter(own)), settings.fit_by)]
        return given, left, prepared.get("covariate_scale", {})

    return rebuild_units(sessions, records, build, fit_by=settings.fit_by, fit=fit)
