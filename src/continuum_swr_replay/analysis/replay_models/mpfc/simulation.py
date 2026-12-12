"""A simulated response for the mPFC series: each cell's spikes drawn on the
real rows of a recording day from a planted truth.

Only the outcome is drawn. The rows, the visits, the event sets and every
covariate are the day's own (``rows.DayRows``), so the design, the fit
and the readings are the series' real functions (``design``, ``fit``, ``readings``). Every
reading of every model has a truth (:func:`truth_table`), or a stated reason
why it has none.

THE PLANTED RATE of cell ``c`` on row ``j`` (:func:`log_rate_without_history`
and :func:`forward_counts`), in log spikes per row::

    log(row length) + log rate[c, epoch]
      + a_arr[c] g_arr(t_arr) + rew (a_rew[c] + a_rc[c] g_rc(t_arr))
      + a_leave[c] g_leave(t_leave) + a_well[c, well]          (the base)
      + sum over the planted responses r of
            sum over r's events e within 250 ms of the row's center
                w_e f_r,c(center - start_e)                    (the events)
      + sum over the cell's own spikes in the bins within 150 ms before
            the row (rows or lead-in bins) of h(lag)           (own history)

- ``g_arr``, ``g_rc``, ``g_leave``: fixed shapes over the clocks (s), held
  flat beyond each clock's basis range in the run (``series_form.clock_basis``:
  the arrival clock's to the run's ``arrival_range_s``, carried by the
  planted day, :attr:`PlantedDay.arrival_range_s`), as the model's curves are (:data:`ARRIVAL_TAU_S`, :data:`REWARD_CURVE_TAU_S`,
  :data:`LEAVING_TAU_S`). Each cell has its own amplitudes and well levels.
- ``f_r,c``: a Gaussian bump over the lag (s), a FUNCTION of the lag, not
  basis coefficients, so a planted curve need not lie in the kernel's basis:
  ``size exp(-(lag - peak)^2 / (2 width^2))``. A share of cells respond to
  each planted response, with either sign, their own size, peak and width
  (:class:`Nuisance`); the others have ``f = 0``. The events reached and the
  lag are those of the model's kernel (``design.kernel_columns``: the
  events of the row's epoch whose start, or ``E_swr@lfp``'s ripple start,
  lies within 250 ms of the row's center).
- ``w_e``: 1 for an unweighted response; for a response weighted by ``m``
  (``current``, ``near_well``, ``near_trunk``, ``far_trunk``, ``rec``,
  ``rew``), the event's ``m`` less the mean of ``m`` over the
  day's events of the set with a value that reach a row the fit keeps (the
  model's own centering, ``design.centered_weights``), 0 for an event
  without a value. So an unweighted and a weighted response on one set
  plant ``f + (m - mean) g``: the response at the mean weight and its change
  per raw unit of the weight. For a response on a share weight
  (``models.SHARE_WEIGHTS``: the event's share on one arm), ``w_e`` is the
  share itself, not centered, as the model's place-difference term reads it:
  the nine arm responses of a kind planted together give an event the
  share-weighted mix of them (the ``place`` scenario).
- Responses to overlapping events add on the log scale (the model's rule; a
  default, :data:`OVERLAP_RULE`).
- ``h``: the own-history curve (:class:`OwnHistoryShape`: a refractory dip,
  an optional burst bump, an optional hard refractory period), read at the
  lags the model's own-history columns use (``design.OwnHistory``: lag
  ``k`` bins of one row length, ``k`` = 1 to ``OwnHistory.n_lags``, over the
  history support: the rows and the day's lead-in bins,
  ``rows.lead_in_bins``, never before the epoch's first bin).
- On a lead-in bin (not a row) the planted log rate is the log of its length,
  the cell's log rate of the epoch and the own history: the visit terms and
  the responses are defined on the rows only, so they are not planted there.

THE DRAW (:func:`draw_response`), forward in time: the own history reads the
cell's DRAWN spikes, so the bins of the history support of a cell (its rows
and the lead-in bins, in time order within each epoch,
:func:`history_support`) are drawn in order, all cells of a chunk at once (a
JAX ``lax.scan`` over the support on the CPU, :func:`forward_counts`); the
counts drawn on the lead-in bins feed the history of the bins after them as
the model reads them, and are stored with the day (``lead_in_counts``);
cells are independent given the planted rates, so chunks of cells are drawn
apart (in threads). A row's count is the Poisson quantile of a uniform
(:func:`poisson_quantile`) at its expected count (the model's likelihood), or,
with ``likelihood="bernoulli"``, 1 when the uniform is above ``exp(-mu)``, the
probability ``1 - exp(-rate dt)`` (at most one spike per row, on the same
uniform: the Bernoulli count is the Poisson count capped at 1 where the
rates agree). Without an own history no row waits for another, and the
quantiles are taken at once.

Measured on a synthetic day of 2.4 million rows (4 epochs of 200 visits of
6 s, 2,400 events) with the default own history, ``every_effect``, on CPU
(2026-12-02): 128 cells in one thread took 110 s (2.8 million cell-rows per
s, peak memory 8.0 GB); 500 cells in 4 threads of 128 cells took 108 s
(11.1 million cell-rows per s, peak memory 28.5 GB). A chunk holds its
rows' log rates and uniforms in float64 (2.5 GB each for 128 cells), so the
memory grows with ``cell_chunk`` times ``n_threads``.

THE RANDOM STREAMS are keyed by the data set's seed, the recording day, the
cell's id and a purpose (the cell's rates, its base, each planted response,
its spikes on the rows, its spikes on the lead-in bins), never by the
scenario. The rows' uniforms are one stream and the lead-in bins' another
(:func:`spike_uniforms`, :func:`lead_in_uniforms`), so drawing the lead-in
takes no number of the rows' stream: without an own history the rows' counts
are those drawn without a lead-in. Two scenarios that plant the same term
give each cell the same parameters of it, and a cell's uniforms are the same
in every scenario, so where two scenarios' rates agree on a row their counts
agree (common random numbers).

THE TRUTH (:func:`truth_table`): for each model, cell and reading of
``readings`` the planted value on the reading's scale and the model's
centering, or why there is none (module constants and the function's
docstring).

Every size below is the author's default, of plausible size, not a value
measured on the real cells; :class:`Nuisance` collects those to be replaced
by values measured on the real cells.
"""

from __future__ import annotations

import dataclasses
import zlib
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import ndtr

from continuum_swr_replay.analysis.regression.runtime import float64_kernel, in_float64
from continuum_swr_replay.analysis.regression.terms import term_name

from .. import series_form as sf
from . import design as mpfc_design
from . import models as mpfc_models
from . import readings as mpfc_readings
from . import rows as mr

__all__ = [
    "ARRIVAL_TAU_S",
    "LEAVING_TAU_S",
    "MAX_COUNT",
    "MEASURED",
    "NUISANCES",
    "Nuisance",
    "OVERLAP_RULE",
    "OwnHistoryShape",
    "PlantedDay",
    "PlantedResponse",
    "REWARD_CURVE_TAU_S",
    "ResponseCells",
    "SCENARIOS",
    "STRONG_OWN_HISTORY",
    "Scenario",
    "SimulatedDay",
    "TruthTables",
    "draw_response",
    "forward_counts",
    "log_rate_without_history",
    "HistorySupport",
    "history_support",
    "lead_in_uniforms",
    "plant_day",
    "poisson_quantile",
    "spike_uniforms",
    "truth_table",
]

# --- The planted shapes -----------------------------------------------------------------

#: The arrival shape ``g_arr(t) = exp(-t / tau)`` (s): a cell's firing changes
#: most just after the first poke-in.
ARRIVAL_TAU_S = 2.0
#: The reward-effect shape ``g_rc(t) = exp(-t / tau)`` over time since arrival
#: (s), on the rows with ``rew`` 1.
REWARD_CURVE_TAU_S = 3.0
#: The leaving shape ``g_leave(t) = exp(-t / tau)`` over time until the final
#: poke-out (s).
LEAVING_TAU_S = 0.5

#: How the responses to overlapping events combine (a default): they add on
#: the log scale, the model's own rule.
OVERLAP_RULE = "the responses of overlapping events add on the log scale"

#: The largest count of a row: a uniform above the Poisson CDF there gives
#: this count (counted, :attr:`SimulatedDay.n_at_max_count`).
MAX_COUNT = 15


def _clamped(clock: str, t: np.ndarray, settings: sf.VisitRateSettings) -> np.ndarray:
    """``t`` clamped to the clock's basis range in a run of ``settings``
    (``series_form.clock_basis``)."""
    lo, hi, _ = sf.clock_basis(clock, settings)
    return np.clip(np.asarray(t, dtype=float), lo, hi)


def _arrival_settings(arrival_range_s: float) -> sf.VisitRateSettings:
    return sf.VisitRateSettings(arrival_range_s=arrival_range_s)


def _arrival_shape(t: np.ndarray, arrival_range_s: float) -> np.ndarray:
    t = _clamped(sf.ARRIVAL, t, _arrival_settings(arrival_range_s))
    return np.exp(-t / ARRIVAL_TAU_S)


def _reward_shape(t: np.ndarray, arrival_range_s: float) -> np.ndarray:
    t = _clamped(sf.ARRIVAL, t, _arrival_settings(arrival_range_s))
    return np.exp(-t / REWARD_CURVE_TAU_S)


def _leaving_shape(t: np.ndarray) -> np.ndarray:
    # the leaving clock's range does not depend on the run's settings
    t = _clamped(sf.LEAVING, t, sf.VisitRateSettings())
    return np.exp(-t / LEAVING_TAU_S)


@dataclass(frozen=True)
class OwnHistoryShape:
    """The own-history curve: the log rate ratio of a row with one earlier
    spike of the cell at ``lag`` (s) against a row with none within 150 ms.

    ``h(lag) = refractory_size exp(-lag / refractory_tau_s)
    + burst_size exp(-(lag - burst_peak_s)^2 / (2 burst_width_s^2))``, and
    minus infinity (no spike) at lags up to ``hard_refractory_s``. The
    defaults are the author's (a soft refractory dip, no burst, no hard
    refractory period), to be replaced by a shape measured on the real cells.
    """

    refractory_size: float = -3.0
    refractory_tau_s: float = 0.004
    burst_size: float = 0.0
    burst_peak_s: float = 0.008
    burst_width_s: float = 0.003
    hard_refractory_s: float = 0.0

    def __call__(self, lag: np.ndarray) -> np.ndarray:
        """``h`` at the lags (s), shape of ``lag``; ``-inf`` within the hard
        refractory period."""
        lag = np.asarray(lag, dtype=float)
        out = self.refractory_size * np.exp(-lag / self.refractory_tau_s)
        if self.burst_size:
            out = out + self.burst_size * np.exp(
                -0.5 * ((lag - self.burst_peak_s) / self.burst_width_s) ** 2
            )
        return np.where(lag <= self.hard_refractory_s + 1e-12, -np.inf, out)


#: The strong own history of :data:`SCENARIOS`' ``own_history_only``: a deep,
#: longer refractory dip and a burst bump at 8 ms.
STRONG_OWN_HISTORY = OwnHistoryShape(
    refractory_size=-5.0, refractory_tau_s=0.006, burst_size=1.5
)


@dataclass(frozen=True)
class Nuisance:
    """How the planted cells vary, the values to be replaced by those measured
    on the real cells (every value here is the author's default).

    Attributes
    ----------
    median_rate_hz, rate_log_sd : float
        A cell's rate (Hz) is log-normal: median 5 Hz, log SD 1.
    epoch_log_sd : float
        Each epoch's log rate differs from the cell's by a Normal draw of this
        SD (0.2).
    own_history : callable or None
        The own-history curve ``h(lag)`` of every cell
        (:class:`OwnHistoryShape`); None for none.
    share_responding : float
        The probability that a cell responds to a planted response (0.3),
        drawn for each cell and response.
    response_median, response_log_sd : float
        The size of a response at its peak (absolute log rate ratio) is
        log-normal: median 0.5, log SD 0.5; its sign is + or - with
        probability 1/2.
    peak_range_s, width_range_s : tuple of float
        A response's peak lag (s, uniform in -50 to 100 ms) and width (its SD,
        s, uniform in 15 to 40 ms): the bump is near zero at +/-250 ms, where
        the kernel is held at zero.
    weight_median : mapping of str to float
        A weighted response's median size per raw unit of the weight:
        ``current``, ``near_well``, ``near_trunk`` and ``far_trunk`` (shares,
        0 to 1) 0.8, ``rec`` (a share times a centered log count of trials)
        0.8, ``rew`` (0/1) 0.5.
    visit_sd : mapping of str to float
        The SD over cells of each base amplitude (log rate ratio): the
        arrival shape 0.3, ``rew`` 0.3, the reward-effect shape 0.2, the
        leaving shape 0.2, each well's level 0.15.
    """

    median_rate_hz: float = 5.0
    rate_log_sd: float = 1.0
    epoch_log_sd: float = 0.2
    own_history: Callable[[np.ndarray], np.ndarray] | None = field(
        default_factory=OwnHistoryShape
    )
    share_responding: float = 0.3
    response_median: float = 0.5
    response_log_sd: float = 0.5
    peak_range_s: tuple[float, float] = (-0.05, 0.10)
    width_range_s: tuple[float, float] = (0.015, 0.04)
    weight_median: Mapping[str, float] = field(
        default_factory=lambda: {
            "current": 0.8,
            "near_well": 0.8,
            "near_trunk": 0.8,
            "far_trunk": 0.8,
            "rec": 0.8,
            "rew": 0.5,
        }
    )
    visit_sd: Mapping[str, float] = field(
        default_factory=lambda: {
            "arrival": 0.3,
            "rew": 0.3,
            "reward_curve": 0.2,
            "leaving": 0.2,
            "well": 0.15,
        }
    )


#: The nuisance values with the rate distribution measured on the real cells
#: (DIAGNOSTIC counts of 2026-12-03, by the project lead's permission M24:
#: each of the 2,648 day-cells' spikes per epoch on its analyzed rows, no
#: model fitted; a scratch count, not kept in the repository): the
#: rate over the day's rows has median 1.68 Hz and its natural log an SD of
#: 1.71 (394 cells under 1,000 spikes, 82 under 100), and a cell's log rate
#: varies across its epochs with a median SD of 0.244. Every other value is
#: the author's default: the lead ruled out setting the own history's shape
#: from the real cells (2026-12-03).
MEASURED = Nuisance(median_rate_hz=1.68, rate_log_sd=1.71, epoch_log_sd=0.244)

#: The nuisance values a run can name (``fit_mpfc_series.py plan --nuisance``).
NUISANCES: dict[str, Nuisance] = {"author": Nuisance(), "measured": MEASURED}

# --- The scenarios ----------------------------------------------------------------------


@dataclass(frozen=True)
class PlantedResponse:
    """A response planted on an event set, optionally weighted.

    Attributes
    ----------
    event_set : str
        One of ``rows.EVENT_SETS``.
    weight : str or None
        One of ``models.WEIGHTS``, or of ``models.SHARE_WEIGHTS`` on a kind of
        ``models.PLACE_SETS`` (a share response, the event's share on one
        arm, not centered: :attr:`is_share`).
    width_range_s : tuple of float or None
        The widths (s) of this response's bumps; None for the nuisance's.
    stream : str or None
        The event set whose unweighted draw of each cell's response (whether
        it responds, its sign, size, peak and width) this response takes;
        None for its own set's and weight's. ``lfp_truth`` takes
        ``E_nonlocal``'s, so that it and ``nonlocal_truth`` plant the same
        cells' responses on different events (paired mirrors); the ``place``
        scenario's nine arm responses of a kind take the kind's, so they
        differ only by ``scale``.
    scale : float
        Multiplies each cell's drawn size (1 for every scenario but
        ``place``, whose arms differ by it).
    """

    event_set: str
    weight: str | None = None
    width_range_s: tuple[float, float] | None = None
    stream: str | None = None
    scale: float = 1.0

    def __post_init__(self) -> None:
        if self.is_share:
            mpfc_models.PlaceTerm(self.event_set)  # checks the set
        else:
            mpfc_models.KernelTerm(self.event_set, self.weight)  # checks both

    @property
    def is_share(self) -> bool:
        """Whether the weight is an arm's share (``models.SHARE_WEIGHTS``)."""
        return self.weight in mpfc_models.SHARE_WEIGHTS

    @property
    def term(self) -> mpfc_models.KernelTerm:
        """The model's kernel on the same events and weight (not for a share
        response, which the model holds in its place-difference term).

        Raises
        ------
        ValueError
            For a share response.
        """
        if self.is_share:
            raise ValueError(f"{self.key}: a share response has no kernel of its own")
        return mpfc_models.KernelTerm(self.event_set, self.weight)

    @property
    def key(self) -> str:
        """The model's term key of that kernel; for a share response, a label
        of the same form (no model has such a term: the place-difference term
        ``models.place_key`` holds it)."""
        return mpfc_models.kernel_key(self.event_set, self.weight)


@dataclass(frozen=True)
class Scenario:
    """One scenario: the base and own history (always planted) and the
    responses.

    Attributes
    ----------
    tests : str
        What it tests.
    failure : str
        What would count as a failure.
    responses : tuple of PlantedResponse
    visit_scale : float
        Multiplies every base amplitude's SD.
    own_history : callable or None
        The own-history curve in place of the nuisance's; None to keep it.
    rate_range_hz : tuple of float or None
        Cell rates log-uniform over this range (Hz) in place of the
        nuisance's log-normal.
    """

    tests: str
    failure: str
    responses: tuple[PlantedResponse, ...] = ()
    visit_scale: float = 1.0
    own_history: Callable[[np.ndarray], np.ndarray] | None = None
    rate_range_hz: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        keys = [(r.event_set, r.weight) for r in self.responses]
        if len(set(keys)) != len(keys):
            raise ValueError("a response is planted twice")


def _both(weight: str | None) -> tuple[PlantedResponse, ...]:
    return PlantedResponse("E_swr", weight), PlantedResponse("E_noswr", weight)


#: The ``place`` scenario's size of each arm's response, relative to the
#: kind's drawn response: three times on arm 0 (a leaf arm) and arm 7 (a
#: trunk arm), once on the other seven (the author's choice).
PLACE_SCALES: dict[str, float] = {
    w: (3.0 if w in ("arm_0", "arm_7") else 1.0) for w in mpfc_models.SHARE_WEIGHTS
}


def _place(kind: str) -> tuple[PlantedResponse, ...]:
    """A kind's nine arm responses: each cell's drawn response to the kind
    (one draw, ``stream``) times the arm's scale (:data:`PLACE_SCALES`), on
    the event's share on the arm, not centered."""
    return tuple(
        PlantedResponse(kind, w, stream=kind, scale=PLACE_SCALES[w])
        for w in mpfc_models.SHARE_WEIGHTS
    )


#: The scenarios, by name.
SCENARIOS: dict[str, Scenario] = {
    "nothing": Scenario(
        "the false-positive rate: the cells' baselines, the visit terms and the "
        "own history only, no response to any event",
        "a kernel's band excludes zero for more cells than its level allows; "
        "a held-out comparison favors a model with a kernel",
    ),
    "every_effect": Scenario(
        "recovery with every term of the joint model planted: responses to SWR "
        "and No SWR events (drawn apart, so they differ), to LFP-only SWRs, and "
        "the six weights (the five content weights: the shares on the current "
        "arm, the other well of the patch, the patch's trunk and the other "
        "patches' trunks, and the recency of the visited far wells; and "
        "reward) on both kinds",
        "a kernel's band misses the truth for more cells than its level "
        "allows; the kernel difference is not recovered",
        (
            *_both(None),
            PlantedResponse("E_lfp_only"),
            *_both("current"),
            *_both("near_well"),
            *_both("near_trunk"),
            *_both("far_trunk"),
            *_both("rec"),
            *_both("rew"),
        ),
    ),
    "swr_only": Scenario(
        "a response to SWR events alone: does the No SWR kernel, or the "
        "LFP-only kernel, take a part of it?",
        "the No SWR or the LFP-only kernel called a response above its "
        "false-positive rate",
        (PlantedResponse("E_swr"),),
    ),
    "noswr_only": Scenario(
        "a response to No SWR events alone: does the SWR kernel take a part of it?",
        "the SWR kernel called a response above its false-positive rate",
        (PlantedResponse("E_noswr"),),
    ),
    "lfp_only_only": Scenario(
        "a response to the LFP's SWRs with no non-local event alone: do the "
        "non-local kernels take a part of it?",
        "an SWR or No SWR kernel called a response above its false-positive rate",
        (PlantedResponse("E_lfp_only"),),
    ),
    "content_only": Scenario(
        "the response changes with the event's share on the current arm alone "
        "(zero at the mean share): do the reward weights, or the shares on the "
        "other well of the patch and the trunks, take it?",
        "a reward, near-well or trunk weighted kernel called "
        "above its false-positive rate, or the content one not recovered",
        _both("current"),
    ),
    "near_well_only": Scenario(
        "the response changes with the event's share on the arm of the other "
        "well of the current patch alone: do the current-arm or trunk weights "
        "take it?",
        "a current-arm or trunk weighted kernel called above its "
        "false-positive rate, or the near-well one not recovered",
        _both("near_well"),
    ),
    "recency_only": Scenario(
        "the response changes with the recency of the visited far wells the "
        "event represents alone (``rec``; events with no such arm have rec 0): "
        "do the share weights take it?",
        "a current-arm, near-well or trunk weighted kernel "
        "called above its false-positive rate, or the recency one not recovered",
        _both("rec"),
    ),
    "reward_only": Scenario(
        "the response changes with reward on the visit alone: do the content "
        "weights, or the base's reward terms, take it?",
        "a content weighted kernel called above its false-positive rate",
        _both("rew"),
    ),
    "equal_kinds": Scenario(
        "the same response, cell by cell, to SWR events, No SWR events and the "
        "LFP's SWRs with no non-local event (one draw for the three, "
        "PlantedResponse.stream): in the matched-count control (Q-lfp-only "
        "matched) the shares of responding cells of the three matched kernels "
        "agree within noise, while on every event (Q-lfp-only) the two "
        "non-local kernels, on more events, call more cells",
        "the matched shares differ beyond noise, or the matched non-local "
        "shares are not below the shares on every event",
        tuple(
            PlantedResponse(s, stream="E_nonlocal")
            for s in ("E_swr", "E_noswr", "E_lfp_only")
        ),
    ),
    "lfp_truth": Scenario(
        "one response on every SWR of the LFP, at the ripple's start, and on "
        "nothing else: the held-out comparison of Q-event against Q-lfp must "
        "favor Q-lfp, and Q-lfp-start must beat Q-kinds",
        "Q-event preferred to Q-lfp, or Q-kinds to Q-lfp-start, on held-out data",
        # the same cells' responses as nonlocal_truth's (its mirror)
        (PlantedResponse("E_lfp", stream="E_nonlocal"),),
    ),
    "nonlocal_truth": Scenario(
        "the mirror: one response on every non-local event at its own start: "
        "Q-event must beat Q-lfp, Q-kinds must beat Q-lfp-start, and the two "
        "kinds' kernels must agree",
        "Q-lfp preferred to Q-event on held-out data, or the kind difference "
        "called above its false-positive rate",
        (PlantedResponse("E_nonlocal"),),
    ),
    "slow_visit_only": Scenario(
        "a strong arrival curve and reward effect (the base three times its "
        "spread) and no event response: how much of it does a kernel take on "
        "the session-only base, against the full base?",
        "a kernel on the full base called above its false-positive rate",
        visit_scale=3.0,
    ),
    "own_history_only": Scenario(
        "strong refractoriness and bursting and no event response: how much "
        "of it does a kernel take without the own history (B0, B5), against "
        "the full base?",
        "a kernel on the full base called above its false-positive rate",
        own_history=STRONG_OWN_HISTORY,
    ),
    "outside_basis": Scenario(
        "a response to SWR events 3 to 8 ms wide, sharper than the kernel's "
        "knots (every 25 ms) can follow: the bias of the kernel's peak and of "
        "its time",
        "a peak of the wrong sign, or a peak time off by more than a knot spacing",
        (PlantedResponse("E_swr", width_range_s=(0.003, 0.008)),),
    ),
    "place": Scenario(
        "the response to an event depends on the arm it represents (the place "
        "models, the project lead, 2026-12-11): each kind's response is the "
        "share-weighted mix of nine arm responses, the cell's response to the "
        "kind three times larger on arms 0 and 7 (PLACE_SCALES): does Q-place's "
        "place-difference term recover the arms' responses, and does "
        "Q-place-content put none of it in the centered content weights?",
        "an arm's response or difference band misses the truth for more cells "
        "than its level allows; a content weighted kernel of Q-place-content "
        "called above its false-positive rate",
        (*_place("E_swr"), *_place("E_noswr")),
    ),
    "place_only": Scenario(
        "a response to each kind and its change with the share on the current "
        "well's arm (current), with no other dependence on the arm: in "
        "Q-place-content the arm differences of a kind must hold zero while "
        "the current kernel holds the change",
        "the arm differences of Q-place-content differ from zero beyond noise, "
        "or its current kernel is not recovered",
        (*_both(None), *_both("current")),
    ),
    "low_rate": Scenario(
        "cells at 0.1 to 1 Hz with responses to both kinds: do the fits end "
        "with a finite maximum, are the curves shrunk toward zero rather than "
        "given the wrong sign, does the false-positive rate hold?",
        "fits not kept; a peak of the wrong sign more often than the "
        "false-positive rate; a kernel with nothing planted called above it",
        _both(None),
        rate_range_hz=(0.1, 1.0),
    ),
}

# --- The planted day ----------------------------------------------------------------------


def _hash(*parts: object) -> int:
    return zlib.crc32("/".join(str(p) for p in parts).encode())


def _rng(seed: int, day: tuple[str, str], cell: int, *purpose: object):
    """The stream of one data set, day, cell and purpose (not the scenario)."""
    return np.random.default_rng([int(seed), _hash(*day), int(cell), _hash(*purpose)])


def spike_uniforms(
    seed: int, day: tuple[str, str], cell: int, n_rows: int
) -> np.ndarray:
    """The uniforms a cell's counts are drawn from, one per row, shape
    ``(n_rows,)``: the cell's stream of the data set and day (drawn in
    blocks of rows by :func:`draw_response`, the same numbers)."""
    return _rng(seed, day, cell, "spikes").random(n_rows)


def lead_in_uniforms(
    seed: int, day: tuple[str, str], cell: int, n_lead_in: int
) -> np.ndarray:
    """The uniforms a cell's counts on the lead-in bins are drawn from, one
    per bin in the day's order of ``lead_in``, shape ``(n_lead_in,)``: a
    stream of its own, apart from the rows' (:func:`spike_uniforms`)."""
    return _rng(seed, day, cell, "lead-in spikes").random(n_lead_in)


@dataclass(frozen=True)
class ResponseCells:
    """One planted response's bump in each cell.

    Attributes
    ----------
    size : np.ndarray, shape (n_cells,)
        At the peak (log rate ratio; per raw unit of the weight for a weighted
        response); 0 for a cell that does not respond.
    peak_s, width_s : np.ndarray, shape (n_cells,)
    """

    size: np.ndarray
    peak_s: np.ndarray
    width_s: np.ndarray

    def __call__(self, lag: np.ndarray, cells: np.ndarray | None = None) -> np.ndarray:
        """The bumps at the lags (s) of the cells (positions), shape
        ``(n_lags, n_cells)``."""
        cells = np.arange(self.size.size) if cells is None else np.asarray(cells)
        lag = np.asarray(lag, dtype=float)[:, None]
        z = (lag - self.peak_s[cells]) / self.width_s[cells]
        return self.size[cells] * np.exp(-0.5 * z**2)


@dataclass(frozen=True)
class PlantedDay:
    """A scenario's planted truth on one day (:func:`plant_day`).

    Attributes
    ----------
    day : tuple of str
        ``(animal, session_date)``.
    scenario : Scenario
    seed : int
    cell_ids : np.ndarray of int, shape (n_cells,)
        ``rows.CELL``, in the day's order.
    sessions : list of tuple
        The day's epochs, in the order of their rows.
    log_rate_hz : np.ndarray, shape (n_cells, n_epochs)
        Each cell's log rate (Hz) in each epoch with every other term zero.
    visit : dict of str to np.ndarray
        ``"arrival"``, ``"rew"``, ``"reward_curve"``, ``"leaving"``: shape
        ``(n_cells,)``; ``"well"``: shape ``(n_cells, 6)`` (well 0 to 5).
    responses : dict of PlantedResponse to ResponseCells
    own_history : callable or None
    weight_means : dict of PlantedResponse to float
        A weighted response's centering constant: the model's
        (``design.centered_weights``), the mean of the weight over the
        set's events that reach a row the fit keeps (NaN unweighted or with
        no such event); for a share response (not centered) the mean share
        over those events, which the planted weights do not read
        (:func:`truth_table` does).
    arrival_range_s : float
        The run's arrival range (s; ``VisitRateSettings.arrival_range_s``):
        the planted shapes over the time since arrival are flat beyond it,
        as the model's arrival basis is.
    """

    day: tuple[str, str]
    scenario: Scenario
    seed: int
    cell_ids: np.ndarray
    sessions: list[tuple]
    log_rate_hz: np.ndarray
    visit: dict[str, np.ndarray]
    responses: dict[PlantedResponse, ResponseCells]
    own_history: Callable[[np.ndarray], np.ndarray] | None
    weight_means: dict[PlantedResponse, float]
    arrival_range_s: float


def _weights(
    events: pd.DataFrame,
    response: PlantedResponse,
    *,
    rows: pd.DataFrame | None = None,
    weight_mean: float | None = None,
) -> tuple[np.ndarray, float]:
    """Each event's ``w_e`` and the centering constant: the model's rule
    (``design.centered_weights``), over the events that reach one of
    ``rows`` or at ``weight_mean``; for a share response the share itself
    (0 without a start or a share) and NaN."""
    if response.is_share:
        start = events[mpfc_models.start_column_of(response.event_set)].to_numpy(
            dtype=float
        )
        share = pd.to_numeric(events[response.weight], errors="coerce").to_numpy(
            dtype=float
        )
        use = np.isfinite(start) & np.isfinite(share)
        return np.where(use, share, 0.0), np.nan
    weight, _, mean = mpfc_design.centered_weights(
        events, response.term, weight_mean, rows=rows
    )
    return weight, mean


def _mean_share(
    events: pd.DataFrame, response: PlantedResponse, rows: pd.DataFrame
) -> float:
    """A share response's mean share over the set's events with a start and
    a share that reach one of ``rows`` (the events a model's kernel on the set
    is built from): the weight of its arm's response in the response a plain
    kernel on the set reads (:func:`truth_table`). NaN with no such event."""
    start = events[mpfc_models.start_column_of(response.event_set)].to_numpy(
        dtype=float
    )
    share = pd.to_numeric(events[response.weight], errors="coerce").to_numpy(
        dtype=float
    )
    use = np.isfinite(start) & np.isfinite(share)
    _, event, _ = mpfc_design.kernel_pairs(rows, events, np.where(use, start, np.nan))
    over = np.unique(event)
    return float(share[over].mean()) if over.size else np.nan


def _kept_rows(day: mr.DayRows) -> pd.DataFrame:
    """The rows a fit of the day keeps (``design.prepare_day``: the
    support rule of the epochs' baselines), over which the model centers a
    weighted kernel."""
    return mpfc_design.prepare_day(
        dataclasses.replace(
            day,
            counts=day.counts[:, :0],
            lead_in_counts=np.asarray(day.lead_in_counts)[:, :0],
        )
    ).rows


def plant_day(
    day: mr.DayRows,
    scenario: Scenario | str,
    *,
    seed: int,
    nuisance: Nuisance | None = None,
    arrival_range_s: float | None = None,
) -> PlantedDay:
    """Draw the planted parameters of each cell of a day.

    Parameters
    ----------
    day : rows.DayRows
    scenario : Scenario or str
    seed : int
        The data set's seed.
    nuisance : Nuisance, optional
        The defaults when None.
    arrival_range_s : float, optional
        The run's arrival range (s); the series' default
        (``models.default_settings``) when None.

    Returns
    -------
    PlantedDay
    """
    scenario = SCENARIOS[scenario] if isinstance(scenario, str) else scenario
    nuisance = Nuisance() if nuisance is None else nuisance
    if arrival_range_s is None:
        arrival_range_s = mpfc_models.default_settings().arrival_range_s
    key = mr.day_of(day.rows)
    sessions, _ = mr.epoch_codes(day.rows)
    cell_ids = day.cells[mr.CELL].to_numpy(dtype=np.int64)
    n, n_epochs = cell_ids.size, len(sessions)
    log_rate = np.zeros((n, n_epochs))
    visit = {k: np.zeros(n) for k in ("arrival", "rew", "reward_curve", "leaving")}
    visit["well"] = np.zeros((n, len(mpfc_models.WELLS)))
    for b, cell in enumerate(cell_ids.tolist()):
        rng = _rng(seed, key, cell, "rate")
        z, z_epoch = rng.standard_normal(), rng.standard_normal(n_epochs)
        if scenario.rate_range_hz is None:
            base = np.log(nuisance.median_rate_hz) + nuisance.rate_log_sd * z
        else:
            lo, hi = np.log(scenario.rate_range_hz)
            base = lo + (hi - lo) * float(ndtr(z))
        log_rate[b] = base + nuisance.epoch_log_sd * z_epoch
        rng = _rng(seed, key, cell, "visit")
        for name in ("arrival", "rew", "reward_curve", "leaving"):
            sd = nuisance.visit_sd[name] * scenario.visit_scale
            visit[name][b] = sd * rng.standard_normal()
        sd = nuisance.visit_sd["well"] * scenario.visit_scale
        visit["well"][b] = sd * rng.standard_normal(len(mpfc_models.WELLS))
    responses: dict[PlantedResponse, ResponseCells] = {}
    weight_means: dict[PlantedResponse, float] = {}
    kept = (
        _kept_rows(day)
        if any(r.weight is not None for r in scenario.responses)
        else None
    )
    for response in scenario.responses:
        size, peak, width = np.zeros(n), np.zeros(n), np.zeros(n)
        # a share response (not centered) is a response at share 1: the
        # size of an unweighted response
        median = (
            nuisance.response_median
            if response.weight is None or response.is_share
            else nuisance.weight_median[response.weight]
        )
        widths = response.width_range_s or nuisance.width_range_s
        for b, cell in enumerate(cell_ids.tolist()):
            rng = _rng(
                seed,
                key,
                cell,
                "response",
                response.stream or response.event_set,
                None if response.stream else response.weight,
            )
            u_resp, u_sign, z_size, u_peak, u_width = (
                rng.random(),
                rng.random(),
                rng.standard_normal(),
                rng.random(),
                rng.random(),
            )
            responds = u_resp < nuisance.share_responding
            sign = 1.0 if u_sign < 0.5 else -1.0
            magnitude = median * np.exp(nuisance.response_log_sd * z_size)
            size[b] = sign * magnitude * response.scale if responds else 0.0
            peak[b] = (
                nuisance.peak_range_s[0] + u_peak * np.diff(nuisance.peak_range_s)[0]
            )
            width[b] = widths[0] + u_width * (widths[1] - widths[0])
        responses[response] = ResponseCells(size, peak, width)
        weight_means[response] = (
            _mean_share(day.events[response.event_set], response, kept)
            if response.is_share
            else _weights(
                day.events[response.event_set],
                response,
                rows=kept,
                weight_mean=np.nan if response.weight is None else None,
            )[1]
        )
    own = (
        scenario.own_history
        if scenario.own_history is not None
        else nuisance.own_history
    )
    return PlantedDay(
        day=key,
        scenario=scenario,
        seed=int(seed),
        cell_ids=cell_ids,
        sessions=sessions,
        log_rate_hz=log_rate,
        visit=visit,
        responses=responses,
        own_history=own,
        weight_means=weight_means,
        arrival_range_s=float(arrival_range_s),
    )


# --- The rate without the own history --------------------------------------------------


@dataclass(frozen=True)
class _Pairs:
    """A response's (row, event) pairs within the half-width, sorted by row:
    the row, the lag (s) and ``w_e``."""

    row: np.ndarray
    lag: np.ndarray
    weight: np.ndarray


def _pairs(
    rows: pd.DataFrame,
    events: pd.DataFrame,
    response: PlantedResponse,
    weight_mean: float,
) -> _Pairs:
    """The (row, event) pairs of a response: the model's reach
    (``design.kernel_pairs``), less the events of weight zero; a
    weighted response's weights centered at ``weight_mean``."""
    start = events[mpfc_models.start_column_of(response.event_set)].to_numpy(
        dtype=float
    )
    w, _ = _weights(events, response, weight_mean=weight_mean)
    row, event, lag = mpfc_design.kernel_pairs(rows, events, start)
    keep = w[event] != 0
    row, event, lag = row[keep], event[keep], lag[keep]
    order = np.argsort(row, kind="stable")
    return _Pairs(row[order], lag[order], w[event][order])


@dataclass
class _DayInputs:
    """What the rate of every cell of a day reads, made once."""

    offset: np.ndarray
    epoch: np.ndarray
    arrival: np.ndarray
    rew: np.ndarray
    reward_curve: np.ndarray
    leaving: np.ndarray
    well: np.ndarray
    pairs: dict[PlantedResponse, _Pairs]


def _day_inputs(day: mr.DayRows, planted: PlantedDay) -> _DayInputs:
    rows = day.rows
    sessions, epoch = mr.epoch_codes(rows)
    if sessions != planted.sessions:
        raise ValueError("the planted day is of other epochs")
    t_arr = rows[sf.ARRIVAL].to_numpy(dtype=float)
    rew = rows[sf.REWARD].to_numpy(dtype=float)
    well = rows[sf.WELL].to_numpy(dtype=float)
    if not np.isin(well, mpfc_models.WELLS).all():
        raise ValueError("a row's well is not one of the six")
    return _DayInputs(
        offset=np.log((rows["bin_end_s"] - rows["bin_start_s"]).to_numpy(dtype=float)),
        epoch=epoch,
        arrival=_arrival_shape(t_arr, planted.arrival_range_s),
        rew=rew,
        reward_curve=rew * _reward_shape(t_arr, planted.arrival_range_s),
        leaving=_leaving_shape(rows[sf.LEAVING].to_numpy(dtype=float)),
        well=well.astype(np.int64),
        pairs={
            r: _pairs(rows, day.events[r.event_set], r, planted.weight_means[r])
            for r in planted.scenario.responses
        },
    )


def _log_rate_block(
    inputs: _DayInputs, planted: PlantedDay, cells: np.ndarray, start: int, stop: int
) -> np.ndarray:
    """The log expected count without the own history of the cells
    (positions) on the rows ``start:stop``, shape ``(stop - start, n)``."""
    v = planted.visit
    rows = slice(start, stop)
    out = (
        inputs.offset[rows, None] + planted.log_rate_hz[cells][:, inputs.epoch[rows]].T
    )
    out += inputs.arrival[rows, None] * v["arrival"][cells]
    out += inputs.rew[rows, None] * v["rew"][cells]
    out += inputs.reward_curve[rows, None] * v["reward_curve"][cells]
    out += inputs.leaving[rows, None] * v["leaving"][cells]
    out += v["well"][cells][:, inputs.well[rows]].T
    for response, pairs in inputs.pairs.items():
        bumps = planted.responses[response]
        responding = np.flatnonzero(bumps.size[cells] != 0)
        if not responding.size:
            continue
        p0, p1 = np.searchsorted(pairs.row, [start, stop])
        if p1 == p0:
            continue
        values = bumps(pairs.lag[p0:p1], cells[responding]) * pairs.weight[p0:p1, None]
        scatter = sparse.csr_matrix(
            (np.ones(p1 - p0), (pairs.row[p0:p1] - start, np.arange(p1 - p0))),
            shape=(stop - start, p1 - p0),
        )
        out[:, responding] += scatter @ values
    return out


def log_rate_without_history(
    day: mr.DayRows, planted: PlantedDay, cells: Sequence[int] | None = None
) -> np.ndarray:
    """The planted log expected count of each row (log rate per second plus
    the log of the row's length) without the own history.

    Parameters
    ----------
    day : rows.DayRows
    planted : PlantedDay
        Of the same day.
    cells : sequence of int, optional
        Positions among the day's cells; all when None.

    Returns
    -------
    np.ndarray, shape (n_rows, n_cells)
    """
    cells = np.arange(planted.cell_ids.size) if cells is None else np.asarray(cells)
    inputs = _day_inputs(day, planted)
    return _log_rate_block(inputs, planted, cells, 0, len(day.rows))


# --- The forward draw ---------------------------------------------------------------------


def poisson_quantile(
    u: np.ndarray, mu: np.ndarray, max_count: int = MAX_COUNT
) -> np.ndarray:
    """The Poisson quantile of ``u`` at mean ``mu``: the number of ``k`` in
    ``0 .. max_count - 1`` whose CDF is below ``u`` (the count, capped at
    ``max_count``). Broadcasts; integer counts."""
    u, mu = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(mu, dtype=float))
    return _quantile_count(u, mu, max_count, np).astype(np.int64)


def _quantile_count(u, mu, max_count: int, xp):
    """:func:`poisson_quantile`'s count with the array module ``xp`` (NumPy,
    or ``jax.numpy`` inside the forward draw), as floats of ``mu``'s type."""
    p = xp.exp(-mu)
    cdf = p
    y = xp.zeros_like(mu)
    for k in range(max_count):
        y = y + (u > cdf)
        p = p * mu / (k + 1)
        cdf = cdf + p
    return y


@dataclass(frozen=True)
class HistorySupport:
    """The bins a day's forward draw runs over (:func:`history_support`).

    Attributes
    ----------
    lags : np.ndarray, shape (n_lags,)
        ``k * step`` (s) for ``k`` = 1 to ``OwnHistory.n_lags``.
    new_run : np.ndarray of bool, shape (n_support,)
        True on the first bin of a run of the support (consecutive bins of
        one epoch): no earlier bin's spike reaches it.
    row_position : np.ndarray of int, shape (n_rows,)
        Each row's position in the support.
    lead_in_position : np.ndarray of int, shape (n_lead_in,)
        Each lead-in bin's position in the support.
    lead_in_epoch : np.ndarray of int, shape (n_lead_in,)
        Each lead-in bin's epoch among the rows' epochs (``epoch_codes``).
    lead_in_offset : np.ndarray, shape (n_lead_in,)
        The log of each lead-in bin's length (s).
    """

    lags: np.ndarray
    new_run: np.ndarray
    row_position: np.ndarray
    lead_in_position: np.ndarray
    lead_in_epoch: np.ndarray
    lead_in_offset: np.ndarray

    @property
    def n_support(self) -> int:
        return int(self.new_run.size)


def history_support(day: mr.DayRows) -> HistorySupport:
    """The history support of a day in time order and the own history's lags,
    from ``design.OwnHistory`` (the model's own rule).

    Raises
    ------
    ValueError
        If a lead-in bin's epoch has no row.
    """
    n_rows, n_lead = len(day.rows), len(day.lead_in)
    own = mpfc_design.OwnHistory(
        day.rows,
        np.zeros((n_rows, 0), dtype=np.uint8),
        day.lead_in,
        np.zeros((n_lead, 0), dtype=np.uint8),
    )
    sessions, _ = mr.epoch_codes(day.rows)
    epoch = mr.event_epochs(day.lead_in, sessions)
    if (epoch < 0).any():
        raise ValueError("a lead-in bin's epoch has no row")
    length = (day.lead_in["bin_end_s"] - day.lead_in["bin_start_s"]).to_numpy(
        dtype=float
    )
    return HistorySupport(
        lags=np.arange(1, own.n_lags + 1) * own.step,
        new_run=own.reach == 0,
        row_position=own.row_position,
        lead_in_position=own.lead_in_position,
        lead_in_epoch=epoch,
        lead_in_offset=np.log(length),
    )


@float64_kernel(static_argnames=("n_hard", "bernoulli", "max_count", "keep_history"))
def _scan(buffer, eta, u, new, history, *, n_hard, bernoulli, max_count, keep_history):
    """The rows of a chunk of cells in order: ``buffer`` (n_lags, n_cells),
    the counts of the last ``n_lags`` rows (row ``j - 1`` first)."""
    hard = (jnp.arange(history.shape[0]) < n_hard)[:, None]

    def step(buf, x):
        e, uu, starts = x
        buf = jnp.where(starts, 0.0, buf)
        hist = history @ buf
        mu = jnp.exp(e + hist)
        if n_hard:
            mu = jnp.where(jnp.any(hard & (buf > 0), axis=0), 0.0, mu)
        if bernoulli:
            y = (uu > jnp.exp(-mu)).astype(jnp.float64)
        else:
            y = _quantile_count(uu, mu, max_count, jnp)
        buf = jnp.concatenate([y[None], buf[:-1]], axis=0)
        return buf, ((y, hist) if keep_history else y)

    return jax.lax.scan(step, buffer, (eta, u, new))


#: Rows per call of the scan (the last block padded to it): one compiled
#: program per chunk width.
_ROW_BLOCK = 1 << 17


@in_float64
def forward_counts(
    eta: np.ndarray,
    u: np.ndarray,
    new_piece: np.ndarray,
    history: np.ndarray,
    *,
    likelihood: str = "poisson",
    return_history: bool = False,
    max_count: int = MAX_COUNT,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Draw counts bin by bin, the own history read from the drawn counts.

    Bin ``j``'s expected count is ``exp(eta[j] + sum_k history[k - 1]
    y[j - k])`` over ``k`` = 1 to ``n_lags`` with bin ``j - k`` in bin ``j``'s
    run (``new_piece`` starts a run: no earlier bin's spike reaches it); a
    ``-inf`` value of ``history`` makes the expected count zero while a spike
    is at that lag (a hard refractory period, the leading lags only). The bins
    are a day's history support in time order (:func:`history_support`) or
    any run of bins.

    Parameters
    ----------
    eta : np.ndarray, shape (n_bins, n_cells)
        The log expected count without the own history.
    u : np.ndarray, shape (n_bins, n_cells)
        The uniforms.
    new_piece : np.ndarray of bool, shape (n_bins,)
    history : np.ndarray, shape (n_lags,)
        ``h`` at lag ``k`` rows, ``k`` = 1 to ``n_lags``.
    likelihood : {"poisson", "bernoulli"}
    return_history : bool
        Also return the own-history term of each row (``-inf`` entries of
        ``history`` read as 0 there).
    max_count : int

    Returns
    -------
    counts : np.ndarray of uint8, shape (n_bins, n_cells)
    own : np.ndarray, shape (n_bins, n_cells)
        With ``return_history``.
    """
    if likelihood not in ("poisson", "bernoulli"):
        raise ValueError(f"likelihood must be poisson or bernoulli: {likelihood!r}")
    eta = np.asarray(eta, dtype=float)
    u = np.asarray(u, dtype=float)
    history = np.asarray(history, dtype=float)
    blocked = np.isneginf(history)
    n_hard = int(blocked.sum())
    if n_hard and not blocked[:n_hard].all():
        raise ValueError("the hard refractory lags must lead the history")
    finite = np.where(blocked, 0.0, history)
    n, k = eta.shape
    counts = np.zeros((n, k), dtype=np.uint8)
    own = np.zeros((n, k)) if return_history else None
    buffer = jnp.zeros((history.size, k))
    for start in range(0, n, _ROW_BLOCK):
        stop = min(start + _ROW_BLOCK, n)
        pad = _ROW_BLOCK - (stop - start) if n > _ROW_BLOCK else 0
        e = np.pad(eta[start:stop], ((0, pad), (0, 0)))
        uu = np.pad(u[start:stop], ((0, pad), (0, 0)))
        nw = np.pad(np.asarray(new_piece[start:stop], dtype=bool), (0, pad))
        buffer, out = _scan(
            buffer,
            jnp.asarray(e),
            jnp.asarray(uu),
            jnp.asarray(nw),
            jnp.asarray(finite),
            n_hard=n_hard,
            bernoulli=likelihood == "bernoulli",
            max_count=max_count,
            keep_history=return_history,
        )
        y = out[0] if return_history else out
        counts[start:stop] = np.asarray(y)[: stop - start].astype(np.uint8)
        if return_history:
            own[start:stop] = np.asarray(out[1])[: stop - start]
    return (counts, own) if return_history else counts


@dataclass(frozen=True)
class SimulatedDay:
    """A drawn day (:func:`draw_response`).

    Attributes
    ----------
    day : rows.DayRows
        The real rows, lead-in bins and events with the drawn counts on the
        rows and the lead-in bins; ``cells``' ``n_spikes_day`` the drawn
        spikes on the rows.
    planted : PlantedDay
    likelihood : str
    n_at_max_count : int
        Row-cell counts at :data:`MAX_COUNT` (the quantile capped there).
    own_history : np.ndarray or None, shape (n_rows, n_cells)
        Each row's own-history term (with ``return_history``).
    """

    day: mr.DayRows
    planted: PlantedDay
    likelihood: str
    n_at_max_count: int
    own_history: np.ndarray | None = None


def _history_values(
    own: Callable[[np.ndarray], np.ndarray] | None, lags: np.ndarray
) -> np.ndarray:
    if own is None:
        return np.zeros(lags.size)
    return np.asarray(own(lags), dtype=float)


def draw_response(
    day: mr.DayRows,
    scenario: Scenario | str,
    *,
    seed: int,
    nuisance: Nuisance | None = None,
    likelihood: str = "poisson",
    cell_chunk: int = 128,
    n_threads: int = 1,
    return_history: bool = False,
    arrival_range_s: float | None = None,
) -> SimulatedDay:
    """Draw every cell's spikes on a day's rows and lead-in bins from a
    scenario's planted truth (module docstring, THE DRAW).

    Parameters
    ----------
    day : rows.DayRows
        The real rows, lead-in bins and event sets; its counts are not read.
    scenario : Scenario or str
    seed : int
        The data set's seed.
    nuisance : Nuisance, optional
    likelihood : {"poisson", "bernoulli"}
        Poisson counts per row (the model's likelihood), or at most one
        spike per row.
    cell_chunk : int
        Cells drawn together (128 was the fastest per cell on the CPU).
    n_threads : int
        Chunks drawn at once.
    return_history : bool
        Keep each row's own-history term.
    arrival_range_s : float, optional
        The run's arrival range (s; :func:`plant_day`).

    Returns
    -------
    SimulatedDay
    """
    planted = plant_day(
        day, scenario, seed=seed, nuisance=nuisance, arrival_range_s=arrival_range_s
    )
    inputs = _day_inputs(day, planted)
    n_rows, n_cells = len(day.rows), planted.cell_ids.size
    support = history_support(day)
    n_lead = support.lead_in_position.size
    history = _history_values(planted.own_history, support.lags)
    forward = bool(np.any(history != 0))
    counts = np.zeros((n_rows, n_cells), dtype=np.uint8)
    lead_in_counts = np.zeros((n_lead, n_cells), dtype=np.uint8)
    own = np.zeros((n_rows, n_cells)) if return_history else None

    def chunk(cells: np.ndarray) -> int:
        ids = [int(planted.cell_ids[b]) for b in cells]
        eta = _log_rate_block(inputs, planted, cells, 0, n_rows)
        u = np.column_stack([spike_uniforms(seed, planted.day, c, n_rows) for c in ids])
        # a lead-in bin: the epoch's rate and the own history only
        eta_lead = (
            support.lead_in_offset[:, None]
            + planted.log_rate_hz[cells][:, support.lead_in_epoch].T
        )
        u_lead = np.column_stack(
            [lead_in_uniforms(seed, planted.day, c, n_lead) for c in ids]
        ).reshape(n_lead, cells.size)
        if forward:
            # the support in time order: rows and lead-in bins in one draw
            e = np.empty((support.n_support, cells.size))
            uu = np.empty_like(e)
            e[support.row_position], e[support.lead_in_position] = eta, eta_lead
            uu[support.row_position], uu[support.lead_in_position] = u, u_lead
            del eta, eta_lead, u, u_lead
            out = forward_counts(
                e,
                uu,
                support.new_run,
                history,
                likelihood=likelihood,
                return_history=return_history,
            )
            y, hist = out if return_history else (out, None)
            y_lead = y[support.lead_in_position]
            y = y[support.row_position]
            hist = None if hist is None else hist[support.row_position]
        else:

            def drawn(u: np.ndarray, eta: np.ndarray) -> np.ndarray:
                mu = np.exp(eta)
                return (
                    poisson_quantile(u, mu)
                    if likelihood == "poisson"
                    else (u > np.exp(-mu)).astype(np.int64)
                ).astype(np.uint8)

            y, y_lead = drawn(u, eta), drawn(u_lead, eta_lead)
            hist = np.zeros_like(eta) if return_history else None
        counts[:, cells] = y
        lead_in_counts[:, cells] = y_lead
        if return_history:
            own[:, cells] = hist
        return int((y == MAX_COUNT).sum())

    chunks = [
        np.arange(i, min(i + cell_chunk, n_cells))
        for i in range(0, n_cells, cell_chunk)
    ]
    if n_threads > 1:
        with ThreadPoolExecutor(n_threads) as pool:
            at_max = sum(pool.map(chunk, chunks))
    else:
        at_max = sum(chunk(c) for c in chunks)
    cells = day.cells.copy()
    cells["n_spikes_day"] = counts.sum(axis=0, dtype=np.int64)
    drawn = mr.DayRows(
        cells=cells,
        rows=day.rows,
        counts=counts,
        events=day.events,
        lead_in=day.lead_in,
        lead_in_counts=lead_in_counts,
        left_out=day.left_out,
        event_counts=day.event_counts,
        dropped_windows=day.dropped_windows,
        recency_center=day.recency_center,
    )
    return SimulatedDay(drawn, planted, likelihood, at_max, own)


# --- The truth ---------------------------------------------------------------------------

#: The physical events of each set: an SWR-overlapping non-local event with
#: its ripple (``swr``), a non-local event with no SWR (``noswr``), an SWR of
#: the LFP with no non-local event (``lfp_only``). Two sets share events when
#: their atoms meet.
_ATOMS: dict[str, frozenset[str]] = {
    "E_nonlocal": frozenset({"swr", "noswr"}),
    "E_swr": frozenset({"swr"}),
    "E_swr@lfp": frozenset({"swr"}),
    "E_noswr": frozenset({"noswr"}),
    "E_lfp": frozenset({"swr", "lfp_only"}),
    "E_lfp_only": frozenset({"lfp_only"}),
    # the matched-count sets are parts of their kind's events
    **{
        part: frozenset({atom})
        for atom, kind in (("swr", "E_swr"), ("noswr", "E_noswr"))
        for part in mr.MATCHED_SETS[kind]
    },
}

#: The sets whose events are the union of other sets' events, at the same
#: starts: a response planted on the whole is a sum of kernels on its parts.
_PARTS: dict[str, tuple[str, ...]] = {
    "E_nonlocal": ("E_swr", "E_noswr"),
    **mr.MATCHED_SETS,
}


def _parent_sets(event_set: str) -> list[str]:
    """The sets ``event_set`` is a part of (:data:`_PARTS`), nearest first."""
    out, here = [], event_set
    while True:
        up = [whole for whole, parts in _PARTS.items() if here in parts]
        if not up:
            return out
        here = up[0]
        out.append(here)


#: The column ``truth_of`` of :func:`truth_table`.
TRUTH_OF = (
    "the planted log rate of the day's rows, read as the model reads the term: "
    "a kernel at a lag is the planted response on its set (on E_swr and E_noswr "
    "each for one planted on E_nonlocal), per raw unit of the centered weight "
    "for a weighted kernel; a clock curve is the planted shape times the cell's "
    "amplitude less its mean over the day's rows; the reward effect is rew plus "
    "its curve; a well level is less the mean of the day's wells"
)


@dataclass(frozen=True)
class TruthTables:
    """The truth of a planted day (:func:`truth_table`).

    Attributes
    ----------
    readings : pd.DataFrame
        One row per model, cell, reading, term and point.
    cells : pd.DataFrame
        One row per model, kernel (or kernel difference) and cell: whether
        the cell truly responds, its peak time and sign.
    population : pd.DataFrame
        One row per model, kernel, statistic and point: the mean and the SD
        over the day's cells of the truth at each lag, and the share of
        cells that respond.
    """

    readings: pd.DataFrame
    cells: pd.DataFrame
    population: pd.DataFrame


def _unweighted_kernels(model: mpfc_models.MpfcModel) -> set[str]:
    return {
        p.event_set
        for key in model.terms
        for p in mpfc_models.TERMS[key].build(mpfc_models.default_settings())
        if isinstance(p, mpfc_models.KernelTerm) and p.weight is None
    }


def _representable(event_set: str, kernels: set[str]) -> bool:
    """A response planted on the set is a sum of the model's kernels: a
    kernel on the set, or on each of its parts (:data:`_PARTS`)."""
    return event_set in kernels or (
        event_set in _PARTS
        and all(_representable(p, kernels) for p in _PARTS[event_set])
    )


def _carries(kernel_set: str, planted_set: str, kernels: set[str]) -> bool:
    """A kernel on ``kernel_set`` reads a response planted (unweighted) on
    ``planted_set``: the same set, or a set it is a part of with no kernel of
    the model on that set or on a set between the two."""
    if planted_set == kernel_set:
        return True
    up = _parent_sets(kernel_set)
    if planted_set not in up:
        return False
    between = up[: up.index(planted_set) + 1]
    return not (set(between) & kernels)


def _planted_keys(planted: PlantedDay) -> list[tuple[str, Callable[[set, set], bool]]]:
    """Each planted term with the test that a model holds it (its unweighted
    kernel sets, its term keys)."""
    out: list[tuple[str, Callable]] = [(mpfc_models.SESSION_KEY, lambda k, t: True)]
    v = planted.visit
    for key, planted_here in (
        (mpfc_models.ARRIVAL_KEY, v["arrival"]),
        (mpfc_models.REWARD_KEY, v["rew"]),
        (mpfc_models.REWARD_EFFECT_KEY, v["reward_curve"]),
        (mpfc_models.LEAVING_KEY, v["leaving"]),
        (mpfc_models.WELL_KEY, v["well"]),
    ):
        if np.any(planted_here != 0):
            out.append((key, lambda k, t, key=key: key in t))
    if np.any(_history_values(planted.own_history, mpfc_models.OWN_GRID_S) != 0):
        out.append((mpfc_models.OWN_KEY, lambda k, t: mpfc_models.OWN_KEY in t))
    for r, bumps in planted.responses.items():
        if not np.any(bumps.size != 0):
            continue
        if r.weight is None:
            out.append((r.key, lambda k, t, s=r.event_set: _representable(s, k)))
        elif r.is_share:
            held = mpfc_models.place_key(r.event_set)
            out.append((r.key, lambda k, t, held=held: held in t))
        else:
            out.append((r.key, lambda k, t, key=r.key: key in t))
    return out


def _long(
    cell_ids: np.ndarray,
    values: np.ndarray,
    points: np.ndarray,
    why: np.ndarray | str,
    **columns: object,
) -> pd.DataFrame:
    """One row per cell and point of ``values`` (n_cells, n_points)."""
    n_cells, n_points = values.shape
    why = np.broadcast_to(np.asarray(why, dtype=object), values.shape)
    return pd.DataFrame(
        {
            mr.CELL: np.repeat(cell_ids, n_points),
            **columns,
            "point": np.tile(np.asarray(points, dtype=float), n_cells),
            "truth": values.ravel(),
            "why_no_truth": why.ravel(),
        }
    )


def truth_table(
    day: mr.DayRows,
    planted: PlantedDay,
    *,
    models: Sequence[str | mpfc_models.MpfcModel] | None = None,
    settings: sf.VisitRateSettings | None = None,
    rows: pd.DataFrame | None = None,
) -> TruthTables:
    """The planted truth of every reading of every model, per cell.

    - ``kernel`` (``readings.kernel_curves``; term the kernel's design
      name, point the lag on ``KERNEL_GRID_S``): an unweighted kernel's truth
      is the sum of the planted responses on its set (a response planted on
      ``E_nonlocal`` is the truth of ``E_swr``'s and ``E_noswr``'s kernels in
      a model with both); a weighted kernel's is the planted weighted
      response on its set and weight, per raw unit of the centered weight;
      zero where nothing is planted. When a response is planted on a set
      that is no sum of the model's kernels (``E_lfp`` in Q-kinds,
      ``E_nonlocal`` in Q-lfp), every kernel of the model on a set that
      shares events with it (:data:`_ATOMS`) has no truth: its estimand
      mixes the planted response with others. A weighted response missing
      from a model is an omitted term of mean zero over the set's events: the
      unweighted kernel's truth stays the planted response at the mean weight.
      Planted arm responses (share responses, ``PlantedResponse.is_share``)
      ``r_a`` on a kind: in a model with the kind's place-difference term
      (``models.PlaceTerm``, the nine arms in the term), the kind's plain
      kernel is the plain truth above plus the equal-weight mean of the
      ``r_a``; an arm's difference ``d(<set>:arm_<a>)`` is ``r_a`` less that
      mean, and its response ``k(<set>:arm_<a>)`` the plain kernel's truth
      plus the difference. In a model without the term, the plain kernel
      reads them at the mean shares (each ``r_a`` times its mean share over
      the set's events that reach a kept row); a planted arm response on a
      set the model has neither a plain kernel nor the term on makes the
      kernels on sets that share its events have no truth.
    - ``kernel_difference`` (``kernel_difference_curves``, SWR less No SWR):
      the difference of the two kernels' truths.
    - ``own_history`` (``own_history_curves``, lags on ``OWN_GRID_S``): the
      planted ``h``; none within a hard refractory period (minus infinity).
    - ``clock`` (``clock_curves``; term the curve's name, point s on the
      clock's grid): a clock curve is the cell's amplitude times the planted
      shape (flat beyond the basis range) less its mean over the day's rows,
      the model's centering; ``reward_effect`` is ``rew``'s amplitude plus the
      reward-effect amplitude times its shape (it does not depend on the
      centering).
    - ``simple`` (``simple_values``; term the estimand): ``rew`` is ``rew``'s
      amplitude plus the reward-effect curve's mean over the rows with
      ``rew`` 1 (the coefficient beside a curve centered there); a well's
      level is its planted level less the mean of the levels of the wells
      with a row.

    ``specified`` is True when the model holds every planted term (the
    base's, the own history, each response); ``missing_terms`` lists those it
    lacks: a reading of a model that lacks one has the truth above, the
    value of the term in the model with every planted term.

    Parameters
    ----------
    day : rows.DayRows
    planted : PlantedDay
        Of the same day (:func:`plant_day` or :attr:`SimulatedDay.planted`).
    models : sequence, optional
        Names of ``models.MODELS`` or ``VARIANTS``, or models; every one
        of both when None.
    settings : VisitRateSettings, optional
        The clocks' grids; the defaults when None. Its arrival range must be
        the planted day's (:attr:`PlantedDay.arrival_range_s`).
    rows : pd.DataFrame, optional
        The rows the fit keeps, over which the clock curves are centered
        (``design.PreparedDay.rows`` when an epoch was left out);
        ``day.rows`` when None.

    Returns
    -------
    TruthTables

    Raises
    ------
    ValueError
        If the settings' arrival range is not the planted day's (the truth
        would be read on another basis than the shapes were planted on).
    """
    settings = mpfc_models.default_settings() if settings is None else settings
    if float(settings.arrival_range_s) != planted.arrival_range_s:
        raise ValueError(
            f"the settings' arrival range is {settings.arrival_range_s} s, the "
            f"planted day's {planted.arrival_range_s} s"
        )
    arrival_range_s = planted.arrival_range_s
    rows = day.rows if rows is None else rows
    if models is None:
        models = [*mpfc_models.MODELS, *mpfc_models.VARIANTS]
    specs = [mpfc_models.model_of(m) for m in models]
    cells = planted.cell_ids
    n = cells.size
    v = planted.visit
    grid = mpfc_models.KERNEL_GRID_S

    # the base's truths, the same in every model that has the term
    t_arr = rows[sf.ARRIVAL].to_numpy(dtype=float)
    t_leave = rows[sf.LEAVING].to_numpy(dtype=float)
    rew_rows = rows[sf.REWARD].to_numpy(dtype=float) == 1
    arr_grid = sf.clock_grid(sf.ARRIVAL, settings)
    leave_grid = sf.clock_grid(sf.LEAVING, settings)
    pieces = {
        key: mpfc_models.TERMS[key].build(settings)[0]
        for key in (mpfc_models.ARRIVAL_KEY, mpfc_models.LEAVING_KEY)
    }
    clocks = {
        mpfc_models.ARRIVAL_KEY: (
            term_name(pieces[mpfc_models.ARRIVAL_KEY]),
            arr_grid,
            np.outer(
                v["arrival"],
                _arrival_shape(arr_grid, arrival_range_s)
                - _arrival_shape(t_arr, arrival_range_s).mean(),
            ),
        ),
        mpfc_models.LEAVING_KEY: (
            term_name(pieces[mpfc_models.LEAVING_KEY]),
            leave_grid,
            np.outer(
                v["leaving"],
                _leaving_shape(leave_grid) - _leaving_shape(t_leave).mean(),
            ),
        ),
        mpfc_models.REWARD_EFFECT_KEY: (
            "reward_effect",
            arr_grid,
            v["rew"][:, None]
            + np.outer(v["reward_curve"], _reward_shape(arr_grid, arrival_range_s)),
        ),
    }
    rew_curve_mean = (
        _reward_shape(t_arr[rew_rows], arrival_range_s).mean()
        if rew_rows.any()
        else np.nan
    )
    rew_truth = v["rew"] + v["reward_curve"] * rew_curve_mean
    rew_why = "" if rew_rows.any() else "no row with rew 1"
    present = [w for w in mpfc_models.WELLS if np.any(rows[sf.WELL].to_numpy() == w)]
    own_values = _history_values(planted.own_history, mpfc_models.OWN_GRID_S)
    own_why = np.where(
        np.isfinite(own_values), "", "a hard refractory lag: no finite log rate ratio"
    )
    own_values = np.where(np.isfinite(own_values), own_values, np.nan)
    planted_keys = _planted_keys(planted)

    def response_truth(r: PlantedResponse) -> np.ndarray:
        return planted.responses[r](grid).T  # (n_cells, n_points)

    parts = []
    for spec in specs:
        kernels = _unweighted_kernels(spec)
        terms = set(spec.terms)
        missing = [k for k, holds in planted_keys if not holds(kernels, terms)]
        meta = {
            "model": spec.name,
            "specified": not missing,
            "missing_terms": "; ".join(missing),
        }
        unrepresented = [
            r.event_set
            for r in planted.responses
            if r.weight is None
            and np.any(planted.responses[r].size != 0)
            and not _representable(r.event_set, kernels)
        ] + [
            r.event_set
            for r in planted.responses
            if r.is_share
            and np.any(planted.responses[r].size != 0)
            and mpfc_models.place_key(r.event_set) not in terms
            and r.event_set not in kernels
        ]
        kernel_truth: dict[tuple[str, str | None], tuple[np.ndarray, str]] = {}
        n_arms = len(mpfc_models.SHARE_WEIGHTS)

        def arm_part(s: str, weight: str) -> np.ndarray:
            """The planted arm responses on set ``s`` and arm ``weight``."""
            out = np.zeros((n, grid.size))
            for r in planted.responses:
                if r.is_share and r.event_set == s and r.weight == weight:
                    out = out + response_truth(r)
            return out

        for key in spec.terms:
            for piece in mpfc_models.TERMS[key].build(settings):
                if isinstance(piece, mpfc_models.PlaceTerm):
                    s = piece.event_set
                    g, why = kernel_truth.get(
                        (s, None),
                        (np.full((n, grid.size), np.nan), f"no kernel of {s}"),
                    )
                    arms = {w: arm_part(s, w) for w in mpfc_models.SHARE_WEIGHTS}
                    mean = sum(arms.values()) / n_arms
                    for w, part in arms.items():
                        d = part - mean if not why else np.full_like(part, np.nan)
                        for name, values in (
                            (piece.arm_name(w), d),
                            (piece.response_name(w), g + d),
                        ):
                            parts.append(
                                _long(
                                    cells,
                                    values,
                                    grid,
                                    why,
                                    reading="kernel",
                                    term=name,
                                    **meta,
                                )
                            )
                    continue
                if not isinstance(piece, mpfc_models.KernelTerm):
                    continue
                s, w = piece.event_set, piece.weight
                blocking = [p for p in unrepresented if _ATOMS[p] & _ATOMS[s]]
                if blocking:
                    values = np.full((n, grid.size), np.nan)
                    why = (
                        f"no truth for this reading: the response planted on "
                        f"{', '.join(blocking)} is not a sum of {spec.name}'s kernels, "
                        f"and {s} shares its events"
                    )
                else:
                    values = np.zeros((n, grid.size))
                    why = ""
                    for r in planted.responses:
                        if r.weight == w:
                            if r.event_set == s or (
                                w is None and _carries(s, r.event_set, kernels)
                            ):
                                values = values + response_truth(r)
                        elif w is None and r.is_share and r.event_set == s:
                            if mpfc_models.place_key(s) in terms:
                                # the kind's kernel is the arms' equal-weight mean
                                values = values + response_truth(r) / n_arms
                            else:
                                # no place-difference term: the plain kernel
                                # reads the arm response at its mean share
                                values = values + planted.weight_means[
                                    r
                                ] * response_truth(r)
                kernel_truth[(s, w)] = (values, why)
                parts.append(
                    _long(
                        cells,
                        values,
                        grid,
                        why,
                        reading="kernel",
                        term=piece.name,
                        **meta,
                    )
                )
        if ("E_swr", None) in kernel_truth and ("E_noswr", None) in kernel_truth:
            (a, why_a), (b, why_b) = (
                kernel_truth[("E_swr", None)],
                kernel_truth[("E_noswr", None)],
            )
            name = f"{mpfc_models.KernelTerm('E_swr').name} - {mpfc_models.KernelTerm('E_noswr').name}"
            parts.append(
                _long(
                    cells,
                    a - b,
                    grid,
                    why_a or why_b,
                    reading="kernel_difference",
                    term=name,
                    **meta,
                )
            )
        if mpfc_models.OWN_KEY in terms:
            parts.append(
                _long(
                    cells,
                    np.tile(own_values, (n, 1)),
                    mpfc_models.OWN_GRID_S,
                    np.tile(own_why, (n, 1)),
                    reading="own_history",
                    term=mpfc_models.OwnHistoryTerm().name,
                    **meta,
                )
            )
        for key, (name, points, values) in clocks.items():
            if key in terms:
                parts.append(
                    _long(cells, values, points, "", reading="clock", term=name, **meta)
                )
        if mpfc_models.REWARD_KEY in terms:
            parts.append(
                _long(
                    cells,
                    rew_truth[:, None],
                    [np.nan],
                    rew_why,
                    reading="simple",
                    term=sf.REWARD,
                    **meta,
                )
            )
        if mpfc_models.WELL_KEY in terms:
            for w, estimand in mpfc_readings.WELL_LEVEL_ESTIMANDS.items():
                if w in present and len(present) >= 2:
                    values = v["well"][:, w] - v["well"][:, present].mean(axis=1)
                    why = ""
                else:
                    values = np.full(n, np.nan)
                    why = (
                        "no row at this well"
                        if w not in present
                        else "fewer than two wells with a row"
                    )
                parts.append(
                    _long(
                        cells,
                        values[:, None],
                        [np.nan],
                        why,
                        reading="simple",
                        term=estimand,
                        **meta,
                    )
                )
    readings = pd.concat(parts, ignore_index=True).assign(
        animal=planted.day[0],
        session_date=planted.day[1],
        scenario=_scenario_name(planted.scenario),
        seed=planted.seed,
        truth_of=TRUTH_OF,
    )
    first = ["animal", "session_date", "scenario", "seed", "model", mr.CELL]
    readings = readings[[*first, *[c for c in readings.columns if c not in first]]]
    return TruthTables(readings, *_cell_and_population(readings))


def _scenario_name(scenario: Scenario) -> str:
    for name, s in SCENARIOS.items():
        if s == scenario:
            return name
    return ""


def _cell_and_population(readings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per cell, whether it truly responds, its peak time and sign; per day,
    the mean and SD over cells at each lag and the share responding."""
    curves = readings[readings["reading"].isin(("kernel", "kernel_difference"))]
    keys = ["animal", "session_date", "scenario", "seed", "model", "reading", "term"]
    cell_rows = []
    for key, part in curves.groupby([*keys, mr.CELL], sort=False):
        truth = part["truth"].to_numpy(dtype=float)
        lag = part["point"].to_numpy(dtype=float)
        why = str(part["why_no_truth"].iloc[0])
        if np.isnan(truth).any():
            responds, peak, sign, value = None, np.nan, np.nan, np.nan
        else:
            i = int(np.argmax(np.abs(truth)))
            responds = bool(np.abs(truth[i]) > 0)
            peak = lag[i] if responds else np.nan
            sign = float(np.sign(truth[i]))
            value = truth[i]
        cell_rows.append(
            {
                **dict(zip([*keys, mr.CELL], key, strict=True)),
                "responds": responds,
                "peak_lag_s": peak,
                "peak_sign": sign,
                "peak_truth": value,
                "why_no_truth": why,
            }
        )
    cell_table = pd.DataFrame(cell_rows)
    grouped = curves.groupby([*keys, "point"], sort=False)["truth"]
    stats = grouped.agg(
        mean="mean", sd=lambda t: float(np.std(t, ddof=0)), n_cells="size"
    )
    has_nan = grouped.apply(lambda t: bool(t.isna().any()))
    stats.loc[has_nan, ["mean", "sd"]] = np.nan
    population = stats.reset_index().melt(
        id_vars=[*keys, "point", "n_cells"],
        value_vars=["mean", "sd"],
        var_name="statistic",
        value_name="truth",
    )
    if len(cell_table):
        share = (
            cell_table.groupby(keys, sort=False)
            .agg(
                truth=(
                    "responds",
                    lambda r: np.nan if r.isna().any() else float(r.mean()),
                ),
                n_cells=("responds", "size"),
            )
            .reset_index()
            .assign(statistic="share_responding", point=np.nan)
        )
        population = pd.concat([population, share], ignore_index=True)
    return cell_table, population
