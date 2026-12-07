"""Visualization utilities and the panels of the paper's figures.

This package holds the drawing code of the continuum replay analysis: the
modules listed under Submodules below, each importable on its own. The package
itself exports two kinds of tool for exploring neural decoding results:

**Static Publication Plots (plots)**
- High-quality matplotlib figures
- Composable plotting functions
- Consistent styling for publications
- Support for multi-panel layouts

**Animated Movies (animation)**
- MP4 videos for presentations
- Dark theme with high DPI
- Synchronized neural and behavioral data
- FFmpeg-based rendering

Submodules
----------
plots
    Static matplotlib panels for decodes and the track
animation
    Movie generation with matplotlib animation
palettes
    The project's color palettes
figure_utilities
    Figure sizes, defaults, saving and panel labels for publication figures
publication_style
    The paper figures' style and the checks a figure passes before it is saved
panel_layout
    Where the panels of a multi-panel figure and their letters sit
series_figure_standards
    The standards every figure of the model series shares
draft_inputs
    The reading of a figure's stored inputs, in full or as a marked draft
example_event_panels
    An example event drawn as a column: ripple trace, spike raster, decode,
    states
simulated_run_panels
    What the figures of the simulated run share: colors and drawing helpers,
    and Figure 1's panels d and e
state_model_diagrams
    The schematics of Figure 1's panels a to c: the states, how each scores
    spikes, how position moves
evidence_drawings
    Small drawings of what Figure 2's evidence panels compare
signal_share_panels
    Where the non-local time sits in a signal
content_along_arms_panels
    Where the events' content lies on the track
rate_series_panels
    What the figures draw from the stored summaries of a rate series run
content_series_panels
    What the figures draw from the stored summaries of a content series run
mpfc_series_panels
    The mPFC series' Figure 7 draft
heldout_gain_panels
    The held-out gain per animal and its mean
distribution_panels
    A cumulative distribution for each group of events: a line per animal and
    their mean
raster_panels
    The rate series' event rasters: the density images of every visit and one
    session's raster
covariate_stretch
    The stretch of visits that the covariate diagrams draw
rate_covariate_diagram
    The rate series' covariates drawn over real visits
content_covariate_diagram
    The content series' outcome and covariates drawn over real visits
spike_evidence_figures
    Diagnostic figures of one epoch's spike-evidence metrics
state_evidence_panels
    The state-evidence run's diagnostic figures

See Also
--------
continuum_swr_replay.data_loaders : Load and process neural data
continuum_swr_replay.analysis : Decoding algorithms
matplotlib : Static plotting library

Notes
-----
**Choosing a Visualization Type:**

Use **plots** when:
- Creating publication figures
- Need precise control over appearance
- Generating batch figures programmatically
- Working with vector formats (PDF, SVG)

Use **animation** when:
- Creating presentation videos
- Showing temporal dynamics clearly
- Need offline playback
- Demonstrating specific events

**Installation Requirements:**

Core functionality:
- matplotlib
- numpy
- pandas
- xarray

For animation:
- ffmpeg (system package)
- tqdm

Examples
--------
Generate a movie of a replay event:

>>> from continuum_swr_replay.visualization import make_non_local_movie
>>>
>>> make_non_local_movie(
...     time_slice=slice(0, 2500),  # 5 seconds at 500 Hz
...     position_info=data['position_info'],
...     posterior=posterior_2d,
...     non_local_prob=non_local_prob,
...     MUA_firing_rate=mua_rate,
...     SWR_zscore=swr_zscore,
...     movie_name='replay_event.mp4'
... )

"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# The exports are loaded lazily (PEP 562 ``__getattr__``), so importing a light
# submodule such as ``palettes`` does not load the movie code
# (``matplotlib.animation``, ``tqdm``) or the static plots (``xarray``).
_LAZY_EXPORTS = {
    # Static plots
    "plot_ripple_consensus_trace_zscore": "continuum_swr_replay.visualization.plots",
    "plot_spike_times": "continuum_swr_replay.visualization.plots",
    "plot_graph_as_1D": "continuum_swr_replay.visualization.plots",
    # Animation
    "make_non_local_movie": "continuum_swr_replay.visualization.animation",
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(target)
    attr = getattr(module, name)
    globals()[name] = attr
    return attr


if TYPE_CHECKING:  # pragma: no cover - types only
    from .animation import make_non_local_movie  # noqa: F401
    from .plots import (  # noqa: F401
        plot_graph_as_1D,
        plot_ripple_consensus_trace_zscore,
        plot_spike_times,
    )
