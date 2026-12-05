"""Visualization utilities for neural decoding results.

This package provides a comprehensive suite of visualization functions for
exploring neural decoding results from the continuum replay analysis. The
tools support multiple visualization paradigms to serve different needs:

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
    Static matplotlib plotting functions for publications
animation
    Movie generation with matplotlib animation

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

# Animation
from .animation import make_non_local_movie
from .plots import (
    plot_graph_as_1D,
    plot_ripple_consensus_trace_zscore,
    plot_spike_times,
)

__all__ = [
    # Static plots
    "plot_ripple_consensus_trace_zscore",
    "plot_spike_times",
    "plot_graph_as_1D",
    # Animation
    "make_non_local_movie",
]
