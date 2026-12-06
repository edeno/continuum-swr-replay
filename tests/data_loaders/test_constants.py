"""The track's mappings in ``data_loaders.constants``."""

from continuum_swr_replay.data_loaders.constants import PATCH_TO_TRUNK_ARM


def test_each_patch_maps_to_its_trunk_arm():
    """Derived from ``TRACK_SEGMENT_TO_PATCH``, it is the mapping
    ``retrospective_metrics`` wrote by hand."""
    assert PATCH_TO_TRUNK_ARM == {1: 6, 2: 7, 3: 8}
