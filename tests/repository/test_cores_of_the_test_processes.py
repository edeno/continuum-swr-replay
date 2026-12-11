"""Each process of a parallel run of the suite keeps to its own cores.

JAX's threads wait by spinning, so test processes that share cores stop each
other (``tests/conftest.py``, where each process takes its share).
"""

from __future__ import annotations

import os

import pytest

from tests.conftest import CORES_DIVIDED_ENV, _share_of_cores


@pytest.mark.parametrize(("n_cores", "n_workers"), [(76, 20), (8, 8), (10, 3), (5, 1)])
def test_the_shares_are_every_core_once_and_about_equal(n_cores, n_workers):
    cores = list(range(100, 100 + n_cores))
    shares = [_share_of_cores(cores, k, n_workers) for k in range(n_workers)]
    assert [core for share in shares for core in share] == cores
    sizes = {len(share) for share in shares}
    assert max(sizes) - min(sizes) <= 1 and min(sizes) >= 1


def test_with_fewer_cores_than_workers_each_has_one_in_turn():
    shares = [_share_of_cores([4, 9], k, 5) for k in range(5)]
    assert shares == [[4], [9], [4], [9], [4]]


@pytest.mark.skipif(
    "PYTEST_XDIST_WORKER" not in os.environ
    or not hasattr(os, "sched_setaffinity")
    or int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", 1)) < 2,
    reason="only in a run of several test processes, on Linux",
)
def test_this_process_has_its_share_only():
    assert os.environ[CORES_DIVIDED_ENV] == "1"
    n_workers = int(os.environ["PYTEST_XDIST_WORKER_COUNT"])
    assert len(os.sched_getaffinity(0)) <= max(1, -(-os.cpu_count() // n_workers))
