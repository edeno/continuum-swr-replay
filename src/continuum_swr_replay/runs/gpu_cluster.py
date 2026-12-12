"""A GPU cluster whose workers each get their share of the CPUs.

``scripts/detection/run_memoryless_detection.py`` and
``scripts/event_evidence/run_state_evidence.py`` run their epochs on a dask
``LocalCUDACluster``, one worker per listed GPU (:func:`cuda_cluster`). dask's
nanny would cap each worker's BLAS and OpenMP at one thread; here each worker
gets ``available_cpus() // n_workers`` threads and the ``XLA_FLAGS`` it is
given. The decoders' cluster (``runs.batch.run_batch``) does not use this.

dask is imported inside :func:`cuda_cluster`, as in ``runs.batch``, so that
importing this module loads no dask.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import TYPE_CHECKING

from continuum_swr_replay.runs.batch import cuda_cluster_class
from continuum_swr_replay.runs.threads import BLAS_THREAD_VARIABLES

if TYPE_CHECKING:
    from distributed.deploy import Cluster

__all__ = [
    "THREAD_VARIABLES",
    "available_cpus",
    "cuda_cluster",
    "environment_holding",
    "worker_thread_environ",
]

THREAD_VARIABLES = BLAS_THREAD_VARIABLES
"""The BLAS and OpenMP thread counts dask's nanny sets to 1 in each worker it
spawns (``distributed.nanny.pre-spawn-environ``). Set before the worker starts,
since numpy reads them when it is imported."""


def available_cpus() -> int:
    """The CPUs this process may run on (its affinity), as its workers inherit."""
    return len(os.sched_getaffinity(0))


def worker_thread_environ(n_workers: int, n_cpus: int) -> dict[str, int]:
    """Each worker's BLAS and OpenMP thread count: its share of the CPUs.

    Parameters
    ----------
    n_workers : int
        Workers sharing the CPUs, one per GPU.
    n_cpus : int

    Returns
    -------
    dict
        Each of ``THREAD_VARIABLES`` set to ``n_cpus // n_workers``, at least 1.
    """
    return dict.fromkeys(THREAD_VARIABLES, max(1, n_cpus // n_workers))


@contextlib.contextmanager
def environment_holding(values: dict[str, str]) -> Iterator[None]:
    """This process's environment holds ``values`` inside the block. Each
    variable is then restored, or removed if it was not set."""
    inherited = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for name, value in inherited.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def cuda_cluster(
    cuda_visible_devices: str, local_directory: str, worker_xla_flags: str
) -> Cluster:
    """A ``LocalCUDACluster``, one worker per listed GPU, whose workers may each
    use their share of the CPUs and run XLA deterministically.

    dask's nanny sets ``THREAD_VARIABLES`` to 1 in the environment it spawns
    each worker with (``distributed.nanny.pre-spawn-environ``), so every worker
    ran its BLAS and OpenMP on one core. A value already in this process's
    environment overrides that configuration, and a nanny leaves its values in
    its parent's environment. So while the cluster is made, and its nannies
    spawn their workers, both this process's environment and the
    configuration hold ``worker_thread_environ``'s share of ``available_cpus``,
    and ``XLA_FLAGS`` set to ``worker_xla_flags``; the environment is then
    restored. The nannies keep the values for any restart.

    Parameters
    ----------
    cuda_visible_devices : str
        The GPUs, such as ``"3,4,6,7"``: one worker each.
    local_directory : str
        The workers' scratch folder.
    worker_xla_flags : str
        Each worker's ``XLA_FLAGS``: the run settings' ``xla_flags``
        (:func:`xla_flags`), so the manifest records what the workers get.
    """
    import dask

    n_workers = len(str(cuda_visible_devices).split(","))
    worker_environ = {
        **{
            name: str(n)
            for name, n in worker_thread_environ(n_workers, available_cpus()).items()
        },
        "XLA_FLAGS": worker_xla_flags,
    }
    environ = {
        **dask.config.get("distributed.nanny.pre-spawn-environ"),
        **worker_environ,
    }
    with (
        environment_holding(worker_environ),
        dask.config.set({"distributed.nanny.pre-spawn-environ": environ}),
    ):
        cluster: Cluster = cuda_cluster_class()(
            CUDA_VISIBLE_DEVICES=cuda_visible_devices,
            local_directory=local_directory,
        )
    return cluster
