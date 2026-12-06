"""The GPU cluster's workers: their share of the CPUs and their XLA_FLAGS.

No test starts a CUDA cluster: ``LocalCUDACluster`` is stood in for by a
``LocalCluster`` of real worker processes, spawned by nannies, so their
environment is set as the GPU workers' is. dask's scratch space is pointed
into the test's ``tmp_path``.
"""

import os

import dask
import pytest
from dask.distributed import Client, LocalCluster

from continuum_swr_replay.runs import gpu_cluster
from continuum_swr_replay.runs.device import xla_flags

needs_cpu_affinity = pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity"),
    reason="the runner counts its CPUs with os.sched_getaffinity, which exists only on Linux",
)

DETERMINISTIC = "--xla_gpu_deterministic_ops=true"
TRITON_OFF = "--xla_gpu_enable_triton_gemm=false"
DUMP = "--xla_dump_hlo_as_text"

GIVEN_XLA_FLAGS = f"{DUMP} {DETERMINISTIC} {TRITON_OFF}"
"""XLA_FLAGS handed to ``cuda_cluster``, as ``main`` hands it the settings'."""


def set_xla_flags(monkeypatch, value: str | None) -> None:
    """This process's XLA_FLAGS for one test; None unsets them."""
    if value is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", value)


def _thread_environ() -> dict[str, str | None]:
    """In a worker: its BLAS and OpenMP thread variables, and the trim setting
    dask's nanny also sets before spawning it."""
    import os

    names = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MALLOC_TRIM_THRESHOLD_",
    )
    return {name: os.environ.get(name) for name in names}


class TestWorkerThreads:
    """dask's nanny sets OMP/MKL/OPENBLAS_NUM_THREADS to 1 in every worker it
    spawns, so the shuffles' matrix products ran on one core each (R4: 18 h
    against 5-6 h). The runner's GPU cluster gives each worker its share of
    the CPUs instead."""

    @pytest.mark.parametrize("inherited", [None, "1"])
    def test_each_worker_gets_its_share_of_the_cpus(
        self, tmp_path, monkeypatch, inherited
    ):
        """Whatever this process's environment says: dask's nanny lets an
        inherited variable override its configuration, and a nanny that has
        spawned a worker leaves its own (1) in its parent's environment."""
        for name in gpu_cluster.THREAD_VARIABLES:
            if inherited is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, inherited)
        made = []

        def worker_processes(**kwargs):
            # LocalCUDACluster's stand-in: real worker processes, spawned by
            # nannies, so the variables are set as the GPU workers' are
            made.append(kwargs)
            return LocalCluster(
                n_workers=1,
                threads_per_worker=1,
                processes=True,
                dashboard_address=":0",
                local_directory=kwargs["local_directory"],
            )

        monkeypatch.setattr(gpu_cluster, "cuda_cluster_class", lambda: worker_processes)
        monkeypatch.setattr(gpu_cluster, "available_cpus", lambda: 13)
        with dask.config.set({"temporary-directory": str(tmp_path / "dask-temporary")}):
            with (
                gpu_cluster.cuda_cluster(
                    "3,4,6", str(tmp_path / "scratch"), GIVEN_XLA_FLAGS
                ) as cluster,
                Client(cluster) as client,
            ):
                seen = client.run(_thread_environ)

        assert made == [
            {
                "CUDA_VISIBLE_DEVICES": "3,4,6",
                "local_directory": str(tmp_path / "scratch"),
            }
        ]
        assert list(seen.values()) == [
            {
                "OMP_NUM_THREADS": "4",  # 13 CPUs shared by 3 workers
                "MKL_NUM_THREADS": "4",
                "OPENBLAS_NUM_THREADS": "4",
                "MALLOC_TRIM_THRESHOLD_": "65536",
            }
        ]
        # this process's own environment is left as it was
        assert {
            name: os.environ.get(name) for name in gpu_cluster.THREAD_VARIABLES
        } == (dict.fromkeys(gpu_cluster.THREAD_VARIABLES, inherited))

    def test_a_worker_never_gets_fewer_than_one_thread(self):
        assert gpu_cluster.worker_thread_environ(n_workers=8, n_cpus=4) == {
            "OMP_NUM_THREADS": 1,
            "MKL_NUM_THREADS": 1,
            "OPENBLAS_NUM_THREADS": 1,
        }

    @needs_cpu_affinity
    def test_the_cpus_are_the_ones_this_process_may_run_on(self):
        assert gpu_cluster.available_cpus() == len(os.sched_getaffinity(0))


def _xla_flags() -> str | None:
    """In a worker: the XLA_FLAGS it was spawned with."""
    import os

    return os.environ.get("XLA_FLAGS")


@needs_cpu_affinity
class TestWorkerXlaFlags:
    """Two runs on the GPU differ unless XLA runs deterministically (R12 smoke
    test, 2026-10-10). XLA reads XLA_FLAGS when JAX starts its backend, so the
    flag must be in a worker's environment when its nanny spawns it."""

    @pytest.mark.parametrize("inherited", [None, "--xla_gpu_deterministic_ops=false"])
    def test_each_worker_gets_the_xla_flags_it_is_given(
        self, tmp_path, monkeypatch, inherited
    ):
        """Whatever this process's environment says: each worker gets the
        XLA_FLAGS ``cuda_cluster`` is given (``main`` gives it the ones the
        settings record), and this process's own are left as they were."""
        set_xla_flags(monkeypatch, inherited)

        def worker_processes(**kwargs):
            # LocalCUDACluster's stand-in: a real worker process, spawned by a
            # nanny, so its environment is set as the GPU workers' is
            return LocalCluster(
                n_workers=1,
                threads_per_worker=1,
                processes=True,
                dashboard_address=":0",
                local_directory=kwargs["local_directory"],
            )

        monkeypatch.setattr(gpu_cluster, "cuda_cluster_class", lambda: worker_processes)
        with dask.config.set({"temporary-directory": str(tmp_path / "dask-temporary")}):
            with (
                gpu_cluster.cuda_cluster(
                    "3,4,6", str(tmp_path / "scratch"), GIVEN_XLA_FLAGS
                ) as cluster,
                Client(cluster) as client,
            ):
                seen = client.run(_xla_flags)

        assert list(seen.values()) == [GIVEN_XLA_FLAGS]
        assert os.environ.get("XLA_FLAGS") == inherited

    @pytest.mark.parametrize(
        "inherited",
        [
            None,
            "--xla_gpu_deterministic_ops=false",
            "--xla_gpu_enable_triton_gemm=true",
            f"{DETERMINISTIC} --xla_gpu_enable_triton_gemm=true",
        ],
    )
    def test_each_worker_carries_both_flags(self, tmp_path, monkeypatch, inherited):
        """The workers get what ``xla_flags`` works out from this process's
        environment: deterministic ops on and Triton GEMM off, last."""
        set_xla_flags(monkeypatch, inherited)

        def worker_processes(**kwargs):
            return LocalCluster(
                n_workers=1,
                threads_per_worker=1,
                processes=True,
                dashboard_address=":0",
                local_directory=kwargs["local_directory"],
            )

        monkeypatch.setattr(gpu_cluster, "cuda_cluster_class", lambda: worker_processes)
        with dask.config.set({"temporary-directory": str(tmp_path / "dask-temporary")}):
            with (
                gpu_cluster.cuda_cluster(
                    "3,4,6", str(tmp_path / "scratch"), xla_flags()
                ) as cluster,
                Client(cluster) as client,
            ):
                (seen,) = client.run(_xla_flags).values()

        flags = seen.split()
        assert [f for f in flags if f.startswith("--xla_gpu_deterministic_ops=")][
            -1
        ] == DETERMINISTIC
        assert [f for f in flags if f.startswith("--xla_gpu_enable_triton_gemm=")][
            -1
        ] == TRITON_OFF
        assert os.environ.get("XLA_FLAGS") == inherited
