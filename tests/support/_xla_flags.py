"""XLA_FLAGS for the tests of the memoryless runner and its run settings: the two
flags every process that runs JAX gets (``runs.device.xla_flags``), and the cases of
inherited flags with what each process gets."""

DETERMINISTIC = "--xla_gpu_deterministic_ops=true"
TRITON_OFF = "--xla_gpu_enable_triton_gemm=false"
DUMP = "--xla_dump_hlo_as_text"

XLA_FLAGS_CASES = [
    (None, f"{DETERMINISTIC} {TRITON_OFF}"),
    ("", f"{DETERMINISTIC} {TRITON_OFF}"),
    # the user's other flags are kept as they are
    (DUMP, f"{DUMP} {DETERMINISTIC} {TRITON_OFF}"),
    (
        f"{DUMP} --xla_gpu_enable_triton_gemm=true --xla_other=1",
        f"{DUMP} --xla_gpu_enable_triton_gemm=true --xla_other=1 "
        f"{DETERMINISTIC} {TRITON_OFF}",
    ),
    # deterministic ops: the last value of the flag decides
    (DETERMINISTIC, f"{DETERMINISTIC} {TRITON_OFF}"),
    (f"{DETERMINISTIC} {DUMP}", f"{DETERMINISTIC} {DUMP} {TRITON_OFF}"),
    (
        "--xla_gpu_deterministic_ops=false",
        f"--xla_gpu_deterministic_ops=false {DETERMINISTIC} {TRITON_OFF}",
    ),
    (
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false",
        "--xla_gpu_deterministic_ops=true --xla_gpu_deterministic_ops=false "
        f"{DETERMINISTIC} {TRITON_OFF}",
    ),
    (
        "--xla_gpu_deterministic_ops=false --xla_gpu_deterministic_ops=true",
        f"--xla_gpu_deterministic_ops=false {DETERMINISTIC} {TRITON_OFF}",
    ),
    # Triton GEMM: the last value of the flag decides, and =false is not repeated
    (TRITON_OFF, f"{TRITON_OFF} {DETERMINISTIC}"),
    # a bare flag has no value of "false", so the required value is appended
    (
        "--xla_gpu_enable_triton_gemm",
        f"--xla_gpu_enable_triton_gemm {DETERMINISTIC} {TRITON_OFF}",
    ),
    (
        "--xla_gpu_enable_triton_gemm=true",
        f"--xla_gpu_enable_triton_gemm=true {DETERMINISTIC} {TRITON_OFF}",
    ),
    (
        f"{DETERMINISTIC} --xla_gpu_enable_triton_gemm=true",
        f"{DETERMINISTIC} --xla_gpu_enable_triton_gemm=true {TRITON_OFF}",
    ),
    (
        f"{TRITON_OFF} --xla_gpu_enable_triton_gemm=true",
        f"{TRITON_OFF} --xla_gpu_enable_triton_gemm=true {DETERMINISTIC} {TRITON_OFF}",
    ),
    (
        f"--xla_gpu_enable_triton_gemm=true {TRITON_OFF}",
        f"--xla_gpu_enable_triton_gemm=true {TRITON_OFF} {DETERMINISTIC}",
    ),
    # both already right: nothing is added
    (f"{DETERMINISTIC} {TRITON_OFF}", f"{DETERMINISTIC} {TRITON_OFF}"),
    (f"{TRITON_OFF} {DETERMINISTIC}", f"{TRITON_OFF} {DETERMINISTIC}"),
]
"""XLA_FLAGS as this process inherits them (None: unset), and as every process
that runs JAX gets them. XLA uses the last value of a repeated flag, so each
required flag (deterministic ops on, Triton GEMM off) is appended unless the last
occurrence of its name already has the required value; the user's flags are
kept."""


def set_xla_flags(monkeypatch, value: str | None) -> None:
    """This process's XLA_FLAGS for one test; None unsets them."""
    if value is None:
        monkeypatch.delenv("XLA_FLAGS", raising=False)
    else:
        monkeypatch.setenv("XLA_FLAGS", value)
