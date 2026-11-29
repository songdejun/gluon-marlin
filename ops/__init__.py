"""Triton / Gluon implementations of the Marlin W4A16 GEMM kernel.

Both expose a drop-in replacement for ``vllm._custom_ops.marlin_gemm``.
"""

from ops.gluon_marlin_gemm import gluon_marlin_gemm
from ops.triton_marlin_gemm import triton_marlin_gemm

__all__ = ["triton_marlin_gemm", "gluon_marlin_gemm"]
