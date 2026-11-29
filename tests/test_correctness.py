"""Correctness tests: Triton / Gluon Marlin GEMM vs the vLLM CUDA kernel.

Run with:  conda activate triton-dev && pytest -v tests
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from vllm._custom_ops import marlin_gemm as vllm_marlin_gemm
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
from vllm.scalar_type import scalar_types

from ops import gluon_marlin_gemm, triton_marlin_gemm


def _quantize(k, n, group_size):
    torch.manual_seed(0)
    w = torch.randn((k, n), device="cuda", dtype=torch.float16)
    _, q_w, s = marlin_quantize(w, scalar_types.uint4b8, group_size)
    return q_w, s


def _run(fn, a, q_w, s, m, n, k, group_size):
    workspace = torch.zeros(n // 64 * 16, dtype=torch.int32, device="cuda")
    return fn(
        a=a, c=None, b_q_weight=q_w, b_bias=None, b_scales=s,
        a_scales=None, global_scale=None, b_zeros=None, workspace=workspace,
        b_q_type=scalar_types.uint4b8, size_m=m, size_n=n, size_k=k,
    )


@pytest.mark.parametrize("m,n,k,group_size", [
    (16, 1024, 1024, 128),
    (16, 1024, 1024, -1),
    (1, 256, 512, 64),
    (64, 512, 2048, 128),
])
@pytest.mark.parametrize("impl", [triton_marlin_gemm, gluon_marlin_gemm],
                         ids=["triton", "gluon"])
def test_matches_vllm(impl, m, n, k, group_size):
    q_w, s = _quantize(k, n, group_size)
    torch.manual_seed(1)
    a = torch.randn((m, k), device="cuda", dtype=torch.float16)

    out = _run(impl, a, q_w, s, m, n, k, group_size)
    ref = vllm_marlin_gemm(
        a=a, c=None, b_q_weight=q_w, b_bias=None, b_scales=s,
        a_scales=None, global_scale=None, b_zeros=None,
        workspace=torch.zeros(n // 64 * 16, dtype=torch.int32, device="cuda"),
        b_q_type=scalar_types.uint4b8, size_m=m, size_n=n, size_k=k,
    )

    err = (out.float() - ref.float()).abs().max().item()
    assert err < 0.5, f"{impl.__name__}: max abs err = {err}"
