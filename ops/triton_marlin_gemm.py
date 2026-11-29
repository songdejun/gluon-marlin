import torch
import triton
import triton.language as tl

from vllm.scalar_type import scalar_types, ScalarType


@triton.jit
def _triton_marlin_single_group_kernel(a_ptr, b_ptr, s_ptr, c_ptr,
                          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m_block: tl.constexpr = 16
    m_offs = tl.arange(0, m_block)
    m_block_id = tl.program_id(0)
    m = m_block_id * m_block + m_offs
    
    n_block: tl.constexpr = 64
    n_offs = tl.arange(0, n_block)
    n_block_id = tl.program_id(1)
    n = n_block_id * n_block + n_offs

    k_block: tl.constexpr = 16
    k_offs = tl.arange(0, k_block)

    waddr = (
        (n_offs % 8 * 16 + n_offs // 16)[None, :] +
        (k_offs % 8 // 2 * 4)[:, None]
    )
    shift = (
        (k_offs  // 8 % 2 + k_offs % 2 * 4)[:, None] +
        (n_offs // 8 % 2 * 2)[None, :]
    )

    n_perm_rev = (
        8 * ((n_offs % 8) // 2)
        + 2 * ((n_offs % 32) // 8)
        + (n_offs % 2)
        + (n_offs // 32) * 32
    )

    acc = tl.zeros((m_block, n_block), dtype=tl.float32)
    NUM_K16_BLOCKS: tl.constexpr = K // k_block
    for k16_block_idx in tl.static_range(0, NUM_K16_BLOCKS):
        w = tl.load(b_ptr + ((k16_block_idx * (N // 64) + n_block_id) * 128 + waddr))
        b = ((w >> (4 * shift)) & 15).to(tl.float16) - 8.0
        a = tl.load(
            a_ptr + (m * K)[:, None] + (k16_block_idx * 16 + k_offs)[None, :]
        )
        acc = tl.dot(a, b, acc)
    scale = tl.load(s_ptr + n_block_id * n_block + n_perm_rev).to(tl.float32)
    acc = acc * scale[None, :]

    tl.store(
        c_ptr + (m * N)[:, None] + n[None, :],
        acc.to(tl.float16)
    )


@triton.jit
def _triton_marlin_multi_group_kernel(a_ptr, b_ptr, s_ptr, c_ptr,
                          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          GROUP_SIZE: tl.constexpr):
    m_block: tl.constexpr = 16
    m_offs = tl.arange(0, m_block)
    m_block_id = tl.program_id(0)
    m = m_block_id * m_block + m_offs
    
    n_block: tl.constexpr = 64
    n_offs = tl.arange(0, n_block)
    n_block_id = tl.program_id(1)
    n = n_block_id * n_block + n_offs

    k_block: tl.constexpr = 16
    k_offs = tl.arange(0, k_block)

    waddr = (
        (n_offs % 8 * 16 + n_offs // 16)[None, :] +
        (k_offs % 8 // 2 * 4)[:, None]
    )
    shift = (
        (k_offs  // 8 % 2 + k_offs % 2 * 4)[:, None] +
        (n_offs // 8 % 2 * 2)[None, :]
    )
    
    n_perm_rev = (n_offs % 8) * 8 + n_offs // 8 

    NUM_K16_BLOCKS: tl.constexpr = GROUP_SIZE // k_block
    NUM_GROUPS: tl.constexpr = K // GROUP_SIZE

    acc = tl.zeros((m_block, n_block), dtype=tl.float32)
    for group_idx in tl.static_range(0, NUM_GROUPS):
        scale = tl.load(s_ptr + group_idx * N + n_block_id * n_block + n_perm_rev)
        for k16_block_off in tl.static_range(0, NUM_K16_BLOCKS):
            k16_block_idx = group_idx * NUM_K16_BLOCKS + k16_block_off
            w = tl.load(b_ptr + k16_block_idx * N * 2 + n_block_id * 128 + waddr)
            b = ((w >> (4 * shift)) & 15).to(tl.float16) - 8.0
            b = b * scale[None, :]
            a = tl.load(
                a_ptr + (m * K)[:, None] + (k16_block_idx * 16 + k_offs)[None, :]
            )
            acc = tl.dot(a, b, acc)

    tl.store(
        c_ptr + (m * N)[:, None] + n[None, :],
        acc.to(tl.float16)
    )


def triton_marlin_gemm(
    a: torch.Tensor,
    c: torch.Tensor | None,
    b_q_weight: torch.Tensor,
    b_bias: torch.Tensor | None,
    b_scales: torch.Tensor,
    a_scales: torch.Tensor | None,
    global_scale: torch.Tensor | None,
    b_zeros: torch.Tensor | None,
    workspace: torch.Tensor,
    b_q_type: ScalarType,
    size_m: int,
    size_n: int,
    size_k: int,
    is_k_full: bool = True,
    use_atomic_add: bool = False,
    use_fp32_reduce: bool = False,
    is_zp_float: bool = False,
):
    # ---------- 和 marlin_gemm 入口一致的检查----------
    m, k = a.shape
    n = b_scales.shape[-1]
    assert (m, k) == (size_m, size_k)
    assert n == size_n
    assert n % 64 == 0 
    assert k % 16 == 0
    assert a.dtype == torch.float16
    assert b_scales.dtype == torch.float16
    assert b_q_type == scalar_types.uint4b8
    assert b_q_weight.is_contiguous()
    assert b_scales.is_contiguous()
    assert a.stride(1) == 1 

    # ---------- group_size ----------
    b_scales = b_scales.view(-1, n)
    num_groups = b_scales.shape[0]
    assert k % num_groups == 0
    group_size = k // num_groups
    assert group_size % 16 == 0

    # ---------- 输出 buffer ----------
    if c is None:
        c = torch.empty((m, n), dtype=torch.float16, device=a.device)

    if group_size == -1 or group_size == k:
        kernel = _triton_marlin_single_group_kernel[(triton.cdiv(m, 16), n // 64)](
                a, b_q_weight, b_scales, c, m, n, k)
    else:
        kernel = _triton_marlin_multi_group_kernel[(triton.cdiv(m, 16), n // 64)](
            a, b_q_weight, b_scales, c, m, n, k, group_size
        )
    # print(kernel.asm["ptx"])
    return c


if __name__ == "__main__":
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm._custom_ops import marlin_gemm as vllm_marlin_gemm

    torch.manual_seed(0)
    device="cuda"
    m, n, k = 16, 1024, 1024
    group_size = 128

    w = torch.randn((k, n), device=device, dtype=torch.float16)
    w_ref, marlin_q_w, marlin_s= marlin_quantize(
        w, scalar_types.uint4b8, group_size
    )

    a = torch.randn((m, k), device=device, dtype=torch.float16)

    workspace = torch.zeros(n // 64 * 16, dtype=torch.int32, device=device)

    out = triton_marlin_gemm(
        a=a,
        c=None,
        b_q_weight=marlin_q_w,
        b_bias=None,
        b_scales=marlin_s,
        a_scales=None,
        global_scale=None,
        b_zeros=None,
        workspace=workspace,
        b_q_type=scalar_types.uint4b8,
        size_m=m,
        size_n=n,
        size_k=k,
    )

    ref = vllm_marlin_gemm(
        a=a,
        c=None,
        b_q_weight=marlin_q_w,
        b_bias=None,
        b_scales=marlin_s,
        a_scales=None,
        global_scale=None,
        b_zeros=None,

        workspace=workspace,
        b_q_type=scalar_types.uint4b8,
        size_m=m,
        size_n=n,
        size_k=k,
    )
    err = (out.float() - ref).abs().max().item()
    print(f"M={m} N={n} K={k} group_size={group_size}")
    print(f"max abs err = {err:.6f}")
    assert err < 0.5, f"correctness check failed: max abs err = {err}"
    print("correctness check passed")


