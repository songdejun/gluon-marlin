import torch
import triton
import triton.language as tl
import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.nvidia.ampere import mma_v2

from vllm.scalar_type import scalar_types, ScalarType


@gluon.jit
def _gluon_marlin_single_group_kernel(a_ptr, b_ptr, s_ptr, c_ptr,
                                M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    MMA_ACC: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 1], instr_shape=[16, 8]
    )
    MMA_B: gl.constexpr = gl.DotOperandLayout(parent=MMA_ACC, operand_index=1, k_width=2)
    MMA_A: gl.constexpr = gl.DotOperandLayout(parent=MMA_ACC, operand_index=0, k_width=2)
    MARLIN_W: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [8, 0], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]],
        warp_bases=[],
        block_bases=[],
        shape=[16, 64],
    )

    m_block: gl.constexpr = 16
    a_m_offs = gl.arange(0, m_block, layout=gl.SliceLayout(1, MMA_A))
    m_block_id = gl.program_id(0)
    m = m_block_id * m_block
    a_m = m + a_m_offs
    
    n_block: gl.constexpr = 64
    w_n_offs = gl.arange(0, n_block, layout=gl.SliceLayout(0, MARLIN_W))
    acc_n_offs = gl.arange(0, n_block, layout=gl.SliceLayout(0, MMA_ACC))
    n_block_id = gl.program_id(1)
    n = n_block_id * n_block

    k_block: gl.constexpr = 16
    w_k_offs = gl.arange(0, k_block, layout=gl.SliceLayout(1, MARLIN_W))
    a_k_offs = gl.arange(0, k_block, layout=gl.SliceLayout(0, MMA_A))

    waddr = (
        (w_n_offs % 8 * 16 + w_n_offs // 16)[None, :] +
        (w_k_offs % 8 // 2 * 4)[:, None]
    )

    shift = (
        ((w_k_offs >> 3) & 1)[:, None] * 4 +
        ((w_n_offs >> 3) & 1)[None, :] * 8
    )

    n_perm_rev = (
        8 * ((acc_n_offs % 8) // 2)
        + 2 * ((acc_n_offs % 32) // 8)
        + (acc_n_offs % 2)
        + (acc_n_offs // 32) * 32
    )

    acc = gl.zeros([m_block, n_block], gl.float32, layout=MMA_ACC)

    NUM_K16_BLOCKS: tl.constexpr = K // k_block
    for k16_block_idx in tl.static_range(0, NUM_K16_BLOCKS):
        k = k16_block_idx * k_block
        a = gl.load(
                    a_ptr + (a_m * K)[:, None] + (k + a_k_offs)[None, :],
                    mask=(a_m < M)[:, None],
                    other=0.0,
                )
        w = gl.load(b_ptr + k16_block_idx * N * 2 + n_block_id * 128 + waddr)
        shifted = w >> shift
        b = gl.inline_asm_elementwise(
            "{ .reg .b32 packed, bias;\n"
            "  lop3.b32 packed, $1, 0x000f000f, 0x64006400, 0xEA;\n"
            "  mov.b32 bias, 0x64086408;\n"
            "  sub.rn.f16x2 $0, packed, bias;\n"
            "}",
            "=r,r,r",
            (shifted,),
            dtype=gl.float16,
            is_pure=True,
            pack=2,
        )
        b = gl.convert_layout(b, MMA_B, assert_trivial=True)
        acc = mma_v2(a, b, acc)
    scale = gl.load(s_ptr + n + n_perm_rev).to(gl.float32)
    acc = acc * scale[None, :]

    Blocked: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [1, 1], [1, 0])
    acc = gl.convert_layout(acc, Blocked)
    c_m = gl.arange(0, 16, layout=gl.SliceLayout(1, Blocked))
    c_n = gl.arange(0, 64, layout=gl.SliceLayout(0, Blocked))
    gl.store(
        c_ptr + (m + c_m)[:, None] * N + (n + c_n)[None, :],
        acc,
        mask=((m + c_m) < M)[:, None],
    )


@gluon.jit
def _gluon_marlin_multi_group_kernel(a_ptr, b_ptr, s_ptr, c_ptr,
                                M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                                GROUP_SIZE: tl.constexpr):
    MMA_ACC: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[1, 1], instr_shape=[16, 8]
    )
    MMA_B: gl.constexpr = gl.DotOperandLayout(parent=MMA_ACC, operand_index=1, k_width=2)
    MMA_A: gl.constexpr = gl.DotOperandLayout(parent=MMA_ACC, operand_index=0, k_width=2)
    MARLIN_W: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=[[1, 0], [8, 0], [0, 8], [0, 16], [0, 32]],
        lane_bases=[[2, 0], [4, 0], [0, 1], [0, 2], [0, 4]],
        warp_bases=[],
        block_bases=[],
        shape=[16, 64],
    )

    m_block: gl.constexpr = 16
    a_m_offs = gl.arange(0, 16, layout=gl.SliceLayout(1, MMA_A))
    m_block_id = gl.program_id(0)
    m = m_block_id * m_block
    a_m = m + a_m_offs
    
    n_block: gl.constexpr = 64
    w_n_offs = gl.arange(0, 64, layout=gl.SliceLayout(0, MARLIN_W))
    n_block_id = gl.program_id(1)
    n = n_block_id * n_block

    k_block: gl.constexpr = 16
    w_k_offs = gl.arange(0, 16, layout=gl.SliceLayout(1, MARLIN_W))
    a_k_offs = gl.arange(0, 16, layout=gl.SliceLayout(0, MMA_A))

    waddr = (
        (w_n_offs % 8 * 16 + w_n_offs // 16)[None, :] +
        (w_k_offs % 8 // 2 * 4)[:, None]
    )

    shift = (
        ((w_k_offs >> 3) & 1)[:, None] * 4 +
        ((w_n_offs >> 3) & 1)[None, :] * 8
    )

    n_perm_rev = (w_n_offs % 8) * 8 + w_n_offs // 8 

    acc = gl.zeros([16, 64], gl.float32, layout=MMA_ACC)

    NUM_K16_BLOCKS: tl.constexpr = GROUP_SIZE // k_block
    NUM_GROUPS: tl.constexpr = K // GROUP_SIZE

    for group_idx in tl.static_range(0, NUM_GROUPS):
        scale = gl.load(s_ptr + group_idx * N + n_block_id * n_block + n_perm_rev)
        for k16_block_off in tl.static_range(0, NUM_K16_BLOCKS):
            k16_block_idx = group_idx * NUM_K16_BLOCKS + k16_block_off
            a = gl.load(
                    a_ptr + (a_m * K)[:, None] + (k16_block_idx * k_block + a_k_offs)[None, :],
                    mask=(a_m < M)[:, None],
                    other=0.0
                )
            w = gl.load(b_ptr + k16_block_idx * N * 2 + n_block_id * 128 + waddr)
            shifted = w >> shift
            b = gl.inline_asm_elementwise(
                    "{ .reg .b32 packed, bias;\n"
                    "  lop3.b32 packed, $1, 0x000f000f, 0x64006400, 0xEA;\n"
                    "  mov.b32 bias, 0x64086408;\n"
                    "  sub.rn.f16x2 $0, packed, bias;\n"
                    "}",
                    "=r,r,r",
                    (shifted,),
                    dtype=gl.float16,
                    is_pure=True,
                    pack=2,
                )
            b = b * scale[None, :]
            b = gl.convert_layout(b, MMA_B, assert_trivial=True)
            acc = mma_v2(a, b, acc)

    Blocked: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [1, 1], [1, 0])
    acc = gl.convert_layout(acc, Blocked)
    c_m = gl.arange(0, 16, layout=gl.SliceLayout(1, Blocked))
    c_n = gl.arange(0, 64, layout=gl.SliceLayout(0, Blocked))
    gl.store(
        c_ptr + (m + c_m)[:, None] * N + (n + c_n)[None, :],
        acc,
        mask=((m + c_m) < M)[:, None],
    )


def gluon_marlin_gemm(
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
        kernel = _gluon_marlin_single_group_kernel[(triton.cdiv(m, 16), n // 64)](
                a, b_q_weight, b_scales, c, m, n, k, num_warps=1)
    else:
        kernel = _gluon_marlin_multi_group_kernel[(triton.cdiv(m, 16), n // 64)](
            a, b_q_weight, b_scales, c, m, n, k, group_size, num_warps=1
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
    w_ref, marlin_q_w, marlin_s = marlin_quantize(
        w, scalar_types.uint4b8, group_size
    )

    a = torch.randn((m, k), device=device, dtype=torch.float16)

    workspace = torch.zeros(n // 64 * 16, dtype=torch.int32, device=device)

    out = gluon_marlin_gemm(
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

