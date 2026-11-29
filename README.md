# gluon-marlin

用 **Triton** 和 **Gluon** 手写 vLLM 的 Marlin（W4A16, `uint4b8` + `group_size` 缩放）GEMM kernel，
并与 vLLM 自带的 CUDA 实现 `vllm._custom_ops.marlin_gemm` 做正确性对比与性能对比。
两个实现都提供与 `marlin_gemm` 一致的函数签名，可以直接替换调用。

## 目录结构

```
.
├── ops/
│   ├── __init__.py              # 导出 triton_marlin_gemm / gluon_marlin_gemm
│   ├── triton_marlin_gemm.py    # Triton 实现（含单 group / 多 group 两个 kernel）
│   └── gluon_marlin_gemm.py     # Gluon 实现（显式 layout + ampere mma_v2 + lop3 反量化）
├── bench/bench.py               # 性能对比：triton / gluon / vLLM
├── tests/test_correctness.py    # 正确性测试（pytest，对比 vLLM 输出）
├── artifacts/                   # 编译产物参考（MLIR / PTX）
├── environment.yml              # conda 环境定义
└── pyproject.toml
```

## 环境

运行代码使用 conda 环境 `triton-dev`：

```bash
conda activate triton-dev
```

环境内已有：`torch 2.13 / triton 3.9 / vllm 0.30`。如需重建：
`conda env create -f environment.yml`（或 `pip install -e ".[dev]"`）。

## 使用

```bash
# 正确性测试（8 个 case，对比 vLLM）
conda activate triton-dev && pytest -v tests

# 单文件快速自检
python ops/triton_marlin_gemm.py
python ops/gluon_marlin_gemm.py

# 性能对比
python bench/bench.py
python bench/bench.py --shapes 512 4096 --batch-sizes 1 8 --group-size 64
```

调用方式与 vLLM 保持一致：

```python
from vllm.scalar_type import scalar_types
from ops import triton_marlin_gemm, gluon_marlin_gemm

c = gluon_marlin_gemm(
    a=a, c=None, b_q_weight=q_w, b_bias=None, b_scales=scales,
    a_scales=None, global_scale=None, b_zeros=None, workspace=workspace,
    b_q_type=scalar_types.uint4b8, size_m=m, size_n=n, size_k=k,
)
```

## 约束

- 权重量化类型仅支持 `uint4b8`（零点为 8，反量化为 `q - 8`）
- `a` / `b_scales` 为 `float16`，`a` 行主序（`stride(1) == 1`）
- `N % 64 == 0`，`K % 16 == 0`；支持 `group_size == -1`（整列一个 group）与多 group
- 当前每个 block 处理 `16 x 64` 的输出 tile，`M` 按 16 向上取整（越界行会被 mask）

## 实现说明

- **Triton 版**：每线程按 Marlin 的权重重排规则（`waddr` / `shift` / `n_perm_rev`）从
  int32 中解包 4bit 权重，转成 fp16 后交给 `tl.dot`；多 group 时每个 group 先乘 scale 再累加。
- **Gluon 版**：手动指定 `NVMMADistributedLayout` / `DotOperandLayout` / 自定义
  `DistributedLinearLayout`，使权重解包后的寄存器布局直接匹配 `mma_v2` 的 B 操作数，
  并用 `inline_asm_elementwise` 里的 `lop3 + sub.f16x2` 完成 4bit → fp16 的反量化，省去转换开销。

## 参考数据（RTX 5060 Ti, 36 SMs, `group_size=128`）

| shape | triton | gluon | vLLM |
|---|---|---|---|
| N512 K512 M1 | 0.009 ms (0.47x) | 0.004 ms (1.04x) | 0.004 ms (1.00x) |
| N1024 K1024 M16 | 0.018 ms (0.22x) | 0.007 ms (0.53x) | 0.004 ms (1.00x) |
| N2048 K2048 M64 | 0.037 ms (0.52x) | 0.015 ms (1.31x) | 0.019 ms (1.00x) |

（完整结果见 `python bench/bench.py` 输出。）
