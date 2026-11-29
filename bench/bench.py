
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import triton

from vllm.scalar_type import scalar_types
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
from vllm._custom_ops import marlin_gemm as vllm_marlin_gemm

from ops import gluon_marlin_gemm, triton_marlin_gemm


def parse_args():
    p = argparse.ArgumentParser(description="Benchmark Marlin GEMM kernels")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--shapes", type=int, nargs="+", default=[512, 1024, 2048],
                   help="square N=K shapes to benchmark")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 16, 64])
    p.add_argument("--rep", type=int, default=100, help="ms per do_bench_cudagraph measurement")
    return p.parse_args()


def main():
    args = parse_args()
    device = "cuda"
    group_size = args.group_size
    shapes = [(s, s) for s in args.shapes]
    batch_sizes = args.batch_sizes
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}, {props.multi_processor_count} SMs | uint4b8 Marlin GEMM | group_size={group_size}")
    print(f"{'shape':>18} | {'triton (ms / x)':>20} | {'gluon (ms / x)':>20} | {'vLLM (ms / x)':>20}")
    print("-" * 90)

    for n, k in shapes:
        torch.manual_seed(0)
        w = (torch.randn(k, n, device=device) * 0.2).half()
        _, marlin_q_w, marlin_s= marlin_quantize(
            w, scalar_types.uint4b8, group_size
        )
        workspace = torch.zeros(n // 64 * 16, dtype=torch.int32, device=device)

        for m in batch_sizes:
            torch.manual_seed(1)
            a = torch.randn(m, k, dtype=torch.float16, device=device)

            fns = {
                "triton": lambda: triton_marlin_gemm(a=a, c=None, b_q_weight=marlin_q_w, b_bias=None, b_scales=marlin_s, a_scales=None, global_scale=None, b_zeros=None, workspace=workspace, b_q_type=scalar_types.uint4b8, size_m=m, size_n=n, size_k=k),
                "gluon": lambda: gluon_marlin_gemm(a=a, c=None, b_q_weight=marlin_q_w, b_bias=None, b_scales=marlin_s, a_scales=None, global_scale=None, b_zeros=None, workspace=workspace, b_q_type=scalar_types.uint4b8, size_m=m, size_n=n, size_k=k),
                "vllm": lambda: vllm_marlin_gemm(a=a, c=None, b_q_weight=marlin_q_w, b_bias=None, b_scales=marlin_s, a_scales=None, global_scale=None, b_zeros=None, workspace=workspace, b_q_type=scalar_types.uint4b8, size_m=m, size_n=n, size_k=k),
            }
            times = {}
            for name, fn in fns.items():
                torch.cuda.synchronize()
                times[name] = triton.testing.do_bench_cudagraph(
                    fn, rep=args.rep, return_mode="median"
                )

            baseline = times["vllm"]
            fields = [f"{times[name]:7.3f} {baseline / times[name]:6.2f}x" for name in fns]
            print(f"{f'N{n} K{k} M{m}':>18} | " + " | ".join(fields))

    print("\nSpeedup = vLLM time / operator time; vLLM is the 1.00x baseline.")


if __name__ == "__main__":
    main()

