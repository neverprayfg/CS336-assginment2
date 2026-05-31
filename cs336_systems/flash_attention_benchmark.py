from __future__ import annotations

import argparse
import gc
from collections.abc import Callable

import torch
import triton

from cs336_systems.flash_attention import FlashAttentionPytorch, FlashAttentionTriton


BATCH_SIZE = 1
SEQ_LENS = [2**i for i in range(7, 17)]
DIMS = [2**i for i in range(4, 8)]
DTYPES = [torch.bfloat16, torch.float32]
DTYPE_NAMES = {
    torch.bfloat16: "bf16",
    torch.float32: "fp32",
}


def reset_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def make_inputs(seq_len: int, dim: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = torch.randn(BATCH_SIZE, seq_len, dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(BATCH_SIZE, seq_len, dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(BATCH_SIZE, seq_len, dim, device=device, dtype=dtype, requires_grad=True)
    do = torch.randn(BATCH_SIZE, seq_len, dim, device=device, dtype=dtype)
    return q, k, v, do


def clear_grads(*tensors: torch.Tensor) -> None:
    for tensor in tensors:
        tensor.grad = None


def bench_ms(fn: Callable[[], None], warmup: int, rep: int) -> float:
    torch.cuda.synchronize()
    return float(triton.testing.do_bench(fn, warmup=warmup, rep=rep))


def bench_forward(
    attention: type[torch.autograd.Function],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    warmup: int,
    rep: int,
) -> float:
    def fn() -> None:
        attention.apply(q, k, v, True)

    return bench_ms(fn, warmup, rep)


def bench_backward(
    attention: type[torch.autograd.Function],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    warmup: int,
    rep: int,
) -> float:
    # Build the autograd graph outside the measured region so this measures the
    # backward kernels for one already-computed output.
    o = attention.apply(q, k, v, True)

    def fn() -> None:
        clear_grads(q, k, v)
        o.backward(do, retain_graph=True)

    return bench_ms(fn, warmup, rep)


def bench_forward_backward(
    attention: type[torch.autograd.Function],
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    warmup: int,
    rep: int,
) -> float:
    def fn() -> None:
        clear_grads(q, k, v)
        o = attention.apply(q, k, v, True)
        o.backward(do)

    return bench_ms(fn, warmup, rep)


def run_one_impl(
    name: str,
    attention: type[torch.autograd.Function],
    seq_len: int,
    dim: int,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int,
    rep: int,
) -> dict[str, str | int | float]:
    q, k, v, do = make_inputs(seq_len, dim, dtype, device)
    result: dict[str, str | int | float] = {
        "impl": name,
        "seq_len": seq_len,
        "dim": dim,
        "dtype": DTYPE_NAMES[dtype],
        "forward_ms": "ERR",
        "backward_ms": "ERR",
        "fwd_bwd_ms": "ERR",
    }

    benchmarks = [
        ("forward_ms", lambda: bench_forward(attention, q, k, v, warmup, rep)),
        ("backward_ms", lambda: bench_backward(attention, q, k, v, do, warmup, rep)),
        ("fwd_bwd_ms", lambda: bench_forward_backward(attention, q, k, v, do, warmup, rep)),
    ]
    for column, benchmark in benchmarks:
        try:
            result[column] = benchmark()
        except torch.OutOfMemoryError:
            result[column] = "OOM"
        except RuntimeError as exc:
            message = str(exc).splitlines()[0]
            result[column] = f"ERR: {message[:72]}"
        finally:
            reset_cuda()

    return result


def format_cell(value: str | int | float) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def print_markdown_table(rows: list[dict[str, str | int | float]]) -> None:
    columns = ["seq_len", "dim", "dtype", "impl", "forward_ms", "backward_ms", "fwd_bwd_ms"]
    headers = ["seq_len", "dim", "dtype", "impl", "forward ms", "backward ms", "fwd+bwd ms"]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        print("| " + " | ".join(format_cell(row[column]) for column in columns) + " |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Triton FlashAttention-2 against a plain PyTorch causal attention implementation.")
    parser.add_argument("--warmup", type=int, default=25, help="Warmup iterations passed to triton.testing.do_bench.")
    parser.add_argument("--rep", type=int, default=100, help="Measured repetitions passed to triton.testing.do_bench.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed used before generating benchmark inputs.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark expects a CUDA GPU, e.g. one B200.")

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    print(f"device: {torch.cuda.get_device_name(device)}")
    print(f"batch_size: {BATCH_SIZE}")
    print("causal: True")
    print(f"warmup: {args.warmup}")
    print(f"rep: {args.rep}")
    print()

    rows: list[dict[str, str | int | float]] = []
    implementations: list[tuple[str, type[torch.autograd.Function]]] = [
        ("triton", FlashAttentionTriton),
        ("pytorch", FlashAttentionPytorch),
    ]

    for seq_len in SEQ_LENS:
        for dim in DIMS:
            for dtype in DTYPES:
                for name, attention in implementations:
                    row = run_one_impl(name, attention, seq_len, dim, dtype, device, args.warmup, args.rep)
                    rows.append(row)
                    print_markdown_table([row])
                    print()

    print("full results:")
    print_markdown_table(rows)


if __name__ == "__main__":
    main()
