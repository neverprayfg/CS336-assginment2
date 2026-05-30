import os
import sys
import timeit
import multiprocessing as mp

import torch
from cs336_basics import model as model_module


config = {
    "batch_size": 8,
    "device": "mps",
}


def sync():
    if config["device"] == "mps":
        torch.mps.synchronize()
    elif config["device"] == "cuda":
        torch.cuda.synchronize()


def benchmark_once(
    warmup_step: int,
    run_step: int,
    d_model: int,
    sequence_length: int,
):
    device = config["device"]

    x = torch.randn(
        config["batch_size"],
        sequence_length,
        d_model,
        device=device,
        dtype=torch.float32,
    )

    model = torch.compile(model_module.CausalMultiHeadSelfAttention(
        d_model=d_model,
        num_heads=1,
        positional_encoder=None,
    ))
    model = model.to(device)

    model.train()

    for _ in range(warmup_step):
        model.zero_grad(set_to_none=True)
        y = model(x)
        loss = y.mean()
        loss.backward()
        sync()

    forward_times = []
    backward_times = []

    for _ in range(run_step):
        model.zero_grad(set_to_none=True)

        sync()
        t0 = timeit.default_timer()

        y = model(x)

        sync()
        t1 = timeit.default_timer()

        loss = y.mean()
        loss.backward()

        sync()
        t2 = timeit.default_timer()

        forward_times.append(t1 - t0)
        backward_times.append(t2 - t1)

    fwd = sum(forward_times) / len(forward_times)
    bwd = sum(backward_times) / len(backward_times)

    print(
        f"d_model={d_model:>3}, seq={sequence_length:>5}, "
        f"forward={fwd:.6f}s, backward={bwd:.6f}s",
        flush=True,
    )


def child_entry(warmup_step, run_step, d_model, sequence_length):
    try:
        benchmark_once(warmup_step, run_step, d_model, sequence_length)
        os._exit(0)

    except RuntimeError as e:
        print(
            f"d_model={d_model:>3}, seq={sequence_length:>5}, OOM or RuntimeError: {e}",
            flush=True,
        )
        os._exit(100)

    except BaseException as e:
        print(
            f"d_model={d_model:>3}, seq={sequence_length:>5}, fatal error: {e}",
            flush=True,
        )
        os._exit(101)


def run_one_case(warmup_step, run_step, d_model, seq, timeout_sec=300):
    p = mp.Process(
        target=child_entry,
        args=(warmup_step, run_step, d_model, seq),
    )
    p.start()
    p.join(timeout=timeout_sec)

    if p.is_alive():
        print(
            f"d_model={d_model:>3}, seq={seq:>5}, timeout, killed",
            flush=True,
        )
        p.kill()
        p.join()
        return False

    return p.exitcode == 0


def main():
    mp.set_start_method("spawn", force=True)

    d_models = [16, 32, 64, 128]
    seq_lens = [256, 1024, 4096, 8192, 16384]

    for d_model in d_models:
        for seq in seq_lens:
            ok = run_one_case(
                warmup_step=10,
                run_step=20,
                d_model=d_model,
                seq=seq,
                timeout_sec=150,
            )

            if not ok:
                print(
                    f"Stop current d_model={d_model}, move to next d_model.",
                    flush=True,
                )
                break


if __name__ == "__main__":
    main()