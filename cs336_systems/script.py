import torch
import numpy as np
import timeit
import contextlib
from cs336_basics import model as model_module
from cs336_basics import data, nn_utils, optimizer

config = {
    "vocab_size": 10000,
    "context_length": 512,
    "d_model": 1024,
    "num_layers": 24,
    "num_heads": 16,
    "d_ff": 4096,
    "batch_size": 4,
    "device": "mps"
}

def benchmark(mode="forward", mixed_precision=False, warmup=5, run_step=10, config=None):
    device = config["device"]
    transformer = model_module.BasicsTransformerLM(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        d_ff=config["d_ff"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"]
    ).to(device)
    
    opt = optimizer.AdamW(transformer.parameters())
    
    arr = np.random.randint(0, 10000, size=2000)
    x, label = data.get_batch(dataset=arr,
                             batch_size=config["batch_size"],
                             context_length=config["context_length"],
                             device=device)

    ctx = torch.autocast(device_type="mps", dtype=torch.bfloat16) if mixed_precision else contextlib.nullcontext()

    for _ in range(warmup):
        opt.zero_grad()
        with ctx:
            y = transformer(x)
            if mode == "backward":
                loss = nn_utils.cross_entropy(inputs=y, targets=label)
        if mode == "backward":
            loss.backward()
        torch.mps.synchronize()

    times = []
    for _ in range(run_step):
        opt.zero_grad()
        torch.mps.synchronize()
        start = timeit.default_timer()
        
        with ctx:
            y = transformer(x)
            if mode == "backward":
                loss = nn_utils.cross_entropy(inputs=y, targets=label)
        
        if mode == "backward":
            loss.backward()
        
        torch.mps.synchronize()
        end = timeit.default_timer()
        times.append((end - start) * 1000)

    return np.mean(times), np.std(times)

def main():
    for mode in ["forward", "backward"]:
        for mp in [False, True]:
            mp_label = "BF16" if mp else "FP32"
            avg, std = benchmark(mode=mode, mixed_precision=mp, config=config)
            print(f"Mode: {mode:8} | Precision: {mp_label:4} | Avg: {avg:8.2f} ms | Std: {std:8.2f} ms")

if __name__ == "__main__":
    main()