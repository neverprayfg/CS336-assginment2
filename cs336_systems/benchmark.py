import torch
import numpy as np
import timeit
from cs336_basics import model as model_module
from cs336_basics import data, nn_utils, optimizer

config = {
    "vocab_size": 10000,
    "context_length": 512,
    "d_model": 768,
    "num_layers": 12,
    "num_heads": 12,
    "d_ff": 3072,
    "batch_size": 4,
    "device": "mps"
}

def benchmark(mode="forward", warmup=5, run_step=10, config=None):
    transformer = model_module.BasicsTransformerLM(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        d_model=config["d_model"],
        d_ff=config["d_ff"],
        num_layers=config["num_layers"],
        num_heads=config["num_heads"]
    ).to(config["device"])
    
    opt = optimizer.AdamW(transformer.parameters())
    
    arr = np.random.randint(0, 10000, size=2000)
    x, label = data.get_batch(dataset=arr,
                             batch_size=config["batch_size"],
                             context_length=config["context_length"],
                             device=config["device"])

    for _ in range(warmup):
        opt.zero_grad()
        y = transformer(x)
        if mode in ["backward", "full"]:
            loss = nn_utils.cross_entropy(inputs=y, targets=label)
            loss.backward()
            if mode == "full":
                opt.step()
        torch.mps.synchronize()

    times = []
    for _ in range(run_step):
        opt.zero_grad()
        
        torch.mps.synchronize()
        start = timeit.default_timer()
        
        y = transformer(x)
        if mode in ["backward", "full"]:
            loss = nn_utils.cross_entropy(inputs=y, targets=label)
            loss.backward()
            if mode == "full":
                opt.step()
                
        torch.mps.synchronize()
        end = timeit.default_timer()
        
        times.append((end - start) * 1000)

    return np.mean(times), np.std(times)

def main():
    modes = ["forward", "backward", "full"]
    for mode in modes:
        avg, std = benchmark(mode=mode, warmup=0, run_step=10, config=config)
        print(f"Mode: {mode:8} | Average: {avg:8.2f} ms | Std: {std:8.2f} ms")

if __name__ == "__main__":
    main()