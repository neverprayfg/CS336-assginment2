import os
import time
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def sync_device():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class DDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module
        if not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before DDP.")
        self.world_size = dist.get_world_size()

        self.broadcast_init()

    def broadcast_init(self):
        params = list(self.module.parameters())
        if not params:
            return

        param_data = [p.data for p in params]
        flat_params = torch._utils._flatten_dense_tensors(param_data)
        dist.broadcast(flat_params, src=0)

        for p, synced in zip(params, torch._utils._unflatten_dense_tensors(flat_params, param_data)):
            p.data.copy_(synced)

    def forward(self, *inputs, **kwargs):
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        params_with_grad = [p for p in self.module.parameters() if p.grad is not None]
        if not params_with_grad:
            return

        grads = [p.grad for p in params_with_grad]
        flat_grads = torch._utils._flatten_dense_tensors(grads)
        dist.all_reduce(flat_grads, op=dist.ReduceOp.SUM)
        flat_grads.div_(self.world_size)

        for grad, synced_grad in zip(grads, torch._utils._unflatten_dense_tensors(flat_grads, grads)):
            grad.copy_(synced_grad)


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29501"

    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def ddp_worker(rank, world_size, epoch, measure=False):
    import numpy as np
    from cs336_basics import data, nn_utils, optimizer
    from cs336_basics.model import BasicsTransformerLM

    setup(rank, world_size)

    try:
        model = BasicsTransformerLM(vocab_size=10000,
                                    d_model=1024,
                                    d_ff=4096,
                                    num_layers=24,
                                    num_heads=16,
                                    context_length=512)

        device = f"cuda:{rank}"

        model.to(device)
        model = DDP(model)

        optim = optimizer.AdamW(model.parameters())

        arr = np.random.randint(0, 10000, size=600)

        # 分布式训练开始
        if measure:
            dist.barrier()
            sync_device()
            train_start = time.perf_counter()

        for _ in range(0, epoch):
            x, label = data.get_batch(arr, 4, 512, device)
            y = model(x)
            loss = nn_utils.cross_entropy(inputs=y, targets=label)
            loss.backward()

            model.finish_gradient_synchronization()
            optim.step()
            optim.zero_grad()

        if measure:
            sync_device()
            dist.barrier()
            train_time_s = time.perf_counter() - train_start
            if rank == 0:
                print(
                    "[simple_ddp] "
                    f"benchmark_epoch={epoch}, "
                    f"train_time={train_time_s:.3f} s, "
                    f"avg_iter={train_time_s / epoch * 1000:.3f} ms"
                )

        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run(warmup_epoch=5, benchmark_epoch=20):

    gpus = torch.cuda.device_count()

    mp.spawn(
        ddp_worker,
        args=(gpus, warmup_epoch, False),
        nprocs=gpus,
        join=True
    )

    mp.spawn(
        ddp_worker,
        args=(gpus, benchmark_epoch, True),
        nprocs=gpus,
        join=True
    )

if __name__ == "__main__":
    run()
