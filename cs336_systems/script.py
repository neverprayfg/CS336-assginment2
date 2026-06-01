import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import time

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29501"
    # 对于 GPU 通信，使用 nccl 后端
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    torch.cuda.set_device(rank)

def benchmark_all_reduce(rank, world_size, sizes_in_mb):
    setup(rank, world_size)
    
    # 打印表头
    if rank == 0:
        print(f"\n--- 运行配置: {world_size} GPUs ---")
        print(f"{'Size (MB)':>10} | {'Time (ms)':>12} | {'Bandwidth (GB/s)':>15}")
        print("-" * 45)

    for mb_size in sizes_in_mb:
        # float32 是 4 字节，计算元素数量
        num_elements = (mb_size * 1024 * 1024) // 4
        data = torch.randn(num_elements, device=f"cuda:{rank}", dtype=torch.float32)
        
        # 预热 (Warm-up)
        for _ in range(5):
            dist.all_reduce(data)
        
        torch.cuda.synchronize()
        dist.barrier() # 确保所有进程同步开始计时
        
        # 开始计时
        num_iters = 20
        start_time = time.perf_counter()
        
        for _ in range(num_iters):
            dist.all_reduce(data)
        
        torch.cuda.synchronize()
        end_time = time.perf_counter()
        
        avg_time_s = (end_time - start_time) / num_iters
        avg_time_ms = avg_time_s * 1000
        
        # 计算算法带宽 (Algorithm Bandwidth)
        # All-reduce 的传输数据量公式通常按 2 * (n-1)/n * size 计算
        bandwidth = (2 * (world_size - 1) / world_size * mb_size / 1024) / avg_time_s
        
        if rank == 0:
            print(f"{mb_size:>10} | {avg_time_ms:>12.3f} | {bandwidth:>15.3f}")

    dist.destroy_process_group()

def run_benchmarks():
    # 测试的设置
    sizes_mb = [1, 10, 100, 1024]  # 1MB, 10MB, 100MB, 1GB
    gpu_counts = [2, 4, 6]
    
    # 检查当前机器可用 GPU 数量
    available_gpus = torch.cuda.device_count()
    
    for world_size in gpu_counts:
        if world_size > available_gpus:
            print(f"跳过 {world_size} GPU 测试，因为只有 {available_gpus} 个可用。")
            continue
            
        # 为每个 gpu_count 启动多进程
        mp.spawn(
            benchmark_all_reduce,
            args=(world_size, sizes_mb),
            nprocs=world_size,
            join=True
        )

if __name__ == "__main__":
    # 注意：在某些环境下，为了避免多次初始化导致的错误，建议在命令行手动指定 GPU 数量
    # 或者像这里一样，在 main 中循环 spawn。
    run_benchmarks()