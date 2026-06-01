以下是 CS336 作业 2 中“5 Distributed Data Parallel Training（分布式数据并行训练）”章节的中文翻译：

---

# 5 分布式数据并行训练

在作业的这一部分中，我们将探索使用多个 GPU 训练语言模型的方法，重点关注**数据并行（Data Parallelism）**。我们将首先介绍 PyTorch 中分布式通信的基础知识。然后，我们将研究分布式数据并行训练的一种简易（naïve）实现，接着实现并基准测试几种提高通信效率的改进方案。

## 5.1 PyTorch 中的单节点分布式通信

让我们先来看一个简单的 PyTorch 分布式应用程序，其目标是生成四个随机整数张量并计算它们的总和。

在下面的分布式示例中，我们将派生（spawn）四个工作进程（worker processes），每个进程都会生成一个随机整数张量。为了在这些工作进程之间对张量求和，我们将调用 **all-reduce** 集合通信操作，该操作会将每个进程上的原始数据张量替换为全规约后的结果（即总和）。

现在让我们来看一下代码：

```python
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    # 初始化进程组，使用 "gloo" 后端
    dist.init_process_group("gloo", rank=rank, world_size=world_size)

def distributed_demo(rank, world_size):
    setup(rank, world_size)
    data = torch.randint(0, 10, (3,))
    print(f"rank {rank} data (before all-reduce): {data}")
    # 执行 all-reduce 操作，设置为同步模式
    dist.all_reduce(data, async_op=False)
    print(f"rank {rank} data (after all-reduce): {data}")

if __name__ == "__main__":
    world_size = 4
    mp.spawn(fn=distributed_demo, args=(world_size, ), nprocs=world_size, join=True)
```

运行上述脚本后，我们得到如下输出。正如预期的那样，每个工作进程最初持有不同的 `data` 张量。在执行 all-reduce 操作（对所有工作进程的张量求和）之后，每个工作进程上的 `data` 都会被原地修改，以持有全规约后的结果。[^2]

```text
$ uv run python distributed_hello_world.py
rank 3 data (before all-reduce): tensor([3, 7, 8])
rank 0 data (before all-reduce): tensor([4, 4, 7])
rank 2 data (before all-reduce): tensor([6, 0, 7])
rank 1 data (before all-reduce): tensor([9, 5, 3])
rank 1 data (after all-reduce): tensor([22, 16, 25])
rank 0 data (after all-reduce): tensor([22, 16, 25])
rank 3 data (after all-reduce): tensor([22, 16, 25])
rank 2 data (after all-reduce): tensor([22, 16, 25])
```

[^2]: 如果你多次运行此脚本，你会注意到打印输出的顺序不是确定的。由于此应用程序在分布式设置中运行，我们无法控制命令运行的确切顺序——我们唯一的保证是在 all-reduce 操作完成后，各个进程将持有位对位相同的（bitwise identical）结果张量。

现在让我们更仔细地回顾一下上面的脚本。`mp.spawn` 命令会派生 `nprocs` 个进程来运行带有提供参数 `args` 的函数 `fn`。此外，函数 `fn` 在调用时会被传入 `fn(rank, *args)`，其中 `rank` 是工作进程的索引（值介于 0 和 `nprocs-1` 之间）。因此，我们的 `distributed_demo` 函数必须接受这个整数 rank 作为其第一个位置参数。此外，我们传入了 `world_size`，它指的是工作进程的总数。

每个工作进程都属于一个**进程组（process group）**，该进程组通过 `dist.init_process_group` 初始化。进程组代表多个工作进程，它们将通过共享的主节点（master）进行协调和通信。主节点由其 IP 地址和端口定义，主节点运行 rank 为 0 的进程。像 all-reduce 这样的集合通信操作会在进程组中的每个进程上运行。

在这个例子中，我们使用 `"gloo"` 后端初始化了进程组，但也有其他后端可用。特别是 `"nccl"` 后端将使用 NVIDIA NCCL 集合通信库，对于 CUDA 张量，它通常具有更好的性能。但是，NCCL 只能在带有 GPU 的机器上使用，而 Gloo 可以在仅有 CPU 的机器上运行。在进行分布式 GPU 训练时，你应该始终使用 NCCL；仅在没有 GPU 可用的本地开发环境中使用 Gloo。在此示例中使用 Gloo 是因为它支持在仅 CPU 的机器上进行本地执行和开发。

运行多 GPU 任务时，请确保不同的 rank 使用不同的 GPU。一种方法是在 `setup` 函数中调用 `torch.cuda.set_device(rank)`，这样 `tensor.to("cuda")` 将自动将其移动到指定的设备。或者，你可以显式创建一个特定于 rank 的设备字符串（例如 `device = f"cuda:{rank}"`），然后将此设备字符串作为任何数据移动的目标设备（例如 `tensor.to(f"cuda:{rank}")`）。

### 术语

在作业的其余部分（以及你可能在网上看到的各种其他资源）中，你可能会在 PyTorch 分布式通信的上下文中遇到以下术语。虽然我们在本作业中专注于单节点、多进程的分布式训练，但这些术语对于理解一般的分布式训练非常有用。参见图 3 的视觉表示。

*   **node（节点）**：网络上的一台机器。
*   **worker（工作者）**：参与分布式训练的一个程序实例。在本作业中，每个 worker 将拥有一个单独的进程，因此我们将 worker、process（进程）和 worker process 互换使用。但在实践中，一个 worker 可能会使用多个进程（例如，用于加载训练数据），因此这些术语并不总是等价的。
*   **world size**：进程组中总的工作者数量。
*   **global rank（全局秩）**：一个整数 ID（介于 0 和 `world_size-1` 之间），用于唯一标识进程组中的一个工作者。例如，对于 world size 为 2 的情况，一个进程的 global rank 为 0（主进程），另一个进程的 rank 为 1。
*   **local world size（本地总进程数）**：跨不同节点运行应用程序时，local world size 是指在给定节点上本地运行的工作者数量。例如，如果我们有一个在 2 个节点上各派生 4 个工作者的应用程序，那么 world size 将为 8，而 local world size 将为 4。请注意，在单节点上运行时，工作者的 local world size 等于（global）world size。
*   **local rank（本地秩）**：一个整数 ID（介于 0 和 `local_world_size-1` 之间），用于唯一标识机器上本地工作者的索引。例如，如果我们有一个在 2 个节点上各派生 4 个进程的应用程序，则每个节点都将拥有 local rank 为 0、1、2 和 3 的工作者。请注意，在运行单节点多进程分布式应用程序时，进程的 local rank 等于其 global rank。

---
（图 3：在 2 个节点上运行、world size 为 8 的分布式应用程序示意图...）

### 5.1.1 分布式应用程序基准测试的最佳实践

在作业的这部分中，你将对分布式应用程序进行基准测试，以更好地了解通信带来的开销。以下是一些最佳实践：

*   只要有可能，就在同一台机器上运行基准测试，以便进行受控比较。
*   在计时目标操作之前，执行多次预热（warm-up）步骤。这对于 NCCL 通信调用尤为重要。通常 5 次预热迭代就足够了。
*   在 GPU 上进行基准测试时，调用 `torch.cuda.synchronize()` 以等待 CUDA 操作完成。请注意，即使在调用 `async_op=False` 的通信操作时，这也是必要的，因为该调用在操作排入 GPU 队列时就会返回（而不是在通信实际完成时）。[^3]
*   不同 rank 之间的耗时可能会略有不同，因此通常会汇总各 rank 的测量值以改进估算。你可能会发现 all-gather 集合通信（特别是 `dist.all_gather_object` 函数）对于收集所有 rank 的结果很有用。
*   通常情况下，先在 CPU 上使用 Gloo 进行本地调试，然后根据给定问题的要求，在 GPU 上使用 NCCL 进行基准测试。

[^3]: 详见 https://github.com/pytorch/pytorch/issues/68112#issuecomment-965932386。

> **问题 (distributed_communication_single_node): 单节点分布式通信 (5 分)**
>
> 编写一个脚本来基准测试单节点多进程设置中 all-reduce 操作的运行时间。上面的示例代码可能提供了一个合理的起点。实验以下不同的设置：
> *   **all-reduce 数据大小**：float32 数据张量，范围包括 1MB、10MB、100MB、1GB。
> *   **GPU/进程数量**：2、4 或 6 个。
> *   **资源要求**：最多 6 个 GPU。每个基准测试运行应耗时少于 5 分钟。
>
> **交付成果**：比较各种设置的图表和/或表格，并附带 2-3 句关于结果以及各种因素如何相互作用的评价。

## 5.2 分布式数据并行训练的简易实现

现在我们已经了解了在 PyTorch 中编写分布式应用程序的基础知识，让我们构建一个分布式数据并行（DDP）训练的极简实现。

数据并行将批次（batches）拆分到多个设备（例如 GPU）上，从而能够使用单台设备无法容纳的大批量进行训练。例如，假设有四个设备，每个设备可以处理的最大批量大小为 32，则数据并行训练将实现 128 的有效批量大小。

以下是进行简易分布式数据并行训练的步骤。最初，每个设备都会构建一个（随机初始化的）模型。我们使用 **broadcast（广播）** 集合通信操作将模型参数从 rank 0 发送到所有其他 rank。在训练开始时，每个设备都持有完全相同的模型参数和优化器状态（例如 Adam 中累积的梯度统计信息）。

1.  给定一个包含 $n$ 个样本的批次，该批次被分片（sharded），每个设备接收 $n/d$ 个互不重叠的样本（其中 $d$ 是用于数据并行的设备数量）。$d$ 应该能整除 $n$，否则某些 rank 会比其他 rank 做更多的工作，且该步骤会受限于最慢的进程。
2.  每个设备使用其本地副本的模型参数，对其接收到的 $n/d$ 个样本运行前向传播和反向传播以计算梯度。请注意，此时每个设备持有的梯度是仅根据其接收到的 $n/d$ 个样本计算出来的。
3.  然后，我们使用 **all-reduce** 集合通信操作在不同设备之间对梯度取平均值，这样每个设备都持有在所有 $n$ 个样本上取平均后的梯度。
4.  接下来，每个设备运行优化器步骤（optimizer step）来更新其参数副本——从优化器的角度来看，它只是在优化一个本地模型。由于所有设备都从相同的初始模型和优化器状态开始，并且在每次迭代中使用相同的平均梯度，因此参数和优化器状态在所有不同设备上将保持同步。至此，我们完成了一次训练迭代，并可以重复此过程。

> **问题 (naive_ddp): 简易 DDP (5 分)**
>
> **交付成果**：实现一个简易形式的分布式数据并行训练，在反向传播后对每个参数的梯度进行 all-reduce。为了测试你的实现，请实现 `[adapters.get_ddp]` 以及（可选的）`[adapters.ddp_on_after_backward]`，然后运行 `uv run pytest tests/test_ddp.py`。

> **问题 (naive_ddp_benchmarking): 简易 DDP 基准测试 (3 分)**
>
> 在这个简易 DDP 实现中，参数梯度在每次反向传播后分别在各 rank 之间进行 all-reduce。为了更好地了解数据并行训练的开销，请创建一个脚本，为您之前实现的语言模型在使用此简易 DDP 实现训练时进行基准测试。测量每次训练迭代的总时间以及用于通信梯度的比例。在单节点设置下（1 节点 x 2 GPU）针对第 2.1.2 节中描述的 **xl** 模型大小收集测量值。
>
> **交付成果**：对基准测试设置的描述，以及每个设置测得的单次训练迭代时间和通信梯度的时间。

## 5.3 改进基础 DDP 实现

我们在第 5.2 节中看到的极简 DDP 实现有几个关键局限：

1.  它为每个参数张量执行单独的 all-reduce 操作。每次通信调用都会产生开销，因此将通信调用进行批处理（batching）以最小化此类开销可能是有利的。
2.  它等待反向传播结束后才开始通信梯度。然而，反向传播是增量计算的。因此，当一个参数的梯度准备就绪时，它可以立即被通信，而无需等待其他参数的梯度。这允许我们将梯度的通信与反向传播的计算重叠（overlap），从而减少分布式数据并行训练的开销。

在作业的这部分中，我们将依次解决这些局限性，并衡量它们对训练速度的影响。

### 5.3.1 减少通信调用次数

与其为每个参数张量发起一次通信调用，不如看看我们是否可以通过对 all-reduce 进行批处理来提高性能。具体来说，我们将获取想要进行 all-reduce 的梯度，将它们连接（concatenate）成一个单一的张量，然后在所有 rank 之间对这个组合后的张量进行 all-reduce。使用 `torch._utils._flatten_dense_tensors` 和 `torch._utils._unflatten_dense_tensors` 可能会有所帮助。

> **问题 (minimal_ddp_flat_benchmarking): 扁平化梯度的极简 DDP 基准测试 (2 分)**
>
> 修改你的极简 DDP 实现，以通信一个包含所有参数扁平化梯度后的张量。在之前使用的条件下（1 节点 x 2 GPU，第 2.1.2 节所述的 **xl** 模型大小），将其性能与为每个参数张量发起 all-reduce 的极简 DDP 实现进行比较。
>
> **交付成果**：在使用单次批处理 all-reduce 调用的分布式数据并行训练下，测得的每次训练迭代时间和通信梯度的时间。用 1-2 句话比较批处理通信与单独通信梯度的结果。

### 5.3.2 计算与单个参数梯度通信的重叠

虽然对通信调用进行批处理可能有助于降低发起大量小型 all-reduce 操作相关的开销，但所有的通信时间仍然直接计入总开销中。为了解决这个问题，我们可以利用以下观察结果：反向传播会逐层增量地计算梯度（从损失函数开始并向输入方向移动）——因此，我们可以在参数梯度准备就绪时立即对其进行 all-reduce，通过将反向传播的计算与梯度的通信重叠来减少数据并行训练的开销。

我们将首先实现并基准测试一个分布式数据并行包装器，该包装器在反向传播期间，当单个参数张量的梯度准备就绪时，异步地对它们进行 all-reduce。以下提示可能有用：

**反向钩子（Backward hooks）**：要在反向传播中累积梯度后自动调用参数上的函数，你可以使用 `register_post_accumulate_grad_hook` 函数。[^4]

[^4]: 参见 https://pytorch.org/docs/stable/generated/torch.Tensor.register_post_accumulate_grad_hook.html 了解更多信息和使用示例。

**异步通信**：所有 PyTorch 集合通信操作都支持同步（`async_op=False`）和异步（`async_op=True`）执行。同步调用将阻塞，直到集合操作在 GPU 上排队。这并不意味着 CUDA 操作已完成，因为 CUDA 操作本身是异步的。尽管如此，后续使用该输出的函数调用将按预期工作。[^5] 相比之下，异步调用将返回一个分布式请求句柄（request handle）——因此，当函数返回时，集合通信操作甚至不保证已在 GPU 上排队，更不用说完成了。要等待操作在 GPU 上排队（从而使输出在后续操作中可用），你可以对返回的通信句柄调用 `handle.wait()`。

[^5]: 在高级情况下，如果你使用多个 CUDA 流，你可能需要跨流进行显式同步以确保输出已准备好供后续操作使用。参见 https://pytorch.org/docs/stable/notes/cuda.html#cuda-streams。

例如，以下两个示例分别通过同步或异步调用对张量列表中的每个张量进行 all-reduce：

```python
tensors = [torch.rand(5) for _ in range(10)]

# 同步：阻塞直到操作在 GPU 上排队。
for tensor in tensors:
    dist.all_reduce(tensor, async_op=False)

# 异步：每次调用后立即返回，并在最后等待结果。
handles = []
for tensor in tensors:
    handle = dist.all_reduce(tensor, async_op=True)
    handles.append(handle)

# ... 
# 可以执行其他不依赖于 all-reduce 结果的命令
# ...

# 确保 all-reduce 调用已排队，
# 从而可以排队依赖于 all-reduce 输出的其他操作。
for handle in handles:
    handle.wait()
handles.clear()
```

> **问题 (ddp_overlap_individual_parameters): 个别参数重叠的 DDP (5 分)**
>
> 实现一个 Python 类来处理分布式数据并行训练。该类应包装任意 `PyTorch nn.Module`，并在训练前负责广播权重（以便所有 rank 具有相同的初始参数）以及发起用于梯度平均的通信调用。我们建议使用以下公共接口：
> *   `def __init__(self, module: torch.nn.Module)`：给定一个已实例化的待并行化的 `PyTorch nn.Module`，构造一个处理跨 rank 梯度同步的 DDP 容器。
> *   `def forward(self, *inputs, **kwargs)`：使用提供的参数调用包装模块的 `forward()` 方法。
> *   `def finish_gradient_synchronization(self)`：被调用时，等待异步通信调用在 GPU 上完成。
>
> 要使用此类进行分布式训练，我们将把一个模块传递给它进行包装，然后在运行 `optimizer.step()` 之前添加对 `finish_gradient_synchronization()` 的调用，以确保优化器步骤（一个依赖于梯度的操作）可以安全地排队：
>
> ```python
> model = ToyModel().to(device)
> ddp_model = DDP(model)
> for _ in range(train_steps):
>     x, y = get_batch()
>     logits = ddp_model(x)
>     loss = loss_fn(logits, y)
>     loss.backward()
>     ddp_model.finish_gradient_synchronization()
>     optimizer.step()
> ```
>
> **交付成果**：实现一个处理分布式数据并行训练的容器类。该类应使梯度通信与反向传播的计算重叠。为了测试你的 DDP 类，首先实现适配器 `[adapters.get_ddp]` 和 `[adapters.ddp_on_after_backward]`（后者是可选的，取决于你的实现，你可能不需要它）。
>
> 然后，要执行测试，运行 `uv run pytest tests/test_ddp.py`。我们建议多次运行测试（例如 5 次），以确保其可靠通过。

> **问题 (ddp_overlap_individual_parameters_benchmarking): 个别参数重叠的 DDP 基准测试 (1 分)**
>
> (a) 在将反向传播计算与个别参数梯度通信重叠时，对 DDP 实现的性能进行基准测试。将其性能与我们之前研究的设置（为每个参数张量发起 all-reduce 的极简 DDP 实现，或在所有参数张量的连接体上发起单个 all-reduce）进行比较，设置相同：1 节点，2 GPU，以及第 2.1.2 节中描述的 **xl** 模型大小。
>
> **交付成果**：在反向传播与个别参数梯度通信重叠时，测得的每次训练迭代时间，并用 1-2 句话比较结果。
>
> (b) 使用 Nsight 性能分析器对你的基准测试代码（使用 1 节点、2 GPU、xl 模型大小设置）进行分析，比较初始 DDP 实现与此重叠实现。直观地比较这两个轨迹，并提供一张性能分析器截图，证明一个实现将计算与通信重叠，而另一个则没有。
>
> **交付成果**：2 张截图（一张来自初始 DDP 实现，另一张来自这个将计算与通信重叠的 DDP 实现），直观地展示通信是否与反向传播重叠。