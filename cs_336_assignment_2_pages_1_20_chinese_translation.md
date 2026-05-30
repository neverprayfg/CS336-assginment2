# CS336 作业 2（系统）：系统与并行

版本 26.1.3  
CS336 教学团队  
2026 年春季

---

# 1 作业概述

在本次作业中，你将亲自实践如何提升单 GPU 训练速度，以及如何将训练扩展到多 GPU。

## 你将实现的内容

1. 基准测试与性能分析框架（benchmarking and profiling harness）
2. 激活检查点（activation checkpointing）
3. Flash Attention 2 Triton Kernel
4. 分布式数据并行训练（Distributed Data Parallel Training）
5. 优化器状态分片（Optimizer State Sharding）
6. 完全分片数据并行训练（Fully Sharded Data Parallel Training）

## 代码结构

本次作业的代码与说明文档托管在 GitHub：

github.com/stanford-cs336/assignment2-systems

请使用 Git 克隆仓库。如果后续有更新，我们会通知你，你只需执行 git pull 即可获取最新版本。

### 目录说明

1. `cs336-basics/`

   在本次作业中，你将对作业 1 中构建的一些组件进行性能分析。该目录包含作业 1 的教师参考实现，因此你会看到：

   - `cs336-basics/pyproject.toml`
   - `cs336-basics/cs336_basics` 包

   如果你希望使用自己实现的模型，可以修改根目录中的 `pyproject.toml`，使其指向你自己的 package。

2. `/`

   即 `cs336-systems` 根目录。我们创建了一个名为 `cs336_systems` 的空模块。注意其中没有任何代码，因此你可以完全从零开始实现。

3. `tests/*.py`

   该目录包含你必须通过的所有测试。这些测试会调用 `tests/adapters.py` 中定义的接口。你需要实现这些 adapter，使你的代码能够与测试对接。

   为了调试，你可以自行编写更多测试或修改测试代码，但最终实现必须能够通过原始提供的测试集。

4. `README.md`

   该文件包含更多关于目录结构的细节，以及环境配置的基础说明。

## 如何提交

你需要向 Gradescope 提交以下文件：

- `writeup.pdf`：回答所有书面问题，请使用排版工具整理答案。
- `code.zip`：包含你编写的全部代码。

运行 `test_and_make_submission.sh` 脚本即可生成 `code.zip`。

---

# 2 性能分析与基准测试（Profiling and Benchmarking）

在作业的第一部分中，我们将探索如何优化 Transformer 模型的性能，以最大化 GPU 利用效率。

我们将对模型进行性能分析，理解前向传播与反向传播过程中时间和显存的消耗位置；随后，我们将使用自定义 GPU Kernel 对 self-attention 操作进行优化，使其速度超过普通 PyTorch 实现。

在后续部分中，我们将进一步利用多 GPU，并学习如何在 GPU 集群上训练模型。

## 2.1 性能分析（Profiling）

在真正开始优化之前，首先对程序进行 profiling 非常重要。这样可以明确程序到底把资源（例如时间与显存）消耗在何处。

否则，我们可能会错误地优化那些并不占据主要时间或内存的部分，从而无法得到可测量的整体性能提升。

我们将实现三种性能评估方式：

1. 使用 Python 标准库，对前向与反向传播进行简单的端到端基准测试。
2. 使用 NVIDIA Nsight Systems 工具进行计算性能分析，以理解 CPU 与 GPU 上各操作的时间分布。
3. 内存性能分析（memory profiling）。

---

## 2.1.1 环境准备 —— 导入你在 Basics 作业中的 Transformer 模型

首先，确保你能够加载上一份作业中的模型。

在上一份作业中，我们将模型封装为 Python package，以便后续能够方便导入。

我们已经在 `./cs336-basics` 文件夹中加入了模型的参考实现，并在 `pyproject.toml` 中进行了配置。正常使用 `uv run [command]` 时，uv 会自动找到该本地 package。

如果你希望使用自己的模型实现，可以修改 `pyproject.toml`，使其指向你自己的 package。

你可以通过以下方式测试模型是否能够被导入：

```bash
$ uv run python
Using CPython 3.13.13
Creating virtual environment at: /path/to/uv/env/dir
 Built cs336-systems @ file:///path/to/systems/dir
 Built cs336-basics @ file:///path/to/basics/dir
Installed 78 packages in 168ms
Python 3.13.13 (main, Apr 7 2026, 20:49:46) [Clang 22.1.1 ] on linux
Type "help", "copyright", "credits" or "license" for more information.
>>> import cs336_basics
```

此时，作业 1 中的相关模块应该已经可用。例如，对于 `model.py`，你可以使用：

```python
import cs336_basics.model
```

---

## 2.1.2 模型规模（Model Sizing）

在整个作业过程中，我们将对不同规模的模型进行 benchmark 与 profiling，以更好地理解性能行为。

为了观察模型规模扩大后的变化，我们将使用下列模型配置。

除 leaderboard 部分外，所有模型均使用：

- 词表大小（vocabulary size）：10000
- batch size：4
- context length：默认 512（除非特别说明）

后续作业会涉及大量表格与图像结果。我们强烈建议你使用代码自动生成论文中的表格，因为手动在 LaTeX 或 Typst 中排版表格会非常繁琐。

可参考：

- `pandas.DataFrame.to_latex()`
- `pandas.DataFrame.to_typst()`

或者自行编写函数，根据你喜欢的数据结构自动生成表格。

| 模型规模 | d_model | d_ff | num_layers | num_heads |
|---|---|---|---|---|
| small | 768 | 3072 | 12 | 12 |
| medium | 1024 | 4096 | 24 | 16 |
| large | 1280 | 5120 | 36 | 20 |
| xl | 2560 | 10240 | 32 | 32 |
| 10B | 4608 | 12288 | 50 | 36 |

表 1：不同模型规模的配置。这些配置大体参考 GPT‑2。

默认使用 context length = 512，除非另有说明。

---

## 2.1.3 端到端基准测试（End-to-End Benchmarking）

现在我们开始实现一个简单的性能评估脚本。

后续我们会测试模型的许多不同变体（例如改变精度、更换层实现等），因此最好通过命令行参数控制这些变体，以便后续快速实验。

首先，我们进行最简单的 profiling：

- 前向传播（forward pass）
- 反向传播（backward pass）
- 优化器更新（optimizer step）

由于我们只关心速度与内存，因此可以直接使用随机初始化的权重与随机数据。

### 关于 GPU Benchmark 的注意事项

性能测量并不简单，一些常见陷阱会导致我们测到错误的结果。

在 GPU benchmark 中，一个重要问题是：

CUDA 调用是异步（asynchronous）的。

例如，当你调用一个 CUDA kernel（如 `torch.matmul`）时，PyTorch 函数会立刻返回控制权，而不会等待 GPU 上的矩阵乘法真正执行完成。

这样做的好处是：CPU 可以继续调度后续操作，而 GPU 同时执行矩阵乘法，从而提高总体吞吐率。

但这也意味着：

如果你只是简单测量 `torch.matmul` 函数返回所需时间，你实际上测到的是 CPU 提交 kernel 的时间，而不是 GPU 真正执行矩阵乘法的时间。

在 PyTorch 中，可以使用：

```python
torch.cuda.synchronize()
```

来等待所有 GPU kernel 执行结束。

这里的 synchronize 指的是：

CPU 运行时与 GPU 运行时同步。

有了这一点，我们才能更准确地测量 CUDA kernel 的真实运行时间。

### 问题（benchmarking_script）：Benchmark 脚本（4 分）

#### (a)

编写一个脚本，对模型进行基础端到端 benchmark。

具体要求如下：

- 根据超参数（如层数）初始化模型。
- 生成随机 batch 数据。
- 运行 `w` 个 warm-up step（不计时），随后测量 `n` 个 step 的执行时间。

测量模式包括：

- 仅 forward
- forward + backward
- 完整训练 step（forward + backward + optimizer step）

具体执行哪种模式由命令行参数控制。

计时可以使用 Python 的 `timeit` 模块，例如：

- `timeit()`
- `timeit.default_timer()`

其中 `default_timer()` 使用系统最高精度时钟，因此比 `time.time()` 更适合 benchmark。

- 每个 step 后调用：

```python
torch.cuda.synchronize()
```

#### Deliverable

一个脚本，能够：

- 根据给定超参数初始化 Transformer
- 创建随机 batch
- benchmark：
  - forward-only
  - forward + backward
  - 完整训练 step

---

#### (b)

对第 2.1.2 节中的各模型规模进行 benchmark：

- 使用 5 个 warm-up step
- 使用 10 个 measurement step
- 统计平均值与标准差

问题：

- forward pass 需要多久？
- backward pass 呢？
- 测量结果波动是否很大？标准差是否较小？

#### Deliverable

1–2 句话总结你的 timing 结果。

---

#### (c)

benchmark 中一个常见问题是：

不进行 warm-up。

请重新运行实验，但不执行 warm-up step。

问题：

- 结果发生了什么变化？
- 为什么会这样？
- 如果只进行 1 或 2 个 warm-up step，结果为什么仍可能不同？

#### Deliverable

2–3 句话说明。

---

## 2.1.4 Nsight Systems Profiler

端到端 benchmark 无法告诉我们：

模型在 forward 与 backward 过程中，时间和显存到底消耗在什么地方。

因此，它无法揭示具体优化机会。

为了知道程序在不同组件（例如函数）上花费了多少时间，我们需要 profiler。

执行 profiler 会在函数开始与结束时插入 instrumentation，从而提供函数级别的详细统计信息，例如：

- 调用次数
- 平均耗时
- 累积耗时

### 为什么普通 Python Profiler 不够用

标准 Python profiler（例如 `cProfile`）无法分析 CUDA kernel，因为 CUDA kernel 在 GPU 上是异步执行的。

幸运的是，NVIDIA 提供了一个 profiler：

`nsys`

在本部分中，你将使用 nsys 分析 Transformer 模型的运行时行为。

### 基础使用方式

直接在 benchmark 脚本前加：

```bash
$ uv run nsys profile -- python benchmark.py
```

随后，你可以使用 NVIDIA Nsight Systems Desktop 应用查看 profile。

在 profile 中：

- CUDA API 行表示 CPU 侧 API 调用
- CUDA HW 行表示 GPU kernel 执行

选中某个 CUDA API 调用后，对应 kernel 会高亮显示。

### 更完整的 profiling 示例

```bash
$ uv run nsys profile \
--trace=cuda,cudnn,cublas,osrt,nvtx \
--pytorch=functions-trace,autograd-shapes-nvtx \
--cudabacktrace=all \
--python-backtrace=cuda \
--gpu-metrics-devices=0 \
-- python benchmark.py
```

其中：

- `--trace`
  指定要记录哪些 API。

- `--pytorch`
  在 module 调用与 autograd 中插入 NVTX 标签。

- `--cudabacktrace`
  与 `--python-backtrace`
  提供更详细的 traceback，以定位 kernel 来源。

- `--gpu-metrics-devices`
  指定测量哪块 GPU 的利用率。

### Profiling 的开销

profiling 本身不是免费的，会降低程序运行速度。

因此，建议只启用当前需要的功能。

特别是：

```bash
--cudabacktrace=all
--python-backtrace=cuda
```

会带来较大额外开销。

如果不需要 traceback，可以关闭。

### NVTX 标注

你也可以使用 NVTX range 对代码进行标注。

这些标注会在 Nsight 的 NVTX 行中显示为 block，并覆盖对应 CUDA API 与 kernel。

特别建议：

使用 NVTX range 忽略 warm-up step。

你可以通过：

```bash
--nvtx-capture
```

对指定 NVTX label 进行过滤。

你还可以进一步标记：

- forward pass
- backward pass
- attention 内部各阶段

例如：

```python
import torch.cuda.nvtx as nvtx

@nvtx.range("scaled dot product attention")
def annotated_scaled_dot_product_attention(...):

    with nvtx.range("computing attention scores"):
        ...

    with nvtx.range("computing softmax"):
        ...

    with nvtx.range("final matmul"):
        ...
```

随后可通过：

```python
cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
```

替换原 attention 实现。

### 关于 torch.compile

需要注意：

`torch.compile` 可能会让 profiling 难以准确归因。

你可能需要：

- 局部使用 `torch.compile`
- 配合 NVTX annotation

才能正确定位时间与资源消耗。

---

### 问题（nsys_profile）：Nsight Systems Profiling（5 分）

从表 1 中任选两种模型规模，并选择三个大于 128 的 2 的幂次 context length。

其中最大的 context length 应该是：

你显存所能容纳的最大长度。

你需要对这些配置进行 profiling，并回答以下问题。

#### (a)

forward pass 总耗时是多少？

它是否与 Python 标准库 benchmark 的结果一致？

Deliverable：

1–2 句话回答。

---

#### (b)

在 forward pass 中：

哪个 CUDA kernel 占用了最多累计 GPU 时间？

它在一次 forward pass 中被调用了多少次？

在同时执行 forward 与 backward 时，是否仍然是同一个 kernel 最耗时？

提示：

查看：

- Stats System View
- CUDA GPU Kernel Summary

并结合 NVTX range 过滤。

Deliverable：

1–2 句话回答。

---

#### (c)

虽然绝大多数 FLOPs 来自矩阵乘法，但你会发现：

还有一些非 matmul kernel 也占据了不可忽略的运行时间。

问题：

forward pass 中，除了矩阵乘法之外，你观察到了哪些 kernel 占用了显著 CUDA 时间？

Deliverable：

1–2 句话回答。

---

#### (d)

profile 一个完整训练 step：

- forward
- loss
- backward
- AdamW optimizer step

问题：

与仅做 inference（forward-only）相比：

- 矩阵乘法占用时间比例发生了什么变化？
- 其他 kernel 呢？

Deliverable：

1–2 句话回答。

---

#### (e)

比较 self-attention 中：

- softmax
- 矩阵乘法

的运行时间。

它们的 runtime 差异与 FLOPs 差异相比如何？

Deliverable：

1–2 句话回答。

---

# 2.1.5 混合精度（Mixed Precision）

到目前为止，我们一直使用 FP32 精度：

即所有模型参数与激活均为 `torch.float32`。

但现代 NVIDIA GPU 包含专门用于低精度矩阵乘法加速的 Tensor Core。

例如：

NVIDIA B200：

- FP32 峰值吞吐：80 TFLOPS
- FP16/BF16 峰值吞吐：2500 TFLOPS

因此，使用低精度 datatype 能显著提升训练与推理速度。

### 低精度的问题

如果简单地把模型直接转换成低精度：

可能会降低模型精度。

例如：

很多梯度值太小，FP16 无法表示，于是会直接变成 0。

因此：

FP16 训练通常会使用 loss scaling：

把 loss 乘上一个缩放因子，以增大梯度量级。

此外：

FP16 的动态范围比 FP32 更小。

因此容易 overflow，表现为 loss 变成 NaN。

相比之下：

BF16 与 FP32 拥有相同动态范围，因此稳定性通常更好。

但它仍可能影响最终模型性能。

### Mixed Precision Training

为了获得低精度加速，同时尽量保持稳定性，通常采用 mixed precision training。

在 PyTorch 中，通过：

```python
torch.autocast
```

实现。

其中：

- 矩阵乘法等操作使用低精度
- reduction 与 accumulation 等需要大动态范围的操作仍保留 FP32

例如：

```python
model : torch.nn.Module = ...
dtype : torch.dtype = ...
x : torch.Tensor = ...

with torch.autocast(device_type="cuda", dtype=dtype):
    y = model(x)
```

### 为什么 accumulation 往往保留高精度

即使 tensor 本身已经降精度，accumulation 仍通常保留高精度。

下面的练习将帮助你理解原因。

---

### 问题（mixed_precision_accumulation）：混合精度累加（1 分）

运行以下代码，并评论结果精度：

```python
s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float32)
print(s)

s = torch.tensor(0,dtype=torch.float16)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float16)
print(s)

s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    s += torch.tensor(0.01,dtype=torch.float16)
print(s)

s = torch.tensor(0,dtype=torch.float32)
for i in range(1000):
    x = torch.tensor(0.01,dtype=torch.float16)
    s += x.type(torch.float32)
print(s)
```

Deliverable：

2–3 句话说明。

---

随后，我们将首先在 toy model 上应用 mixed precision，以建立直觉；之后再应用到 benchmark 脚本。

### 问题（benchmarking_mixed_precision）：Benchmark Mixed Precision（2 分）

#### (a)

考虑如下模型：

```python
class ToyModel(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, 10, bias=False)
        self.ln = nn.LayerNorm(10)
        self.fc2 = nn.Linear(10, out_features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.ln(x)
        x = self.fc2(x)
        return x
```

假设：

- 在 GPU 上训练
- 模型参数初始为 FP32
- 使用 FP16 autocast mixed precision

问题：

以下对象的数据类型分别是什么？

- autocast context 中的模型参数
- 第一层全连接输出（ToyModel.fc1）
- LayerNorm 输出（ToyModel.ln）
- 模型 logits
- loss
- 模型梯度

Deliverable：

给出上述每项的数据类型。

---

#### (b)

你应该已经观察到：

FP16 mixed precision 对 LayerNorm 的处理方式与 feed-forward layer 不同。

问题：

LayerNorm 中哪些部分对 mixed precision 敏感？

如果使用 BF16 而不是 FP16，是否还需要特殊处理 LayerNorm？为什么？

Deliverable：

2–3 句话说明。

---

#### (c)

修改 benchmark 脚本，使其支持：

使用 BF16 mixed precision。

随后，对第 2.1.2 节中的所有模型规模进行 benchmark：

- forward
- backward

比较：

- full precision
- mixed precision

并讨论：

随着模型规模变化，趋势如何。

提示：

你可能会发现 `nullcontext` 很有用。

Deliverable：

2–3 句话，包含 timing 与分析。

---

# 2.1.6 内存 Profiling（Profiling Memory）

目前为止，我们主要关注计算性能。

现在，我们将关注另一个关键资源：

内存（memory）。

PyTorch 提供了强大的 memory profiler，可跟踪随时间变化的内存分配。

### 使用方法

可以这样修改 benchmark 脚本：

```python
# warm-up

torch.cuda.memory._record_memory_history(max_entries=1000000)

# profiling 部分

torch.cuda.memory._dump_snapshot("memory_snapshot.pickle")

# 停止记录

torch.cuda.memory._record_memory_history(enabled=None)
```

这会输出：

```text
memory_snapshot.pickle
```

随后，可在以下在线工具中查看：

pytorch.org/memory_viz

该工具允许你查看：

- 总体内存时间线
- 每次 allocation
- allocation 大小
- stack trace

使用方法：

打开网页后，把 pickle 文件拖入页面即可。

---

### 问题（memory_profiling）：内存 Profiling（4 分）

对表 1 中的 xl 模型进行 profiling：

- context length = 128
- context length = 2048

分析完整训练 step：

- forward
- backward
- optimizer step

#### (a)

在 profiling 脚本中加入 memory profiler 开关。

随后，获取：

- inference-only
- full training step

的 memory profile。

问题：

你的 memory timeline 长什么样？

是否能根据峰值判断当前运行阶段？

Deliverable：

- 两张 Active Memory Timeline 图片
- 2–3 句话分析

---

#### (b)

forward pass 的 peak memory usage 是多少？

完整训练 step 呢？

Deliverable：

一个表格。

---

#### (c)

使用 mixed precision 时：

xl 模型的 peak memory usage 是多少？

问题：

mixed precision 是否显著影响内存使用？

Deliverable：

2–3 句话说明。

---

#### (d)

考虑 xl 模型。

在给定超参数下：

Transformer residual stream 中 activation tensor 的大小是多少？

要求：

使用单精度（single precision），并以 MiB 表示。

Deliverable：

1–2 句话，并给出推导。

---

#### (e)

观察 memory_viz 中 xl 模型 forward pass 的 Active Memory Timeline。

当降低 Detail level 时：

较小 allocation 会被隐藏。

问题：

最大的 allocation 有多大？

从 stack trace 中，能否判断这些 allocation 来自哪里？

Deliverable：

1–2 句话回答。

---

#### (f)

Nsight Systems 同样支持 memory profiling。

你可以结合之前的 Nsight flag 与 PyTorch NVTX label：

分析模型不同阶段的内存分配。

问题：

一个 TransformerBlock 为 backward 保存了多少 memory（residual）？

指出：

贡献最大的 5 个操作，以及它们占总体 memory 的比例。

在 backward 中，这些 tensor 会被释放，同时新的 gradient tensor 会生成。

根据 profiling：

计算一个 TransformerBlock 产生的 gradient tensor 占用多少 memory。

它是否符合你的预期？

Deliverable：

- Nsight Systems 截图
- 1–2 段分析

---

# 3 单 GPU 内存（Single-GPU Memory）

后续部分将探索：

如何把 tensor 分片到多个 GPU。

但也存在一些：

即使单 GPU 也能使用的内存优化技巧。

其中最常见的是：

Gradient Checkpointing（Activation Checkpointing）。

---

# 3.1 Autograd Residuals

为了执行 backward pass，我们必须保存 forward pass 中产生的 activation。

有些操作显然需要保存 activation。

但默认情况下：

PyTorch 实际保存的 tensor 可能比你想象得更多。

这些为 backward 保存的 tensor 被称为：

- residuals
- saved tensors

下面通过 RMSNorm 观察。

代码略（与原文一致）。

输出显示：

保存了大量 tensor，其中很多还是完整 activation 大小。

例如：

```text
Saving residual: shape=torch.Size([4, 512, 2560])
```

说明完整 activation 被保存。

---

# 3.1.1 Operator Fusion

这里显然存在问题：

操作粒度过细。

理想情况是：

一个单独 op：

- 输入 RMSNorm 权重与 activation
- 输出最终结果
- backward 也整体处理

这正是 kernel fusion 的动机之一。

由于 RMSNorm 结构较简单，可以直接使用：

```python
torch.compile
```

自动 fusion。

fusion 后：

只需保存：

- 输入 activation
- weight
- 少量辅助 tensor

memory 使用明显下降。

PyTorch 也会把整个 RMSNorm 视为单一函数。

---

# 3.2 Activation Checkpointing

即使使用 fusion，memory 节省仍有限。

例如：

一个 xl 规模 TransformerBlock。

编译后统计 saved tensor memory：

```text
Total size of saved tensors in single TransformerBlock: 3651.31 MiB
```

即：

单层就需要约 3.6 GiB activation memory。

如果 32 层全部保存：

约 114 GiB。

attention residual 中仍存在大量浪费。

后续 FlashAttention 会进一步优化。

但即使如此：

memory 仍会随：

- batch size
- sequence length
- embedding size

线性增长。

---

# 3.2.1 Recomputation（重计算）

一种思路：

不要保存所有 tensor。

而是：

- 只保存部分 checkpoint
- backward 时重新计算中间结果

PyTorch 提供：

```python
torch.utils.checkpoint.checkpoint
```

其行为：

## Forward 中

1. 保存函数输入
2. 禁止保存中间 tensor

## Backward 中

1. 重新执行 forward
2. 生成 backward 所需 tensor
3. 执行 backward
4. 释放 tensor

示例中：

4 个 block 不做 checkpoint：

```text
14605.25 MiB
```

使用 checkpoint 后：

```text
160.00 MiB
```

memory 大幅下降。

但要注意：

memory 并没有消失。

而是被分成：

- 长期 checkpoint memory
- backward 时短期 recomputation memory

由于关注的是 peak memory：

因此需要平衡：

- checkpoint 数量
- recomputation memory

checkpoint 越多：

- 单次 materialized residual 越小
- checkpoint 本身越多

因此存在 tradeoff。

---

### 问题（gradient_checkpointing）：最优 Gradient Checkpointing（4 分）

考虑一个由 N 个相同 block 顺序堆叠的 Transformer。

不使用 checkpoint 时：

所有 residual 同时存在：

peak activation memory = O(N)

你可以任意嵌套 checkpoint。

#### (a)

忽略计算代价时：

什么 checkpoint 策略能最小化 peak activation memory？

要求：

- 描述 checkpoint 布局
- 给出 peak memory 与 compute complexity
- 给出代码草图

Deliverable：

3–5 句话 + 代码。

---

#### (b)

考虑 xl 模型：

- batch size = 4
- sequence length = 2048

如果只允许一层 recomputation（即不能嵌套 checkpoint）：

最优 checkpoint 策略是什么？

请通过 profiling 验证。

并比较：

- 更小 block size
- 更大 block size

Deliverable：

3–5 句话 + peak memory。

---

# 4 GPU Kernel

# 4.1 使用 FlashAttention‑2 优化 Attention

## 4.1.1 Benchmark PyTorch Attention

你的 profiling 很可能已经表明：

attention layer 在：

- memory
- compute

方面都存在明显优化空间。

attention 操作：

genui{"math_block_widget_always_prefetch_v2":{"content":"\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\mathrm{mask}\left(\frac{QK^T}{\sqrt{d_k}}\right)\right)V"}}

naive attention 需要保存：

形状为：

```text
seq_len × seq_len
```

的 attention score matrix。

对于长序列：

该矩阵会极其巨大。

最终导致 OOM。

因此：

我们将实现 FlashAttention‑2。

它通过 tile 方式计算 attention：

避免显式 materialize 完整 attention matrix。

从而支持更长 sequence length。

---

### 问题（pytorch_attention）：PyTorch Attention Benchmark（2 分）

#### (a)

编写 benchmark 脚本：

1. batch size 固定为 8
2. 不使用 multi-head
3. head dimension：

```text
[16, 32, 64, 128]
```

4. sequence length：

```text
[256, 1024, 4096, 8192, 16384]
```

5. 创建随机 Q/K/V
6. benchmark 100 次 forward
7. 测量 backward 前 memory usage，并 benchmark 100 次 backward
8. 包含 warm-up 与 synchronize

部分配置会 OOM。

问题：

- 哪些配置 OOM？
- 哪个规模开始 OOM？
- attention memory 如何随 sequence length 变化？
- 如何消除这种 memory 开销？

Deliverable：

- timing 表格
- memory 计算
- 1–2 段分析

---

# 4.2 Benchmark JIT Compiled Attention

PyTorch 2.0 开始：

提供了强大的 JIT compiler：

```python
torch.compile
```

它会尝试：

- 自动 fusion
- 自动生成 Triton kernel
- 动态分析 computation graph

例如：

```python
compiled_layer = torch.compile(layer)
```

或者：

```python
torch.compile(model)
```

甚至可以 compile Python function。

---

### 问题（torch_compile）：Torch Compile（2 分）

#### (a)

扩展 attention benchmark：

加入 compiled attention。

比较：

- compiled
- uncompiled

的性能。

Deliverable：

forward/backward timing 表。

---

#### (b)

compile 整个 Transformer。

问题：

- forward 性能如何变化？
- forward+backward+optimizer 呢？

Deliverable：

vanilla 与 compiled Transformer 对比表。

---

随着 sequence length 增大：

当前 attention implementation 的 memory access pattern 极差。

因此：

即使 torch.compile 也远远不够。

接下来：

我们将实现 Triton FlashAttention‑2。

---

# 4.2.1 示例 —— Weighted Sum

为了介绍 Triton，我们先实现一个 weighted sum kernel。

给定矩阵 X 与列向量 w：

每行执行加权求和。

即：

genui{"math_block_widget_always_prefetch_v2":{"content":"y_i=\sum_j x_{ij}w_j"}}

forward 实现：

```python
def weighted_sum(x, weight):
    return (weight * x).sum(axis=-1)
```

Triton 中：

每个 program instance 负责：

一个 row tile。

kernel 参数不再是 Tensor，而是：

- pointer
- stride

通过 block pointer 与 tiling：

实现显式 memory access。

随后：

使用 `torch.autograd.Function` 封装 Triton kernel。

forward 中：

- reshape 输入
- 保存 backward 所需 tensor
- launch Triton kernel

backward 中：

需要手动实现梯度。

根据链式法则：

对于：

genui{"math_block_widget_always_prefetch_v2":{"content":"f(x,w)=xw"}}

有：

genui{"math_block_widget_always_prefetch_v2":{"content":"\nabla_x L = w \otimes \nabla_f L"}}

以及：

genui{"math_block_widget_always_prefetch_v2":{"content":"(\nabla_w L)_j = \sum_i x_{ij}(\nabla_f L)_i"}}

由于多个 thread block 会同时写 grad_weight：

因此：

kernel 中先写 partial gradient buffer。

随后：

在 PyTorch 中再 reduce。

最终：

```python
f_weightedsum = WeightedSumFunc.apply
```

即可像普通 PyTorch op 一样使用。

---

# 4.2.2 FlashAttention‑2 Forward Pass

接下来：

你将使用 Triton 实现 FlashAttention‑2。

建议阅读：

- FlashAttention 原论文
- FlashAttention‑2 论文

核心思想：

在线（online）计算 softmax。

---

## 标准 Attention 的低效之处

attention forward：

genui{"math_block_widget_always_prefetch_v2":{"content":"S=\frac{QK^T}{\sqrt{d}}"}}

genui{"math_block_widget_always_prefetch_v2":{"content":"P=\mathrm{softmax}(S)"}}

genui{"math_block_widget_always_prefetch_v2":{"content":"O=PV"}}

backward：

需要保存巨大 activation：

特别是 attention matrix：

```text
(batch, heads, seq_len, seq_len)
```

其 memory complexity：

对 sequence length 为平方增长。

FlashAttention 的目标：

避免在 HBM 中读写完整 attention matrix。

主要技巧：

1. tiling
2. recomputation
3. operator fusion

### Tiling

通过 tile 化 attention：

softmax reduction 不再依赖完整矩阵。

### Recomputation

不保存巨大 attention matrix。

而是在 backward 中重算。

同时保存：

logsumexp：

genui{"math_block_widget_always_prefetch_v2":{"content":"L_i=\log\sum_j e^{S_{ij}}"}}

用于简化 backward 计算。

（第 24 页之后内容未继续翻译）

