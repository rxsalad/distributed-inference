# 在线 Softmax（Online Softmax）笔记 

> 按"attention 怎么算 → 面临什么挑战 → 在线 softmax 方案 → 应用、历史与硬件"展开。姐妹篇：[context-parallel.md](context-parallel.md)（CP 的分片与通信）。

**目录**：

- [1. Attention 是怎么算的](#1-attention-是怎么算的)（[1.1 输入与投影](#11-输入与投影) / [1.2 四步计算](#12-四步计算) / [1.3 计算流与执行形态](#13-计算流与执行形态)）
- [2. 挑战：长序列下朴素算法走不通](#2-挑战长序列下朴素算法走不通)
- [3. 方案：在线 softmax——可"反悔"的流式累积](#3-方案在线-softmax可反悔的流式累积)
- [4. 应用：FlashAttention](#4-应用flashattention)
- [5. 局限与注意点](#5-局限与注意点)
- [6. 历史脉络](#6-历史脉络)
- [7. 硬件无关性：算法层与 kernel 层的区分](#7-硬件无关性算法层与-kernel-层的区分)
- [8. 参考文献](#8-参考文献)

## 1. Attention 是怎么算的

### 1.1 输入与投影

序列有 $T$ 个 token。每个 token 的隐藏向量经三个线性投影得到 query、key、value（单 head 下 head dim 为 $d$），堆成矩阵 $Q, K, V \in \mathbb{R}^{T \times d}$。

### 1.2 四步计算

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\mathrm{mask}\!\left(\frac{QK^\top}{\sqrt{d}}\right)\right) V
$$

**第一步：打分。**

$$
S = \frac{QK^\top}{\sqrt{d}},\qquad S \in \mathbb{R}^{T \times T},\qquad S_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}}
$$

$(T \times d) \times (d \times T) \to T \times T$：$K$ 转置后每一列是一个 key，第 $(i,j)$ 元 = query $i$ 与 key $j$ 的内积（$d$ 作为内维被消耗）。自注意力里 Q 和 K 来自同一序列，两维相等——$T$ 个 token 两两配对共 $T^2$ 个分数，这就是 attention O(T²) 计算量、序列翻倍开销翻四倍的来源。（cross-attention 则为 $T_q \times T_k$。）

**第二步：掩码。** 自回归 LLM 只允许"看左边"：token $i$ 不得聚合未来 token $j > i$ 的信息。做法是上三角置 $-\infty$，softmax 后这些位置概率恰为 0：

$$
S'_{ij} = \begin{cases} S_{ij}, & j \le i \\ -\infty, & j > i \end{cases}
$$

两点澄清，避免误解"后面依赖前面"：

- mask 造成的是**语义上**的信息流依赖，**不是计算顺序上的依赖**——K/Q/V 投影逐 token 独立，mask 只是按位置查表的逐元素操作，无需通信；真正的顺序依赖在**层间**（第 $l$ 层输入依赖第 $l-1$ 层输出）。
- 因此 mask 不影响任何流式/分块协议：逐块计算时 $j > i$ 的块跳过或填 $-\infty$ 即可。

mask 的真实代价是**负载不均**：第 $i$ 行的工作量正比于 $i$，全矩阵近似只有一半有效（$T^2/2$）。单卡可以跳过掩掉的块；把序列切到多卡时，朴素均分会让持有后段的卡远重于前段——这是序列切分需要**负载均衡（zigzag）分块**的根源（多卡侧的展开见姐妹篇 3.2）。

**第三步：归一化（softmax）。** 每行独立归一成概率分布：

$$
P_{ij} = \frac{e^{S'_{ij} - m_i}}{\sum_j e^{S'_{ij} - m_i}},\qquad m_i = \max_j S'_{ij}
$$

减行内最大值是防溢出的数值技巧（为什么必须减，见第 2 节）。"$T \times T$ 规模很大"要拆成两层看，这个拆解正是第 3 节方案的切入点：

- **整体看**：输入输出都是 $T \times T$，显存墙的直接来源（见 2.1）。
- **行内看**：第 $i$ 行只依赖**本行**元素和本行 max，**行与行完全独立**——softmax 是 $T$ 个"长度为 T 的向量归一"的堆叠，可按行任意切分、乱序、流式处理。真正的依赖在行内（先见全部可见 key 才能定 max）——online softmax 消的正是它。

**第四步：加权求和。** $O_i = \sum_j P_{ij} v_j$，$O \in \mathbb{R}^{T \times d}$。直觉：每个 token 的输出 = 可见 token 的 value 按"相关度"加权混合。多 head 是各组独立算一遍再拼接（batch 维堆叠，不改变单 head 内的 $T \times T$）。

### 1.3 计算流与执行形态

```
Q [T×d]  K [T×d]        V [T×d]
    \      /                 |
     QKᵀ/√d → S [T×T]        （打分，O(T²) 计算与显存）
         |                   |
      + causal mask          （上三角置 −∞，只看左边）
         |                   |
      softmax 按行           （归一，行独立；行内需先见全局 max）
         \                  /
          P [T×T] × V [T×d]
                 |
              O [T×d]        （每个 token 一个输出向量）
```

矩阵公式是数学上的"全集视角"，实际执行按阶段有两种形态：

- **Prefill**（处理输入 prompt）：$T$ 个 token 一次性已知，$Q$ 侧是"批"——$T \times T$ 矩阵是真实威胁，FlashAttention 的分块正为它服务。
- **Decode**（生成）：每步只有 **1 个新 query**，$K/V$ 换成逐步增长的 cache。score 退化为 $1 \times t$ 的一行，**从头到尾没有 T×T 矩阵**——decode 的瓶颈是 KV cache（O(T)）本身，不是 score。

online softmax 对两种形态都成立：它只关心"key/value 块以什么顺序流过来"，不关心 query 侧是批还是流。

## 2. 挑战：长序列下朴素算法走不通

### 2.1 挑战一：S 矩阵存不下来（显存墙）

$T \times T$ 的 score 矩阵，fp16（2 字节/元素）、单 head 单层：

| 序列长度 T | score 矩阵大小 |
|---|---|
| 4K | 32 MB |
| 32K | 2 GB |
| 128K | **32 GiB**（$131072^2 \times 2\,\text{B} = 2^{35}$ B） |
| 1M | **2 TB** |

再乘上 head 数与层数只会更夸张。128K 上下文下这个矩阵放不进任何单卡——**O(T²) 的显存墙是硬的**，朴素实现直接 OOM。

### 2.2 挑战二：指数会溢出（数值 NaN）

不存矩阵、逐块算、直接累加 $\sum_j e^{S'_{ij}} v_j$？不行。$S'_{ij}$ 量级轻松到几十上百，$e^{100}$ 在 float16/float32 里都是 inf；inf/inf → NaN，结果直接错。所以 softmax 必须减 max（1.2 第三步的做法）。

### 2.3 挑战三：减 max 需要"先见全局"（两遍扫描死结）

要减的 max 是**行内全局最大值**——必须先看完一整行（全部可见 key 的 score）才知道。于是：**全局 max 未定之前，任何部分和都没有稳定的数值尺度。**朴素出路全部失败：

| 路线 | 后果 |
|---|---|
| A：拼出完整 S 矩阵再 softmax | **OOM**（挑战一） |
| B：不存矩阵，直接累加 $e^{S'_{ij}}$ | **溢出 → NaN**（挑战二） |
| C：先扫一遍求 max，再扫一遍算加权和 | **计算 ×2**（第一遍 score 全作废；存下来又回到 A） |
| C'：用拍脑袋的固定 max（"不安全的 softmax"） | 小 score 被 underflow 抹成 0，**精度崩掉** |
| D：换近似算法（滑窗/稀疏/low-rank） | 不再是**精确** attention，改变计算结果 |

### 2.4 定位：可行性问题，不只是性能问题

| 语境 | 没有在线 softmax 的后果 |
|---|---|
| 长上下文精确 attention（FlashAttention 分块、Ring Attention 流式传递、KV 分片归并） | **搞不定**——显存墙 / NaN / 2× 计算三条路都封死 |
| 短序列、显存够用 | 勉强能跑（两遍扫描或存矩阵），但访存/计算翻倍，性能差一档 |

**在线 softmax 是使能者（enabler）而非优化器**：先把"精确长序列 attention"从不可能变成可能，性能收益是可行性顺带送的红利。

## 3. 方案：在线 softmax——可"反悔"的流式累积

核心思想：**max 可以先按当前值算着，来了更大的就整体重缩放旧累积——于是既不需要预先知道全局 max，也不需要把矩阵存下来。来一块、算一块、扔一块，最终结果与拿到全部数据一次性计算严格相等。**

它与流式均值（Welford）、在线方差同源：把"必须先见全局"的计算改写成顺序无关、分块无关的增量累积。

### 3.1 Running state

对每个 query 向量维护三个状态：

| 状态 | 含义 |
|---|---|
| $m$ | 到目前为止见过的最大 score（running max） |
| $l$ | softmax 分母的 running sum：$\sum e^{x - m}$ |
| $O$ | 未归一的加权输出：$\sum e^{x - m}\, v$ |

三个状态都只跟 query 数（$T$）相关、与 key 数无关——这是显存从 O(T²) 降到 O(T) 的关键。

### 3.2 更新规则：每收到一个 KV 块

$$
m_{new} = \max(m_{old},\ \max_{j \in \text{block}} x_j)
$$

$$
l \leftarrow l \cdot e^{m_{old} - m_{new}} + \sum_{j} e^{x_j - m_{new}},\qquad
O \leftarrow O \cdot e^{m_{old} - m_{new}} + \sum_{j} e^{x_j - m_{new}}\, v_j
$$

流程：**更新 max → 用 $e^{m_{old}-m_{new}}$ 把旧累积量统一缩回去（"反悔"）→ 以新尺度累加本块贡献**。最后归一 $\hat{O} = O/l$。

```
收到块 1:  m=5,  l=e^(x−5)之和,  O=加权和(以 m=5 为尺度)
收到块 2:  新 max m=8
           → 旧 l、旧 O 全部 × e^(5−8)   ← 反悔/重缩放
           → 累加块 2 的贡献(以 m=8 为尺度)
收到块 3:  ...
结束:      O / l                            ← 一次性归一
```

每块处理完即释放；任何时刻中间状态只有 O(块大小)，而不是 O(T)。掩码块（$j > i$）直接跳过，协议不变。

### 3.3 挑战如何逐个被解开

| 挑战/失败路线 | 解法 | 原理 |
|---|---|---|
| 一 / A：矩阵存不下 | 块算完即弃 | $T \times T$ 矩阵从不落显存 |
| 二 / B：指数溢出 | 始终减当前 max | 数值安全 |
| 三 / C：先见全局 | max 可反悔 | 不需预先知道全局 max，单遍扫描 |
| C'：固定 max 精度崩 | running max | 尺度始终跟随数据 |
| D：近似 | 严格相等（见 3.4） | 不是近似 |

### 3.4 正确性：为什么严格相等

softmax 的归一化项可分解为逐块的 log-sum-exp，而 **LSE 满足结合律**：

$$
\mathrm{LSE}(a, b) = m + \log\!\big(e^{a-m} + e^{b-m}\big),\qquad m = \max(a, b)
$$

先合并块 1、2 再合并块 3，与一次合并全部完全一致——**顺序无关、分块无关**。无论 KV 按什么顺序、分成多少块流过来，最终 $O/l$ 都精确等于全量 softmax。这就是"最终等效于拿到所有数据"的数学保证。这个结合律再多走一步就到多卡：把"块"换成"卡"，同一组公式就是 KV 分片归并（姐妹篇 3.5 路线四）的数学许可——**块间归并与卡间归并只是粒度不同，公式不变**。

## 4. 应用：FlashAttention

**出发点：朴素 attention 是访存瓶颈，不是算力瓶颈。** 原生实现里 score 要写回 HBM、读回来做 softmax、再读回来乘 V——HBM 来回三趟，而 HBM 带宽（A100 ~2 TB/s）比计算吞吐慢得多，FLOPs 大量空转。分块（tiled）计算是显然的解法，但它有一个前提——softmax 必须能增量修正——恰好由 online softmax 提供。

**FlashAttention = tiling + online softmax + SRAM 流水**，数据流全部围绕"**HBM 只进不出 T×T，计算只在 SRAM 做**"：

```
HBM（大而慢，A100 ~2 TB/s，80 GB）
  │  Q/K/V 分块（tile，如 128×128）逐块装载
  ▼
SRAM / shared memory（小而快，A100 ~19 TB/s，每 SM ~256 KB）
  │  在 SRAM 内算：QKᵀ → mask → online softmax 更新 → 加权 V
  │  中间的 score 块用完即弃，从不写回 HBM
  ▼
HBM：只写回最终的 O（和 m、l 摘要）
```

"把 $T \times T$ 从 HBM 里消灭"的精确含义是**从未存在过，而不只是不保留**——任何时刻、任何地方（HBM 或 SRAM），完整的 $T \times T$ 矩阵都没有被分配出来过：

```
朴素实现：
HBM: Q,K,V → 算 S = QKᵀ 整块，写入 HBM      ← T×T 在这里诞生（显存 + 访存）
     读回 S → softmax → P 写入 HBM           ← 又一份 T×T
     读回 P、V → 乘得 O → 写入 HBM           ← score 三趟 HBM 往返

FlashAttention：
HBM: Q,K,V ──逐块搬进 SRAM──▶ 算 S 块 [128×128] → 用 → 扔
HBM: 只写回 O [T×d]
```

每个 score 小块在 SRAM 里算出、更新 running state 后即被丢弃，下一块覆盖同一块 SRAM。"消灭"的两层含义对应论文标题的两个词：

| 层面 | 朴素实现 | FlashAttention |
|---|---|---|
| **显存**（Memory-Efficient） | $S$、$P$ 两份 $T \times T$ 完整驻留 HBM | 从未分配，O(T²) → O(T) |
| **访存**（Fast 的来源） | score 三趟 HBM 往返 | T×T 零 HBM 流量，只有 Q/K/V 进、O 出 |

其他要点：

- **GPU 的"SRAM"实为 shared memory / L1**（每 SM 几百 KB，正好装几个 tile）；NVIDIA 芯片上它是片上缓存而非独立 SRAM 芯片，论文沿用此叫法。
- **IO 复杂度**：分块装载后 HBM 访问从 $O(T^2 + Td)$ 降到 $O(T^2 d^2 / M)$（$M$ 为 SRAM 大小），论文证明这达到访存下界；tile 大小由 SRAM 容量决定。
- **流水线**：当前块在 SRAM 计算时，下一块已在异步预取——访存延迟被计算掩盖。掩码块直接跳过，mask 的负载不均被块调度吸收。
- **层间数据流照常**：$O$ 仍写回 HBM（下一层要用它做投影）——被消灭的只是 score/P 中间产物。

一句话：**没有 online softmax，就没有 FlashAttention**——分块与流水的前提是 max 可反悔，它的 "Exact" 和 "Memory-Efficient" 都靠归一化可增量修正兑现。

## 5. 局限与注意点

- **"反悔"不是免费的**：每来一个更大的 max，旧累积量都要整体重缩放。块切得越小，重缩放次数越多。分块大小需在 SRAM 容量与重缩放开销间权衡。
- **数值精度**：重缩放引入额外乘法，float16 下有精度损失风险；关键累积（$l$、$O$）通常以 float32 维护。
- **只解决 softmax 的流式化**：O(T²) 的计算量依然存在，online softmax 只消掉 O(T²) 显存和"先见全局"的依赖；attention 之外的算子（LayerNorm、FFN）天然逐 token 独立，无需它。

## 6. 历史脉络

- **2018 — Milakov & Gimelshein（NVIDIA），[Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)**。提出 online softmax。动机朴素：**消除 softmax 的两遍扫描**，实现单遍计算——softmax 才能写成流式的 fused kernel，不用把输入读两遍。应用场景是普通长度的语言模型 softmax，与长序列 attention 无关。
- **2022 — FlashAttention**。转折点。洞察：attention 瓶颈不是 FLOPs 而是**访存**，而分块计算的唯一障碍是 softmax 要先见全局 max——恰好 2018 年的"可反悔累积"技巧能把障碍消掉。论文的核心贡献是 IO 复杂度分析（证明分块 attention 达到访存下界），online softmax 是被引用的工具而非发明点——但标题里的 "Exact" 和 "Memory-Efficient" 都靠它兑现。
- **2023 — Ring Attention**。同一技巧放到**多卡**：KV 块沿 ring 传递，每卡 online softmax 逐块推进——序列从"单卡放得下"扩展到"卡数 × 单卡"。此后 Ulysses、vLLM DCP（LSE 归并是 online softmax 的跨卡版）都是这条线。

因果链值得澄清：**不是"为了长序列 attention 发明了 online softmax"，而是"长序列 attention 需要分块，而分块的最后障碍恰好被这个已存在的技巧解开"**——通用算法在多年后找到应用宿主，这类模式在系统领域很常见。

### 6.1 上下文长度进化与"必需区间"

"不实现 online softmax 就没法用"是有**适用区间**的，由上下文长度的进化划定：

| 时代 | 上下文长度 | score 矩阵（单 head 单层，fp16） | online softmax 的地位 |
|---|---|---|---|
| ChatGPT 发布（2022-11，GPT-3.5） | **4K** | 32 MB | **不需要**：朴素/两遍扫描实现完全跑得动 |
| GPT-4 及同代（2023+） | 32K ~ 128K | 2 GB ~ 32 GiB | **必需**：不实现就 OOM，FlashAttention 成为所有框架标配 |
| Gemini 等（2024+） | 1M+ | 2 TB | **必需且不够**：还要叠加多卡 CP（Ring Attention / DCP） |

史实注记：ChatGPT 发布于 2022 年 11 月底，FlashAttention 论文 2022 年 5-6 月才发布、行业大规模采纳在 2023 年——时间线对不上，GPT-3.5 几乎不可能用了 FlashAttention；其技术报告未公开 attention kernel 细节，2022 年可用的 xFormers memory-efficient attention（Rabe & Staats 2021，本质即 online softmax 式分块累积，比 FlashAttention 更早）是否在训练栈中纯属推测。上下文长度十倍百倍增长的曲线，恰与 online softmax 从"可选优化"变成"生存必需"的过程重合。

## 7. 硬件无关性：算法层与 kernel 层的区分

**online softmax 是数学层面的算法，与硬件无关；它的各种实现（kernel）才是分硬件的。**

- **算法层**：核心只有 running state（$m/l/O$）和 LSE 结合律——纯数学，任何能"逐块读数据、做乘加"的设备都成立（CPU 也能跑，只是没有收益）。
- **Kernel 层**：分块 attention 要求"块算完即弃"，即块要装进最快的存储层（SRAM / shared memory）——这一步才与硬件强相关：

| 硬件 | 实现载体 |
|---|---|
| NVIDIA | FlashAttention 2/3（手写 CUDA）、cuDNN fused attention、Triton 版 |
| AMD（ROCm） | aiter、composable_kernel 版 FlashAttention、Triton 版 |
| Intel GPU（XPU） | Triton 版、IPEX |
| 华为昇腾（NPU） | vllm-ascend 的 flash attention 算子 |

  它们内部都是同一套 online softmax 协议，差异只在 tile 大小、数据布局、矩阵单元指令、数值路径。**Triton 是关键角色**：把"块状编程 + online softmax"编译到多后端，一份 kernel 跑多硬件（vLLM DCP 的 `vllm/v1/attention/ops/dcp.py` 即 Triton 实现）。

"底层核心"的程度：所有主流框架（vLLM、SGLang、TensorRT-LLM、Megatron、PyTorch SDPA）的所有 attention 后端，只要自称 "flash/exact"，底层必然是 online softmax——没有例外，因为不用它就绕回第 2 节那三条死路。各家比拼的（FA3 vs aiter vs CANN）都是**同一个算法的工程优化**。

## 8. 参考文献

- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)（tiled online softmax 的出处，标题强调 "Exact"）
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)（Milakov & Gimelshein, NVIDIA，在线 softmax 数值分析）
- [Self-attention Does Not Need O(n²) Memory](https://arxiv.org/abs/2112.05682)（Rabe & Staats，2021，online softmax 式分块累积，比 FlashAttention 更早）
- [Ring Attention with Blockwise Transformers for Near-Infinite Context](https://arxiv.org/abs/2310.01889)
- 姐妹篇：[context-parallel.md](context-parallel.md)
