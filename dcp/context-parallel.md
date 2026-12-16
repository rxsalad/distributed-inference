# 上下文并行（Context Parallelism, CP）综述 

> 概念、动机、技术路线、vLLM 实现。姐妹篇：[online-softmax.md](online-softmax.md)——CP 的数学基础（序列切开后 softmax 为何严格成立）。
> 配套实测：[decode-context-parallelism.md](decode-context-parallelism.md)——B300×8 上 TP8/DCP/DPA 的对比实验（本文实测数字的出处，口径见文末附录）。

**目录**（快速了解 DCP 可直接跳 4.2；想先搞懂数学基础先读姐妹篇）：

- [1. 概念](#1-概念)（[1.1 并行方式对比](#11-与其他并行方式的对比) / [1.2 activation](#12-什么是-activation激活值)）
- [2. 动机：为什么需要 CP](#2-动机为什么需要-cp)
- [3. 技术路线（产业视角）](#3-技术路线产业视角)（[3.1 前提](#31-一个前提kqv-没有跨块计算依赖) / [3.2 Ring Attention](#32-路线一ring-attentionkv-环形传递--在线-softmax算力切分) / [3.3 Ulysses](#33-路线二ulyssesall-to-all-转置成-head-切分算力切分) / [3.4 Pass-KV](#34-路线三pass-kv--all-gatherpartial-q-full-kv算力切分) / [3.5 KV 原地分片](#35-路线四kv-原地分片--部分结果归并decode-方向显存切分) / [3.6 对比](#36-两组需求四种路线对比)）
- [4. vLLM 的两阶段实现](#4-vllm-的两阶段实现)
  - [4.1 PCP（Prefill Context Parallel）](#41-pcprefill-context-parallel)
  - [4.2 DCP（Decode Context Parallel）——生产主力](#42-dcpdecode-context-parallel生产主力)
  - [4.3 相关方案对比：DP Attention（DPA）vs DCP](#43-相关方案对比dp-attentiondpa-vs-dcp)
  - [4.4 组合使用：PDD × DCP × EP × MTP](#44-组合使用pdd--dcp--ep--mtp)
- [5. 训练 vs 推理中的 CP](#5-训练-vs-推理中的-cp)
- [附：配套实测的口径](#附配套实测的口径)
- [6. 参考文献](#6-参考文献)

## 1. 概念

**上下文并行（Context Parallelism, CP）：把一个长序列沿 token 维度切分到多张 GPU，让每张卡只计算、只存储序列的一小段，而不是让单卡扛下整个序列。**

### 1.1 与其他并行方式的对比

各并行轴在训练和推理中都存在，但角色差异很大。先按**切的对象**分三类，一张表看全：

- **切模型**（权重放不下）：TP、PP、EP —— 模型太大，把权重拆到多卡
- **切数据**（数据太大/太多）：DP 切 batch 维度的**请求间**；CP 切一个请求内部的**序列维**——完全不同的两种"切数据"
- **切中间张量**（前向过程产生的 activation）：SP（训练专属）；KV cache 是推理特有的中间张量，DCP 切的正是它

| 并行轴 | 切的对象 | 切的维度 | 训练中的角色 | 推理中的角色 |
|---|---|---|---|---|
| **DP**（数据并行） | **数据（请求间）** | batch 维度 | 数据并行训练：各卡吃不同 batch，反向后 all-reduce 同步梯度 | **多副本部署**：各卡跑独立请求，权重不同步，纯提吞吐（名同实异） |
| **TP**（张量并行） | **模型（权重）** | 权重矩阵（hidden/head 维度） | 切权重解决单卡放不下 + 加速每层计算；每层前后 all-reduce/all-gather，走 NVLink | 同样切权重，但低 batch decode 下通信开销更难掩盖 |
| **PP**（流水线并行） | **模型（权重）** | 层（深度维度） | 切层数解决模型放不下，interleave 减 bubble；只在 stage 边界传 activation，通信最少 | 同样切层数；decode 时 microbatch 小而多，bubble 相对小 |
| **SP**（序列并行，Megatron 狭义） | **中间张量（activation）** | 仅 LayerNorm/Dropout 等非 attention 区域，沿序列 | **训练专属**：切 activation 是为省反向传播显存；复用 TP 的 all-gather/reduce-scatter，无新通信 | 无对应物——推理没有反向，动机消失；隐含在 TP 通信域里 |
| **EP**（专家并行） | **模型（权重）** | MoE 专家（整专家为单位） | 切专家，路由 all-to-all | 同样切专家，路由 all-to-all 形态不同 |
| **CP（本文主角）** | **数据（请求内序列）/ 中间张量（KV cache）** | **整个序列 / token 维度，含 attention 内部** | ring attention 切长序列 activation，为长上下文训练；attention 内部 K/V 交换或 LSE 归约 | 拆成 PCP（切 prefill 算力）+ DCP（切 KV cache 显存），动机完全不同 |

关键区别：

- TP/PP/EP 解决"**模型太大**"；DP 解决"**请求太多**"；CP 解决"**某一次请求的序列太长**"。前三类并行下每张卡仍要看到完整序列（至少完整 K/V）。
- DP 和 CP 都"切数据"但方向相反：DP 把**不同请求**分给不同卡（请求间，各干各的）；CP 把**同一个请求**的序列拆到所有卡协作（请求内，合起来干同一件事）。这个区别贯穿全文：4.3 的 DPA vs DCP 之争正是它在"KV 复制"问题上的重演。
- Megatron 的 SP 只是"半个 CP"：只在非 attention 区域沿序列切 activation，attention 前会 gather 回来；CP 在 attention 内部也切分，**从不恢复完整序列**。社区说的 Ulysses / Ring Attention 式"序列并行"，实际更接近 Megatron 的 CP。
- 各轴要点：SP 的收益绑定在"反向需要 activation"上，是训练特化；DP 在两种场景里通信模式完全不同；CP 在推理里利用了"没有反向、KV cache 可跨步驻留"这些推理独有的性质。

### 1.2 什么是 activation（激活值）

**Activation = 前向计算过程中产生的所有中间张量**，不只是每层的输出。包括：

- 每层的输入/输出：形状 `[batch, seq_len, hidden]`
- 每层内部中间量：LayerNorm 后的值、FFN 升维张量 `[batch, seq, ffn_hidden]`（约 4× hidden）、GLU 的 gate/up 分支等
- Attention 中间量：Q/K/V 投影结果、attention score 矩阵 `[batch, heads, seq, seq]`

| 张量 | 随序列长度 T 的增长 |
|------|---|
| 一般 activation | **O(T)** |
| attention score 矩阵 | **O(T²)** |
| 模型权重 | O(1) |

易混区分：

1. **Activation ≠ KV cache**。KV cache 特指**推理时为增量 decode 缓存的 K/V**（O(T)，随 decode 步逐步增长）；activation 是单次前向的中间量，用完即弃。DCP 省的是 KV cache，训练 CP 省的是 activation。
2. **训练时 activation 更重**：反向传播需要它们（除非重计算），是硬约束；推理 prefill 里用完即弃，瓶颈移到 KV cache 与算力。

## 2. 动机：为什么需要 CP

为什么不用现成手段解决长上下文？训练侧的老办法是 activation 重计算（约 30% 额外计算）——只救显存，救不了算力；推理侧的办法是加大 TP 度——但 TP 度过高后每层计算太短，通信掩盖不住。CP 的回答是给"可切的维度"再添一个：**序列维**——把每卡的计算与显存近似按 CP 度等分，绕开这两堵墙。

而长上下文请求有两个瓶颈——**背后都是 attention 的 O(T²)/O(T) 规模，但卡在两个不同的资源上**（也是 vLLM 拆成 PCP/DCP 两半、第 3 章技术路线分两组的原因）：

| | Prefill | Decode |
|---|---|---|
| 每步计算量 | O(T²)（整个 prompt 的 attention，QKᵀ 是 $T\times T$ 矩阵乘） | O(T)（1 个 query × T 个 key） |
| 瓶颈资源 | **算力**（compute-bound）：128K 请求 prefill 计算量巨大，单卡串行、其他卡闲置 | **显存容量**（memory-bound）：计算量极小不是瓶颈，但每步要扫整个 KV cache |
| 直接症状与受损指标 | TTFT 长（首字延迟） | KV cache 占满显存 → batch 上不去 → 吞吐塌（吞吐 = batch × 每步速度） |
| CP 对策 | PCP：摊薄**每卡算几行**，要加卡（TP×PCP，见 4.1） | DCP：摊薄**每卡存几段**（消除复制换容量，省的是容量不是算力），**不加卡** |

一个容易忽略的连带关系：两者会**互相传导**——prefill 算出的 KV cache 留给 decode 用（同一请求），prefill 越长、decode 的 KV 负担越重；decode 的 batch 上不去时新请求堆积、prefill 排队变长，TTFT 也跟着涨。所以 TTFT 和吞吐要一起优化，vLLM 拆 PCP/DCP 两半正是分别下药。

## 3. 技术路线（产业视角）

第 2 节把长上下文的两个瓶颈分到了两个资源上：prefill 卡算力（attention O(T²) 的计算量），decode 卡显存（KV cache O(T) 的存储）。CP 的产业路线也分两组，**不是平行竞争，而是各对一个瓶颈、数据流方向相反**——第一组让数据向计算流动（K/V 流到 Q 处），第二组让计算向数据靠拢（只回传摘要）：

- **算力切分组**（prefill/训练）：瓶颈是计算量，要把"每卡要算的行数"摊薄。query 分块，K/V 以不同方式"流"到计算处。→ 路线一、二、三（**三选一**，差别只在 K/V 怎么流）
- **显存切分组**（decode）：瓶颈不是算力（每步只算 1 行）而是 KV cache 的存储。KV 分片驻留，只汇总计算结果。→ 路线四（这组**没有竞争者**）

一个容易混淆的边界：TP 也切 prefill 算力，但它切的是 head 维、第一目的是切权重放得下模型，属于 1.1 的"切模型"类；本谱系四条路线说的都是**token 维**的切法。

阅读顺序：3.1 是全部路线共享的前提；3.2~3.4 依次讲第一组的三条（环形传递 / all-to-all 转置 / 一次 all-gather）；3.5 讲第二组；3.6 汇总对比。

### 3.1 一个前提：KQV 没有跨块计算依赖

序列切块后，**每块的 K/Q/V 只由本块 token + 共享权重算出**——线性投影逐 token 独立，块 i 不需要等块 i-1 算完。各卡独立算 KQV 没有问题。

（自回归的 causal mask 造成的是**语义上**的信息流依赖——token $i$ 只聚合 $<i$ 的信息——不是计算顺序上的依赖；真正的顺序依赖在层间。详见姐妹篇 1.2 节。）

真正的难点在 attention：query 块 $i$ 要和**所有** key 块做点积并 softmax——每行需要先见全局 max，这个依赖如何消除，见姐妹篇 [online-softmax.md](online-softmax.md)。**CP 的全部技巧就在"切开后 softmax 如何全局成立"。**

### 3.2 路线一：Ring Attention（K/V 环形传递 + 在线 softmax）｜算力切分

**机制一句话：序列切成 N 份，每卡持 1 份 Q 和 1 份 K/V 驻留；K/V 沿环形拓扑逐跳单向传递，转完一圈，每卡就完成了自己那份 query 对全部 K/V 的 attention。**以 4 卡、每 chunk 4 个 token 为例（一拍 = 传一个 K/V 块的时间）：

```
起步     各卡持自己的 Q 和 K/V：GPU0: Q₀=[t0..t3], K₀/V₀    GPU1: Q₁, K₁/V₁  ...
第 1 拍  用【自己的】K/V 算第一块 partial attention
          同时把自己的 K/V 发给环上的下一跳
第 2 拍  收到【邻卡的】K/V → 并入 running state，算完即弃
          同时继续把它转发给下一跳
第 3~N 拍 同上
一圈结束 每卡见过全部 K/V → 本地归一 → 自己 chunk 的输出即是终值
```

每卡用在线 softmax 维护 running state（$m/l/O$），逐块推进、算完即弃——**顺序无关**（LSE 结合律，详见姐妹篇），与全局 softmax 严格相等。通信与计算必须重叠（原论文在 TPU/JAX 上用异步集合通信实现；GPU 移植版如 flash-attn ring 用不同 CUDA stream 达成同一效果）。可扩展到 1M+ token（PyTorch TorchTitan / `context_parallel()` API）。

**输出归属（核心结论）：每卡算出且只算出自己 chunk 那些行的最终输出。**

- **几何——切序列就是切行**："行"指 score 矩阵的行：第 $i$ 行 = token $t_i$ 作为 query 对所有 key 的打分，softmax 按行独立归一。GPU0 拿 chunk $[t_0..t_3]$，即负责矩阵的前 4 行；行切每卡算"全部列 × 自己的行块"——一条完整条带，能独立算完（列切的形态见 3.5）。
- **归并——在卡内的时间轴上**：running state 逐块并入，一圈转完、本地 $O/l$ 归一即是终值，**没有最后一步跨卡汇总**。"全局性"体现在时间维度（先后见过全部 K/V），不在空间维度。

**三重角色：算自己的 Q、消费路过的 K/V、中继转发。**自己的 K/V 同样全程供给 ring——一卡卡住，整圈停摆。causal mask 下"未来"的 K/V 块可以跳过不算，但**仍须转发**：转发负担不随掩码减少，是下面负载不均的另一半来源。

**因果掩码的负载不均问题**：causal mask 下 query 块 $i$ 只看 key 块 $\le i$，后面的块天生更重（后段 token 的 query 要看更多 key），朴素均分被最慢的卡拖住（约 2× 失衡）。解法是 **zigzag / 负载均衡分块**——交错分配使每卡的（大三角+小三角）面积相等。命名归属：Megatron-LM / TransformerEngine / NeMo 称 **zigzag**；TorchTitan / PyTorch 称 **load balancing**（`context_parallel` 的 `enable_load_balance` 选项）——同一思想，两个名字。

**一个有启发性的类比：其他 GPU 就是多出来的那层"HBM"。**从单卡视角看，存储层级在分布式场景下多了一层——SRAM（本地算 score）→ 本地 HBM（自己的 K/V 分片）→ **远端 GPU 的显存**（别人的 K/V 分片，经 NVLink/IB 流过来）。数据流结构与 FlashAttention 完全同构：

```
FlashAttention:   HBM ──逐块搬运──▶ SRAM ──算──扔──▶ running state
Ring Attention:   远端 GPU ──逐块搬运（ring 传一圈）──▶ 本地 SRAM ──算──扔──▶ running state
```

kernel 骨架（分块 + online softmax + 流水）一模一样，只是数据来源变了。但类比有两个边界：

1. **带宽差一个量级，重叠从优化变成生命线**。HBM ~2（A100）~3.35（H100）TB/s、NVLink ~600（A100）~900（H100）GB/s、跨节点 IB ~50 GB/s（400Gb/s 单向 per-NIC，实际有效常约一半）——远端层比 HBM 慢得多，FlashAttention 里异步预取是锦上添花，ring 里**通信与计算重叠是生死攸关**：K/V 在路上传的同时必须算着上一块，否则 GPU 大部分时间在等网络。
2. **远端不是哑存储，而是也在算的同伴**。HBM 只会被读；ring 里的其他 GPU 一边把 K/V 转发给你、一边在算自己的 query chunk——每个 GPU 同时是别人的"HBM"和自己的计算核。这个不对称会**加剧**上文的不均：HBM 是均匀的，而 ring 上的"存储"们各自要干的计算量不同（causal mask 下后段卡更重）——慢卡不仅自己晚交答案，还拖慢整圈 K/V 的转发，zigzag 因此更不可省。

### 3.3 路线二：Ulysses（all-to-all 转置成 head 切分）｜算力切分

ring 费力地把 K/V 送来送去，Ulysses 换了个思路问：attention 里有没有一个**天然独立**的维度，直接按它分卡？有——head。

**机制一句话：每卡先独立算自己 chunk 的 QKV（全 head），然后用 all-to-all 按 head 交换——让每张卡拿到【某一个 head 的全部 token】的 Q/K/V；attention 就在卡内完整地算；最后再一次 all-to-all 把结果换回各卡的 token 份。**

**完整流水线**（关键是第 0 步：投影在交换**之前**，各卡只投影自己的 chunk）：

```
第 0 步  各卡对自己的 chunk 做完整 QKV 投影（全 head）——逐 token 独立，零通信（3.1 前提）
第 1 步  all-to-all #1：交换的是【投影后的 Q/K/V 分片】，不是原始输入
         （先投影再交换，传输量更小；全 token 是收拢来的，不是重算的）
第 2 步  attention：每卡对自己 head × 全 token 完整地算
第 3 步  all-to-all #2：换回序列切分
第 4 步  o_proj：各卡对自己 chunk 的完整输出做投影（concat 已在换回时完成）
```

以 4 卡、16 token、4 head 为例：

```
转置前（序列切，各持全 head）          转置后（head 切，各持全 token）
GPU0: token [t0..t3],   head 0~3      all-to-all    GPU0: token [t0..t15], head 0
GPU1: token [t4..t7],   head 0~3        ────────▶    GPU1: token [t0..t15], head 1
GPU2: token [t8..t11],  head 0~3                     GPU2: token [t0..t15], head 2
GPU3: token [t12..t15], head 0~3                    GPU3: token [t0..t15], head 3

每卡对【自己 head 的全部 token】做完整 attention（softmax 卡内天然完整）
attention 后再一次 all-to-all 换回：GPU0 拿回 [t0..t3] 全部 head 的结果
```

几何视角：这是一次**转置**——切分维度从"序列维"换到了"head 维"（token 份 × 全 head → 全 token × head 份），attention 结束再转回来。与 ring 的对比：ring 里 K/V **反复流经**每张卡（每块传 N-1 跳），Ulysses 里每份 Q/K/V 只**换手一次**（从序列 owner 送到 head owner）——数据移动的总量同为全量级，但次数和方向都不同。

**为什么能转：attention 的 softmax 从来不跨 head。**多 head 本来就是 H 份互不通气的小 attention：head 0 只用自己的 $Q_0/K_0/V_0$ 算自己的 softmax（$\text{softmax}(Q_h K_h^\top/\sqrt d)\, V_h$），与 head 1 零交互。head 之间的整合要等到出口的 **o_proj**：各 head 输出 concat 成 `[T, H·d]` 后乘 $W_O$ 压回 hidden，此后 LayerNorm/MLP 看到的已是完整结果。所以"按 head 分给 8 张卡"在数学上天然合法——Ulysses 动的只是"拆 head 之后、拼回来之前"这一段。**softmax 的难题被转置绕开，而不是被解决。**

**输出归属**（中间与最终分两段）：

- **中间——按 head**：attention 结束时，每卡持"全部 token × 自己 head"（**head 条带**，与 ring 的行条带对偶）——**别人家的 token 也在算**。
- **最终——回到 chunk**：第二次 all-to-all 把各 head 份拼回各家，每卡拿回"自己 chunk × 全 head"——**最终交付的还是自己 chunk 的输出**，只是它是 8 张卡各写一个 head 份、由 all-to-all 装订起来的（ring 则是每卡从头到尾独立算完自己的行）。
- **没有归并**：softmax 在卡内天然完整——**既没有跨卡汇总，也不需要 online softmax 的跨卡版**，attention kernel 完全复用单卡实现。"实现简单、吞吐好"的来源，也是"转置绕开"的收益本体。
- **附赠**：每条 head 条带都是完整三角、面积相等，**没有 causal 负载不均**，不需要 zigzag——ring 的不均换切法后自然消失。

**代价**：绕开的账记在转置上——两次 all-to-all 是对 Q/K/V 分片的全量重排，且每卡的工作集是**全序列**（超长序列的显存节省不如 ring）。

**限制**：head 数是硬门槛。原版要求 head 数可被卡数整除；2024-10 后（DeepSpeed PR #6392）支持不均等切分，仅剩 **`num_kv_heads ≥ 卡数`** 一条硬约束。

（训练里没有 KV cache，K/V 用完即弃；若把 Ulysses 带到推理 prefill，持久 KV cache 会随第 0 步的投影自然落成 token 维分片——每卡存自己 chunk × 全 head，总量 1/N、零复制——decode 则交由 3.5 路线四处理：存储从来是另一条决策轴，只是投影步骤顺手决定了它最自然的落法。）

### 3.4 路线三：Pass-KV / all-gather（partial Q, full K/V）｜算力切分

ring 逐跳流、Ulysses 换手一次——前两条路线都在"精细地"安排 K/V 的旅程。本路线反其道而行：**用一次粗放的全量通信，换实现最简单**。

**机制一句话：每卡只持有自己的 query 块；K/V 用一次 all-gather 把各卡的份拼成完整副本放本地；然后每卡跑一次标准 FlashAttention，只算自己的 Q 行块；算出的就是最终结果。**

**完整流水线**（注意与 ring/Ulysses 的分界在第 1 步）：

```
第 0 步  各卡对自己的 chunk 做完整 QKV 投影（全 head）——K/V 驻留本地（3.1 前提）
第 1 步  all-gather：各卡把【别人的 K/V 份】收进来，拼出完整 K/V
         （自己的没动、别人的是副本——ring/Ulysses 里别人的份"路过/换手"，这里直接"抄一份回家"）
第 2 步  attention：每卡对自己的 Q 行块 × 本地完整 K/V 跑标准 FlashAttention
         （softmax 卡内完整，不需要 online softmax 的跨卡版）
第 3 步  o_proj：本地完成——没有第二次通信、没有归并
```

以 4 卡、16 token 为例：

```
GPU0: Q=[t0..t3],  K/V=[t0..t3]   ──all-gather──▶  每卡本地都拼出完整 K/V [t0..t15]
GPU1: Q=[t4..t7],  K/V=[t4..t7]   ──all-gather──▶

之后每卡：本地完整 softmax——attention 在卡内自然成立
```

**为什么实现最简单。** softmax 的"先见全局 max"依赖在 all-gather 完成的那一刻就解决了——K/V 都在本地，直接用标准 FlashAttention 算，**不需要 online softmax 的跨卡版本，也不需要任何归并协议**：分布式部分只有一次 all-gather，attention kernel 完全复用单卡实现。

**输出归属：每卡算出且只算出自己 query 块的最终输出——与 ring 完全相同**（行条带、独立算完、无跨卡汇总）。三条算力路线的最终归属其实一样，差异全在"K/V 怎么到眼前"：ring 让它流、Ulysses 让它换手、pass-KV 干脆抄一份放本地。

**代价与适用边界。**

| 维度 | 情况 |
|---|---|
| 算力 | 每卡只算 $T/N$ 行 query，**prefill 计算近似按卡数均分**——这是它唯一的收益 |
| 通信 | 一次 all-gather，把 $(N-1)/N$ 的 K/V 全量搬一遍 |
| 显存 | **attention 瞬时峰值没省**（见下），序列太长时照样 OOM |
| 后续 | 本卡算出的 O 就是最终结果，无需二次归并 |

"不省显存"需要拆成两类才准确：**持久存储其实是省的**（每卡只存自己 chunk 的 K/V，1/N——持久布局由第 0 步的投影顺手决定，与 3.3 相同）；**不省的是 attention 时的瞬时工作集**——完整 K/V 拼进本地显存再算，峰值 O(T)，"完整 K/V 放不进单卡"的显存墙原样保留。所以产业语境里的 pass-KV 特指朴素形态（实现最简单正是它的卖点）。

因此它**只切算力、不切（峰值）显存**：适合"算力是瓶颈但单卡放得下 K/V"的中等长度请求（几 K ~ 几十 K），拿 prefill 的 TTFT 换一次 all-gather 的开销；对真正的超长序列（K/V 本身放不下）无能为力，那时只能回到 ring——为什么"回到 ring"顺理成章，见下。

**与路线一的关系（收尾深读）：一家人，一个决策点。**ring 和 pass-KV 不是并列路线，而是同一条谱系的两个端点，决策点只有一个：**收进来的 K/V 是"落地驻留"还是"流过即弃"**——在存储层级图上，就是远端数据**有没有在本地 HBM 歇这一脚**：

```
单卡 FlashAttention：  HBM（本地本来就有）──▶ SRAM
pass-KV：             远端 ──▶ 本地 HBM（歇一脚）──▶ SRAM         ← 落地
ring：                远端 ──▶ 直达 SRAM（跳过本地 HBM，算完即弃）  ← 流过
```

歇与不歇完全对称：歇了，K/V 落地成普通本地张量——kernel 完全看不出它是拼装来的（"零改动复用"的物理原因：数据来源的信息在落地那一刻就抹掉了）——但峰值 O(T)；不歇，峰值 O(T/N)，但 kernel 必须改成流式协议，重叠变生死攸关。三个同源证据：NCCL 的 all-gather 底层本身就是环形实现（网络拓扑上是同一个动作，差别只在"存起来慢慢算"还是"边到边算扔"）；PyTorch 的 CP 里没有独立的 pass-KV 机制——它是 Ring 框架的选项（`set_rotate_method`：`ALL_GATHER` 默认、`ALL_TO_ALL` 备选，Llama3 训练用 `ALL_GATHER`）；中间还有连续带——逐块 gather + online softmax 即滑向 ring 形态。选哪一点由唯一的环境变量决定：**单卡放不放得下完整 K/V**。

### 3.5 路线四：KV 原地分片 + 部分结果归并（decode 方向）｜显存切分

decode 每步只有 **1 个** query token，算力切分组的三条路线全都不划算：ring 传一圈大块 K/V 只为算 1 行 score；Ulysses 切不了显存还要求 head 富余；pass-KV 干脆把整个 KV cache 搬一遍。decode 方向的路线整个反过来——**数据不动，计算就地，只回传摘要**。

**机制一句话：KV cache 沿 token 维分片、原地不动；每步把 q（1 行）广播到全部卡，各卡对自己的段算 partial attention，交出"本地输出 + 本地 LSE"；一次小通信把八份局部答案加权归并成【这个 token 的 attention 输出行】——与对全部上下文一次算 softmax 严格相等。**（归并产物归谁，见输出归属）

**完整流水线**（前提与前三条不同：KV cache **早已分片驻留**，不是本流水线建立出来的——它怎么来的，见第 1 步）：

```
第 0 步  分片已就位：每卡持 1/N 的 KV cache
第 1 步  本步输入 = 上一步生成的新 token，经投影得到 Q/K/V（3.1 前提）：
         Q 算出后广播（谁来算是实现细节）；K/V 只由【owner 卡】单点算出
         并写入本地 cache——写入即分片，第 0 步的前提由此持续维持
第 2 步  q（1 行，KB 级）已在各卡——广播这 1 行远比搬任何 K/V 分块便宜
第 3 步  各卡对本地段算 partial attention（1 行 q × 本地列块）
         → 本地输出 o_i + 本地 LSE（本地 online softmax）
第 4 步  小通信：交换 {o_i, L_i} → 全局 LSE → 加权合并 → 这个 token 的输出行
```

以 4 卡为例：

```
GPU0 持有 K/V[0 .. T/N)      GPU1 持有 K/V[T/N .. 2T/N)     ...
     ↓                            ↓
q 对本段算 partial attn       q 对本段算 partial attn
     ↓                            ↓
本地输出 o0 + 本地LSE L0      本地输出 o1 + 本地LSE L1
                  ↓        ↓
        小通信：只传 {o_i, L_i}（几个标量 + 一行输出）
                  ↓
        全局 LSE → α_i = exp(L_i − L) → O = Σ α_i·o_i
```

**为什么严格等价：这就是 online softmax 的"块间归并"放大到"卡间"。**单卡内，online softmax 把逐块的 $m/l/O$ 按固定公式归并；跨卡只是把"块"换成"卡"——粒度变了、公式没变：本地 $L_i = m + \log l$，全局 $L = \max_i L_i + \log\sum_i e^{L_i - \max}$，$O = \sum_i \alpha_i o_i,\ \alpha_i = e^{L_i - L}$。LSE 满足结合律（姐妹篇），所以无论 KV 怎么分、分几段，结果与对全序列做一次 softmax **严格相等**——注意 LSE 是 softmax 的【分母】（取对数），$\alpha_i = l_i / \sum_k l_k$ 即"你那段分母占全局的比例"：softmax 唯一的跨片信息恰好是个可加的标量，这是归并得以成立的前提。

**输出归属：与前几条相反——没有任何一张卡单独算出最终输出。**每卡只有那一行的**部分和**，最终输出由第 4 步的归并产生；行数只有 1，"归属"问题收敛为"谁做归并"。归并的产物**不回到某一张卡**——与第 1 步恰好对称，都是"谁用给谁"：K/V 只有 owner 卡要用，所以只有它算、只写它那里；层输出**所有卡都要用**（下游层的权重切在各卡上），所以归并后人人有份（常见实现是顺手切成各卡的 hidden 份）。

几何上这是**列切**：每卡算"全部行 × 自己的列块"（图中的 q × 本段 KV）——只是每一行的**片段**，softmax 的分母被切在各卡上，所以归并（第 4 步）必须留在卡间、attention 结束时做。这与行切恰成对偶：行切（3.2）每卡拿完整条带、归并在卡内时间轴上、无跨卡汇总；列切每卡只有行片段、归并在卡间、结束时一次做。decode 时行数只有 1，行切列切在图上难以区分，区别全在"归并放哪、谁传摘要"。

通信账要分"量"和"次数"看：**量**极小——每层每头只传几个标量 + 一行输出；**次数**躲不掉——每个 attention 层、每个 decode 步至少两次集合通信：Q 下行广播（每层的 Q 都不同，每层重发）+ 结果上行归并（实现上常拆成 AG LSE + RS 输出）。单次 KB 级、全组同步、延迟固定，这是维护分片布局的每步代价（具体实现的每层调用次数见 4.2 通信后端）。与算力切分组的关系一句话概括：**那三条是"数据向计算流动"，本路线是"计算向数据靠拢、只回传摘要"**——"谁小谁动"在 decode 的形态下永远指向 Q，数据流向因此反转。

### 3.6 两组需求、四种路线对比

对比之前先立一条贯穿的原则：**算力切分只规定"谁算哪些行"，不规定"谁存哪些 KV"**——存储布局是另一个正交决策轴。训练里 K/V 是用完即弃的 activation，存储问题不存在；推理里 K/V 会落为持久 KV cache，怎么存（复制还是分片）取决于 decode 的利益，与 prefill 算力怎么切无关。四条路线里只有路线四以存储布局为第一目标，其余三条的存储只是计算安排的副产品（分头、分块或全量，见各节）。

**算力切分组**（prefill/训练——切的是"每卡算几行"，差别在 K/V 怎么到计算处）：

| 路线 | K/V 移动 | 传什么 | softmax 对齐方式 | 适用 |
|---|---|---|---|---|
| Ring Attention | 整块环形传一圈 | 大块 K/V | 各卡 running online softmax 边传边算 | 超长序列（K/V 单卡放不下时的唯一解） |
| Ulysses | all-to-all 转置成 head 切分 | Q/K/V 重排 | 转置后卡内自然完成 | `num_kv_heads ≥ 卡数`，中等长序列 |
| Pass-KV | all-gather 完整 K/V | 完整 K/V | 本地完整 softmax（kernel 复用单卡） | 中等长度（单卡放得下 K/V），省算力不省显存 |

组内演进逻辑（3.4 深读的决策树）：先问**单卡放不放得下完整 K/V**——放得下选 pass-KV（最简单），放不下只能 ring（两者本是一条谱系的端点）；head 富余时，Ulysses 提供换维度的备选（转置绕开 softmax 对齐，且免去 zigzag）。三条路线**选一条**即可。

**显存切分组**（decode——切的是"每卡存几段 KV"）：

| 路线 | K/V 移动 | 传什么 | softmax 对齐方式 | 适用 |
|---|---|---|---|---|
| KV 原地分片 | **不动** | LSE 标量 + partial 输出 | LSE 加权归并 | decode（算力不是瓶颈），省显存不加卡 |

这组不与前三条竞争：decode 时 query 只有 1 个 token，"搬 K/V 给计算"全都不划算——**让计算就地发生、只传摘要**是唯一合理解。生产系统按生命周期阶段分别取用两组：训练只用第一组（没有 KV cache）；推理服务 prefill 用第一组、decode 用第二组（一个具体实现见第 4 章 vLLM）。

## 4. vLLM 的两阶段实现

推理的 prefill 与 decode 特征、SLO 不同，vLLM 把 CP 分成两半——正是 3.6 结尾"生产系统按生命周期阶段取用两组"的落地。但**对应不是对称的**：PCP 是第一组的原样实现，DCP 只继承了路线四的地基：

| | PCP（prefill） | DCP（decode） |
|---|---|---|
| 与第 3 章的关系 | **第一组的原样实现**："partial Q + full K/V" = 路线三、"partial Q + partial K/V" = 路线一 | **继承路线四的地基**（token 维分片 + LSE 归并），且 prefill 也走同一套归并（core 已有 DCP prefill 路径，见 4.2 机制 2） |
| 瓶颈 | 算力（attention O(T²)，TTFT 长） | 显存（KV cache O(T)，占 batch 空间） |
| 切法（§3 几何） | **行切**（Q 行块） | **列切**（KV 列块） |
| 加不加 GPU | 加（TP×PCP 个 GPU，摊算力） | **不加**（消除 KV 冗余复制） |
| 通信 | 重（K/V 全量搬运：一次 all-gather 或 ring 逐跳） | 轻（Q 广播 + LSE 归并；每层 ≥2 次小集合通信，见 3.5 通信账） |
| 成熟度 | 快速成熟中：v0.30~0.33 已解除大部分限制（**官方文档清单滞后于代码**，见 4.1）；GQA/MQA 限 PCP | **生产主力**（MLA/GQA 均支持，可与 MTP 组合） |

"加不加 GPU"是两个方案最本质的经济差异：**PCP 是资本开支**——它的每份算力来自一张实体卡（TP=8 开 PCP=2 就要 16 卡），买的是 prefill 算力；**DCP 是配置优化**——还在原 TP 组的 8 张卡内（`tp ≥ dcp` 且整除），只是把 KV 从"8 份复制"改成"1 份分片"，把浪费的 7 份显存收回来（7.92× 容量），票价只有每步 2~4 ms 的归并税。

### 4.1 PCP（Prefill Context Parallel）

把请求的 T 个 token 切成 N 份。两种策略正是第一组的两条："partial Q + full K/V"（中等长度，= **路线三** pass-KV）、"partial Q + partial K/V"（超长请求，= **路线一** ring attention）。示例（ROCm eager）：

```bash
VLLM_ROCM_USE_AITER=1 vllm serve deepseek-ai/DeepSeek-V4.1-Flash \
  --language-model-only --tensor-parallel-size 2 \
  --prefill-context-parallel-size 2 --no-enable-prefix-caching --enforce-eager
```

限制曾经很多，但**截至 2026 年底大部分已在代码里解除，官方文档的清单滞后**（逐条状态见下表）。仍剩的硬约束：GQA/MQA 只支持 PCP 且须 DCP=1；MegaMoE、ROCm monokernel 等后端组合；TP 与 PCP 相乘不变（TP=2 + PCP=2 需 4 卡）。

**为什么 TP×PCP 相乘——它们切的是两个正交的维度**，TP×PCP 张卡是一个二维网格（TP=2、PCP=2）：

```
                 PCP 维（切序列）：chunk 0     chunk 1
TP 维（切权重/head） TP rank 0：    GPU0          GPU1
                    TP rank 1：    GPU2          GPU3
```

- **PCP 维（列）**：序列切成 PCP 份——GPU0/2 管前半段的行，GPU1/3 管后半段的行，每组行数减少 → **算力切分**
- **TP 维（行）**：管同一段的 TP 张卡按权重/head 维度切分、协作算它 → **权重切分**

卡数 = 序列份数（PCP）× 每份内部的合作卡数（TP），即 `world_size = TP × PCP`。

**请求具体怎么切（query 侧）：连续区间切。**每个 rank 拿一段连续 token 区间（PCP=2 即前后对半）：

```
请求 A: [t0 t1 ... t63]  (T=64, PCP=2)

rank 0: [t0  ... t31]   ← 前半段，连续区间
rank 1: [t32 ... t63]   ← 后半段，连续区间
```

softmax 按行独立，query 行怎么分组数学上都成立；选连续段是因为块表局部性好、整块通信、与 causal mask 的三角结构对齐。causal 负载不均的处理差异：Megatron 用 zigzag；vLLM 的 PCP 用 chunk 调度吸收（chunk 动态调度，长短请求混合的 batch 各 step 自然摊平）。

**为什么限制这么多——每条都不是随意的，共同根源是：PCP 把一个请求的计算拆到了多卡/多个时间片上，而 vLLM 的很多机制假设"一个请求在一组卡上完整地算"。**逐条归因（含当前状态）：

| 限制 | 根源 | 状态（2026 底） |
|---|---|---|
| 要求 PP=DP=DCP=1 | PCP 已把卡组织成 TP×PCP 二维网格，再叠 PP/DP 通信域组合爆炸——先只打通最简单拓扑 | 部分解除（PP×PCP v0.32；PCP×DCP v0.30，见 4.4） |
| 不支持 microbatching | chunk 调度本身已把长 prefill 切成多个时间片流水推进，再叠多请求交错，调度状态机失控 | 未变 |
| 不支持投机解码 | 投机解码要一次验证多个 draft token（decode 侧的小 prefill），与 chunk 化 prefill 路径的调度逻辑打架 | 进行中（#63208） |
| 不支持 prefix caching | prefix cache 复用"整个请求的完整 KV"；PCP 下 KV 按序列段分散在各卡且 prefill 被切时间片——索引/失效/跨卡命中都要重新设计 | 已解除（v0.33，#59857） |
| 不支持 KV transfer | KV 已按 PCP 维度分布，再叠跨实例迁移（disaggregated serving）分布方式对不上 | 未打通（见 4.4 PCP×PDD） |
| `--enforce-eager` | chunk 间动态调度（序列长短不一、块数不同）CUDA graph 捕获不了，只能回退 eager，性能再打折扣 | 已解除（v0.33 PCP decode CUDA graph，#62377） |

规律：**每条限制都是"chunk 化 prefill 路径"与"vLLM 某个既有优化"的交互路径尚未打通**——算法本身（ring attention）早已成熟，难的是与推理引擎调度生态逐个握手；状态列显示这些握手正在逐个完成。一句话：**DCP 是"在现有引擎的缝隙里加一层分片"（对调度器透明，各机制基本不受影响），PCP 是"动引擎的调度主干"**——这也正是 vLLM 主推 DCP 的深层原因（DCP 限制为何少的完整对照见 4.2/4.3）。

**这个方案下 decode 怎么处理。**确定的部分：PCP 在 prefill 时把 K/V 就地写进了**各卡自己的 KV cache**——prefill 结束后 **KV 天然已是分片驻留的**（切 query 的副产品）。但 decode 怎么消化这份分片 KV，不能想当然推断成"自动 LSE 归并"：vLLM 官方文档未专门描述 PCP 实例的 decode 路径；vllm-ascend 设计文档的描述是——**DCP=1 时 decode 走轮转请求所有权**：每个请求每步归一个 owner rank 处理（cache 更新同步、所有权可轮换），而不是 DCP 式的"Q 复制 + LSE 归并"；core 侧对应 v0.32 的 "decode requests sharded across PCP ranks"（#52162）。要 DCP 式的 decode（3.5 节路线）就直接开 DCP——如今 PCP+DCP 也可同开（见 4.4）。配套工程细节（[vllm-ascend 设计文档](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/Design_Documents/context_parallel.html)）：采样前各卡 chunk 的 hidden state all-gather 回全局 batch 顺序；每卡跟踪自己分片的有效 KV 长度；MLA 与 GQA 后端的 chunked prefill 走不同路径。

### 4.2 DCP（Decode Context Parallel）——生产主力

DCP 是 3.5 节路线的 vLLM 实现：`-dcp <size>` 把 KV cache 沿 token 维度切到 TP 组各卡，attention 改为"列切 + LSE 归并"，**不加卡、只消除 KV 复制**。

**命名澄清**：`-dcp` 虽然名字带 "Decode"，但它开启的**不是"只管 decode 的开关"，而是从头到尾生效的 KV 分片模式**——prefill 期间每块 KV 就分着写（否则容量不可能到 7.92×），decode 期间在这个分片上就地计算。叫 "Decode" 只是因为**收益几乎全部来自 decode**：prefill 用它不赚不亏（实测 TTFT 与 TP8 持平），decode 用它容量翻 8 倍。另外 PCP 和 DCP 不在一个层面：**PCP 切的是计算（行切，加卡），DCP 定的是存储（列切，不加卡）**——概念正交，实现可组合（v0.30 起可同开，唯 GQA/MQA 只支持 PCP 且须 DCP=1，见 4.4）。

**四个核心机制**：

1. **KV 分片**：轮转表（部署时固定，`block0→GPU0, block1→GPU1 ... block7→GPU7, block8→GPU0`，粒度由 `cp_kv_cache_interleave_size` 控制）+ 虚拟 block 表（逻辑 token → `(rank, 本地 block)`，对调度器透明）。轮转而非对半的原因：decode 是增量写，对半会让新 token 永远落在后半段卡、迅速失衡；轮转使未来 token 天然均摊到各卡。
2. **列并行**：score 矩阵 $S \in \mathbb{R}^{T\times T}$，PCP 按行切、DCP 按列切——每卡算"全部 query 行 × 自己的列分片"，各卡拼起来正好完整的 $T\times T$，总计算量不增不减、天然均分。所以 prefill 阶段 DCP 也在工作（Q 不分片，各卡算 $T_{chunk}$ 行 × 本地列），与 decode 用同一套归并算子，只是 Q 从 1 行变 $T_{chunk}$ 行——**vLLM core 已有真实的 DCP prefill 路径**：PR #56881 的 `_context_parallel_compute_prefill_context`（chunked prefill 走共享 MLA 实现，测试断言 partial/lse 归并）、v0.33 的 FlashInfer DCP prefill（#62029）。官方博客（2026-08）把 prefill 划给 PCP 路线图的口径**滞后于代码**——博客写作早于这些合入；vllm-ascend 设计文档描述的细节略有差异（逐 chunk 收拢 context KV 恢复连续序再算当前 query chunk，归并同样 partial+LSE）。
3. **分工原则**：**Q 全员算、KV 谁存谁算**——Q 及所有非 attention 层标准 TP8（每卡全量 token），KV 由轮转到的卡算并写入本地（算 1/8、存 1/8、零搬运、零冗余，依据是 3.1 的逐 token 独立投影前提）。
4. **带宽分摊**：decode 每步每卡只扫自己名下的 1/8 KV——**访存节省随"在途总 token 数"增长，而 DCP 的通信开销只随序列数增长**（Q/输出/LSE 的通信量与上下文长度无关），所以平均上下文越长、序列数越少，DCP 越划算；反过来短上下文、序列多则纯亏。这解释了一个反直觉实测：**TP8 的 KV 还没满时 DCP 的 TPOT 也可能更低**（长文档 c=32：71 对 79 ms；超长 c=16：71 对 89 ms——见 `decode-context-parallelism.md`；机制未做 profile 验证）。

**配置与约束**：决策顺序是"单卡放得下→不用；放不下→先 TP 切 head 维；再不够→`-dcp` 切 token 维"。**MLA**（等效 1 KV head，可切满 TP 度）要求 `tp ≥ dcp 且 tp % dcp == 0`；**GQA** 上限是复制因子 `tp // num_kv_heads`（vLLM core 的支持范围；vllm-ascend 已整个移除 GQA 的 DCP、GQA 在那里只走 PCP，见 RFC #21305）。DCP 越大冗余越少但每层归约通信越多（Kimi-K2 选 `-dcp 8` 而非 16，把通信限在单节点 NVLink）。有效 block size 可经 `engine_client.vllm_config.cache_config.effective_attention_block_size` 或 gRPC `GetServerInfo` 查询（物理 16-token block + DCP=4 表示 64 token）。**指导原则：先加 `-tp` 拿算力，再补 `-dcp` 消除复制。**

```bash
# DeepSeek-V3（官方 Recipe）
vllm serve deepseek-ai/DeepSeek-V3 \
  --trust-remote-code --tensor-parallel-size 8 \
  --enable-expert-parallel --decode-context-parallel-size 8
```

| 模型 | 配置 | 效果 |
|---|---|---|
| DeepSeek-R1（MLA） | `-tp 8 -dcp 8` | 消除 8× 复制 |
| Kimi-K2 | `-tp 16 -dcp 16` | 完全消除 16× 复制；`-dcp 8` 留 2× 但通信限单节点 |
| Qwen3-235B-A22B（GQA，4 KV heads） | `-tp 8 -dcp 2` | 消除 2× 复制 |

实现：LSE 归并的 Triton 核在 [`vllm/v1/attention/ops/dcp.py`](https://github.com/vllm-project/vllm/blob/a9dcfae9/vllm/v1/attention/ops/dcp.py)，跨硬件；通信后端 `ag_rs`（默认，每层 3 次 NCCL：AG Q → AG LSE → RS 输出）或 `a2a`（每层 2 次：AG Q + 一次 all-to-all 交换 partial 输出，LSE 归并改由本地 Triton 核完成，[PR #34883](https://github.com/vllm-project/vllm/pull/34883)）。

**官方博客实测**（[vLLM Blog 2026-08](https://vllm.ai/blog/2026-08-07-decode-context-parallelism)，8×B200 / Kimi K2.6 NVFP4 / Mooncake agentic trace，中位输入 ~67K）：

| | TP 基线 | DCP |
|---|---|---|
| KV cache 打满点 | 并发 64（100% 占用） | 并发 512 时仍只 82% |
| 吞吐 | ~1,863 tok/s/GPU | **6,091 tok/s/GPU** |

约 **3.3× 吞吐、8× 并发**；200K+ 长桶下 DCP 仍保持稳定 Pareto 前沿，TP 基线直接 OOM。社区延伸：sparse MLA（[PR #46145](https://github.com/vllm-project/vllm/pull/46145)）KV 容量 1.0×→7.33×、128K 并发 2→19 个；GLM-5.2 社区基准 TP4+DCP4+MTP 跑通 ~1M 上下文。其他：`FLASH_ATTN_DIFFKV` 后端支持 Q/K 与 V head 维不等时的 DCP；GQA out-of-tree 模型需设 `supports_multi_kv_head_dcp = True`。

**一个请求的走读**（`-tp 8 -dcp 8`、DeepSeek-R1、67K prompt、生成 400 token）——

**Prefill**：67K 切 9 个 chunk 逐个推进；每 chunk 每层 attention 走"Q 全员算（all-gather 拼完整，或 `VLLM_DCP_Q_REPLICATE` 免这步）→ KV 谁存谁算 → 列切 8 路 partial + LSE → 归并（公式同 3.5）"。9 个 chunk 跑完后每卡只存 ~8.4K token 的 KV 份——**没有任何一张卡持有过完整 KV**，省下的 7/8 直接变成 ~7 个额外请求的并发空间；采样出第一个 token，TTFT 交付。（口径注见机制 2：core 已有 DCP prefill 路径；vllm-ascend 文档描述的细节略有差异。）

**Decode**：此后每生成 1 个 token 走一轮，**8 卡全程配合**（80 层循环，每层都是 TP8 协作 + attention 层的 DCP 分工）——

```
每层 attention（1 个 token，8 卡配合）：
  Q：1 行，all-gather 拼完整（KB 级；或 MLA 预复制免这步）
  K/V：由轮转表指定的【某一张卡】单点算出并写入本地
       （其余 7 卡既不算也不存它；80 层各份都落在同一 rank）
  Attention：每卡 1 行 Q × 自己的分片 → partial o_i + LSE_i
  LSE 归并（AG+RS 或 a2a）→ 精确输出 → o_proj all-reduce → 下游层
走完 80 层 → 采样出新 token → 未满 400 个则开启下一轮
```

两个要点：**其一**，没有任何一层是"单卡算完"的——DCP 只改变 attention 层内部"谁看哪段 KV"，协作反而更紧（多了归并）；**其二**，每张卡不必看到每个 token 的 KV——各管好自己那 1/8，归并把"8 个局部视角"合成"全局的正确结果"（没存这个 token 的 7 张卡，其 partial 求和后与持有它的卡贡献在数学上完整计入）。新 token 的 K/V 写入开销 = 每层 ~1.15 KB（MLA latent）落到指定卡，轮转天然均衡。80 层 × 400 步形状固定 → CUDA graph 可捕获（MLA 后端 FULL，GQA PIECEWISE），延迟不受损。

多请求并发时 continuous batching 照常（DCP 不改调度），通信随 batch 行数线性涨、KV 容量是纯 TP 的 8 倍——这就是上表实测数字的微观机制。

**性质总结**——先给一个三问判别式，浓缩 DCP 到底动了什么：

> - 问"**改了什么**"：一个东西——KV 的存放方式（轮到谁谁算谁存，写入即分片）。
> - 问"**什么跟着变了**"：attention kernel（head 切 × 全 KV → head 切 × 本地列切 + LSE 归并）、每层 2~3 次小集合通信——都是分片的**推论**，不是独立改动。
> - 问"**什么没变**"：其他一切——TP 的骨架（卡数、权重切法、head 切法）、非 attention 层、调度器、MoE。一句话：**DCP ≈ TP8 + KV 分片，"只不过"的代价全部记在 attention 层内部。**

| 性质 | 如何实现 |
|---|---|
| 任何卡任何时刻不持有完整 KV | 写入即分片（谁存谁算），读取即列切 |
| 数学精确（非近似） | 每层 LSE 归并 = online softmax 的跨卡版，严格等价 |
| 调度无感 | 虚拟 block 表 |
| **算力与显存都均衡——结构性的，非调度出来的** | 每卡 KV 恒为全局 1/8（与请求长短混合无关）；算力侧 Q 全员算、KV 谁存谁算、列切轮转三角面积相等。对比 DPA 的组间热点与 PCP 的 chunk 调度，DCP 把均衡做进数据布局——"调度器透明"的深层含义是**负载本身也透明** |
| 与 TP/MTP 等兼容 | 只动 attention 层内部，其余照旧 |

一句话总纲：**prefill 和 decode 共用同一套机制——"Q 永远全员算、K/V 永远谁存谁算、attention 永远列切、softmax 永远 LSE 归并"；两个阶段唯一的区别只是 Q 从 8192 行变成了 1 行**。

**与 MoE 的关系**：MoE 层完全不用处理——LSE 归并结束时每卡的激活值是"全部 token × 自己 hidden 份"，经 o_proj + all-reduce 后变成 `[rows, hidden]` 完整、8 卡复制——与纯 TP 一模一样的干净形态，MoE 的路由/all-to-all 照旧（Kimi-K2.6 Recipe 即 TP8+EP8+DCP8）。三个关键结论：

- **"完整复制"是 o_proj 的 all-reduce 刻意造成的**，为 MoE 准备"人人都有全量"的入口（路由器可每卡独立算）；DPA 的 attention→MoE 重排，解决的正是没有这个干净形态时的错配。注意 o_proj GEMM 刚完成、all-reduce 之前每卡形状虽完整、**数值是部分和**——两步绑定出现才是 attention 模块的形态出口
- **MoE 切法与 DPA/DCP 都正交，但代价结构不同**：两者都不挑 MoE-TP 或 MoE-EP（选择由 MoE 自身稀疏性决定，方向是 EP——TP 切专家全员 all-reduce 付全价，EP 按 top-k 按需派发，**MoE 的稀疏性只有 EP 能兑现成通信节省**，EPLB 等生态投入也全在 EP 线）。差别在 attention→MoE 交界的形态：**DPA 的形态错配是本质性的**（attention 各 DP 组持不同 token 集，MoE 无论 TP/EP 都作用于全局）——每层都要重排，只是 EP 的 all-to-all 顺便把这笔通信兜掉大半、选 TP 则开销裸露，这就是"天然为 MoE 设计"的准确含义（dense 上失去兜底、收益不成立）；**DCP 的交界是天然干净的**（o_proj + all-reduce 后已是 `[rows, hidden]` 完整复制），MoE 怎么切都零额外代价。**"TP + DCP + EP"是当前 agentic 部署的标准形态**，DCP 的上限只挂 attention 侧 TP 组（`tp ≥ dcp`，与 MoE 怎么切无关），省下的 KV 显存也给专家权重腾了空间
- **hidden 是逐步生灭的瞬时数据**（每步只有当前在途行的 hidden 在场），**跨 step 持久驻留的只有分片的 KV cache**——"工作数据全员复制、记忆数据分片驻留"是 DCP 的分工哲学

**显存账本的关键结论**：那份"8 卡复制"的 activation 是真实开销，但两端量级悬殊——以 DeepSeek-R1 为例，在途 ~8K 行的完整 hidden 一份约 115 MB，含 FFN 升维等中间量的瞬时峰值约**几 GB/卡**；而 DCP 消掉的 KV 复制是**几十 GB/卡**的持久驻留。更本质的差别：activation 复制的规模被调度器捏在手里（chunk 预算/batch 上限就是阀门）、层过即弃不累积；KV 复制随在途请求自然膨胀、无人为上限、一直涨到池打满——**所以要优先消灭的是后者**。这也解释了两边的分工：训练里 activation 要为反向驻留、复制是硬约束，于是 Megatron SP 切的是它；推理里没有反向、这份复制过层即弃，于是 DCP 只切 KV，把 activation 复制当作可接受成本。

### 4.3 相关方案对比：DP Attention（DPA）vs DCP

同一问题（MLA 模型 TP 下 KV cache 整份复制）的另一条产业解法是 **DP Attention**（DeepSeek-V3 提出，vLLM `--enable-dp-attention` + `--dp-size N`）：**对 attention 层用 DP、对 MoE 层保持全局 EP**——8 卡分成 N 个 DP 组，每组有独立调度器、喂不同请求；每卡只服务"自己那部分请求"，MLA 的 KV **天然无复制**（不是把 KV 切开，而是各管各的请求）；MoE 层仍全局 EP，激活值在两种并行度之间每层重排，增量通信被 MoE 通信兜住——这也是它**天然为 MoE 模型设计**的原因。SGLang 等价方案实测高 QPS 短中请求场景 decode 吞吐 ~1.9×。

**切的对象不同**：DP Attention 切**请求**（每组喂不同请求），DCP 切**序列**（每卡存每个请求的一段）：

| 维度 | DP Attention | DCP |
|---|---|---|
| 消复制原理 | 各组各管各的请求，天然无复制 | 显式序列分片，每 token 只存一份 |
| 单个超长请求 | **受单组 KV 容量约束**——1M token 单组放不下就服务不了 | **可横跨全组**——序列切到每卡 |
| 负载均衡 | 组间不均风险（长请求把某组 KV 挤爆） | 每请求均匀分片，永远均衡 |
| 每层通信 | attention 组内无归并（MoE all-to-all 兜底重排） | 每层 LSE 归并（标量级） |
| 调度 | 每 DP 组独立调度器，chunked prefill size 被除以组数、调度更保守 | 对调度器透明 |
| 适用模型 | 主要为 MLA + MoE 组合设计 | MLA 与 GQA 均支持 |
| 甜点场景 | 高 QPS、短中请求的 chat | 长请求、长短混杂的 agentic |

一句话：**DCP 的核心优势在"长"——按序列切使单请求不受单卡容量约束、显存永远均衡，正对 agentic 工作负载（单请求 64K~1M、长短混杂）的痛点；DP Attention 更适合请求多而短的传统 chat。**两者是第 1.1 节 DP 行 vs CP 行的本质区别（"各干各的请求" vs "合起来干同一个请求"）在 KV 复制问题上的重演。

**选型决策表**——分界不是"请求长短"，而是**长度分布 + 负载形态**（浪费的 KV = 复制倍数 × 在途请求数 × 平均长度，与单请求绝对长度无关）：

| 场景 | 推荐 | 原因 |
|---|---|---|
| 并发低，或 TP 基线的 KV/调度预算未顶满 | **先 TP，都不用** | 实测：TP8 未饱和前在全部场景最快，DPA、DCP 都是纯开销（见 `decode-context-parallelism.md`） |
| 高 QPS、长度均匀的中短 chat | **TP8 起步，并发逼到上限后换 DPA**（DCP 在此全程吃亏） | 实测：短对话 c=16 TP8 最快；c=256 起 DPA 反超（+13%）、c=1024 +49%；**DCP 全程 -25%~-27%**（归并税在短上下文无带宽红利可抵） |
| 长度混杂（中短 + 长尾） | **DCP** | DPA 的组间热点是结构性风险；DCP 结构性均衡 |
| 长上下文 / agentic | **DCP** | 单请求横跨全组 + decode 带宽分摊 + 免运维 |
| dense 模型 | **只有 DCP** | DPA 依赖 MoE 通信兜重排，dense 上不成立 |
| 单请求极长且要求低 TPOT | **DCP** | 扫长 KV 的带宽被 8 卡分摊（Kimi-K3 PR 实测单请求 TPOT p50 13.8→10.5ms；注意这是**低并发/单请求口径**——自家并发实测里 DCP 的 TPOT 反而更高，因为容量大导致同跑请求更多、批量更大） |

注意三个 DPA 的隐性坑：**长度均匀是前提**——高 QPS 里混进几个 100K 长尾就会挤爆所在组（"中短"的"中"一超标即露软肋）；每 DP 组独立调度、chunked prefill 预算被除以组数，**TTFT p99 通常差一点**；且 **MoE all-to-all 的 rank 同步把长 prefill 的干扰传导给所有在 decode 的请求**——实测混入长 prefill 的场景 ITL p99 达秒级（最高 7.7 s，TP8 的 ~6-7 倍），对 token 间隔敏感的交互式流量是硬伤。而 DCP 的收益不看单请求长短——博客基准中 47% 的请求不到 64K，DCP 仍全档位领先。**不是"中短用 DPA、特别长用 DCP"，而是"分布一旦变宽、有长尾、或模型非 MoE，分界就滑向 DCP；并发没把 TP 逼到墙角前，谁都不用"——agentic 时代的流量恰恰是这几种特征俱全**。

**短上下文的细分对比**（决策表第二行的展开）：短上下文是 DPA 的甜点区，DCP 整体略处下风，但仍有几个**不受上下文长度影响**的结构性优势（混长短与 dense 两项与决策表重复，不赘）：

| 维度 | 短上下文下谁占优 | 原因 |
|---|---|---|
| 单步 TPOT | **DPA 略优** | DPA 组内零跨卡归并；DCP 每层多一次 LSE 归并。短上下文 KV 小，DCP 的"带宽分摊"红利不存在，这次通信纯粹是开销 |
| 并发容量 | 打平 | 都消复制；短上下文 KV 绝对量小，容量压力本身不大 |
| prefix caching / MTP | **DCP** | DCP 对调度器透明、这些加速器照常开；DPA 的独立调度器让 prefix 命中变难（需按组粘滞路由）、调度更保守 |
| 运维复杂度 | **DCP** | DPA 要处理组间路由与均衡 |

一句话：**短上下文 + 长度均匀 + MoE + 不用 prefix caching + 并发很高 → DPA 每层省一次归并、TPOT 略好；并发不高时 TP8 才是最快的（两个都不是）；带 prefix caching 的多轮会话、或有长尾、或模型非 MoE，DCP 的优势就回来了**。短上下文场景 DPA 与 DCP 的差距随并发拉大（实测短对话 c=16 时 DPA 比 DCP 快约 15%，c=1024 时接近 2 倍——但两者都对照 TP8 才有意义），不像长上下文那样一边倒——这是可测的：单集群换配置分别 bench 短输入（如 2K/256）的 TP 基线与 DCP 即可量化（见 `decode-context-parallelism.md` 实验）。

> **实测校准（2026-12-13/14，B300×8 / DeepSeek-V3 FP8 / vLLM 0.35.0，详见 `decode-context-parallelism.md`，口径见文末附录）**——上表与上文结论以这三组实测数字为界：
> ① **归并税**：每步固定 +2~4 ms（80 层 × 每层 3 次通信），decode 步越便宜占比越大——单请求 1K 输入 TPOT 7.1→11.0 ms（+55%），短对话吞吐 **-25%~-27%**；并发未把 TP8 顶满前，TP8 在全部场景最快（决策表第一行）。
> ② **DPA 的 prefill 硬伤**：attention 单卡（TP1）对长上下文 prefill 是 3~4.9× 级（100K 单请求 TTFT 22.1 s 对 4.5 s）——"单请求极长 → DCP"行的另一侧证据；其高并发反超幅度 +49%~+181%（含每 rank 独立调度预算 8× 的未控因素）。一处反常细节：饱和区长文档点上 DPA 的 TTFT **p50** 反而全场最低（c=384：48 s 对 DCP 144 s——8 个 rank 分摊 prefill 所致，推断），但 **p99 与 DCP 相当**——最慢的请求一样慢。
> ③ **容量收益的兑现**：TP8 的 KV 满点上 DCP 吞吐 +20%~34%、TTFT p50 降 6~18 倍；但 8× 容量不直接转化为吞吐——长文档 c=384 时 KV 才用 46%、吞吐已封顶（瓶颈转到 prefill 算力/每步处理能力）。

**演进趋势：从 DPA+EP 到按负载分流、DCP+EP 上升。**DPA+EP 是 DeepSeek-V3 时代（2024-25）MLA+MoE 服务的主流答案；2026 年的重心明显迁移——分流而非替代：

| 工作负载 | 主流方案 | 状态 |
|---|---|---|
| 高 QPS、短中请求的 chat | DPA + EP（SGLang 实测 decode 吞吐 ~1.9×） | 存量方案，稳定 |
| 长上下文 / agentic（64K~1M、长短混杂） | **DCP + EP** | 官方主推，增长最快 |

DCP 上升的三个硬证据（2026 年中）：① 官方 Recipes 全线收录 DCP（DeepSeek-V3、Kimi-K2.5/K2.6 性能调优节）；② [Kimi-K3 DCP 支持已合并](https://github.com/vllm-project/vllm/pull/50484)——KV 容量 **1.9M → 19.75M tokens/GPU**（~10×）、TPOT p50 **13.8ms → 10.5ms**（借对称内存 A2A 归并，连单请求 decode 延迟也在降——带宽被 8 卡分摊的红利，修正了"DCP 只提并发不提延迟"的印象）、GSM8K 精度持平；③ DeepSeek-V4-Flash 的 DCP 在路上（[PR #44573](https://github.com/vllm-project/vllm/pull/44573)）。结构性原因有三：主战场从 chat 换成 agentic（DPA 的组间热点被放大，DCP 的结构性均衡对症）；DCP 不挑模型结构（dense/MLA/GQA/KDA 通用，DPA 离开 MoE 不成立）；DCP 免运维（DPA 要处理请求路由与组间均衡）。两者在 attention 层是**替代关系而非组合**——目前无公开的 DPA+DCP 组合支持；但都与 EP 正交，"DCP+EP"是当前 agentic 部署的事实标准。

### 4.4 组合使用：PDD × DCP × EP × MTP

以上机制**各管一层，正交者随便叠、重叠者二选一**。分层：

```
┌─ 请求路由层 ─────── Dynamo / 网关：按 SLO 与水位分发
├─ 实例拓扑层 ─────── PDD（P/D 分离）：prefill 池 / decode 池 / KV transfer 解耦
├─ 实例内并行层 ───── TP（权重）、DCP（KV 分片）、EP（MoE 专家）、PP
├─ kernel 层 ──────── FlashAttention + online softmax（一切的地基，见姐妹篇）
└─ 加速器层 ───────── MTP / 投机解码、prefix caching、CUDA graph
```

**为什么不互相替代**：DCP 解决"一个实例里装多少"（容量），PDD 解决"不同性质的活怎么不打架"（SLO 隔离与弹性）——67K prompt 的 prefill chunk 在 GPU 上要跑几百 ms，而 decode 要每 ~10ms 踩一步，混跑时 TPOT 全体抖动，这个问题 DCP 动不了；agentic 的 1M 输入把干扰放得更大，**DCP 的普及反而让 PDD 更重要**。两个佐证：博客的基准负载就叫 "Mooncake trace"（Mooncake 本身是 Kimi 的 P/D 分离式 KVCache 系统）；DCP 路线图明写 "hardened P/D disaggregation support"。

**兼容性矩阵**（2026-12 核对；vLLM 迭代快、官方文档滞后于代码——**以 PR/发布说明为准**，本表按此口径维护）：

| 组合 | 状态 | 原因 |
|---|---|---|
| TP × DCP | ✅ 基础组合 | DCP 定义在 TP 组内（`tp ≥ dcp`） |
| DCP × EP | ✅ 事实标准 | 各管 attention/MoE 层，交接状态与纯 TP 一致 |
| DCP × MTP / prefix caching / CUDA graph | ✅ 已验证 | GLM-5.2 基准（DCP4 + MTP 跑通 1M）；prefix caching（#50493/#53324）、spec decode+DCP（#61464）；虚拟 block 表对调度器透明 |
| **DCP × PDD** | ✅ 落地中 | NIXL P/D × DCP（#50611）；博客 "hardened P/D" 仍在推进；KV 逐 shard 迁移 |
| **PCP × PDD** | ❌ 暂不支持 | KV transfer 是 PCP 仍未打通的少数限制之一（4.1 归因表，截至 2026 底）——PCP 成熟前 prefill 池先裸 TP+EP |
| PCP × DCP | ✅ 可组合（v0.30+） | v0.30.0 起支持同开（sparse-MLA，#56157）；组合形态目前限 AG/RS 通信后端（packed A2A 限纯 DCP，#72386 扩展中）；GQA/MQA 例外——只支持 PCP 且须 `DCP=1` |
| **DPA × DCP** | ❌ 无公开支持 | attention 层的**替代关系**（都消 KV 复制），二选一 |

**一个完整的 agentic 服务形态**（当前实践）：

```
        ┌─ prefill 池（算力型，可横向扩）─────────┐
        │ TP8 + EP8 + chunked prefill            │
        │ KV 按目标布局产出，8 shard 并行 transfer │
        └───────────────┬────────────────────────┘
                        │ KV transfer（逐 shard 并行）
                        ▼
        ┌─ decode 池（带宽/显存型）───────────────┐
        │ TP8 + DCP8 + EP8                       │
        │ + MTP 投机解码 + prefix caching          │
        │ （多轮 agentic 会话的前缀复用在这里赚）  │
        └────────────────────────────────────────┘
```

**两池为什么这么配**——每个池的痛点画像不同：

| | prefill 池 | decode 池 |
|---|---|---|
| 痛点 | 算力（TTFT） | 显存（并发）+ TPOT |
| CP 选择 | **暂不叠**：PCP 的 KV transfer 未打通（见矩阵）；DCP 收益小——prefill 实例的 KV 是**过路数据**（算完就 transfer 走），复制驻留极短，不值得为它加每层归并 | **DCP 必开**：KV 在这里长期驻留、随并发增长，复制就是容量天花板 |
| 算力压力的出口 | **横向加实例**（PDD 的弹性伸缩本来就是干这个的），而不是给单实例叠复杂并行 | DCP 消复制拉并发 + MTP 降 TPOT |

**KV 导入的布局匹配**（长上下文 PD 分离最要紧的衔接细节）：decode 实例的 DCP 布局是一张部署时固定的 `逻辑block → (rank, 本地block)` 轮转表（block 粒度如 16 token，周期 = DCP 度）。KV 导入（PD transfer / prefix cache 恢复）必须逐逻辑 block 查表落卡——67K ≈ 4224 个 block，每卡收 ~528 个，与 prefill 现算的结果逐位一致。两种衔接方式：

1. **prefill 侧按目标布局产出**（最优）：prefill 算 KV 时就按同一张轮转表分片暂存，transfer 时 8 路 shard **流式直灌**各卡——无中间暂存、无重排，1M 级大搬运被 8 路并行摊薄
2. **传输层 fan-out**：prefill 产出整块，transfer 服务端按 block 表分发——prefill 简单，但多一跳 buffer，1M 级搬运的开销不可忽视

由此一个协议级要求：**轮转表不是 KV 数据自带的属性，而是 decode 侧的配置**（DCP 度 / block size / interleave 粒度）——prefill 侧（或 transfer 层）必须拿到 decode 集群的 DCP 配置才能正确产出/分发；两池配置不一致（如 decode 改 DCP 度）时旧布局 cache 要么重排、要么失效。这正是路线图 "hardened P/D disaggregation" 要把 DCP 布局纳入 KV transfer 协议的原因——也是"组合反而更顺"的最终落点：DCP 分片好的 KV 让大搬运天然 8 路并行，代价只是协议要多协商一张表。

一句话收束第 4 章乃至全文：**PDD 解决 SLO 干扰、DCP 解决 decode 容量、EP 解决 MoE 稀疏性、PCP（成熟中）解决 prefill 算力——每层各对付一个痛点，没有一层能替代另一层，这正是它们能干净叠在一起的原因。**

## 5. 训练 vs 推理中的 CP

（各并行轴的角色差异见 1.1；这里聚焦 CP 本身。）

| | 训练（Megatron / TorchTitan 等） | 推理（vLLM 等） |
|---|---|---|
| 目标 | 长 sequence 的 activation 显存 + 计算切分 | TTFT（PCP）+ KV cache 显存（DCP） |
| 主要算法 | ring / Ulysses / pass-KV 三选一（PyTorch CP 默认 `ALL_GATHER`，即 pass-KV 式），zigzag 负载均衡分块 | prefill 用 full/partial KV 策略（= 路线三/一）；decode 用 KV 分片 + LSE 归并（= 路线四；DCP 的 prefill 也走同一套归并，见 4.2 机制 2） |
| 推荐时机 | 序列 ≥ 8K | KV 复制明显（KV head 少 + TP 大）**且并发把 TP 基线逼到容量/调度上限**（未顶满前纯 TP 最快，见 4.3 决策表与实测）；或超长输入 |
| 成熟度 | 已大规模用于长上下文训练 | DCP 生产主力；PCP 快速成熟（2026 底大部分限制已解除，见 4.1） |

## 附：配套实测的口径

本文 4.2 / 4.3 各处引用的实测数字（标注 `decode-context-parallelism.md` 者）全部出自同一实验，与官方博客等外部数字口径不同，引用时注意区分：

| 项 | 口径 |
|---|---|
| 硬件 / 模型 / 引擎 | 单节点 B300×8（NVLink，无跨节点）；DeepSeek-V3 FP8；vLLM 0.35.0 |
| 对比对象 | TP8 / DCP8（`ag_rs` 默认后端）/ DPA8 三方案，除并行参数外完全同配置（EP8 全开、prefix caching 关闭） |
| DCP 细节 | KV 池 18.28M token（7.92×）；有效 block 64 token |
| 压测方式 | 闭环（`--request-rate inf --max-concurrency c`），回答"c 个并发时的吞吐/延迟"，不回答固定到达率下的 SLO 达标问题 |
| 数据质量 | 每点单次、无噪声测量；差距 <10% 视为持平；高并发点为过载压测（TTFT 常到分钟级），对交互式业务不是可用工作点 |
| 已知未控因素 | DPA 每 rank 独立调度预算（整机为 TP8 的 8 倍），可能抬高其高并发优势 |

与外部数字的关系：官方博客的 3.3× 吞吐（Kimi K2.6 / B200 / agentic trace、prefix caching 开启）与本实验的 +20%~34%（长上下文饱和区、prefix caching 关闭）量级不同属正常——负载、硬件、缓存策略均不同；引用各自结论时应连口径一起引。实验的完整环境、设计、局限与复现步骤见 `decode-context-parallelism.md`。

## 6. 参考文献

### CP 综述与训练侧

- [NVIDIA Megatron Core — Context Parallel Overview](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel)
- [Megatron-LM — context_parallel.md](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/context_parallel.md)
- [Megatron-LM — Parallelism Guide](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/parallelism-guide.md)
- [PyTorch — Introduction to Context Parallel](https://docs.pytorch.org/tutorials/unstable/context_parallel.html)
- [Charles Xu — Trace a Token Through TP + CP + SP + EP + DP + PP in MoE Inference](https://charlesxu.io/tp-cp-sp-ep-dp-pp/)
- [Duo's Tech Blog — Megatron Context Parallel and Load-Balanced Rings](https://duoan.github.io/posts/megatron-context-parallel/)
- [Sequence and context parallelism with Ulysses and Ring attention](https://fusedkernel.com/blog/sequence-context-parallelism)
- [Zhuoli Ouyang — Splitting The Sequence: Megatron-SP And Ring Attention](https://dominator-index.github.io/blog/2026/splitting-the-sequence/)

### vLLM 实现侧

- [vLLM — Context Parallel Deployment（官方文档）](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/)
- [vLLM Blog — Efficient Decode Context Parallelism for Long Context Workloads](https://vllm.ai/blog/2026-08-07-decode-context-parallelism)
- [vLLM Recipes — DeepSeek-V3 / Kimi-K2.5 / Kimi-K2.6（DCP 官方配置示例）](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V3)
- [vLLM PR #34883 — All-to-All communication backend for DCP](https://github.com/vllm-project/vllm/pull/34883)
- [vLLM PR #46145 — DCP for sparse MLA](https://github.com/vllm-project/vllm/pull/46145)
- [vLLM PR #50484 — Kimi-K3 DCP support](https://github.com/vllm-project/vllm/pull/50484)
- [vLLM PR #44573 — DeepSeek-V4 DCP decode support](https://github.com/vllm-project/vllm/pull/44573)
- [vLLM RFC #16037 — Data Parallel Attention and Expert Parallel MoEs](https://github.com/vllm-project/vllm/issues/16037)
- [Eight copies of the same KV cache — attention data parallel explainer](https://aiengineeringfromscratch.com/interviews/gpu-memory-quantization/attention-data-parallel-for-latent-attention)
- [vllm/v1/attention/ops/dcp.py](https://github.com/vllm-project/vllm/blob/a9dcfae9/vllm/v1/attention/ops/dcp.py)
- [vllm-ascend — Context Parallel (CP) 设计文档](https://docs.vllm.ai/projects/ascend/en/main/developer_guide/Design_Documents/context_parallel.html)
- [vLLM DCP and PCP: Decode and Prefill Context Parallelism](https://zhongzhoutan-coder.github.io/frameworks/serving/vllm/vllm-context-parallelism/)
- [vLLM DCP Attention: From Local LSE to Exact Global Output](https://zhongzhoutan-coder.github.io/frameworks/serving/vllm/dcp-attention/)

### 2026-12 核查引用的 PR / RFC（组合支持与 PCP 限制解除的版本落点）

- [vLLM PR #56157 — PCP+DCP 组合（sparse-MLA）](https://github.com/vllm-project/vllm/pull/56157)（v0.30.0）
- [vLLM PR #56881 — DCP prefill 路径（_context_parallel_compute_prefill_context）](https://github.com/vllm-project/vllm/pull/56881)
- [vLLM PR #62029 — FlashInfer DCP prefill](https://github.com/vllm-project/vllm/pull/62029)（v0.33）
- [vLLM PR #52162 — PCP decode 请求分片到各 rank](https://github.com/vllm-project/vllm/pull/52162)（v0.32）
- [vLLM PR #59857 — PCP + prefix caching](https://github.com/vllm-project/vllm/pull/59857)、[PR #62377 — PCP decode CUDA graph](https://github.com/vllm-project/vllm/pull/62377)（v0.33）
- [vLLM PR #59139 — PP×PCP](https://github.com/vllm-project/vllm/pull/59139)（v0.32）、[PR #57075 — PCP+DP/EP/MTP](https://github.com/vllm-project/vllm/pull/57075)（v0.31）
- [vLLM PR #50493 / #53324 — DCP + prefix caching](https://github.com/vllm-project/vllm/pull/50493)、[PR #61464 — spec decode + DCP](https://github.com/vllm-project/vllm/pull/61464)
- [vLLM PR #50611 — NIXL P/D × DCP](https://github.com/vllm-project/vllm/pull/50611)
- [vLLM PR #72386 — 组合 PCP+DCP 的 packed all-to-all（draft）](https://github.com/vllm-project/vllm/pull/72386)
- [vLLM Issue #63208 — MTP draft prefill under PCP（进行中）](https://github.com/vllm-project/vllm/issues/63208)
- [vLLM RFC #21305 — vllm-ascend 移除 GQA 的 DCP](https://github.com/vllm-project/vllm/issues/21305)
- [DeepSpeed PR #6392 — Ulysses head 不均等切分](https://github.com/deepspeedai/DeepSpeed/pull/6392)

### 数学基础（姐妹篇）

- [online-softmax.md](online-softmax.md)
- 起源论文：*Sequence Parallelism: Long Sequence Training from System Perspective*（2021）；Ring Attention、DeepSpeed Ulysses（2023）
