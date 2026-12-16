# MLA（Multi-head Latent Attention）学习笔记

> **前置篇**：[mha.md](mha.md)——MHA 的原理、cache 结构与 TP 免费午餐。本文是"治病的方案"篇：MHA cache 随 head 膨胀（真实量级单请求 ~500 GB），本文讲压缩谱系的终点方案。
> **本文一律用我们自己的代码** [mla_tp_8rank.py](mla_tp_8rank.py) 的教学维度讲机制：d_model=256、H=8（head）、d_latent=128、d_nope=d_v=32——你在调试器里看到的形状与本文的数字一一对应。真实模型的量级只在个别括注中出现。
> 并行的下半篇（为什么 MLA 逼出 DCP/DPA）见 [../dcp/context-parallel.md](../dcp/context-parallel.md)；本文只点到为止。
> 配套验证代码：[mla_dcp_tp_8rank.py](mla_dcp_tp_8rank.py)（吸收等价 + token 分片归并 + TP 骨架——收官脚本，代码 + 集群验证）。

## 1. 出发点：MHA 的病，与两条不够好的老路

病在 [mha.md](mha.md) §3-4 已立（cache 按 head 组织、随 head 数线性膨胀且互不共享；真实量级单请求 ~500 GB）。治法方向明确：**让多个 head 共享同一份 KV**。已有的两条路（完整对照表见 mha.md §6）：

- **MQA**：全部 head 共享 1 份（教学账 64 维，缩 8×）——质量明显掉，所有 head 被迫看同一种"记忆"；
- **GQA**：分组共享（折中）——质量略掉、仍有浪费。

两条路的共同局限一句话：**在"K/V 成品"上共享——一份要么整个给一个 head、要么整个共享，全有或全无**。MLA 的洞察是：**共享可以更聪明——在"生成 K/V"的路上共享，而不是在成品上共享**（见下节）。

## 2. 核心思想：存瓶颈，不存结果

K 和 V 都是同一个 hidden 经过线性投影得到的——而线性投影天然可以做**低秩分解**：

```
MHA：    hidden(256) ──W_K──▶ K（8 head × 32 维 = 256 维）   ← 存这个，512 维里的一半
         hidden(256) ──W_V──▶ V（8 head × 32 维 = 256 维）   ← 存这个，另一半

MLA：    hidden(256) ──W_DKV──▶ c_KV（128 维 latent）    ← 只存这个！（K+V 共 512 维被压成 128）
                                │
             需要的时候：        ├──W_UK──▶ 恢复出 8 head 的 K（256 维）
                                └──W_UV──▶ 恢复出 8 head 的 V（256 维）
```

直觉：**W_K ≈ W_UK · W_DKV（秩 128 的因式分解）**。MHA 直接算出大矩阵 K 存起来；MLA 把这个大投影拆成"压 → 存 → 恢复"三步，只持久化中间的瓶颈。8 个 head 的 K/V 全部从这同一个 128 维 latent 恢复——**head 之间的差异从哪里来？从各自不同的 W_UK/W_UV 列块来**。每个 head 看到的还是"自己的" K 和 V（质量不掉），但**原料是共享的一份**（cache 只有 1 份）。

一句话：**MQA/GQA 共享的是成品，MLA 共享的是原料；成品只能全有或全无，原料可以按 head 各取所需地重塑。**

代码对照（`mla_tp_8rank.py` 第二幕）：

```python
c_kv = x @ W_DKV          # [B,T,128] ★ 唯一持久化的东西（K+V 共用一个源头，无 head 维）
                           # 对照 MHA 版：k_h/v_h 各自按 head 产出、每卡只存自己 head 的份
W_UK / W_UV               # "恢复"用的上投影——但推理时被吸收（见 4.2），循环里从未调用它们恢复
```

注意 `c_kv` 里 K 和 V **不是拼接关系而是共享源头**：`W_UK` 从中抽出 K 的内容、`W_UV` 抽出 V 的内容——一份原文（latent），两个视图。

## 3. 数字账

每 token 每层的 cache（教学形状，fp32，与代码打印同口径）：

| 方案 | 缓存内容 | 尺寸 |
|---|---|---|
| MHA | 8 head × (K 32 维 + V 32 维) | **512 维 = 2 KB** |
| GQA（4 组） | 4 × (K+V 32 维) | 256 维 = 1 KB |
| MQA | 1 × (K+V 32 维) | 64 维 = 0.25 KB |
| **MLA** | **latent 128 维**（共享，无 head 维） | **128 维 = 0.5 KB** |

教学账：MLA 是 MHA 的 **1/4**、比 GQA-4 小一半，同时保留全部 8 个独立 head 的 Q——比 MQA 大一倍，**但一个 head 都不少**（MQA 的 0.25 KB 是拿掉 7 个 head 换的）。

**为什么教学只有 4×，真实模型能到 ~55×**——压缩比的公式：

$$\text{压缩比} = \frac{H \times (d_K + d_V)}{d_{latent}}$$

| | 教学形状 | 真实模型（V3） |
|---|---|---|
| 分子（head 的膨胀） | 8 × 32 × 2 = 512 维 = 2 KB | 128 × 128 × 2 = 32,768 维 ≈ 64 KB（**×64**）|
| 分母（latent 的膨胀） | 128 维 = 0.5 KB | 512 + 64 = 576 维 ≈ 1.15 KB（仅 **×4**）|
| 压缩比 | **4×** | **~55×** |

关键：**head 数/维度放大 64 倍，latent 只需放大 4 倍**——latent 服务全体 head，head 涨它不必跟着涨（128 个 head 共享一份 576 维原料，每 head 摊到的原料成本反而降到 ~4.5 维）。head 越多、模型越大，MLA 越划算——这正是"共享原料"的杠杆。换算到整请求：128K 上下文 × 61 层，MHA 要 ~500 GB（放不下的量级），MLA 只要 ~9.2 GB——长上下文服务能成立靠的就是这个数。

**和 §5.2 的 8× 复制放在一起才是完整的账**：

```
教学形状：压缩 4×  <  复制 8×  →  TP8 下 MLA 反而比 MHA 更占显存（净亏 2×）
真实模型：压缩 55×  ≫  复制 8×  →  净剩 ~7×（所以 V3 敢用 MLA）
```

两行的共同点：相对"理想的一份"仍复制 8×——`mla_tp_8rank.py` 病灶打印里"这正是 DCP 要收回的"说的就是它。

## 4. 关键技术细节与完整计算流

### 4.1 RoPE 解耦：为什么 cache 是 latent + 一条小通道

位置编码 RoPE 是**逐位置旋转**的：位置 $p$ 的 key 要先旋转一个位置相关的角度再参与点积。这跟"压缩-恢复"的顺序**不交换**：

```
想放进 latent：  rope(K) =? W_UK · f(c_KV)        ✗ 不成立
原因：① 旋转角度随位置 p 变化，latent 是"一份共享"，容不下逐位置的变化；
     ② 旋转作用在 head 维上，latent 里根本没有 head 维——旋转矩阵穿不过 W_UK
（一句话：不是"怕丢位置信息"的精度保守，是【装不进】latent 的数学不相容——
 对照 nope 部分反而敢有损压缩，对可压的放手压、对不可压的原样保留）
```

MLA 的处理干脆：**位置相关的部分单独走一条不压缩的小通道**——每 token 额外存一个 RoPE key（所有 head 共享），其余（大头）进 latent。attention 的 score 也相应分两段：$q_{nope} \cdot k_{nope} + q_{rope} \cdot k_{rope}$。**本目录代码统一省略这条通道**（`mla_tp_8rank.py` 与收官脚本 `mla_dcp_tp_8rank.py` 都只有 nope 部分）：核心机制更清晰，且省略不改变任何论点——rope 通道同样无 head 维、同样被 8 卡复制（"cache 不可切"不受影响）；对归并也无影响：rope 项只是 score 的一段加法，归并数学对"分数由几段相加而来"无感知（各段分数同属一个 softmax 的分母）。

### 4.2 权重吸收：decode 时连 K/V 都不用真恢复

**先立一个关键事实：还原出来的 K/V 与 MHA 的分毫不差**——`W_UK`/`W_UV` 从 latent 恢复的 K、V 都是每 head 独立、拼接后与 MHA 同宽的成品（教学形状：各 8×32 = 256 维，与 `mha_tp_8rank.py` 里的 K/V 同形同宽）。**MLA 压缩的是"仓库"（存档 512 维），不是"车间"（每 head 消费的 K/V 还是原样）**——车间没缩，所以 head 数不减、质量不掉；对照 MQA 把车间也缩了（全部 head 共用一份 K），所以掉质量。端点不变，是压缩不伤质量的形状保证。

既然还原等价，为什么推理时**从不还原**？K 和 V 各有一个用途，吸收把两个用途都改写到 latent 上，还原从计算流里彻底消失：

```
K 的用途（与 Q 点积）——改写为"Q 变换到 latent 视角"：
  朴素：  K = c_KV·W_UK（还原）→ score = q·K          ← K materialize 了
  吸收：  score = (q·W_UK)·c_KV                         ← 结合律，K 从未出现
          （还原被"移"到 Q 侧：对 1 行 Q 做一次变换）

V 的用途（被加权求和）——改写为"先在 latent 求和，最后投影一次"：
  朴素：  V = c_KV·W_UV（还原）→ out = Σ p_i·V_i        ← T 个 token 各还原一次
  吸收：  out = (Σ p_i·c_KV_i)·W_UV                     ← W_UV 线性，可穿过求和
          （还原从"每 token 一次"变成"输出一次"）
```

V 这条尤其划算：朴素路径要为 **T 个 token 各还原一份 V**，且还原方向是**升维**（教学形状 128 → 256）；吸收路径把整批求和先在 latent 上做完（一次矩阵乘），最后只做**一次** `@ W_UV`。线性算子可穿过求和——这是"先算后还原"合法性的来源。

效果：decode 的 attention 是**直接对 128 维 latent 算的**——不恢复 8 head 的 K/V，既省算力也省带宽（每步扫的 cache 天然就是最小的那份）。`mla_dcp_tp_8rank.py` 的 check 1 在集群上验证了这条等价性（max|Δ| ≈ 1e-5）。

完整的层级账：

| 层 | MHA | MLA |
|---|---|---|
| 存档（cache） | 每 head 存一份 K/V | **一份 latent（唯一压缩点）** |
| 还原（若做） | —（不需要） | latent → 各 head 的 K/V，升维、每 token 两次 |
| 消费（每 head） | 自己 head 的 K/V | 同形同宽的 K/V——**虚拟存在，推理从不展开** |

一句话：**原料压缩存档、车间按需虚拟、端点原样——"可以还原"是等价性的保证，"从不还原"是效率的来源。**

### 4.3 完整计算流（一次 prefill 步）

`mla_tp_8rank.py` 第二幕的循环体（每 head 一圈，教学维度、省略 rope 通道）：

```python
c_kv  = x @ W_DKV                                        # latent [B,T,128]，★病灶：TP8 下每卡整份拷贝
q_h   = (x @ W_Q[:, cols]).view(B,T,1,32)                # head h 的 Q（列切，同 MHA 版）
q_abs = torch.einsum("btd,ld->btl", q_h[...,0,:], W_UK[:, cols])   # 吸收：32 维 head 视角 → 128 维 latent 视角
score = torch.einsum("btl,bsl->bts", q_abs, c_kv)        # 直接对 latent 打分 [B,256,256]
o_lat = score.softmax(-1) @ c_kv                         # latent 空间求和 [B,T,128]
o_h   = o_lat @ W_UV[:, h*32:(h+1)*32]                   # 上投影 V（唯一一次"还原"，且在求和之后）
part  = part + o_h @ Wo_h                                # 累加进本卡的一票，交给 all-reduce
```

decode 步只有两处不同：`q_h` 只剩 1 行（`[B,1,1,32]`）、`c_kv` 是从 cache 读出的历史（不再当场投影）——机制与上表完全相同。

### 4.4 TP8 下的每卡走读（把零件串成管线）

前三个小节给了零件（吸收的数学、RoPE 解耦、代码）；这里以**一张卡**的视角把一次 forward 串成一条线——七步、三个空间：

| # | 步骤 | 代码行（mla_tp_8rank.py） | 空间 |
|---|---|---|---|
| 1 | 拿到全量 x（广播/上层归约） | `x` | hidden(256) |
| 2 | 只算自己 head 的 Q（head 切在 MLA 下完好） | `q_h = x @ W_Q[:, cols]` | head(32) |
| 3 | 吸收：Q 换算到 latent 视角 | `q_abs = einsum(q_h, W_UK[:, cols])` | **→ latent(128)** |
| 4 | alignment：对【本卡的整份 latent】打分（★病灶就在这行拿到的整份上） | `score = einsum(q_abs, c_kv)` | latent |
| 5 | **加权 latent**（不是加权 V——见下段） | `o_lat = softmax(score) @ c_kv` | latent |
| 6 | 上投影出 latent：加权和变回 head 输出 | `o_h = o_lat @ W_UV[:, h…]` | **→ head(32)** |
| 7 | 过自己 head 的 W_O 行块（先乘后加），all-reduce 收票 | `part += o_h @ Wo_h`；`all_reduce` | → hidden(256) |

第 5 步是初学者最常带进来的惯性（"attention 就是加权 V"）——**在 MHA 里对，在 MLA 里词要换**：V 在计算流中从未出现，被加权的是原料 latent，随后经 W_UV 一次性上投影（线性穿过求和，§4.2 的 V 改写）。两端与 MHA 完全相同（第 2 步的 head 切分、第 7 步的收票），**变的只有中间第 3~6 步搬进了 latent 空间**——外加第 4 步拿到的 cache 是整份拷贝（免费午餐丢的那一格，§5.2/§5.3）。

调试器里看形状即可自检位置：256=hidden 空间、128=latent 空间、32=单 head 空间——
全程**看不到 256 维的 K 或 V**，它们只存在于公式里。

## 5. 代价与副作用

天下没有免费的注意力。按轻重排：先四条不伤结构的轻量代价，再讲伤到 TP 根基的结构副作用，最后给 TP8 下的完整解剖。

### 5.1 轻量代价（不伤结构）

- **训练算力**：多两级投影（下投影 + 上投影），训练时每层多出可观的 GEMM；
- **量化更麻烦**：latent 被所有 head 共享，量化误差会被全部 head 同时放大，per-head 量化那种技巧用不上；
- **kernel 变形**：attention kernel 要按"latent 打分 + 两段 score"重写（FlashMLA 等），不能直接复用标准 FlashAttention kernel；
- **Q 侧同理压缩**：真实模型（V3）的 Q 也走 latent 压缩（另一组 W_DQ/W_UQ）——本文为清晰略去这层，原理与 KV 侧完全相同。

### 5.2 结构副作用：等效 1 个 KV head，丢掉了 TP 的免费午餐

免费午餐的完整机制见 [mha.md](mha.md) §5；这里只算丢掉它的账。KV head 越少，一个 KV head 就要被越多卡共享，只能复制——**复制倍数 = tp ÷ KV head 数**：

| 方案 | KV head 数 | TP8 下 cache 总量（相对一份） |
|---|---|---|
| MHA | 8 | 1（÷8 分摊，零复制）|
| GQA（4 组） | 4 | 2 |
| GQA（2 组） | 2 | 4 |
| **MLA** | **1** | **8** ← 病根 |

MLA 把 KV head 压到 1，复制就顶满 TP 度：**8 张卡只剩 1 张卡的 KV 容量**。这笔债引出了整个"上下文并行"的故事（DCP 切 token 维 / DPA 切请求维），**见姐妹篇 [context-parallel.md](../dcp/context-parallel.md)，本文不展开**；压缩与复制的净账见 §3 末尾。代码版的三种待遇：`mha_tp_8rank.py`（k_h/v_h 按 head 切，合计 1 份）→ `mla_tp_8rank.py`（病灶两行：`c_kv = x @ W_DKV` 每卡整份拷贝，合计 8 份）→ `mla_dcp_tp_8rank.py`（`c_s` 谁存谁算 + LSE 归并，合计 1 份）。

### 5.3 TP8 解剖清单：排除所有嫌疑后，病只剩一项（与 `mla_tp_8rank.py` 注释同源）

**① 逐项对照（MHA+TP vs MLA+TP）**

| | MHA+TP | MLA+TP |
|---|---|---|
| 输入/输出 | x 进、hidden 出 | **不变** |
| 每层通信 | 1 次 all-reduce | **不变**（没省也没加——"冗余计算换零通信"省的是假想广播方案的通信，不是 MHA 的：MHA 本来就不为 K/V 花通信） |
| 每卡算力 | 自己 head 的 K+V 投影（64 维输出） | 整份 latent 投影（128 维）≈2×——小投影，零头 |
| attention 车间 | head 空间 | latent 空间（吸收，进出各一次变换）——等价不变 |
| cache | 每卡 head 份、合计一份 | **每卡整份、合计八份 ★ 唯一的病** |

**② 权重分片清单——"下行复制、上行切"**：`W_Q`/`W_UK`/`W_UV` 按 head 切列（★上投影也照切——判断标准只有一条：**权重一侧的维度是否按 head 组织**，W_UK 的输出维和 W_Q 一样按 head 分块）、`W_O` 切行；唯一复制的是 `W_DKV`（输出为 latent 维，无 head 归属）。权重侧的免费午餐几乎完好（四个大头全切），坏的只有 cache 一格。

**③ c_kv 的冗余计算——recompute vs communicate**：8 卡各自算同一份 latent 而非"1 卡算好再 broadcast"——W_DKV 是全模型最小的投影之一（冗余 7 份是零头），且 8 份 GEMM 并行跑完，快于"1 份 + 广播同步点"。同族原则：activation 重计算、DCP 的"谁存谁算"——**能便宜重算的数据，不值得通信**。注意：冗余的是计算（算完即弃），浪费的根源是存储（落进 cache 的 8 份）。

**④ latent 为什么硬切也没用**：`score = q_abs · c_kv` 是对**全部 128 维**的收缩点积——head h 的打分依赖 latent 的每一维；硬把 latent 切 8 份，每算一行仍需另外 7 份（只能归拢 = 复制）。对照 token 维：score 对 token 是**求和的展开维**，可拆开各算各的（`mla_dcp_tp_8rank.py` 的 `c_s` + LSE 归并）——**latent 维纠缠（收缩维，切不得）、token 维独立（展开维，切得）——DCP 选的就是能切的那个**。

## 6. 一句话总结

**MLA = 把"每 head 一份 K/V"改成"全体 head 共享一份 latent"——在投影的路上共享（低秩分解），而不是在成品上共享（MQA/GQA）——cache 缩小（教学 4×、真实模型 55×）而 head 数不掉；代价是训练算力、等效单 KV head 的并行结构，以及"必须配专用 kernel"的工程债。**

## 7. 参考文献

- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)——MLA 的出处（§2.1 节，真实维度与消融在论文里）
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)——真实形状（latent 512 + rope 64、61 层）
- [FlashMLA](https://github.com/deepseek-ai/FlashMLA)——权重吸收的工程实现
- 配套：[mla_tp_8rank.py](mla_tp_8rank.py)（本文的教学载体）、[mla_dcp_tp_8rank.py](mla_dcp_tp_8rank.py)（收官脚本：吸收等价 + 分片归并 + TP 骨架）、[../dcp/context-parallel.md](../dcp/context-parallel.md)（并行下半篇）、[../dcp/decode-context-parallelism.md](../dcp/decode-context-parallelism.md)（B300×8 实测，其 KV 池 7.92× 正是本文 §5.2 的 8× 复制被 DCP 收回后的结果）
