# MHA（Multi-head Attention，标准多头注意力）学习笔记

> MHA 是一切变体（MQA/GQA/MLA）的**基准原点**——后面的压缩方案都是在治它的病，所以先把它的原理和账目讲清楚。
> **本文一律用我们自己的代码** [mha_tp_8rank.py](mha_tp_8rank.py) 的教学维度：d_model=256、H=8（head）、d_head=32——与调试器里看到的形状一一对应。
> 姐妹篇：[mla.md](mla.md)（治 MHA cache 之病的第一方案）、[../dcp/context-parallel.md](../dcp/context-parallel.md)（病在 TP 下的下半篇）。
> 数学基础（softmax 为何能分块）见 [../dcp/online-softmax.md](../dcp/online-softmax.md)。

## 1. MHA 是什么：H 份互不通气的单头注意力

先看单头：一次 attention 就是"打分 → 归一 → 加权混合"三步（[online-softmax.md](../dcp/online-softmax.md) §1 的四步，省略掩码）：

```
单头 attention，三步、三个名字（紧凑合写见下一行）：
  score = q · Kᵀ / √d      ← ① 打分：T×T 的原始分数（logits，未归一）
  w     = softmax(score)   ← ② 归一：每行变成总和为 1 的权重
  att   = w · V            ← ③ 加权混合：输出——每个 token 的新表示
                            #   = 全部 token 的 V 按相关度加权混合
  （紧凑写法：att = softmax(q·Kᵀ/√d) · V——注意结果叫 att 不叫 score，
    score 只是①的名字；代码里三个变量各管一步：mha_tp 的 score→softmax→att_h）
```

**多头 = 把这一套做 H 遍，每遍用自己的投影、看自己的子空间**：

```
x [256]
  ├─ head 0 的 W_Q/W_K/W_V → 自己的 q,k,v [32] → 自己的 attention → o_0 [32]
  ├─ head 1 的 …                                              → o_1 [32]
  ├─ …（共 8 份，互不知道彼此的存在）
  └─ 拼接 o_0..o_7 [256] ──W_O──▶ 新 hidden [256]
```

代码对照（`mha_tp_8rank.py` 参考段，head 摆进 batch 维一次算完 8 份）：

```python
q, k, v = qkv.split(H * d_head, -1)               # 每份 [B,T,8×32]——Q/K/V 三段
q = q.view(B, T, H, d_head).transpose(1, 2)       # [B, 8, T, 32]——head 维挂上，8 份并排
att = (q @ k.transpose(-1, -2) / d_head**0.5).softmax(-1) @ v   # 8 份独立地算
att = att.transpose(1, 2).reshape(B, T, H * d_head)             # 拼接（免费摆位）
ref = att @ W_O                                    # 混合成新 hidden
```

## 2. 为什么要多个 head

一个 head 只能看到一种"相关"——它的 W_Q/W_K 投影把 token 压到一个 32 维子空间里，**只在这个子空间里比较相似性**。但"相关"有很多种：语法相关、指代相关、主题相关……单头被迫用一种视角应对所有问题。

多头给模型 **H 个不同的子空间**：head 0 的投影学"找主语"、head 1 学"找修饰语"……最后 `W_O` 把 8 份意见加权揉成一句话。**多头的表达力 = 多视角 + 混合**，这是 Transformer 效果的核心来源之一。

一个精确的事实（后面所有并行都靠它）：**head 之间唯一的交互发生在 W_O**——attention 内部 softmax 从不跨 head（每份独立算完），拼接只是摆位。所以：

- 按说"head 0 的 K 和 head 1 的 K 毫无关系"——是的，它们是**不同的向量**（不同 W_K 的产物），只是维度结构一样；
- 这个"唯一整合点在 W_O"的性质，正是 TP 能按 head 切卡的数学许可（§5）。

## 3. 数字账（教学形状）

```
每 token 每层：
  Q：8 head × 32 维 = 256 维        （用完即弃，不进 cache）
  K：8 head × 32 维 = 256 维        ★ 进 cache
  V：8 head × 32 维 = 256 维        ★ 进 cache
  cache = K + V = 512 维 = 2 KB（fp32，与 mha_tp 的 [cache] 打印同口径）

投影参数（W_QKV 合并矩阵）：256 × 768；W_O：256 × 256
attention 计算量：score 是 [8, T, T] —— O(H·T²)，全模型 attention 量就长在这里
```

注意 cache 与 head 数的关系：**cache 随 H 线性膨胀**（每 head 各存一份 K/V，head 之间无共享）——这条直线的斜率就是后来 MQA/GQA/MLA 要治的病（[mla.md](mla.md) §1 的出发点）。

## 4. KV cache：MHA 的结构决定了它的待遇

cache 里存的是"每个 head 各自的 K 和 V"——**按 head 组织、带 head 归属**：

```
K [B, T, 8, 32]：第 0..31 维属于 head 0、32..63 属于 head 1……（W_K 的输出天然按 head 分块）
```

这个"带归属"的结构带来一个决定性后果（TP 的免费午餐，§5），也带来决定性代价（cache 随 H 膨胀）。两种命运都在这个结构里写好了。

## 5. MHA × TP：免费午餐（本笔记最重要的半节）

### 5.1 权重为什么能分：独立维的兑现

因果链（最容易倒置的一处）：不是"因为各卡独立计算 → 所以权重能分"，而是

```
数学许可（head 间独立：softmax 不跨 head + concat·W_O == Σ a_h·W_O^(h)）
  → 权重敢分（按 head 切列/切行）
    → 切完才是"各卡独立计算"（既是许可的兑现，也是分片后的形态）
```

源头是数学事实，不是计算安排。且"权重可分解"**不止 attention**——整个模型按"**列并行 + 行并行配对**"的同一公式分：

| 层 | 列并行（输出维独立 → 切列） | 行并行（输入维独立 → 切行） | 每层通信 |
|---|---|---|---|
| attention | W_QKV（按 head 切列） | W_O（按 head 切行） | 1 次 all-reduce |
| MLP | W_up / W_gate（按中间维切列） | W_down（切行） | 1 次 all-reduce |
| LayerNorm | —（逐 token 独立，参数仅几个标量） | 复制（太小，不值得分） | 0 |

MLP 与 attention 完全同构（升维列切、降维行切、部分和可加）——**"列切 + 行切 + 一次归约"就是 TP 的通用公式**，attention 只是它的一个实例；每层恰有两对配对，这也是 5.3 通信账"每层 2 次 all-reduce"的来源。

自检法（读任何 TP 实现都能用）：看到一个权重，问"**它的哪个维度天然独立**"——输出按 head/中间维分块 → 切列；输入按 head 分块 → 切行；只有 token 维独立 → 复制。申请到独立维的切走分掉，申请不到的（LayerNorm 太小、MLA 的 W_DKV 输出是纠缠的联合维）复制了事——后者正是免费午餐丢掉的那一格（[mla.md](mla.md) §5.2）。

### 5.2 attention 实例：三样东西同时被切

TP 按 head 切卡时（`mha_tp_8rank.py` 全文演示，实测 max|Δ| ≈ 4e-7），head 维同时切三样：

```
权重：W_QKV 列切、W_O 行切          ← 5.1 公式的实例
算力：每卡只算自己 head 的 attention  ← softmax 不跨 head → 卡内完整，无需对齐
cache：每卡只持久化自己 head 的 K/V  ← 8 卡合计恰好一份、零复制 ★（免费午餐的独有部分）
```

一层的完整数据流（每张卡）：

```
持有：x 全量（8 份复制，上一层 all-reduce 的产物）
      Wqkv_h / Wo_h 各 1/8；k_h / v_h 自己 head 的份
产出：part（先乘后加的部分和）→ all-reduce → 完整 Attention(x)，每卡一份
```

一个值得点破的对称性："**都拿到全量输入**"和"**经 all-reduce 统一**"是同一枚硬币的两面——输出能一次求和就统一，正因为大家的输入相同（同题各做一部分，答案才能直接相加）；输入敢全量复制，因为输出反正要 all-reduce（复制的成本被通信顺路覆盖）。**TP 的设计就是让两端互相成全，中间的独立计算才得以零通信。**

### 5.3 通信账：脚本 vs 真实系统

本脚本只建了 attention block，每步恰好 1 次集合通信；真实 vLLM TP8 每 decode 步的完整清单：

| 通信 | 频率 | 备注 |
|---|---|---|
| attention 出口 all-reduce | 每层 1 次 | **就是脚本里的这次**（o_proj 部分和） |
| **MLP 出口 all-reduce** | 每层再加 1 次 | 脚本未模拟——MLP 的 down_proj 同样行并行，也要归约（5.1 表的第二对配对） |
| MoE 的 all-to-all | 每个 MoE 层 | EP8 下 token 按专家路由派发/回收 |
| embedding / 采样 | 少量 | 层外 |

即**每个 Transformer 层 ≈ 2 次 all-reduce**，61 层每步 ≈ 120+ 次——这就是 **TP 自己的税**：decode 每步只算 1 行，这百余次同步的延迟占比却不变（"低 batch decode 下通信难掩盖"的机制来源）。且它与 DCP 的归并税是**叠加**关系：DCP 只动 attention 内部（LSE 归并加 61×2~3 次），o_proj 之后的 all-reduce 照旧要付——实测 DCP 每步 +2~4 ms 叠在 TP 基础税之上，不是替代。

### 5.4 免费的根源

MHA 的 cache 天生按 head 分块（§4），而"每个 head 只被一张卡需要"——归属清晰，切一刀就干净。后来的一切变体（GQA 复制 2×、MLA 复制 8×）都是**把这份归属弄丢**的代价——[mla.md](mla.md) §5.2 的谱系表就是从这行"零复制"开始的退化史。

## 6. MHA 的病与后续（衔接姐妹篇）

MHA 的结构没有任何"错"，它的病只有一个：**cache 随 head 数线性膨胀，且 head 之间完全不共享**。head 越多（模型越强）cache 越大——表达力与显存需求绑在同一根线上：

| 方案 | 对 MHA 的改动 | cache（教学账） | 代价 |
|---|---|---|---|
| **MHA** | 基准 | 512 维 = 2 KB | 放不下（真实形状 ×64） |
| MQA | 全部 head 共享 1 份 K/V（成品共享） | 64 维 | 质量掉 |
| GQA | 分组共享（成品共享，折中） | 256 维（4 组） | 质量略掉 |
| **MLA** | K/V 压成 latent（原料共享） | 128 维 | 结构副作用：等效 1 个 KV head，TP 复制 8× |

注意这条谱系的两条路线：**MQA/GQA 在成品上共享**（全有或全无），**MLA 在投影的路上共享**（原料可重塑、head 不掉）——展开见 [mla.md](mla.md) §2。

## 7. 一句话总结

**MHA = H 份互不通气的单头注意力 + 出口一次混合（W_O）——多视角带来表达力；cache 按 head 组织带来 TP 的零复制免费午餐；代价是 cache 随 head 数线性膨胀，这份膨胀催生了 MQA/GQA/MLA 整条压缩谱系。**

## 8. 参考文献

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)——MHA 的出处（Multi-Head Attention 一节）
- [../dcp/online-softmax.md](../dcp/online-softmax.md)——单头 attention 的数学（分块/softmax 逐行）
- [mla.md](mla.md)——压缩谱系的终点方案（对照本文 §6 表）
- 配套代码：[mha_tp_8rank.py](mha_tp_8rank.py)（本文的教学载体，含 CPU/GPU 两版）、[mha_tp_8rank_gpu.py](mha_tp_8rank_gpu.py)
