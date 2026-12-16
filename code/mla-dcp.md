# DCP 分片归并的学习笔记（药方篇）

> 文档链的位置：[mha.md](mha.md)（病与基准）→ [mla.md](mla.md)（治法及其副作用：cache 复制 8×）→ **本文**（副作用的并行解法，代码级）→ [../dcp/context-parallel.md](../dcp/context-parallel.md)（产业谱系的完整理论）。
> **本文一律用** [mla_dcp_tp_8rank.py](mla_dcp_tp_8rank.py)（**收官脚本**）的教学维度：B=1、T=256、H=8、d_latent=128——**与 `mla_tp_8rank.py` 完全相同**，两文件可逐行 diff，diff 出来的就是 DCP 的全部增量。
> 配套：[mla_dcp_min.py](mla_dcp_min.py)（最小概念版，单进程 ~60 行，只想懂"怎么避免复制"看它就够了）。
> **建议阅读顺序**：本文 → min（概念）→ 收官脚本（完整验证）。

## 1. 它模拟什么：药方两行

病理（`mla_tp_8rank.py`）：latent 无 head 维，TP8 下每卡被迫整份拷贝——8 卡合计 8 份。药方（DCP）：**latent 按 token 维轮转切成 8 份、谁存谁算，每卡对自己的份算 partial attention + 本地 LSE，一次小通信归并成精确结果**：

```python
my_tokens = torch.arange(rank, T, world)        # 轮转表：token t → rank t mod 8
c_s = x[:, my_tokens] @ W_DKV                    # ★ 药方两行——谁存谁算：只投影、
                                                 #   只存自己名下 1/8 的 latent（全量从未在任何卡上存在）
```

收官脚本模拟的是**完整形态**：外层 TP 骨架（head 切权重、o_proj 出口 head 切、all-reduce 收票）+ 内层 DCP（token 切、partial + LSE 归并）——与 `mla_tp` 逐行 diff，差异全部在第二幕的 attention 内部，这正是 context-parallel.md 4.2"只动 attention 层内部，其余照旧"的代码版。教学省略 rope 通道（mla.md §4.1：归并对"分数由几段相加而来"无感知）。

两个 check（`mla_dcp_tp_8rank.py` 实测，B300 集群 CPU/gloo）：

| check | 验证什么 | 结果 |
|---|---|---|
| 1 | 权重吸收 vs 朴素恢复 K/V（mla.md §4.2 的等价） | 1.4e-5 ✓ |
| 2 | **8 卡 token 分片 + LSE 归并 vs 单卡全量 latent**（本文主角） | 3.7e-6 ✓ |

## 2. 分片的几何：列切，以及为什么 token 维切得

本脚本的切法是**列切**——与 ring/PCP 的行切恰成对偶（context-parallel.md §3.5）：

```
行切（ring/PCP）：每卡算"全部列 × 自己的行块"——完整条带，独立算完，无归并
列切（DCP）：    每卡算"全部行 × 自己的列块"——score 的每行被切成 8 段片段，
                softmax 的分母被切散在 8 卡上 → 必须归并
```

为什么切的是 token 维而不是 latent 维（mla.md §5.3 ④ 的代码对照）：

```
score = q_abs · c_kv    ← 对 latent 维是【收缩点积】：head h 的打分依赖 latent 每一维
                          → latent 维纠缠，硬切 8 份每算一行仍需另外 7 份
        Σ_tokens …       ← 对 token 维是【求和的展开维】：可拆开各算各的（LSE 归并拼回）
                          → token 维独立，切得
```

一个张量、两个维度，一可切一不可切——**DCP 选的就是能切的那个**。另外轮转表是**交错**的（t mod 8）而非连续切：交错保证每卡分到的 token 在序列上均匀散布，因果掩码下的负载天然均衡、不依赖 chunk 调度；真实 DCP 按 16-token block 轮转（部署期固定），与逐 token 轮转同构。

（上面"全部行"里还藏着一个 head 维——收官脚本的 score 是 `[B, H, T, S]`，行 = (head, token) 的组合；head 怎么排、为什么必须"Q 全员算全部 head"，见 §4 的分工网格——那是调试时踩出的第三课。）

## 3. 归并数学：LSE 是什么，以及两课教训

**先把交换的东西说清楚：LSE 不是"softmax 结果"，是 softmax 的分母（取对数）。**

```
softmax 的解剖（本地分片上）：
  score：[3.2, 1.1, 0.05, ...]      ← 本地 token 的分数
  分母：  l = Σ e^{score}            ← ★ LSE = log(l)——"归一化要除的那个和"
  输出：  w = e^{score} / l          ← 这才是 softmax 结果（权重）
```

归并交换的正是**分母**而非权重——看 α 的恒等变形：

$$\alpha_i = e^{L_i - L} = \frac{e^{L_i}}{e^L} = \frac{l_i}{\sum_k l_k}$$

**α_i = 你那段的分母占全局分母的比例。** 本地 `o_i` 是按"只算本地 token 的分母"归一的输出——分母不完整所以单独看是错的；归并时每卡交出自己的分母 `l_i`（log 形式防爆，即 LSE），全局分母 = 各卡分母之和，α 加权 = 把每个"本地视角"按其分母份额校准到全局。

| 量 | 是什么 | 谁参与 |
|---|---|---|
| `o_i`（货） | 按**本地分母**归一的输出——分母不完整，单独看是错的 | 本地 token |
| `L_i`（摘要） | **本地分母的对数**——不是权重不是输出，就是分母本身 | 本地 token |
| `α_i`（归并权重） | 本地分母 ÷ 全局分母——"你那段占 softmax 总质量的份额" | 全部 8 卡的 L_i 共同决定 |

归并之所以可能：softmax 只有一个跨片信息（分母），而它恰好是**可以加起来的标量**。下面两课是这个标量在实现上的坑（本目录调试时真踩过，脚本注释里留了案）：

**① 尺度配对**：本地归一输出 $o_i = \sum e^{s-m_i} c / \text{exp}(L_i - m_i)$——分子用 $e^{s-m}$ 尺度，除数**必须也是** $e^{s-m}$ 的和（即 $\text{exp}(L_i - m_i)$），**不是 exp(L_i)**：$\alpha_i = e^{L_i - L}$ 的重缩放只认 $m$ 之外的那部分。尺度配错，归并整体偏移。

**② LSE 的 LSE**：全局 LSE 不是 $\max_i L_i$，而是

$$L = \max_i L_i + \log \sum_i e^{L_i - \max}$$

**第二项不可省**——漏掉它输出被整体放大 $e^{L'-L}$ 倍，且**误差随分片数增长**（实测：D=2 错 0.6、D=8 错 2.9；D=1 时 max 恰好等于 LSE，所以单进程调试发现不了）。归并必须是**两级的**：先归并 LSE 本身，再拿它加权输出——这正是 context-parallel.md §3.5 第 2 步公式逐字的实现版。而且两次归并**形式相同**：$l = \sum_i l_i$ 两边取 log 即 $L = \log\sum e^{L_i}$——先取 log 再求和、求和方式不变，只是对象从 score 换成了 LSE，公式自然嵌套。

## 4. 分工网格：head × token 的外积（第三课）

**分工的顺序不能错**：token 先切（attention 内部）、head 后切（o_proj 出口才切）。若反过来——每卡只算自己 head × 自己 token 列——all-gather 归并会把**不同 head** 的部分和加到一起（垃圾；实测 max|Δ| = 5.5，且 world=1 时隐形：单卡包揽全部 head，网格错误看不出来——与"两课"同族：**分片维度退化时，跨片错误全部隐形**）。

正确网格及其推论：

```
每卡算【全部 head】× 自己的 token 列   →  归并是"同一 head 跨卡求和" ✓
推论 1：Q 必须全员算全部 head——自己的 token 列要被所有 head 打分，每卡必须有完整 Q
        （真实实现：各卡算自己 hidden 份再 all-gather 拼装——AG Q 那笔通信的来源）
推论 2：head 切分退到出口——归并产物是全部 head 的完整输出，
        o_proj 才取自己 head 份（行切、先乘后加）→ all-reduce 收票
```

## 5. 通信账：交换什么、归谁

收官脚本每层的通信清单（对照 `mla_tp` 的 1 笔，增量 2~3 笔）：

| 通信 | 方向 | 位置 | 传什么 | mla_tp 有吗 |
|---|---|---|---|---|
| `broadcast`(x) | 1 → N | 仅第一层入口（此后由上层归约复制） | 输入 hidden | 有（相同） |
| AG Q（真实） | 各卡份 → 全体 | 每层：Q 拼装 | 完整 Q（§4 推论 1 的产物） | **新增**（mla_tp 各算自己 head 份，无需拼装） |
| `all_gather` ×2 | N → N（各取一份） | 归并：{o_i, L_i} | **摘要**：本地归一输出 + 标量 LSE | **新增**（真实实现是 AG LSE + RS 输出——RS 边归约边散，省一次传输） |
| `all_reduce` | N 融合 → N | 收票：part | o_proj 部分和 | **照旧不变** |

归并的量级：每卡传 `o_i`（本地归一输出）+ LSE 标量，对照"搬全量 latent"只需 **~1/8**——"只回传摘要"不是修辞，是实测数字。

**三种数据、三种归属（"谁用给谁"的完整版，全在这一层里）**：

| 数据 | 消费者 | 归属模式 | 通信 |
|---|---|---|---|
| `c_s`（latent KV） | **1 个**：只有 owner 卡 | 单点存、谁存谁算 | 零通信（从不搬家） |
| `q_abs`（完整 Q） | **8 个**：每卡的 token 列要被全部 head 打分 | 全员拼装 | AG Q |
| `part`（层输出） | **8 个**：下一层每卡都要全量 hidden | 全员复制 | all-reduce |

## 6. 数据流全貌（每张卡）

```
持有：  x 全量（broadcast / 上层归约的产物）
        q_abs 全量【全部 head】（Q 全员算——AG Q 的来源）
        c_s 本地 1/8 latent（★ 与病理版的唯一差别：整份 → 1/8，谁存谁算）
产出：  score_s（全部 head × 本地列）→ o_s + L_i（货与摘要）
        → all_gather → L（LSE 的 LSE）→ α_i → merged（同一 head 跨卡求和）
        → W_UV 上投影（离开 latent 空间）→ 自己 head 份过 Wo_h → part → all-reduce
        → 每卡拿到全部 token 的完整输出（下一层的 x）
```

**每卡对哪些 token/head 干活（MLA+TP vs MLA+DCP 的分工表）**——"只算自己的"仅限 KV 侧：

| 每卡算什么 | MLA+TP | MLA+DCP |
|---|---|---|
| 非 attention 层（TP） | 全部 token | 全部 token（不变） |
| Q | 全部 token、**自己 head 份**（无拼装） | 全部 token、**全部 head**（AG 拼装 ★） |
| attention | 自己 head × 整份 latent | **全部 head × 自己 token 列**（网格外积） |
| latent K/V | 全部 token（8 卡冗余算同一份） | **只算自己名下的 1/8 ★（谁存谁算）** |
| o_proj 出口 | 自己 head 份 | 自己 head 份（不变） |

两笔账各归各位：x 的全量每卡仍然要拿——它服务于 Q 和非 attention 层，且是**瞬时数据**（用完即弃），复制便宜；被切的只有**驻留数据**（cache）。"KV 只算 1/8"可行的依据是逐 token 独立投影（context-parallel.md §3.1）。且**"算 1/8"与"存 1/8"是同一件事的两面**——只算自己的才只写自己的（写入即分片），只存自己的也永远不必算别人的——谁存谁算 = 谁算谁存，闭环无冗余（收官脚本里 `c_s = x[:, my_tokens] @ W_DKV`，卡 0 对 token 1,3,5,7 的 latent 既没算过也没存过）。

三脚本的 cache 三种待遇（同一病灶的三种命运，实测合计）：

| 脚本 | cache 的待遇 | 8 卡合计 | 角色 |
|---|---|---|---|
| `mha_tp_8rank.py` | k_h/v_h 按 head 切 | 1 份 | 免费午餐 |
| `mla_tp_8rank.py` | 每卡整份拷贝 | 8 份 | 病理 |
| **`mla_dcp_tp_8rank.py`** | **按 token 轮转切 1/8、谁存谁算 + LSE 归并** | **1 份** | **药方** |

## 7. 教学偷懒 vs 真实 DCP

| 本目录脚本 | 真实 vLLM DCP |
|---|---|
| 逐 token 轮转（t mod 8） | 16-token block 轮转（部署期固定 + 虚拟 block 表对调度器透明） |
| 省略 rope 通道（mla.md §4.1：归并对分数分段无感知） | rope 通道同样按 token 分片、两段 score |
| Q 直接全量投影（同 seed 各卡同值） | 各卡算自己 hidden 份再 AG 拼装（AG Q 那笔通信） |
| 归并用 all_gather ×2（教学清晰） | AG LSE + RS 输出（边归约边散，省一次传输；ag_rs 后端） |
| 有考官段（rank 0 算全量 ref） | 不存在——没有一张卡见过全量 |
| 单步 forward（prefill 形态） | prefill 按 chunk 同机制推进；decode Q=1 行同机制 |

## 8. 一句话总结

**DCP 的药方两行 = 把"每卡整份 latent"改成"谁存谁算的 1/8 token 轮转分片"；代价 = 本地 online softmax + 每层 2~3 笔 KB 级小通信（AG Q、归并摘要）；分工网格是 head × token 的外积——token 先切、head 后切——数学严格等价（1e-6 级），cache 从 8 份收回 1 份。**

## 9. 参考文献

- [../dcp/context-parallel.md](../dcp/context-parallel.md) §3.5——归并公式的产业版（本文是它的实现）
- [../dcp/context-parallel.md](../dcp/context-parallel.md) §4.2——真实 DCP 的完整机制（轮转表/列并行/ag_rs 后端）
- [mla.md](mla.md) §4.2/§5.3——吸收的等价性、切不动/切得动的几何
- [../dcp/online-softmax.md](../dcp/online-softmax.md) §3.4——LSE 结合律（块间 → 卡间的数学许可）
- 配套代码：[mla_dcp_tp_8rank.py](mla_dcp_tp_8rank.py)（收官脚本：完整形态）、[mla_dcp_min.py](mla_dcp_min.py)（最小概念版）
