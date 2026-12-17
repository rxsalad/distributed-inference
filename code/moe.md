# MoE（Mixture of Experts，专家混合）学习笔记

> 目标：用最小的可运行代码 + 8 张 B300，把 MoE 的**前向、反向、专家并行**各走一遍——每一步都有可对照的数字（考官范式与本目录其余脚本一致）。
> **本文以** [layer_tp_ep_8rank.py](layer_tp_ep_8rank.py)（**完整一层**：TP attention → all-reduce 入场券 → EP MoE，8 rank CPU/gloo）**为主载体**——它把 `mha_tp` 的出口和 `moe_ep` 的入口首尾相接，从数据流上回答"MoE 层在真实部署里的位置"。
> **教学维度**：`layer_tp_ep`（本文锚点）N=16 专家、top-2、D=32；`moe_min`（§2 概念版）N=8 专家——两套各自内部自洽，数字不跨脚本对比。**真实模型的量级只在 §7 参考文献一处出现。**
> 配套：[moe_min.py](moe_min.py)（前向概念，单进程）、[moe_fwd_bwd.py](moe_fwd_bwd.py)（反向对账 + aux 训练，单进程）、[layer_tp_ep_8rank.py](layer_tp_ep_8rank.py)（**完整一层，本文主载体**）。

## 1. MoE 解决什么：参数与算力解耦

想让模型"大"（参数多）但不想让每个 token 的计算跟着大。办法：把 FFN 换成 **N 个并列的"专家"**，每个 token 只激活其中 **top-k** 个：

```
参数：N 份专家全在显存（放得下就行）
算力：每个 token 只走 k 条路（k/N 的计算量）
两根线解耦了——模型变大，每 token 成本不变
```

教学账（`layer_tp_ep` 的 16 专家 top-2）：参数 `(D×H_f + H_f×D) × N = 4096 × 16 = 65,536` 个全在；算力 = **等参数 dense 的 2/16 = 12.5%**。注意对照基准：拿"单个 dense FFN"比会得出 200% 的荒谬结论——**基准选错，结论全反**。

## 2. 前向五步（`moe_min.py`，单进程概念版）

```
① router：每个 token 给 N 个专家打分（softmax 成概率）——"该找谁"
② top-k：只留最高 k 个，其余概率清零 ←★ 稀疏性的全部来源
③ dispatch：按专家分组 token（负载在这一步显形）
④ expert：每个专家只对自己名下的 token 跑 FFN（0 个 token = 完全不计算）
⑤ combine：y_t = Σ_e p_{t,e} · o_e[t]（router 概率加权混合 k 位专家的意见）
```

**五步的六个易混点**（逐条都踩过或问过，代码注释里各在其位）：

1. **`W_r` 是一份，不是 N 份**——输出 N 列只是打分表（对照 `W_QKV`：输出按 head 分列 ≠ 每 head 一份权重）；真正的专家权重是 `W1/W2`，每份与 dense FFN 同构（**多份、少走**，不是"小矩阵"）；
2. **gate 的两步**：`x@W_r` 出 logits，softmax 才出概率——`dim=-1` 是独立性的声明：token 之间零交互（EP 里 router 零通信的地基）；`/√D` 初始化守的是"softmax 不饱和"（不除则分数 std ×√D → one-hot，top-k 与 aux 全失去意义）；
3. **`topk_p/topk_i` = 信多少 + 去哪**——softmax 单调，选在概率上或分数上结果相同；但梯度经 softmax 传给**所有**专家（aux 的前提）；
4. **mask 是加权系数表，不是计算开关**——"只算选中的"靠 ④ 的循环结构（`if len(sel)==0: continue`）；dense 变体（训练常用）反过来：全算 + mask 清零加权；
5. **两种负载**：`tokens_per` 人头（算力瓶颈的真实度量；循环计数、**不可微**——aux 的 f 必须 stop-grad 的根源）vs `counts` 质量（可微但会与 dp̄ 抵消）——**正确的度量不可微、可微的度量不正确**；
6. **combine 是加权求和不是平均**：权重和 < 1（落选者分走其余），尺度由下一层 LayerNorm 吸收；反向**双向**（`dp = dY·o`、`do = p·dY`）——意见好 → 信任升 → 下次更多 token 来找它，专家"专业化"的长出点。

## 3. 反向三段 + 三个真踩过的坑（`moe_fwd_bwd.py`，手写 vs autograd 对账）

对照前向五步逐段倒推，四项梯度全部与 autograd 严格相等（e-6~0 级）：

| 段 | 反向 | 要点 |
|---|---|---|
| ⑤ combine | `dP[t,e] = dY·o_e`；`dO_e = p·dY` | dP 对 `outs` 缩并**不带 p**——`dOuts` 已含 p，再乘一次 = 概率乘两遍 |
| ④ expert | 普通 FFN 反向，**只对被路由的 (token,expert) 对存在** | ★激活导数在**前激活 u** 上取值（坑 1） |
| ① router | `dS = g⊙(dḡ − Σg·dḡ)` | ★路由不可微（坑 3） |

**坑 1：激活导数取错点。** `h = silu(u)`——回穿要乘 `silu'(u)`，**u 是激活前的值**。在 h 上取导数，症状：dW2 严格相等（不过激活）而 dW1/dX 全错。数值验证不会暴露（两边同点，自洽地错）——**对账必须对 autograd，不能只对公式**。

**坑 2：aux 的 f 必须 stop-grad。**

```
aux = N · Σ_e f_e · p̄_e     f_e = token 计数占比【常数，不回传】
                            p̄_e = 平均 router 概率【可微】
aux = 1 为完美均衡（下界）
```

若把 f 做成可微函数，`df` 与 `dp̄` 两股梯度**互相抵消**——aux 卡在 0.254 不动（实测）；f 作常数时只剩 `dp̄` 一股力，百步收敛到 **aux=1.0000 完美均衡**。深层原因见易混点 5。真实训练里 aux 权重很小（~0.001）——**均衡是"不塌缩"的护栏，不是目标本身**。

**aux 的作用链与两个"不"**：aux → dWr → router 分流 → 闲专家接客 → 任务损失经 dW1/dW2 训到专家。①**不碰 `W1/W2`**——aux 只保证"那条路有流量"，训练专家靠任务损失（修水渠的不是送水的）；②**不是逐步保证**——aux=1.0 是长期平均均衡，**逐步硬保证是 dense 变体的活**。

**坑 3：路由不可微——"局部精确、全局失明"。** 已算的部分严格精确（四项对账全过）；问题在**没算的**：top-k 的选择（1/0）没有梯度。辐射三层：

1. **未选中专家本步梯度为零** → 长期不选中 → **死专家**；
2. **credit assignment 失明**：没试过就不知道好不好——探索/利用困境；
3. **梯度是"局部信息"、选择是"全局动作"**：翻转名次要靠多步软化——aux 训练缓慢收敛的代价。

**驯化手段**（各治一层；机制细节见 §3.1）：

| 手段 | 治哪层 | 机理 |
|---|---|---|
| aux loss / bias 调整 | ①② | 强迫探索 |
| dense 变体训练 | ①② 根治 | 每专家每步都有梯度，死专家机制上不可能 |
| 重归一化 / z-loss | ③ | 管住概率尺度 |

**退一层：离散函数不可导的通用谱系**——离散性没有"解"，只有"绕"：

| 绕法 | 思路 | MoE 里的对应 |
|---|---|---|
| 连续松弛 | soft top-k / Gumbel-softmax | 研究方向，主流未用 |
| 直通估计（STE） | 前向离散、反向装作恒等 | **未用**——绕路概率化已够 |
| **绕路：概率化** | softmax 全体可微，top-k 只清零；梯度走斜坡不走悬崖 | ★主选——`dS` 验过的那条 |
| 补梯度 | 外部注入信号 | ★辅选——aux / bias 双管 |
| 换梯度估计器 | REINFORCE / 策略梯度 | Shazeer 2017 血统 |

一句话：top-2 的反向不是"错"，而是"局部精确、全局失明"——MoE 训练的全部特殊设计都是在给这个失明补眼睛；镜片技术是**绕路概率化 + 补梯度**两味。

### 3.1 训练的特殊性（工程全景）

**① 均衡的流派**：aux（软化，给概率梯度）vs bias 调整（刚调，直接改分数——推理时 bias 归零）。
**② 数值与吞吐**：z-loss（管 logits 漂移）；token dropping（早期工程兜底）；dense 变体的完整动机（不只吞吐——**每专家每步都有梯度**，杜绝死专家）。
**③ 初始化 → upcycling**：先训 dense 再复制 FFN 成 N 份专家（同构所以能克隆——§2"每份与 dense FFN 同构"的方法论兑现）。
**④ EP 训练通信翻倍**：推理每层 3 笔 → 训练每层 5 笔 + DP 归约。

| | 推理 | 训练 |
|---|---|---|
| 均衡 | 只影响速度 | 塌缩滚雪球 → aux / bias |
| 计算 | sparse dispatch | 常走 dense 变体 |
| 通信 | 每层 3 笔 | 每层 5 笔 + DP 归约 |
| 初始化 | 加载即用 | upcycling |
| router | 冻结 | 端到端训练 |

## 4. 完整一层：TP(attention) → all-reduce → EP(MoE)（`layer_tp_ep_8rank.py`，端到端 6e-8 ✓）

MoE 层不是孤立的——**它接在 attention 层后面**。本节以完整一层为主载体（8 rank CPU/gloo；GPU 验证版 4.8e-7 ✓），从数据流上走通"MoE 层在真实部署里的位置"。

### 4.1 四段流水线

```
第一段  attention（TP）：每卡只算自己 head → part 累加
第二段  all-reduce ★ → 每卡拿到全部 32 token 的完整 attention 输出（入场券）
第三段  MoE（EP）：从入场券按段认领（每卡 4 token）
        → router 本地 → dispatch all-to-all → 2 个专家看病
        → 回收 all-to-all → 家卡 combine
第四段  对账：与"一张虚拟大卡全算"严格相等
```

| check | 验证什么 | 8 rank | world=1 |
|---|---|---|---|
| 1 | **入场券**——all-reduce 后每卡 attention 逐位相等 | 1.2e-7 ✓ | 0.0 |
| 2 | **端到端**——TP(attn) + EP(MoE) 与单卡全量严格相等 | 6.0e-8 ✓ | 0.0 |

### 4.2 "持有全量、只管一段"——EP 层的数据权属

`part` 经 all-reduce 后 8 卡逐位相同，但不意味着 8 卡做同样的事：

| 数据 | 谁持有 | 谁管 |
|---|---|---|
| `part`（全量 activation） | 8 卡都有一份 | 只切自己的段 |
| `X_loc`（本段 4 token） | 只有本卡 | ★本卡做 router + dispatch + combine |
| `Wr`（router 权重） | 8 卡都有一份 | 只对本地 4 token 用 |
| `W1[e]/W2[e]`（专家权重） | 每卡名下 2 个 | ★只算自己名下 2 个专家 |

规则：**"持有"是免费的（all-reduce 白送），"管"是分工的**。两条分工表——**token 表**（按 rank 切段，管通信代理）和**专家表**（`e % world == rank`，管计算归属）。8 卡各管 4 token 的通信 + 2 专家的计算，**并起来恰好是全局无遗漏**。

### 4.3 两次 all-to-all——传什么、不传什么

| | dispatch（第 1 次） | 回收（第 2 次） |
|---|---|---|
| 传什么 | **症状**（token 的 activation） | **诊断**（各专家的 FFN 输出） |
| 每行 | `(expert_id, tok, x_t[32])` | `(expert_id, tok, o_e[32])` |
| **不传** | **信任度 mask（留在家卡）** | **信任度 mask（留在家卡）** |
| 最终结果在哪算 | — | ★家卡 combine（Σ p·o） |

"信任度不离开家卡"在 dispatch / 回收 / combine **三处兑现**——诊断归诊断、决定归决定，专家只交意见，家卡做决定。

### 4.4 交界即交接——为什么"MoE 的路由/all-to-all 照旧"

两段之间**零额外转换**：all-reduce 的产物 `part [T, D]` 直接就是 EP 的输入，`X_loc = part[rank*4:...]` 一行认领完就开始 router。设计原则：

```
attention（TP/DCP/DPA 怎么切都行）的出口保证一个形态：
  [全部 token, hidden] 完整、每卡一份
→ MoE 层只依赖这个形态——拿到"人人有全量"的标准入场券，照旧干活
→ attention 侧怎么改，MoE 这层一行不用动
```

### 4.5 通信账：每层恰 3 笔集合通信

```
① attention 出口 all-reduce（入场券）    ×1
② EP dispatch（稀疏对发专家家卡）       ×1
③ EP 回收（输出按原路发回家卡）         ×1
```

对照 dense FFN（TP8）：通信也是层末 all-reduce（1 笔），**但量级差一个维度**——all-reduce 传 hidden 全宽，EP 只传**被路由的稀疏对**（≤ `T_loc × K` 行/卡）。这就是"**MoE 的稀疏性只有 EP 能兑现成通信节省**"的数字版。

**8×8 通信矩阵——负载不均的通信形态**。dispatch 实际是 64 个 (src→dst) 对各传不同量：

```
行和恒为 8（4 token × top-2）——总量不变，分布不均
列和 = 本卡 2 个专家被多少 token 选中——更不均
```

| 兜底路线 | 做法 | 代价 |
|---|---|---|
| 固定容量 + 丢 token（生产） | 超过 C 直接丢 | 丢的 token 梯度为零 |
| 动态容量 | 先 all-to-all 行数 → 再 all-to-all 实际行 | 两次变三次 |
| 定长 padding（教学版） | 每对固定 `[C, D+2]`、空位 -1 | 能跑但浪费带宽 |

**aux 在训练侧管均衡（§3.1）、本表的列和在推理/EP 侧管均衡——同一个负载不均在两个维度呈现。**

### 4.6 同步点——all-to-all 是"全员到场才能开门"

8 卡必须**全部到齐才能一起走**（NCCL busy-wait，GPU 不放）。同步点本身不慢——**慢的是"等最慢的那张卡到"**：

| | TP8 attention 的 all-reduce | EP 的 dispatch/回收 |
|---|---|---|
| 到达前的计算 | 大家算**同样的活**——等待窗口窄 | 上游不均匀时**等差很大** |
| DPA 场景 | — | **某卡长 prefill → 其余 7 卡 decode 卡在等待 → ITL p99 爆到秒级**（实测 7.7 s）——通信把计算的不均放大了 |

三个知识库连接，全部落到这两个 all-to-all 上：

1. **"MoE 的稀疏性只有 EP 能兑现成通信节省"**——dense FFN / TP MoE 没有这一跳可省；
2. **DPA 的 ITL p99 长尾**（实测 7.7 s）——机制现场就在 `dist.all_to_all` 那行；
3. **DCP 与 MoE 的交界天然干净**——`part` 就是 `mla_dcp_tp` 走完 o_proj + all-reduce 之后的入场券——**把第一段换成 DCP 的 attention，第二段 EP 一行不用改**。

## 5. 调试教训清单（与 §3 的坑体系对齐；全部留在脚本原位注释）

| 教训 | 坑 | 症状 | 规则 |
|---|---|---|---|
| 激活导数在 h 上取值 | §3 坑 1 | dW2 对、dW1/dX 全错 | 部分对部分错 → 先查激活边界；对账必须对 autograd |
| dP 里概率乘两遍 | §3 对照表要点 | dGate 全体偏小 p 倍 | 缩并 `outs` 不是 `dOuts` |
| aux 的 f 可微化 | §3 坑 2 | aux 卡 0.254 不动 | f 必须 stop-grad |
| 广播后不重播种 | `moe_ep`/`layer_tp_ep` | 专家 {0,8,1} 输出错 | **凡 broadcast 后生成权重，先 `manual_seed(1)`** |
| ref 只让 rank 0 算 | `moe_ep` | 7 卡拿零在对账 | **考官每卡都算** |
| 专家归属写死 8 卡 | `moe_ep` | world=1 漏 14 专家/112 token | **凡 world 在语义里，不写死常量** |

（第四条**同一根因、两种症状**：`mha_tp` weights 全错、`moe_ep` 只有 owner 错——直接记规则比反推指纹快。最后两条是"world=1 最大风险不是跑不起来，而是悄悄只验了一部分"的实例。）

## 6. 一句话总结

**MoE = N 个并列专家 + 每 token 只走 top-k 条路——参数随 N 涨、算力随 k/N 涨，两根线解耦；反向的命门是路由不可微（softmax 绕路为主、aux/bias 补眼为辅），并行的命门是 all-to-all 同步点（DPA 长尾的现场）——它接在 attention 的 all-reduce 入场券之后，交界零额外转换，两者叠加就是当前 agentic 部署的事实标准（TP + DCP + EP）。**

## 7. 参考文献

- [Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538)——Shazeer 2017，现代 MoE 起点
- [Switch Transformers](https://arxiv.org/abs/2101.03961)——top-1 路由 + aux loss 出处（f·p̄ 式）
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)——256 专家 top-8 + bias 调整（aux 的进化版）
- 知识库连接：[../dcp/context-parallel.md](../dcp/context-parallel.md) §4.2（DCP×MoE 交界）、§4.3（DPA 长尾）、§4.4（TP+DCP+EP 组合矩阵）
- 配套代码：[moe_min.py](moe_min.py)（前向概念）、[moe_fwd_bwd.py](moe_fwd_bwd.py)（反向对账 + aux）、[layer_tp_ep_8rank.py](layer_tp_ep_8rank.py)（**完整一层，主载体**）
