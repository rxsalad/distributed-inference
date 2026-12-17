# code/ 目录导读

> 本目录的脚本都是**教学验证**：用最小的可运行代码验证一个并行 / 注意力机制的核心命题，并打印可对照的数字。代码即文档——关键行都有"是什么 / 为什么"注释，可独立读懂。
> 两条故事线：**attention 侧**：mha_tp（免费午餐）→ mla_tp（病理：cache 复制 8×）→ mla_dcp_tp（药方：token 分片 + LSE 归并）。**MoE 侧**：moe_min（前向概念）→ moe_fwd_bwd（反向 + aux）→ layer_tp_ep（完整一层：attention 出口接 MoE 入口）。

## 文档地图（本目录 + 姐妹篇）

| 文档 | 讲什么 |
|---|---|
| [mha.md](mha.md) | 病与基准：MHA 原理、cache 结构、TP 免费午餐与诚实税单 |
| [mla.md](mla.md) | 治法与副作用：latent 压缩、权重吸收、复制 8× 的病根 |
| [mla-dcp.md](mla-dcp.md) | 药方：归并数学（LSE 解剖 + 三课）、分工网格、通信账 |
| [moe.md](moe.md) | MoE：前向五步 + 六易混点、反向三坑 + 谱系、完整一层（TP→AR→EP） |
| [../dcp/context-parallel.md](../dcp/context-parallel.md) | 产业谱系（四条路线 + vLLM 完整理论） |
| [../dcp/decode-context-parallelism.md](../dcp/decode-context-parallelism.md) | B300×8 实测（TP8/DCP/DPA 三方案对比） |

## 通用约定（所有实验共享）

**验证范式**：每个脚本把同一计算跑两遍——参考（单进程全量，"考官"）vs 分布式（分活 + 归约），打印 `max|Δ|` 判等（阈值 1e-3；实测 e-7 ~ 1e-5 量级）。等价 ⇒ "分活"没有改变数学。

**环境**：

| 位置 | 路径 | 用途 |
|---|---|---|
| pod（server-0） | `/root/code/` | 运行 + VS Code 远程调试 |
| 本地 | `distributed-inference/code/` | 版本管理（**权威版本**）；改完 `kubectl cp` 同步到 pod |

pod 的 `/root` **非持久**（Pod 重建即丢，实测发生过）：恢复 = 把本地 8 个脚本 + `.vscode/launch.json` 拷回去。

**三种运行形态**（与被验证的数学无关，随需要选）：

```bash
# ① 单进程调试（world=1）：无需 torchrun，VS Code F5 即可——单步走的就是分布式里每卡的真实代码路径
MASTER_ADDR=127.0.0.1 MASTER_PORT=29699 RANK=0 WORLD_SIZE=1 python3 xxx.py
# ② 8 rank 分布式（CPU/gloo，8 进程模拟 8 卡）
torchrun --nproc_per_node=8 xxx.py
# ③ GPU/NCCL（GPU 版脚本：8 rank 真落在 8 张 B300 上，通信走 NVLink）
torchrun --nproc_per_node=8 xxx_gpu.py
```

**VS Code 调试配置**（`.vscode/launch.json`，本地与 pod 各一份）：

| 配置名 | 脚本 |
|---|---|
| MHA+TP 单rank (world=1) | `mha_tp_8rank.py` |
| MLA+TP 单rank【latent 复制·病理】 | `mla_tp_8rank.py` |
| MLA+DCP+TP 单rank【药方·收官】 | `mla_dcp_tp_8rank.py` |
| MLA+DCP 最小概念版（无需 dist） | `mla_dcp_min.py` |
| MoE 前向+反向（单进程，无需 dist） | `moe_fwd_bwd.py` |
| 完整一层 TP(attn)+EP(MoE) 单rank (world=1) | `layer_tp_ep_8rank.py` |

调试 8 卡中的某一张：代码里加 `if rank == k: breakpoint()`，其余 7 卡会停在集合通信处等它（`kubectl exec -it` 交互执行）。注意**"world=1 隐形"教训**（`mla-dcp.md` 三课 + `moe.md` §5 教训表最后两条）：归并网格、LSE 的 LSE、专家归属、T_loc——跨片错误在单进程下全部隐形，**分布式验证必须在真 8 rank 下跑**。

## 实验一览

| 脚本 | 验证什么 | 形态 | 结果 |
|---|---|---|---|
| `mha_tp_8rank.py` | MHA + TP：按 head 分活与单卡全算严格等价 | CPU/gloo，world 可变 | 4.2e-7 ✓ |
| `mha_tp_8rank_gpu.py` | 同上（与 CPU 版只差三行：nccl/绑卡/device） | GPU/NCCL，8×B300 | 3.9e-7 ✓ |
| `mla_tp_8rank.py` | MLA + TP：latent 无 head 维 → cache 复制 8×（病理） | CPU/gloo | 2.1e-6 ✓ |
| `mla_dcp_min.py` | MLA + DCP 最小概念版：怎么避免 KV 复制（谁存谁算） | 单进程 ~60 行 | 2.4e-7 ✓ |
| **`mla_dcp_tp_8rank.py`** | **MLA+DCP+TP 收官：完整形态（外层 TP + 内层 DCP）** | CPU/gloo，8 rank | 1.4e-5 / 3.7e-6 ✓ |
| `moe_min.py` | MoE 前向五步 + 稀疏账（参数 ×N、算力 ×k/N） | 单进程 | 负载表实测 ✓ |
| `moe_fwd_bwd.py` | MoE 反向：手写三段梯度 vs autograd + aux 训练 | 单进程 | 4 项 e-6~0 ✓；aux→1.0 ✓ |
| **`layer_tp_ep_8rank.py`** | **完整一层：TP(attn)→all-reduce→EP(MoE) 首尾相接** | CPU/gloo，8 rank | 1.2e-7 / 6.0e-8 ✓ |

> 新实验按此表追加一行，并在下面开一节介绍（格式参照 mha_tp_8rank.py）。

---

## mha_tp_8rank.py —— MHA + 张量并行（TP）的教学验证

### 它模拟什么

一个 MHA 层的**一次 forward**，用两种方式各算一遍，证明结果分毫不差：

```
参考段（rank 0 执行）        "一张虚拟大卡"独立算全量 → ref（标准答案）
TP 段（所有 rank 执行）      每卡只算自己分到的 head → 部分和
                            → all-reduce 求和 → 必须 == ref
```

代码把 8 个进程模拟成 8 张卡（`rank` = 卡号），验证的命题是：**"按 head 分活"与"一张卡全算"严格等价**——这正是真实 vLLM TP 里每张卡执行的计算路径。

注意：模拟的是 **prefill 形态**——全部 token 一起作为 query（score 是 O(T²) 方阵）；省略了 causal mask 和 cache 的积累语义（均不影响被验证的命题），decode 形态（1 行 query × 历史 cache）未模拟。

### 它演示的三件事

1. **head 维同时切了三样东西**（MHA+TP 的"免费午餐"）：权重（`Wqkv_h`，每卡 1/8 宽）、算力（每卡只算自己 head 的 attention）、**KV cache（每卡只存自己 head 的 K/V，8 卡合计恰好一份全量、零复制）**；
2. **head 之间天然独立**——softmax 从不跨 head，这是能切给 8 张卡的数学前提；
3. **唯一的跨卡通信是 all-reduce**——把各卡的"部分和"加成完整输出，传的是 activation（256 KB），cache 从不移动。

### 代码的四幕结构

| 幕 | 对应代码 | 干什么 |
|---|---|---|
| 一、考官 | `if rank == 0:` 段 | 用全量权重把标准答案算一遍（真实 TP 系统里不存在，是验证脚手架） |
| 二、分活 | `for h in my_heads:` 循环 | 分工表 `my_heads` 定下本卡的 head → 切权重列块 → 算单 head attention → 乘 `Wo_h` 累加进 `part` |
| 三、收票 | `dist.all_reduce(part)` | 原地求和，8 卡各自拿到完整输出（activation 变 8 份复制，为下一层开工） |
| 四、对账 | `[check]` 打印 | part vs ref，实测 max\|Δ\| ≈ 4e-7，严格等价 ✓ |

### 关键变量（详见文件头"变量名速查"）

- `my_heads`——分工表，`range(rank, 8, world)`：8 卡时每卡 1 个 head，单进程时 8 个全归它；
- `Wqkv_h` / `Wo_h`——权重的**列切 / 行切配对**（QKV 出口按列分块、W_O 入口按行分块），两头各切一半，attention 整段留在卡内；
- `part`——本卡的"那一票"：先乘后加（每个 head 的 attention 输出先乘自己的 W_O 行块、再累加），all-reduce 后原地变成完整输出。

### 一层的完整数据流（8 GPU 视角）

每张卡（rank k）在一层里持有的与产出的：

```
持有：  x        完整输入 [B, T, 256]     ← 8 份复制（上一轮 all-reduce 的产物）
        Wqkv_h   head k 的列块 [256, 96]  ← 1/8 分片
        Wo_h     head k 的行块 [32, 256]  ← 1/8 分片
        k_h/v_h  head k 的 KV cache       ← 1/8 分片，零复制 ★
产出：  part →（all-reduce）→ 完整的 Attention(x)，每卡一份（下一层的 x）
```

注意"每个 GPU 都有全量输入 x"的来源——**不是谁特意广播的，正是上一层的 all-reduce 送来的**：层输出 = 下一层的输入，all-reduce 后天然 8 份复制。第一层的 x 才是真广播（token embedding 进来），此后每层"人人有全量输入"都是 all-reduce 的免费副产品——这个自洽循环正是 TP 能一层层堆下去的原因。

分工哲学一句话：**复制的是廉价的瞬时数据（x，用完即弃），分片的是昂贵的驻留数据（权重、cache）**——MHA 下 head 维把两样驻留数据都自动切了。

TP 的定义背下来就是四步：**全量输入 × 分片权重 → 各算各的 head → all-reduce → 人人得到完整输出。**

而 MLA 恰好只打破这条链的一环：x 照样全量、W_QKV 照样切——**唯独 KV cache 没有 head 维可切，8 卡被迫 8 份整拷贝**。所以修复方案（DCP）改的是"谁存哪段 KV"，而不是别的。

### 运行与调试

见开头"通用约定"；本脚本的 launch.json 配置名：**MHA+TP 单rank (world=1)**。

### 延伸阅读

- [mha.md](mha.md) §5——免费午餐的完整理论与全模型分片公式；
- [mla.md](mla.md) §5.2——这份"免费午餐"在 MLA 手里为什么没了（等效 1 个 KV head，复制倍数 = tp ÷ KV head 数）。

---

## mla_tp_8rank.py —— MLA + TP（病理：cache 复制 8×）

与 `mha_tp_8rank.py` 同一骨架、同一考官，attention 换成 MLA 吸收形态（`q_abs` 直接对 latent 打分）——**病灶两行**：`c_kv = x @ W_DKV`，latent 无 head 维，每卡整份拷贝（8 卡合计 8 份）。四行打印念全账：cache 整份拷贝 ×8、对照 MHA 的零复制、教学尺寸下压缩 4× < 复制 8× 的净亏、**"破的只有 cache 那一格"**。调试重点是权重分片清单（"下行复制、上行切"）与 latent 空间全家（`c_kv/q_abs/o_lat` 均 128 维）——完整解读见 [mla.md](mla.md)（§4.4 有七步走读表）与文件头"变量名速查"。

---

## mla_dcp_min.py —— MLA + DCP 的最小概念版（只回答一个问题）

**"DCP 怎么避免 KV 复制？"**——60 行、单进程、无 dist、无吸收、无 rope，三幕打印念出来：①每卡只从自己名下的 token 构建 cache（谁存谁算，全量从未在场）②partial + 本地 LSE ③"LSE 的 LSE"归并 = 严格相等。只想懂概念看它；要完整验证看收官脚本。

---

## mla_dcp_tp_8rank.py —— MLA + DCP + TP 收官脚本（完整形态，详见 [mla-dcp.md](mla-dcp.md)）

三步故事线的最后一环：外层骨架与 `mla_tp_8rank.py` 逐行相同（head 切权重、o_proj 出口 head 切、all-reduce 收票），attention 内部换成 DCP（token 轮转切 1/8、谁存谁算 `c_s = x[:, my_tokens] @ W_DKV`、全部 head × 本地列的 partial + LSE、归并）。与 mla_tp **逐行 diff 可见 DCP 的全部增量**（四处，全在第二幕）——"只动 attention 层内部，其余照旧"从口号变成可 diff 的事实。两个 check：①吸收 vs 朴素恢复 K/V（1.4e-5 ✓）②分片归并 vs 单卡全量（3.7e-6 ✓）。完整解读（归并几何、LSE 的解剖、分工网格外积、通信账、谁存谁算）见 **[mla-dcp.md](mla-dcp.md)**。

---

## moe_min.py —— MoE 前向概念版（单进程）

五步走完一个 MoE 层的 forward：router → top-2 → dispatch（负载表实测不均）→ expert FFN（稀疏：0 个 token 不算）→ combine（概率加权求和）。结尾打印稀疏账（参数 8 份全在、算力只有等参数 dense 的 25%）——**基准选错则结论全反**（拿单个 dense FFN 比会得出 200%）。六个易混点全在行内注释（`W_r` 一份不是 N 份 / mask 是系数表不是计算开关 / 人头不可微 vs 质量可微 / combine 求和不平均等）。详见 [moe.md](moe.md) §2。

---

## moe_fwd_bwd.py —— MoE 反向对账 + aux loss 训练（单进程）

手写三段梯度（combine / expert / router）与 autograd 四项逐一严格相等（e-6~0 级）。三个坑各在其位：①激活导数在前激活 u 上取值（在 h 上取会 dW2 对 dW1 错——"部分对部分错 → 先查激活边界"）②aux 的 f 必须 stop-grad（可微 f 与 dp̄ 抵消 → aux 卡 0.254 不动；f 作常数则百步收敛到 1.0000 完美均衡）③路由不可微（"局部精确全局失明"——三层辐射 + 驯化表 + 五条绕法谱系）。详见 [moe.md](moe.md) §3。

---

## layer_tp_ep_8rank.py —— 完整一层：TP(attention) → all-reduce → EP(MoE)

**8 rank CPU/gloo；把 `mha_tp` 的出口和 MoE 的入口首尾相接成完整的一个 Transformer block**。四段流水线：attention TP（每卡自己 head）→ all-reduce（入场券：全量 activation 每卡一份）→ EP MoE（按段认领 → dispatch all-to-all → 2 专家看病 → 回收 all-to-all → 家卡 combine）→ 对账（单卡全量 vs 分布式，端到端 6e-8 ✓）。每层恰 3 笔集合通信（all-reduce ×1 + all-to-all ×2）。系列四条教训全部预置（广播后重播种 / 考官每卡算 / 专家归属不写死 / T_loc 由 world 算出）。详见 [moe.md](moe.md) §4。
