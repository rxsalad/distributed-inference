# Decode Context Parallelism（DCP）实测：TP8 / DCP / DPA 在 B300×8 上的对比

> 2026-12-13 实测，2026-12-14 补测。DeepSeek-V3 FP8，单节点 B300×8，vLLM 0.35.0。
> 配套文件：原始数据 `results/`、汇总 CSV `csv/`、画图脚本 `figures/plot.py`、压测脚本（见附录 B）。本文把环境、设计、结果、分析与复现步骤合在一起，可独立阅读。
> 文中 **实测** 指有数据直接支持；**推断** 指与数据一致、但没有做 profile 验证。

## 目录

- [0. 摘要](#0-摘要)
- [1. 背景：三种方案的区别](#1-背景三种方案的区别)
- [2. 实验设置](#2-实验设置)
- [3. 结果](#3-结果)：容量与进程结构 · 单请求 · 吞吐 · 延迟 · KV 水位
- [4. 分析](#4-分析)：容量 · DCP · DPA · 假设检验 · 选型指引
- [5. 局限与后续验证](#5-局限与后续验证)
- [附录 A：进程树](#附录-a三种方案的进程树)
- [附录 B：环境搭建与复现](#附录-b环境搭建与复现)

## 0. 摘要

比较三种并行方式在 DeepSeek-V3（MLA 注意力 + MoE）上的性能与适用场景：

| 方案 | 做法 |
|---|---|
| **TP8** | attention 与 MoE 都用 8 卡并行（MoE 按 EP8 分专家） |
| **DCP** | 在 TP8 基础上加 `--decode-context-parallel-size 8`，把 KV cache 按 token 切到 8 卡 |
| **DPA** | 数据并行 attention（每卡独立处理自己的请求）+ EP8 的 MoE |

四个场景（短对话、长文档、超长上下文、长生成）、17 个并发点 × 3 种方案，另加单请求延迟，**全部 0 失败**。其中 11 个点属于主测，6 个点是把 KV 压力推到 DCP / DPA 自己装满的补测。

**选型一览**（吞吐相对 TP8；详见 4.5 节）

| 场景 | 低并发 | 高并发 / TP8 的 KV 装满后 |
|---|---|---|
| 短对话 1K/512 | **TP8** | **DPA**（c=1024 +49%）；DCP 最差（-25%~-27%） |
| 长文档 32K/512 | **TP8** | **DCP**（c=96 +20%，c=384/576 +28%~29%） |
| 超长上下文 100K/1K | **TP8** | **DCP**（c=48 +26%，c=128/192 +33%~34%）；DPA 只追平 TP8 |
| 长生成 1K/4K | TP8 ≈ DPA | **DPA**（c=512 +89%，c=1024 **+181%**） |

**主要结论**

1. **TP8 是默认选择**：低并发、KV 没装满时，延迟最低、吞吐最高。
2. **DCP 把 KV 池扩大 7.92 倍**（18.3M 对 2.3M token）。在 TP8 的 KV 装满的点（长文档 c=96、超长 c=48）上吞吐高 20% 和 26%，TTFT 中位数低 6.6 倍和 6.2 倍。补测把负载推到 DCP 自己也接近装满（超长 c=192 时 KV 93%），优势不但没有消失，反而扩大到 **+28%~34%**。代价是每个 decode 步固定多 2~4 ms，短上下文场景慢 19%~29%。TTFT 的大幅下降主要是等待被转移（排队变成了和更多请求一起慢慢 decode），端到端延迟只好 12%~25%（4.2 节）。
3. **DPA 在"短上下文 + 并发很高"时遥遥领先**（短对话 c=1024 +49%；长生成 c=512/1024 达 +89% / +181%），但**长上下文 prefill 很慢**（单请求 100K 的 TTFT 是 TP8 的 4.9 倍），低并发长上下文最差（-51%），且 decode 有明显卡顿（ITL p99 最高 7.7 s，为 TP8 的 6~7.6 倍）。长上下文高并发下 DPA 自己的 rank 也装满（超长 c=128/192 最忙 rank 100%）后，吞吐只能追平 TP8（+3% / -1%），明显落后 DCP。
4. **局限**：每点只跑一次、没有测噪声；DPA 高并发优势的来源没能与"每 rank 独立调度预算"分开；高并发点是过载压测（TTFT 常到分钟级），对交互式业务不是可用工作点，对 agent 长任务和离线批处理才有参考价值；prefix caching 全程关闭。见第 4.5、5 节。

## 1. 背景：三种方案的区别

### 1.1 要解决的问题

MLA 把每个 token 的 KV 压缩成一个很小的 latent，不能像普通多头注意力那样按 head 切到不同 GPU。在 TP 下，**每张卡都保存全部请求的整份 KV**，8 卡的 KV 容量等于 1 卡的容量。长上下文、高并发时 KV 先被装满，请求只能排队。DCP 与 DPA 是两种消除这种复制的办法。

### 1.2 三种方案的机制

三种方案都开了专家并行（`--enable-expert-parallel`），MoE 层的专家都按 EP8 分到 8 卡；区别在 attention 与 MoE 的**通信方式**。

| 方案 | KV 怎么放 | attention 通信 | MoE 通信 | 调度器 |
|---|---|---|---|---|
| TP8 | 8 卡各存整份 | TP 组 all-reduce | 无 all-to-all；各卡只算本地专家，层末一次 TP 组 all-reduce | 1 个 |
| DCP | 按 token 切到 8 卡（不复制） | TP 组 all-reduce，另加每层 3 次 DCP 组通信：Q all-gather、LSE all-gather、输出 reduce-scatter | 同 TP8 | 1 个 |
| DPA | 每个请求的 KV 只在一张卡上；attention 权重每卡一份 | 无（attention 在本卡内完成） | FlashInfer NVLink one-sided all-to-all | 8 个 |

**调度器**是每一步决定"哪些请求上 GPU、各处理多少 token"的部分。TP8 与 DCP 只有一个，统一调度；DPA 每个 rank 一个，互相不知道对方的负载，而且 MoE 的 all-to-all 要求各 rank 每一步同步。

**这张表的核实方式**（vLLM 0.35.0 的启动日志与源码，只读）：

- **TP8、DCP 的 MoE**：日志出现 `MoEPrepareAndFinalizeNoDPEPMonolithic`；源码里它的 `prepare` 不做通信，`moe_runner.py` 在输出未归并时调用 `tensor_model_parallel_all_reduce`。这是静态读代码的结论，**没有在运行时抓通信验证**。
- **DCP**：日志参数含 `dcp_comm_backend=ag_rs`（默认）；源码默认路径是 Q all-gather → 本地算部分 attention 与 LSE → `cp_lse_ag_out_rs`（all-gather LSE，再 reduce-scatter 输出）。源码里还有 direct symmetric-memory 变体，**本次是否启用未检查**。
- **DPA**：日志出现 `FlashInferNVLinkOneSidedManager`。该后端由 `all2all_backend=auto` 自动选中（源码规定单节点 HGX B200/B300 且开启 EP 时选它），**不是我们指定的**。

## 2. 实验设置

### 2.1 环境

```
 nuc（跳板机：kubectl / doctl、脚本与结果）
   │ kubectl
   ▼
 DOKS 集群 rs-sfo2-dcp-solutions（sfo2，k8s 1.37.2，HA）
   ├─ rs-b300x8-pool ×1 ── Pod server-0：8× B300，依次运行 TP8 / DCP / DPA 的 vllm serve
   │                          ▲  Service `server` :8000（集群内网）
   └─ rs-cpu-pool ×2    ── Pod bench：vllm bench serve 压测客户端
```

全部压测在**单台 B300×8 节点**内完成，没有跨节点通信。`server-0` 只 `sleep infinity`，三种方案的 `vllm serve` 依次在里面启动，切换方案不用重建 Pod；`bench` 在 CPU 节点上经 Service 访问 server，不占 server 的 CPU。搭建命令见附录 B。

| 项 | 内容 |
|---|---|
| GPU 节点 | `gpu-b300x8-2304gb-fabric-contracted`：8× NVIDIA B300 SXM6 AC（每卡 275,040 MiB）；224 vCPU（2× Intel Xeon 6767P，2 个 NUMA）；约 3.5 TiB 内存；Debian 13，内核 6.12.113 |
| GPU 互联 | 8 卡两两 NVLink（`nvidia-smi topo -m` 显示 NV18）；GPU0–3 在 NUMA0，GPU4–7 在 NUMA1；另有 16 个网卡，单节点实验未使用 |
| 驱动 / CUDA | 驱动 580.196.07，CUDA 13.2 |
| CPU 节点 | 2 个 `s-4vcpu-16gb-320gb-intel`（4 vCPU / 16 GB），其中一个运行压测客户端 |
| 推理引擎 | vLLM 0.35.0（镜像 `vllm/vllm-openai:v0.35.0`，固定 tag，三种方案同一镜像），torch 2.14.0+cu132 |
| 模型 | `deepseek-ai/DeepSeek-V3`（FP8，checkpoint 641.3 GiB），HF 缓存挂 hostPath（642 GB），Pod 重启不丢 |
| 压测工具 | 同镜像自带的 `vllm bench serve` |
| 其他 | `NCCL_DEBUG=INFO`（所有方案相同） |

### 2.2 启动参数

三种方案**只有并行参数不同**，其余完全一致：

``` bash
# TP8
vllm serve deepseek-ai/DeepSeek-V3 \
  --trust-remote-code \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 131072 --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 16384 --max-num-seqs 1024 \
  --no-enable-prefix-caching

# DCP：与 TP8 唯一差异是多一行
  --decode-context-parallel-size 8

# DPA：与 TP8 唯一差异是把 --tensor-parallel-size 8 换成
  --data-parallel-size 8
```

用 `kubectl exec server-0 -- bash -c 'nohup vllm serve ... > /root/vllm-<scheme>.log 2>&1 &'` 后台启动（前台会话断开会杀掉服务）。

**为什么显式写 `--max-num-batched-tokens 16384` 与 `--max-num-seqs 1024`**：源码里这两个值的默认来自"显存 ≥160 GB 的 B200/B300 档"，换硬件或版本可能变化；显式写死，保证三种方案以及以后重跑用同一个值。16384 只是为与旧实验一致，不代表最优。**这两个参数对 DPA 含义不同**：TP8、DCP 是整机一份，DPA 是每个 rank 各一份（整机 8 倍），这是一个未控制的因素（见第 5 节）。

### 2.3 测试设计

**目标**：不是证明哪种方案好，而是回答"什么场景该选哪个"。为控制时间只保留核心问题，不做重复实验、SLO 分析和正确性对照。

**第一层：基础特性**（每种方案约 10 分钟）

| 测什么 | 怎么测 |
|---|---|
| 容量 | 读启动日志：权重占用、每卡可用 KV 显存、KV 池大小 |
| 进程结构 | 启动后、压测前，用 `snapshot.sh` 采一次快照（进程树、GPU 占用、监听端口、日志关键行），见附录 A |
| 单请求延迟 | 并发 1，输入 1K / 32K / 100K，输出 256，各 5 条 |

**第二层：场景矩阵**

| 场景 | 输入 / 输出 | 代表什么 | 主测并发点 | 补测并发点 | 请求数 |
|---|---|---|---|---|---|
| 短对话 | 1K / 512 | 聊天、客服 | 16、256、1024 | — | 4× 并发 |
| 长文档问答 | 32K / 512 | RAG、文档分析 | 8、32、96 | 384、576 | 3× 并发（补测 2×） |
| 超长上下文 | 100K / 1K | 整本书、代码库 | 2、16、48 | 128、192 | 2× 并发 |
| 长生成 | 1K / 4K | 推理、思维链 | 64、256 | 512、1024 | 2× 并发 |

**并发点怎么选**：TP8 的 KV 池约 230 万 token，长文档每请求约 33K，约 70 个并发就满，所以 c=96 已超过；超长上下文每请求约 100K，约 23 个就满，c=48 约为 2 倍。每个场景取"低负载 / 接近 TP8 装满 / 超过 TP8 装满"几档。短对话和长生成上下文短，TP8 的 KV 远没装满，看的是"没有容量压力时的差别"。

**第三层：饱和区补测**。第二层只覆盖到 TP8 装满，DCP、DPA 自己的饱和点没有测到。补测把 KV 压力继续往上推（执行步骤见附录 B.4），共 6 个点，请求数 = 2 × 并发，其余约定与第二层相同。结果是 DCP 的 KV 最高用到 93%（超长 c=192）、DPA 的最忙 rank 打满（100%）。不补短对话：c=1024 已顶到 `max-num-seqs=1024`，要看更高并发需改这个参数，会引入新变量。

### 2.4 方法约定

- **输出长度固定**：`--ignore-eos`，range-ratio 对输出设为 0（`--random-range-ratio '{"input":x,"output":0}'`）。单个小数会同时让输入和输出随机浮动。
- **输入长度**按比例随机（短对话、长文档、长生成 ±50%，超长上下文 ±25%），固定 seed=0，三种方案吃同一份请求序列。超长用 ±25% 是因为 100K ±50% 最长到 150K，超过 `max-model-len`（131072）会失败；±25% 最长 125K，加 1K 输出共 126K。
- **每档请求数** = 倍数 × 并发（最少 8 条），每档前 warm-up 2 条；并发由 `--max-concurrency` 控制。
- **闭环压测**：`bench.sh` 用 `--request-rate inf --max-concurrency c`，即以无穷大的速度发请求（不按时间间隔限速），但同时在途的请求最多 c 个；一个请求完成，才补发下一个，直到发完。所以服务端始终有 c 个请求在处理，发送节奏由"哪个请求先完成"决定。这与"开环"（按固定速率到达，如 `--request-rate 2`，不管前面是否处理完）不同，有三点影响：
  1. 请求数不会无限堆积，"过载"有上限（队列最长约为 c），TTFT 反映的是"c 个请求同时在系统里"的状态；
  2. 每个请求在系统里待的总时间 ≈ 并发数 ÷ 请求吞吐（Little 定律），4.2 节据此解释"等待被转移"；
  3. 只能回答"并发为 c 时的吞吐和延迟"，回答不了"每秒来 N 个请求时 p99 TTFT 能否达标"，后者需要开环扫描（见第 5 节后续验证第 1 条）。
- **指标**：吞吐（整档输出 tok/s）、TTFT p50/p99、TPOT p50/p99、ITL p99、失败数，以及 KV 利用率。KV 每 2 秒从 `/metrics` 采样，同一时刻对各引擎取平均与最大，再取时间峰值；DPA 应看到 8 个引擎，实测确认为 8。
- **吞吐是整档吞吐**，含起步与收尾，没有剔除前 10%。每档只有 2~4 个波次，绝对值偏低，但三种方案同口径。
- **不使用 `prefill_tok_s`**：它是总输入 token 除以整档时长，实质是总吞吐的换算，不是独立的 prefill 速率。prefill 速度用单请求 TTFT 看。
- **差距小于约 10% 视为持平**（经验阈值，不是实测噪声）。
- 每种方案只启动一次，所有测试跑完再切换，顺序 TP8 → DCP → DPA；每档结束立即落盘。

## 3. 结果

### 3.1 容量与进程结构

![图 1 KV cache 总容量](figures/fig1_kv_capacity.png)

*图 1 KV cache 总容量*

- TP8 的 8 张卡各存一整份 MLA KV，8 张卡的显存只相当于 1 份 KV 的容量，池只有 2.31M token。
- DCP 把 KV 按 token 切到 8 卡，池扩大到 18.28M，接近理论 8 倍。
- DPA 也不复制 KV，但每卡 KV 池较小（原因见图 2），合计 12.67M；而且池分在 8 个 rank 里，一个请求只能用自己所在 rank 的那份。

![图 2 单卡显存构成](figures/fig10_gpu_mem.png)

*图 2 单卡显存预算的构成（预算 = 0.92 × 267.69 = 246.27 GiB）*

- TP8 与 DCP 的开销几乎一样（权重 79.7 GiB），各剩约 150 GiB 给 KV，所以 DCP 的池几乎正好是 8 倍。
- DPA 的权重多 16.4 GiB（attention 权重每卡一整份），激活预留多约 18 GiB，CUDA graph 多约 9 GiB，合计让每卡 KV 池比 TP8 少约 47 GiB。DPA 的容量劣势主要来自"每卡要多放的东西"，而不是 KV 本身被复制。

| 项 | TP8 | DCP | DPA |
|---|---|---|---|
| KV 池（token） | 2,306,496 | **18,276,864（7.92×）** | 1,583,744/rank × 8 = 12.67M（**5.49×**） |
| 131K 上下文的并发上限 | 17.6 | 139.4 | 12.08/rank（请求不能跨 rank） |
| 每卡权重占用 | 79.74 GiB | 79.74 GiB | **96.09 GiB（+16.35）** |
| 每卡 KV 显存（初始估计） | 159.98 GiB | 158.85 GiB | 122.35 GiB |
| 每卡 KV 池（预热、CUDA graph 之后的实际值） | 150.95 GiB | 149.52 GiB | **103.65 GiB** |
| 调度器（EngineCore） | 1 | 1 | **8** |
| API Server | 1（主进程） | 1（主进程） | 8（另有 1 个 DPCoordinator） |
| Worker | 8 | 8 | 8 |
| 启动用时 | 10.4 分钟（首次，含编译） | 5 分钟 | 7.5 分钟 |

两种"每卡 KV 显存"的区别见 4.1 节。进程树见附录 A。

### 3.2 单请求延迟（并发 1，输出 256，各 5 条）

![图 3 单请求 TTFT / TPOT 随输入长度变化](figures/fig3_single.png)

*图 3 单请求 TTFT / TPOT 随输入长度变化（横轴按输入长度等比例绘制，纵轴为线性刻度）*

| 输入 | TTFT：TP8 | DCP | DPA | TPOT：TP8 | DCP | DPA |
|---|---|---|---|---|---|---|
| 1K | 0.05 s | 0.05 s | 0.12 s | 7.1 ms | 11.0 ms | 10.1 ms |
| 32K | 0.96 s | 0.96 s | **3.2 s** | 8.0 ms | 11.1 ms | 11.2 ms |
| 100K | 4.50 s | 4.54 s | **22.1 s** | 9.1 ms | 11.2 ms | 12.1 ms |

- 并发 1 时 DCP 的 TTFT 与 TP8 几乎相同（100K：4.54 对 4.50 s），prefill 没有损失。
- DCP 的 TPOT 比 TP8 高 2~4 ms（1K：11.0 对 7.1 ms），这是每层多出的 3 次 DCP 通信的固定开销；输入越长差距越小（+3.9 → +3.1 → +2.1 ms）。
- DPA 的 TTFT 随长度恶化最快（100K 为 22.1 s，TP8 的 4.9 倍），与"单个请求的 attention 只在一张卡上算"一致（**推断**）。

### 3.3 并发吞吐

四个场景、17 个并发点。★ 表示补测点（请求数 = 2 × 并发，三种方案同口径）。输出吞吐，括号内为相对 TP8：

| 场景 | 并发 | TP8 | DCP | DPA |
|---|---|---|---|---|
| 短对话 | 16 | 1,214 | 859 (-29%) | 987 (-19%) |
| 短对话 | 256 | 6,776 | 5,059 (-25%) | 7,646 (+13%) |
| 短对话 | 1024 | 10,170 | 7,432 (-27%) | **15,114 (+49%)** |
| 长文档 | 8 | 280 | 262 (-6%) | 217 (-22%) |
| 长文档 | 32 | 368 | 403 (+9%) | 340 (-8%) |
| 长文档 | 96 | 392 | **469 (+20%)** | 437 (+12%) |
| 长文档 | 384 ★ | 396 | **508 (+28%)** | 499 (+26%) |
| 长文档 | 576 ★ | 398 | **513 (+29%)** | 505 (+27%) |
| 超长 | 2 | 109 | 97 (-10%) | 54 (-51%) |
| 超长 | 16 | 158 | **179 (+13%)** | 85 (-46%) |
| 超长 | 48 | 161 | **204 (+26%)** | 150 (-7%) |
| 超长 | 128 ★ | 161 | **214 (+33%)** | 167 (+3%) |
| 超长 | 192 ★ | 160 | **215 (+34%)** | 158 (-1%) |
| 长生成 | 64 | 3,016 | 2,373 (-21%) | 3,043 (+1%) |
| 长生成 | 256 | 7,510 | 6,057 (-19%) | **9,918 (+32%)** |
| 长生成 | 512 ★ | 9,000 | 8,013 (-11%) | **17,016 (+89%)** |
| 长生成 | 1024 ★ | 9,065 | 9,882 (+9%) | **25,525 (+181%)** |

![图 4 各场景输出吞吐](figures/fig2_throughput.png)

*图 4 各场景输出吞吐*

- 注意四个子图纵轴量级不同：短对话、长生成是千到万级，长文档、超长是百级。
- 没有一种方案在所有场景都最好：短对话和长生成的最高并发点是 DPA 最高，长文档、超长的中高并发点是 DCP 最高，TP8 只在低并发点领先。
- 长上下文的吞吐随并发很快变平（超长 c=16 到 c=48，TP8 只从 158 涨到 161），因为 c=16 时 TP8 的 KV 已用到 72%、c=48 时打满；TP8 的长生成 c=512 也已 KV 打满（100%），吞吐停在 9,000 附近不再涨。

![图 5 吞吐相对 TP8 的变化](figures/fig5_relative.png)

*图 5 吞吐相对 TP8 的变化*

- **DCP** 的收益随并发（即 KV 压力）单调上升：长文档从 -6% 到 +20% 再到 +28%，超长从 -10% 到 +26% 再到 +34%；短对话上始终落后 19%~29%。长生成到 c=1024 时 DCP 也反超 TP8（+9%），因为 TP8 的 KV 已打满、DCP 才用 30%。
- **DPA** 是两头分化：短上下文高并发大幅领先（长生成 c=512/1024 达 +89% / +181%），长上下文低并发大幅落后（-51%、-46%）；长上下文高并发下它自己的 rank 也装满，吞吐只能追平 TP8（超长 c=128/192：+3% / -1%），而长文档 c=384/576 仍有 +26%~27%。
- 小于约 10% 的差距（如 +9%、+3%、-1%、-7%）视为持平，没有测噪声。

### 3.4 延迟分布

#### TTFT p50 / p99（秒）

| 场景 | 并发 | TP8 | DCP | DPA |
|---|---|---|---|---|
| 短对话 | 256 | 1.4 / 5.8 | 1.1 / 5.9 | 3.1 / 4.9 |
| 短对话 | 1024 | 1.5 / 23.0 | 1.6 / 24.7 | 9.4 / 16.7 |
| 长文档 | 8 | 4.2 / 7.2 | 4.1 / 5.9 | 8.9 / 13.0 |
| 长文档 | 32 | 4.1 / 28.9 | 4.6 / 29.0 | 15.9 / 39.8 |
| 长文档 | 96 | **35.3** / 109 | **5.3** / 87 | 24.5 / 88 |
| 长文档 | 384 ★ | **405.7** / 478 | 144.2 / 368 | **48.0** / 372 |
| 长文档 | 576 ★ | **650.7** / 727 | 331.5 / 554 | **219.9** / 546 |
| 超长 | 2 | 5.5 / 10.1 | 5.5 / 10.2 | 19.6 / 35.4 |
| 超长 | 16 | 15.9 / 67.9 | 20.7 / 68.2 | 69.5 / 178 |
| 超长 | 48 | **166** / 280 | **26.9** / 198 | 91.7 / 301 |
| 超长 | 128 ★ | **664.5** / 762 | **37.2** / 557 | 145.8 / 729 |
| 超长 | 192 ★ | **1068.5** / 1185 | **138.5** / 861 | 518.6 / 1103 |
| 长生成 | 1024 ★ | 20.6 / 195 | **2.0** / 24.8 | 8.9 / 16.5 |

![图 6 TTFT p50 与 p99](figures/fig6_ttft.png)

*图 6 TTFT p50 与 p99（对数轴，柱高的视觉差距小于实际倍数）*

- TP8 在 KV 装满后排队最久：长文档 c=96 的 TTFT p50 为 35.3 s、超长 c=48 为 166 s，继续恶化到长文档 c=576 的 651 s、超长 c=192 的 1069 s。DCP 在长文档 c=576、超长 c=192 分别为 332 s 和 138 s；超长 c=128 只有 37 s（对 TP8 的 664 s）。
- 长文档 c=384/576 上 DPA 的 TTFT p50 反而最低（48 s / 220 s，对 DCP 的 144 s / 332 s）（可能是 8 个 rank 分摊请求、prefill 并行度高，**推断**）；但它的 p99 与 DCP 相当，最慢的请求一样慢。
- DPA 在没有容量压力时 TTFT 也偏高（长文档 c=8：8.9 对 4.2 s；超长 c=2：19.6 对 5.5 s），与单请求 prefill 慢一致。
- 长生成 c=1024：TP8 的 KV 打满，TTFT p50 20.6 s（p99 195 s）；DCP 2.0 s、DPA 8.9 s，DCP 最低。

#### TPOT p50 / p99（毫秒）

| 场景 | 并发 | TP8 | DCP | DPA |
|---|---|---|---|---|
| 短对话 | 16 | 12.5 / 13.2 | 18.0 / 18.5 | 15.4 / 16.3 |
| 短对话 | 1024 | 97 / 99 | 134 / 136 | **49 / 66** |
| 长文档 | 32 | 79 / 84 | 71 / 77 | 59 / 96 |
| 长文档 | 96 | 166 / 170 | 196 / 204 | 173 / 217 |
| 长文档 | 384 ★ | 166 / 179 | 480 / 490 | 683 / 739 |
| 超长 | 16 | 89 / 96 | 71 / 84 | 130 / 176 |
| 超长 | 48 | 129 / 135 | 215 / 234 | 214 / 301 |
| 超长 | 128 ★ | 130 / 137 | 563 / 582 | 625 / 686 |
| 超长 | 192 ★ | 130 / 141 | 742 / 758 | 652 / 756 |
| 长生成 | 256 | 33.7 / 34.0 | 41.9 / 42.1 | **25.1 / 25.7** |
| 长生成 | 1024 ★ | 79.6 / 131 | 102.6 / 103.1 | **37.8 / 40.2** |

![图 7 TPOT p50 与 p99](figures/fig7_tpot.png)

*图 7 TPOT p50 与 p99*

- DCP 的 TPOT 多数点高于 TP8（短对话 c=16：18.0 对 12.5 ms），是固定通信开销。但长上下文高并发点要小心解读：超长 c=48 为 215 对 129 ms，部分原因是 DCP 同时跑的请求更多、批量更大，而 TP8 的其余请求在排队，不能直接当作 DCP 更慢。补测把这一现象推到极致：超长 c=128/192 时 DCP 同时服务的请求最多，TPOT 达 563 / 742 ms（TP8 约 130 ms）。
- DPA 在短上下文高并发时 TPOT 最低（长生成 c=1024：38 对 80 ms；短对话 c=1024：49 对 97 ms），在长上下文则明显最高（超长 c=128：625 ms）。同样不能脱离吞吐单看。
- 多数点 p50 与 p99 贴得很近，说明 decode 步长稳定；DPA 的 p99 与 p50 差距更大。

#### ITL p99（毫秒，token 间隔的长尾，反映 decode 卡顿）

| 场景 | 并发 | TP8 | DCP | DPA |
|---|---|---|---|---|
| 短对话 | 1024 | 361 | 397 | **188** |
| 长文档 | 32 | 544 | 533 | **2,176** |
| 长文档 | 96 | 597 | 585 | **3,485** |
| 长文档 | 384 ★ | 597 | 618 | **3,864** |
| 超长 | 16 | 966 | 966 | **4,866** |
| 超长 | 48 | 1,010 | 1,067 | **6,663** |
| 超长 | 128 ★ | 1,013 | 1,164 | **7,701** |
| 超长 | 192 ★ | 1,018 | 1,185 | **7,707** |
| 长生成 | 1024 ★ | 337 | 375 | **128** |

![图 8 ITL p99](figures/fig8_itl.png)

*图 8 ITL p99*

- DPA 在含长 prefill 的场景下 token 间隔长尾达到秒级：长文档 c=96 为 3.5 s，超长 c=48 为 6.7 s，超长 c=128/192 达 7.7 s，约为 TP8 的 5.8~7.6 倍；TP8 与 DCP 基本一致（约 0.5~1.2 s）。
- 一个与数据相符的**推断**：MoE 的 all-to-all 每步需要各 rank 同步，某个 rank 做长 prefill 时拖住其余 rank 的 decode。DPA 的 ITL p99 随并发继续恶化（长文档 c=384 为 3.9 s），而 TP8/DCP 停在 0.6~1.2 s，进一步支持这一解释。
- 只有 prefill 很短的点（短对话 c=1024、长生成 c=1024），DPA 的 ITL p99 最低（188 ms、128 ms），也支持这一解释。

### 3.5 KV 峰值水位

KV 水位取时间峰值；DPA 为"平均 / 最忙 rank"。

| 点 | TP8 | DCP | DPA（平均 / 最忙 rank） |
|---|---|---|---|
| 短对话 c=1024 | 68.2% | 9.8% | 12.5% / 13.0% |
| 长文档 c=32 | 47.5% | 6.0% | 8.6% / 18.8% |
| 长文档 c=96 | **99.9%** | 18.3% | 26.4% / 33.0% |
| 长文档 c=384 ★ | **100%** | 46.4% | 99.1% / **100%** |
| 超长 c=16 | 71.8% | 9.1% | 13.1% / 37.8% |
| 超长 c=48 | **98.5%** | 27.5% | 39.6% / 52.3% |
| 超长 c=128 ★ | **100%** | 71.8% | 98.3% / **100%** |
| 超长 c=192 ★ | **100%** | 92.6% | 98.3% / **100%** |
| 长生成 c=1024 ★ | **100%** | 29.9% | 41.5% / 42.5% |

![图 9 长上下文高并发点：TTFT p50、ITL p99、KV 峰值](figures/fig4_saturation.png)

*图 9 长上下文高并发点（含饱和区补测）：TTFT p50、ITL p99、KV 峰值*

三个指标放在同一张图里对照，但含义不同：**TTFT 反映排队，ITL 反映 decode 卡顿，两者不是因果关系**。TP8 的 TTFT 随并发从 35 s 涨到 1069 s，ITL p99 却一直在 0.6~1.0 s；DPA 的 ITL p99 高，来自长 prefill 拖住其余 rank 的 decode（4.3 节），不是排队。

- 图里五个点 TP8 的 KV 全部用到 99%~100%，TTFT p50 随并发一路升高：35 s（长文档 c=96）→ 406 s（c=384）；166 s（超长 c=48）→ 665 s（c=128）→ 1069 s（c=192）。
- DCP 的 KV 水位随并发从 18% / 28% 升到 46% / 72% / 93%，TTFT p50 从 5.3 s / 26.9 s 升到 144 s / 37 s / 138 s，仍只有 TP8 的 1/2.8 ~ 1/17.9；ITL 始终与 TP8 持平（约 0.6~1.2 s）。解读见 4.2。
- DPA 在 c=96、c=48 时 KV 水位不高（26%、40%），ITL p99 已达 3.5 s、6.7 s（中间图）；补测点最忙 rank 打满（右图），ITL p99 达 7.7 s。解读见 4.3。

![图 10 各点 KV 使用率峰值](figures/fig9_kv_peak.png)

*图 10 各点 KV 使用率峰值*

- 同样的负载，DCP 的水位只有 TP8 的约 1/4~1/8（长文档 c=96：18% 对 100%；超长 c=16：9% 对 72%），因为池大了 7.92 倍。
- DPA 的水位各 rank 不均衡：超长 c=16 时均值 13%、最忙 rank 38%，约 2.9 倍；短对话则很均衡。
- 长生成 c=1024（短提示、长输出，KV 压力来自输出长度）：只有 TP8 打满，DCP 用 30%，DPA 用 41%。
- TP8 在长文档 c=32 已用到 48%，超长 c=16 为 72%，c=96 / c=48 打满，与 3.3 节里长上下文吞吐增长在这里变平一致。

## 4. 分析

### 4.1 容量：DCP 接近理论 8 倍，DPA 只有 5.5 倍

KV 池的大小由每卡最终分到的 KV 显存决定。启动日志里有两个数：加载权重后的**初始估计**（`Available KV cache memory`：159.98 / 158.85 / 122.35 GiB），和预热、捕获 CUDA graph 之后按实测重新定的**实际池**（`Extended KV cache`：150.95 / 149.52 / 103.65 GiB，每块 64 token）。池的 token 数由后者决定：36,039 块 × 64 = 2,306,496（TP8）；DPA 24,746 块 × 64 = 1,583,744 每 rank。

每卡显存预算都是 246.27 GiB（`gpu_memory_utilization` 0.92 × 267.69），扣掉各项开销，剩下的才是 KV 池：

| 每卡 GiB | TP8 | DCP | DPA | DPA 比 TP8 多 |
|---|---|---|---|---|
| 权重 | 79.74 | 79.74 | 96.09 | **+16.35** |
| 其他 non-torch | 1.97 | 3.10 | 5.25 | +3.3 |
| 临时激活预留 | 7.20 | 6.98 | 25.62 | **+18.4** |
| CUDA graph | 5.84 | 6.10 | 14.82 | **+9.0** |
| **KV 池** | **150.95** | **149.52** | **103.65** | **−47.3** |

（各项相加与预算相差 0.6~0.8 GiB，未归类。）

- **DCP 7.92 倍**（理论 8 倍）：开销与 TP8 几乎一样，每卡 KV 池 149.52 对 150.95 GiB，不再复制 KV，所以池几乎正好是 8 倍：35,697 块 × 8 ÷ 36,039 块 = 7.92。
- **DPA 5.49 倍**：同样不复制 KV，但每卡 KV 池只有 103.65 GiB，是 TP8 的 69%，8 × 0.69 = 5.49。少掉的 47.3 GiB 来自四项：
  1. **权重复制 +16.35**：attention 权重每卡一整份，不再 8 路切分（加载 96.09 对 79.74 GiB）。
  2. **激活预留 +18.4**：峰值激活实际分配 22.58 对 4.58 GiB。原因是**推断**：DPA 的 MoE 用 all-to-all，每卡既处理自己的 token，又接收其他 7 个 rank 路由到本卡专家的 token，缓冲区更大；TP8/DCP 没有 all-to-all。
  3. **CUDA graph +9.0**：捕获占 14.82 对 5.84 GiB，原因未查。
  4. **non-torch +3.3**：可能含 FlashInfer one-sided NVLink 的缓冲区，日志没有直接标出。
- **为什么不能用初始估计折算**：按初始估计折算，DPA 应约 6.1 倍（122.35 对 159.98 GiB），与实测 5.49 倍差约 10%。差距来自初始估计本身：它发生在预热和 CUDA graph 之前，对 DPA 少算了约 18.7 GiB（激活和 CUDA graph 后来占掉的），对 TP8 只少算 9 GiB，所以会高估 DPA。用最终的实际池算，正好是 5.49 倍。
- DPA 的池是**分 rank 的**：请求不能跨 rank，所以"12.08 倍并发上限"是每个 rank 的。

### 4.2 DCP：什么时候赚，什么时候亏

**亏：固定的每步通信开销**（实测）

单请求 TPOT 比 TP8 慢 3.9 / 3.1 / 2.1 ms（输入 1K / 32K / 100K），prefill 速度与 TP8 相同，与每层多 3 次 DCP 组集合通信的机制一致。短上下文、没有容量压力的场景里它就是纯开销：短对话慢 25%~29%，长生成在 TP8 未装满时慢 19%~21%（c=512 收窄到 11%）。上下文越长、KV 压力越大，这个差距越小。

**赚 1：TP8 的 KV 装满时，DCP 基本不因 KV 排队**（水位与 TTFT 为实测，"不排队"为据此的推断）

| 点 | TP8 KV 峰值 | TTFT p50：TP8 → DCP | 吞吐 |
|---|---|---|---|
| 长文档 c=96 | 99.9% | 35.3 s → 5.3 s（6.6×） | +20% |
| 超长 c=48 | 98.5% | 166 s → 26.9 s（6.2×） | +26% |

此时 DCP 的 KV 水位只有 18%~28%，请求基本一来就能被调度，不再因 KV 不足而等待，TTFT p50 因此大幅下降。需要注意：

1. "不排队"只指不因 KV 不足而排队。DCP 的 p99 TTFT 仍有 87 s 和 198 s（TP8 为 109 s 和 280 s），说明仍有请求在等，只是 p50 上不再等 KV。
2. 本实验没有直接测等待队列长度（如 `num_requests_waiting`），是由"TP8 的 KV 满且 TTFT 很高、DCP 的 KV 有大量空位且 TTFT 低"推断的。
3. DCP 并非永不排队：并发推到它自己的 KV 接近装满（约 93%）时它也会排队，见赚 2。

**赚 2：并发推到 DCP 自己快装满时，优势反而扩大**（补测）

补测把并发推到 TP8 装满的 4~8 倍，DCP 的 KV 最高用到 93%，但相对 TP8 的优势不但保持，还从 +20%~26% 扩大到 +28%~34%：

| 点 | TP8 KV | DCP KV | 吞吐 | TTFT p50：TP8 → DCP |
|---|---|---|---|---|
| 长文档 c=384 | 100% | 46% | +28% | 406 s → 144 s |
| 长文档 c=576 | 100% | 46% | +29% | 651 s → 332 s |
| 超长 c=128 | 100% | 72% | +33% | 664 s → 37 s |
| 超长 c=192 | 100% | 93% | +34% | 1069 s → 138 s |

原因（**推断**）：DCP 的池大 7.92 倍，同时能跑的请求多得多，每步批量更大（代价是 TPOT 更高：超长 c=128 达 563 对 130 ms），整机吞吐因此更高。长生成 c=1024 上 DCP 也反超 TP8（+9%）：TP8 的 KV 在 c=512 就打满、吞吐封顶，DCP 才用 30%。

**赚 3：TP8 的 KV 还没满时，DCP 也可能更快**（实测现象，机制为推断）

长文档 c=32、超长 c=16 这两个点 TP8 的 KV 分别只有 47.5% 和 71.8%，没满，但 DCP 的 TPOT 已经更低（71 对 79 ms，71 对 89 ms），对应吞吐 +9% 和 +13%。而短对话、长生成的 TPOT 却是 DCP 更差。与数据一致的**推断**是：

- DCP 的好处是每卡每步读取的 KV 只有 1/8，**节省量随"在途总 token 数"增长**；
- DCP 的开销与每步的**序列数**（Q、输出的通信量）有关，不依赖上下文长度。

所以平均上下文越长、序列数越少，DCP 越划算；短上下文、序列多（短对话 c=1024）则开销占优。这一解释没有用 profile 验证。

**交叉点**：长文档在 c=8（-6%）到 c=32（+9%）之间，超长上下文在 c=2（-10%）到 c=16（+13%）之间，即 TP8 的 KV 大约用到一半左右开始；长生成在 TP8 装满之后（c=512 与 c=1024 之间）。但这些差距有的小于 10%，不应当作精确边界。

**怎么读这些 TTFT：等待被转移了，不是每个请求整体变快**

TTFT 降 6 倍，吞吐却只 +20%，原因有三层：

1. **TTFT = 排队等待 + prefill 本身。** 长文档 32K 的单请求 prefill 约 1 s（3.2 节），而 TP8 在 c=96 时 TTFT p50 是 35.3 s，超长 c=48 时是 166 s（单请求 100K 约 4.5 s），差出来的基本是排队，主因是 KV 池装满后新请求进不来。但排队并不全因 KV：每步 token 预算（16384）有限，并发请求同时到达时 prefill 算力也要排队（TP8 在长文档 c=32 时 KV 只用 48%，TTFT p50 也有 4.1 s，就不是 KV 造成的）。两者各占多少没有拆开测，"主因是 KV"是推断。
2. **两者都顶到了各自的吞吐上限。**

   | 长文档并发 | TP8 | DCP |
   |---|---|---|
   | 96 | 392 | 469 |
   | 384 ★ | 396 | 508 |
   | 576 ★ | 398 | 513 |

   TP8 停在约 396；DCP 在 c=384、576 时 KV 只用 46%，吞吐也不再涨，停在约 510，所以不是 KV 限制，c=96 时已到上限的约 91%。上限是算力、显存带宽还是每步开销，没做 profile，只能说是"每步处理能力的瓶颈"（**推断**）。
3. **总时间只差一点，差别在花在哪。** 本实验是闭环压测，始终有 c 个请求在系统里，每个请求待的总时间 ≈ 并发数 ÷ 请求吞吐（Little 定律）。长文档 c=96：TP8 为 96 ÷ 0.765 ≈ 125 s，DCP 为 96 ÷ 0.915 ≈ 105 s，只差约 17%。

   | | TTFT p50 | TPOT p50 | 大致构成 |
   |---|---|---|---|
   | TP8 | 35.3 s | 166 ms | 先排队约 35 s，再以较快的速度 decode |
   | DCP | 5.3 s | 196 ms | 几乎不排队，但同时跑的请求多，每个 decode 得更慢 |

DCP 的 KV 池大，能同时跑更多请求，等待从"排队"变成了"和更多请求一起慢慢 decode"。所以 TTFT 降 6 倍主要反映**等待被转移**。把 TTFT 与 TPOT × 输出长度相加，粗估端到端（只用 p50，仅作量级参考）：

| 点 | TP8 | DCP | DPA |
|---|---|---|---|
| 长文档 c=96（输出 512） | 约 120 s | 约 106 s | 约 113 s |
| 长文档 c=384（输出 512，补测） | 约 491 s | 约 390 s | 约 398 s |
| 超长 c=48（输出 1024） | 约 298 s | 约 247 s | 约 311 s |
| 超长 c=128（输出 1024，补测） | 约 797 s | 约 614 s | 约 786 s |
| 超长 c=192（输出 1024，补测） | 约 1202 s | 约 899 s | 约 1186 s |

![图 11 端到端延迟估算](figures/fig11_e2e.png)

*图 11 端到端延迟估算（TTFT p50 + TPOT p50 × 输出长度，仅作量级参考）*

端到端的改善远小于 TTFT 的改善：第二层两个点 DCP 比 TP8 只好 12%、17%，补测的三个点扩大到 21%、23%、25%。吞吐收益主要来自"让更多请求同时跑"，而不是单个请求变快。DPA 在补测点上与 TP8 接近（超长 c=128/192 只好 1%~2%），只有长文档 c=384 因 TTFT 低而与 DCP 相当（398 对 390 s）。

### 4.3 DPA：两面性

**优势：短上下文、高并发、decode 为主（实测）**

- 短对话 c=1024：吞吐 15,114 tok/s（TP8 的 1.49 倍），TPOT 49 ms（TP8 为 97 ms），ITL p99 也最低。
- 长生成 c=256：吞吐 +32%，TPOT 25 ms 对 34 ms。
- 长生成 c=512/1024：TP8 的 KV 在 c=512 打满、吞吐封顶在 9,000 附近；DPA 继续线性上涨到 25,525 tok/s（**+181%**），TPOT 仍只有 38 ms（TP8 为 80 ms），ITL p99 128 ms（TP8 为 337 ms）。

这是本实验最出乎预期的结果。可能的原因（**推断，没有分离**）：

1. DPA 没有 attention 层的 TP all-reduce，每层通信只剩 MoE 的 all-to-all；
2. 每个 rank 有独立的 `max-num-batched-tokens`（16384）和 `max-num-seqs`（1024）预算，整机预算是 TP8 的 8 倍；
3. TP8 在短对话 c=1024 时恰好顶到 `max-num-seqs=1024` 的上限，可能压低了 TP8 的数；长生成 c=1024 同样受这一上限约束。

后两点是**对比条件不完全对等**，因此"DPA 在高并发短上下文快 49%~181%"应理解为"在各自的默认调度预算下"，而不是纯粹的并行方式差异。

**劣势：长上下文 prefill 慢（实测）、decode 卡顿（实测）**

- 单请求 prefill：1K 慢 2.3×，32K 慢 3.4×，100K 慢 **4.9×**（22.1 对 4.5 s）。差距随长度增大，与"单个请求的 attention 只在一张卡上算（TP1）"一致（**推断**；其余 7 张卡此时没有工作）。
- 低并发长上下文最差：超长 c=2 吞吐只有 TP8 的一半；c=16 仍是 -46%。并发上去后差距缩小（c=48 为 -7%），因为 8 个 rank 都有活干了；但再往上（c=128/192，最忙 rank 已 100%）DPA 就到头了：吞吐只能追平 TP8（+3% / -1%），明显落后 DCP（+33% / +34%）。长文档 c=384/576 虽然最忙 rank 也已打满，仍有 +26%~27%，没有出现超长那样的"追平 TP8"，原因没有查。
- **ITL p99 大幅恶化**：长文档 c=96 为 3.5 s、超长 c=48 为 6.7 s，超长 c=128/192 达 7.7 s，约为 TP8 的 5.8~7.6 倍。与"MoE all-to-all 要求各 rank 同步，某个 rank 做长 prefill 时拖住其余 rank"一致（**推断**）。
- **rank 间负载不均**（实测）：超长 c=16 时 KV 平均 13.1%、最忙 rank 37.8%（约 2.9 倍）；长文档 c=32 为 8.6% 对 18.8%（2.2 倍）。短对话则很均衡（12.5% 对 13.0%）。

**容量在低并发时不是 DPA 的瓶颈，在饱和区是**：长文档 c=96、超长 c=48 时最忙 rank 才 33% 和 52%，劣势来自 prefill 速度与同步；但长文档 c=384、超长 c=128/192 最忙 rank 已 100%，分 rank 的池（请求不能跨 rank）成为先于 DCP 饱和的硬上限。

### 4.4 计划中的三个假设

| 假设 | 结论 | 依据 |
|---|---|---|
| H1：短上下文、没有容量压力时 TP8 最快 | **大部分成立**：低并发下 TP8 在四个场景都最好或并列最好；**但高并发短对话、长生成被 DPA 超过** | 3.3 节 |
| H2：长上下文并发多、TP8 的 KV 装满时，DCP 和 DPA 才有机会 | **DCP 成立且优势随并发扩大；DPA 部分成立** | 长文档 c=96：DCP +20%、DPA +12%；超长 c=48：DCP +26%、DPA -7%；饱和区：DCP +28%~34%，DPA 超长 c=128/192 只追平 TP8 |
| H3：DPA 单请求长上下文延迟较差 | **成立，且比预期严重** | 100K 单请求 TTFT 22.1 s 对 4.5 s |

### 4.5 选型指引

先看**平均上下文长度**和**并发是否高到 TP8 的 KV 会满**：

| 条件 | 推荐 | 注意 |
|---|---|---|
| 并发低，或 KV 不会满 | **TP8** | 延迟最低；不需要 DCP/DPA |
| 长上下文（≥32K）+ 并发高到 TP8 的 KV 将满或已满 | **DCP** | 吞吐 +20%~34%、排队明显缩短；单请求每步多 2~4 ms；实测到 KV 93% 仍保持优势 |
| 短上下文（≤数 K）+ 并发很高，或 decode 为主 | **DPA** | 吞吐可到 +32%~181%；TTFT p50 会变长；**不要用于长上下文低并发** |
| 长上下文、低并发 | TP8（或 DCP） | DPA 在这里最差 |
| 长上下文、并发超过 DPA 单 rank 容量 | DCP | DPA 的最忙 rank 先打满，吞吐退回 TP8 水平 |
| 对 token 间隔抖动敏感且有长 prefill 混入 | 避免 DPA | ITL p99 可达秒级（实测最高 7.7 s） |

**再按业务的延迟容忍度分一层。** 本实验的高并发点是过载压测，TTFT 常到数百秒甚至上千秒，这些点对不同类型的业务意义不同：

| 业务类型 | 关心什么 | 本实验数据怎么用 |
|---|---|---|
| 交互式（聊天、实时 RAG） | p99 TTFT 在秒级 | 短对话 c≤256 三种方案的 p99 TTFT 都约 5~6 s，可接受，此时 DPA 的吞吐更高（c=256 +13%）；长上下文场景只有最低并发点（长文档 c=8、超长 c=2）接近，其余点都超标，不能作为可用工作点，该范围内 TP8 最好 |
| agent / 长任务 | 任务完成时间、单位时间完成的任务数；分钟级 TTFT 可接受 | 高并发点有参考价值（长上下文下 DCP +20%~34%，短上下文高并发下 DPA 领先）。但**不能直接套用**：全程关了 prefix caching、用随机输入，真实 agent 会反复复用长上下文；agent 的步骤是串行的，每步延迟会累加，没有测多步任务 |
| 离线批处理 | 只看吞吐 | 直接适用，按上表选 |

另外要注意：**DCP 的 KV 池大 7.92 倍，不等于能多扛约 8 倍并发**。长文档 c=384 时 DCP 的 KV 只用 46%，TTFT p50 已达 144 s，此时瓶颈已是 prefill 算力和每步处理能力，不是 KV。

## 5. 局限与后续验证

**局限**

- **每个点只跑一次，没有测噪声**。差距小于约 10% 视为持平：长文档 c=32 的 DCP（+9%）、长生成 c=64 的 DPA（+1%）、超长 c=48 的 DPA（-7%）、超长 c=128/192 的 DPA（+3% / -1%）、长生成 c=1024 的 DCP（+9%）等都在此范围。
- **每档只有 2~4 个波次**，整档吞吐里起步和收尾占比大，绝对值偏低；三种方案同口径，对比有效，但不是稳态极限。
- **并发点已覆盖三种方案各自的饱和区（长上下文与长生成）**：DCP 最高用到 KV 93%（超长 c=192）、DPA 最忙 rank 100%、TP8 100%。短对话没有补测（受 `max-num-seqs=1024` 限制），DCP 与 DPA 在短对话上的饱和点仍未测到；DCP 在长文档、超长上的真正 100% 水位也没有测到。
- **DPA 的对比条件不完全对等**：每 rank 独立的 `max-num-batched-tokens` / `max-num-seqs` 预算使整机预算是 TP8 的 8 倍，这可能抬高了 DPA 的高并发优势，没有做对照实验。
- **机制分析多为推断**：没有做 profile；DCP 的 direct symmetric-memory 变体是否启用未检查；DPA 的 MoE 后端是 `auto` 选的，没有与其他后端对比；TP8/DCP 的 MoE 通信路径来自静态读代码。DPA 激活预留变大的原因（all-to-all 缓冲区）是推断，CUDA graph 为何多占 9 GiB 未查。
- **高并发点是过载压测，没有做 SLO 分析**：TTFT 常到数百秒，不代表在线可用范围；没有测"满足延迟要求下的最大吞吐"（goodput）。这些点对 agent 长任务、离线批处理有参考价值，对交互式业务不适用（见 4.5）。
- **prefix caching 全程关闭、输入为随机文本**：真实 agent 会反复复用长上下文，开启后 prefill 成本与 KV 占用会不同，三种方案的差距可能改变。没有测 agent 式的多步串行任务。
- **压测客户端可能成为瓶颈**：`bench` 跑在 4 vCPU 的 CPU 节点上，c=1024 或 100K 长提示词下客户端本身可能限制吞吐；本实验没有专门验证这一点（计划里只做了冒烟）。
- 单节点、单模型、单版本；输出长度固定且忽略 EOS，真实业务的长度分布可能不同；没有做输出正确性对照。

**建议的后续验证**（按价值排序）

1. **按延迟要求扫描**：改用固定请求速率（`--request-rate`）而不是固定并发，测每种方案在 p99 TTFT / TPOT 达标时的最大吞吐（goodput），回答交互式场景该选哪个。
2. **开启 prefix caching 并模拟 agent**：用带共享前缀的多轮请求复测，并按"多步串行任务"测任务完成时间和单位时间完成的任务数。
3. 固定 `--max-num-seqs` 与每步 token 预算，使 DPA 与 TP8 对等，复测短对话 c=1024 和长生成 c=512/1024，分离"并行方式"与"调度预算"。
4. 对关键点（长文档 c=32/96/384、超长 c=16/48/192）各重复 3 次，量出噪声。
5. 补测短对话的饱和区，画完整曲线。
6. 对 DCP 的单步时间、DPA 的 rank 同步等待做 profile，验证 4.2、4.3 中的推断；并确认 DCP 在长文档 c=384 时的瓶颈（prefill 算力 / 每步开销 / 带宽）。

## 附录 A：三种方案的进程树

来自启动后、压测前的 `snapshot.sh` 快照（`results/<scheme>/process-*/ps.txt`，`ps --forest`）。已去掉前几轮留下的 `<defunct>` 僵尸进程、`resource_tracker` 辅助进程和采集命令本身。

**TP8**：1 个 API Server（主进程）、1 个调度器、8 个 Worker

```
vllm serve ...                          # API Server（主进程）
└─ VLLM::EngineCore                     # 调度器，1 个
   ├─ VLLM::Worker_TP0_EP0              # 每卡 1 个 Worker，TP 与 EP 同为 8 路
   ├─ VLLM::Worker_TP1_EP1
   ├─ ...
   └─ VLLM::Worker_TP7_EP7
```

**DCP**：与 TP8 相同，只是 Worker 名里多了 DCP 编号

```
vllm serve ... --decode-context-parallel-size 8
└─ VLLM::EngineCore
   ├─ VLLM::Worker_TP0_DCP0_EP0
   ├─ ...
   └─ VLLM::Worker_TP7_DCP7_EP7
```

**DPA**：8 个调度器、每个调度器 1 个 Worker，另有 8 个 API Server 和 1 个 DPCoordinator

```
vllm serve ... --data-parallel-size 8   # 主进程
├─ VLLM::DPCoordinator                  # DP 协调进程（推断：在各 rank 间分发请求、同步状态）
├─ VLLM::EngineCore_DP0                 # 调度器，每个 rank 一个
│  └─ VLLM::Worker_DP0_EP0              # 每个 rank 只有 1 个 Worker（1 张卡）
├─ VLLM::EngineCore_DP1
│  └─ VLLM::Worker_DP1_EP1
├─ ...
├─ VLLM::EngineCore_DP7
│  └─ VLLM::Worker_DP7_EP7
├─ VLLM::APIServer_0                    # 8 个 API Server，对外都监听同一端口
├─ ...
└─ VLLM::APIServer_7
```

| | TP8 | DCP | DPA |
|---|---|---|---|
| API Server | 1（主进程） | 1（主进程） | 8（+1 DPCoordinator） |
| EngineCore（调度器） | 1 | 1 | 8 |
| Worker | 8 | 8 | 8 |

## 附录 B：环境搭建与复现

### B.1 创建集群与部署

命令按现有集群属性（`doctl kubernetes cluster get` 的输出）整理，**并非当时的实际执行记录**；`--ha` 依据集群 `ha: true` 补上，GPU 规格需账号已开通对应配额。

``` bash
doctl kubernetes cluster create rs-sfo2-dcp-solutions \
  --region sfo2 --version 1.37.2-do.0 --ha \
  --node-pool "name=rs-cpu-pool;size=s-4vcpu-16gb-320gb-intel;count=2" \
  --node-pool "name=rs-b300x8-pool;size=gpu-b300x8-2304gb-fabric-contracted;count=1" \
  --tag "rs-test"

doctl kubernetes cluster kubeconfig save rs-sfo2-dcp-solutions   # context: do-sfo2-rs-sfo2-dcp-solutions
kubectl get nodes -o wide                                        # 3 个节点 Ready

kubectl apply -f server.yaml      # Service `server`（8000）+ StatefulSet `server`（1 副本）
kubectl apply -f bench.yaml       # 压测 Pod `bench`
kubectl get pods -o wide          # server-0 在 GPU 节点，bench 在 CPU 节点
```

GPU 节点带 `nvidia.com/gpu:NoSchedule` 污点，所以没有 toleration 的 `bench` 自然落在 CPU 节点。`bench.yaml` 是同镜像的 Pod，2–3 vCPU、6–8 GiB，结果目录用 hostPath `/root/bench`。

### B.2 文件清单

脚本、yaml、`csv/`、`figures/`、`results/` 都在同一个实验目录里，本文就是其中的 `decode-context-parallelism.md`：

| 文件 | 作用 |
|---|---|
| `server.yaml`、`bench.yaml` | 部署基座 Pod 与压测 Pod |
| `snapshot.sh` | 采集进程快照：`./snapshot.sh <tp8\|dcp\|dpa> [pod] [日志路径]`，结果写到 `results/<scheme>/process-<时间戳>/` |
| `bench.sh`、`run_scheme.sh` | 压测：`./bench.sh <scheme> <single\|chat\|doc\|long\|gen> [点...]`；`./run_scheme.sh <scheme> [场景...]` 跑完整矩阵 |
| `run_extra.sh`、`extra_driver.sh` | 饱和区补测：`./run_extra.sh <scheme>`，跑长生成 c=512/1024、长文档 c=384/576、超长 c=128/192；`extra_driver.sh` 是接力脚本：等 DCP 补测结束后，同步结果、切换到 DPA 并跑 DPA 补测 |
| `figures/plot.py` | 由 `csv/*.csv` 生成全部图表（`figures/fig*.png`） |
| `results/{tp8,dcp,dpa}/` | 原始数据：`startup.log`、进程快照、每个场景的 `summary.csv`（含补测点）、`c*.json`、`c*.kv`、`c*.raw.log`、`run.log`；`results/extra_driver.log` 是补测总日志 |

### B.3 手工执行步骤（每种方案重复一次）

以下命令在能访问集群的机器上执行（本实验是跳板机 nuc），`<scheme>` 取 `tp8`、`dcp`、`dpa`，`cd` 到实验目录。每种方案只启动一次，所有测试跑完再切换，顺序 TP8 → DCP → DPA。

**步骤 0：确认环境干净**

``` bash
kubectl get pod server-0 bench                       # 都应为 Running
kubectl exec server-0 -- nvidia-smi --query-gpu=index,memory.used --format=csv
# 8 张卡显存应接近 0 MiB；若不是，说明有旧服务在跑，先做步骤 6
```

`server-0` 的 PID 1 是 `sleep infinity`，不回收子进程，所以会有大量 `<defunct>` 僵尸进程。无害，脚本已排除；Pod 重启后会清空。

**步骤 1：启动服务**（参数见 2.2 节，三种方案只有并行参数不同）

``` bash
kubectl exec server-0 -- bash -c 'nohup vllm serve deepseek-ai/DeepSeek-V3 \
  --trust-remote-code --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 131072 --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 16384 --max-num-seqs 1024 --no-enable-prefix-caching \
  > /root/vllm-<scheme>.log 2>&1 & echo started'
# 上面是 tp8 的参数；dcp 加 --decode-context-parallel-size 8；
# dpa 把 --tensor-parallel-size 8 换成 --data-parallel-size 8
```

必须后台启动（`nohup … &`），前台的 `exec` 会话断开会杀掉服务。日志写在 Pod 内 `/root/vllm-<scheme>.log`（Pod 重启会丢，步骤 5 会拷出来）。

**步骤 2：等待就绪**（日志出现 `Application startup complete.`；本实验 TP8 首次约 10 分钟含编译，DCP 约 5 分钟，DPA 约 7.5 分钟）

``` bash
kubectl exec server-0 -- bash -c 'until grep -q "Application startup complete" /root/vllm-<scheme>.log; do sleep 10; done; echo ready'
# 超过 15 分钟仍未就绪，看日志末尾排查：
kubectl exec server-0 -- tail -30 /root/vllm-<scheme>.log
```

**步骤 3：采集进程快照**

``` bash
./snapshot.sh <scheme> server-0 /root/vllm-<scheme>.log
cat results/<scheme>/process-*/summary.txt   # 看进程个数是否与附录 A 一致
```

若 `summary.txt` 提示"未发现运行中的 vLLM 进程"，说明服务还没起来或已退出，回到步骤 2 检查。

**步骤 4：采集容量数字**（从启动日志读，对应 3.1 节的容量表）

``` bash
kubectl exec server-0 -- grep -a -E "Model loading took|Available KV cache memory|GPU KV cache size" /root/vllm-<scheme>.log | cut -c1-200 | sort -u
```

**步骤 5：把启动日志拷出存档**

``` bash
mkdir -p results/<scheme>
kubectl exec server-0 -- cat /root/vllm-<scheme>.log > results/<scheme>/startup.log
```

**步骤 6：停止服务并确认释放**（切换到下一个方案前必做）

``` bash
kubectl exec server-0 -- pkill -f "vllm serve"
sleep 20
kubectl exec server-0 -- nvidia-smi --query-gpu=index,memory.used --format=csv   # 应回到接近 0 MiB
```

**步骤 7：部署压测脚本到 bench Pod**（每次改脚本后重做）

``` bash
for f in bench.sh run_scheme.sh; do
  kubectl exec -i bench -- bash -c "cat > /root/$f && chmod +x /root/$f" < $f
done
kubectl exec bench -- curl -sf http://server:8000/health && echo "server 可达"
```

**步骤 8：单请求延迟**

``` bash
kubectl exec bench -- /root/bench.sh <scheme> single      # 输入 1K / 32K / 100K，各 5 条，并发 1
kubectl exec bench -- cat /root/bench/<scheme>/single/summary.csv
```

**步骤 9：场景矩阵**（耗时长，后台跑）

``` bash
kubectl exec bench -- bash -c 'nohup /root/run_scheme.sh <scheme> chat doc long gen > /dev/null 2>&1 &'
kubectl exec bench -- tail -f /root/bench/<scheme>_run.log          # 看进度
# 只补跑某个点：kubectl exec bench -- /root/bench.sh <scheme> doc 64 128
# 先看命令不执行：kubectl exec bench -- env DRY_RUN=1 /root/bench.sh <scheme> doc
```

跑完后看每个场景的 `summary.csv`；失败的点不会写入，日志里有 `!!!` 标记。

**步骤 10：把结果拷回**（停服务之前或之后都可以，结果在 bench Pod 所在节点的 hostPath 上）

``` bash
kubectl exec bench -- tar -C /root/bench -cf - <scheme> | tar -C results -xf -
```

### B.4 饱和区补测步骤（第三层，每种方案重复）

在第二层跑完之后，对每种方案再做一次（顺序 TP8 → DCP → DPA）：

``` bash
# 0) 部署脚本（只需一次，之后改脚本再做）
kubectl exec -i bench -- bash -c "cat > /root/run_extra.sh && chmod +x /root/run_extra.sh" < run_extra.sh

# 1~2) 启动服务、等待就绪：同 B.3 步骤 1~2（补测不需要再采进程快照）

# 3) 后台跑补测，看进度
kubectl exec bench -- bash -c 'nohup /root/run_extra.sh <scheme> > /dev/null 2>&1 &'
kubectl exec bench -- tail -f /root/bench/<scheme>_extra.log

# 4) 拷结果（会覆盖同名文件，原有的 c2/c16/c48 等不受影响；点追加到各场景原有的 summary.csv）
kubectl exec bench -- tar -C /root/bench -cf - <scheme> | tar -C results -xf -

# 5) 停服务：同 B.3 步骤 6
```

本实验中 TP8、DCP 的补测按上述步骤手工启动；DCP 补测结束后由 `extra_driver.sh` 接力（等 DCP 完成 → 同步结果 → 停服务 → 启动 DPA → 跑 DPA 补测 → 同步结果），日志在 `results/extra_driver.log`：DCP 补测于 2026-12-13 19:01 结束，DPA 补测 19:09 开始、21:33 结束（约 2.4 小时）。

### B.5 压测脚本的可调参数与耗时提示

- `MULT=`：每档请求数 = MULT × 并发（默认 chat 4 / doc 3 / long 2 / gen 2，最少 8 条）；`NUM_PROMPTS=` 直接指定每档请求数。
- `SAVE_DETAILED=1`：保存逐请求明细（单请求场景默认开，其余默认关，文件很大），需要稳态分析时用。
- `DRY_RUN=1`：只打印将要执行的命令，不发请求。
- 总 prefill 量 = 请求数 × 平均输入长度，长文档约 1300 万、超长约 1400 万 token。**DPA 的长上下文 prefill 明显更慢**，同样的点会长几倍；需要缩短时用 `NUM_PROMPTS` 压低请求数，并在结论里注明，不要删点。
- 压测客户端在 CPU 节点上，c=1024 或 100K 长提示词时先冒烟再放量。
