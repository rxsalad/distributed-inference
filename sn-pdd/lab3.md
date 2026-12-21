# Lab3:1P1D + vllm-router 的额外时延与 KV 传输

> **目的**:只看 **1 个 Prefill + 1 个 Decode(各 TP1、各独占 1 张 GPU)+ 1 个 vllm-router(PD 模式、NIXL)**,回答两件事:
> 1. 相对「聚合 + router」,PD 路径多出来的时延**由哪些部分组成、各占多少**;
> 2. **KV cache 多大、传输得多快**,传输被切成多少个 descriptor,descriptor 数量怎样影响传输时间。
>
> **状态**:已执行(2026-12-20),结论见 [§1](#1-问题与结论),结果见 [§4](#4-结果)。聚合基线不重测,直接取 `lab2.md` 的数据(router 普通模式 → 单个 vLLM)。PD 的价值与度量口径见 `pd-disaggregation-overview.md`;router 的两阶段协议见 `vllm-router.md` §3.2。
>
> **符号**:P / D = Prefill / Decode 实例;ISL / OSL = 输入 / 输出 token 数;N = 某个请求的 prompt 长度,位置从 0 到 N−1;t₁ = 第一个输出 token(位置 N);TTFT / TPOT = 首 token 时延 / 之后每个 token 的间隔;R-T / R-I = 经 router 的 PD 路径,prompt 为文本 / token id。

## 目录

- [1. 问题与结论](#1-问题与结论)
  - [1.1 核心结论](#11-核心结论)
  - [1.2 对优化的启示](#12-对优化的启示)
  - [1.3 问题与结论对照](#13-问题与结论对照)
- [2. 背景:PD 路径上多出来哪些时延](#2-背景pd-路径上多出来哪些时延)
  - [2.1 请求在 router PD 模式下的流程](#21-请求在-router-pd-模式下的流程)
  - [2.2 额外时延的构成(与聚合相比)](#22-额外时延的构成与聚合相比)
  - [2.3 D 为什么要完整 prompt、还要重算最后一个 token](#23-d-为什么要完整-prompt还要重算最后一个-token)
  - [2.4 KV cache 尺寸与 descriptor 的基础公式](#24-kv-cache-尺寸与-descriptor-的基础公式)
- [3. 实验设计](#3-实验设计)
  - [3.1 拓扑与部署](#31-拓扑与部署)
  - [3.2 两种 prompt 形式与差分法](#32-两种-prompt-形式与差分法)
  - [3.3 实验点](#33-实验点)
  - [3.4 采集](#34-采集)
  - [3.5 分析规则](#35-分析规则)
- [4. 结果](#4-结果)
  - [4.1 自测结果](#41-自测结果)
  - [4.2 首 token 流程核对](#42-首-token-流程核对)
  - [4.3 P1:c=1 的额外时延与分解](#43-p1c1-的额外时延与分解)
  - [4.4 P2:block size 对 KV 传输的影响](#44-p2block-size-对-kv-传输的影响)
  - [4.5 P3:c=64](#45-p3c64)
  - [4.6 P4:GPU 点对点拷贝](#46-p4gpu-点对点拷贝)
  - [4.7 假设检验](#47-假设检验)
- [5. 局限与遗留问题](#5-局限与遗留问题)
- [6. 脚本与复现](#6-脚本与复现)
- [7. 范围外](#7-范围外)

---

## 1. 问题与结论

结论只在 1P1D、TP1、单节点 NVLink、关闭 prefix cache、c=1(并发点除外)下成立,边界见 [§5](#5-局限与遗留问题)。细节与出处见 [§4](#4-结果)。

### 1.1 核心结论

**一句话**:1P1D + router 相比「聚合 + router」,首 token 时延(TTFT)在 c=1 时多 **116 / 254 / 534 ms**(1K / 8K / 32K 输入),decode 速度(TPOT)不变。额外时延的**两大块是"多一次分词"和"KV 传输"**,合计占 60%–82%,**都随 prompt 变长而增大**。

**1. 额外 TTFT 有多少**

| 输入长度 | 聚合 + router(lab2) | PD + router(lab3) | 多出 | 相对 |
|---|---|---|---|---|
| 1K | 79.9 ms | 195.5 ms | **+116 ms** | +145% |
| 8K | 561.3 ms | 814.8 ms | **+254 ms** | +45% |
| 32K | 2631 ms | 3165 ms | **+534 ms** | +20% |

绝对值随长度增长,相对比例下降(聚合本身的 prefill 涨得更快)。TPOT 没有变化,端到端的差等于 TTFT 的差。

**2. 额外时延由什么组成**

| 输入长度 | 多出的一次分词 | KV 传输 | 其余(D 侧其余 + P 侧与转发) | 合计 |
|---|---|---|---|---|
| 1K | 17 ms(15%) | 52 ms(45%) | 47 ms(41%) | 116 ms |
| 8K | **108 ms(43%)** | **88 ms(35%)** | 58 ms(23%) | 254 ms |
| 32K | 223 ms(42%) | 215 ms(40%) | 96 ms(18%) | 534 ms |

- **8K 的数是实测**(分词 108 ms 来自 R-T 与 R-I 的差);1K、32K 的分词用 lab2 的单次分词耗时估计,传输取各点实测,"其余"是总额减去前两项。
- **分词近似正比于长度**(约 7 µs/token);**传输的字节数正比于长度,但耗时不是**:1K 就要 52 ms,其中约 45–50 ms 是固定开销,所以短 prompt 上传输占比最大,长 prompt 上分词与传输各占约四成。
- "其余"随长度缓慢增长(47 → 58 → 96 ms)。

**3. 分词是 PD 路径的实现产物,可以消除**:文本 prompt 在 P、D 各分词一次(聚合只有一次),多出的那一次在 8K 下约 108 ms,与 lab2 的单次分词(100 ms)吻合。客户端直接发 token id 就没有分词,代价是分词挪到客户端。

**4. KV 传输远没有用满硬件**
- **字节数**:256 KiB/token(8K = 2 GiB,32K = 8 GiB),与理论值完全一致。
- **速度**:默认 block 下 8K 为 24.6 GB/s,最好(block 256)38.6 GB/s,32K 为 40 GB/s;GPU 点对点整块拷贝为 758 GB/s,所以只用到 **3%–5%**。
- **原因**:不是带宽,而是约 **45–50 ms 的固定开销**加上每个 descriptor 的开销(约 7 µs);descriptor 是每块每层一个;8K、32K 下合并后实际数为"块数 × 64 层"的 54%–84%(1K 只有 16 块,没有合并)。
- **block size**:64 → 256 使传输耗时降约 39%(90.6 → 55.6 ms),TTFT 少约 32 ms;128 已拿到大部分收益;512 反而回升,原因未查清。

**5. 流程与正确性**:router 先发 P(`max_tokens=1`)、后发 D,两次串行;客户端的首 token 来自 D,P 采出的 token 既不返回也不传给 D;D 收到完整 prompt,只重算最后 1 个 token(不是整块);经 PD 路径的输出与聚合逐字符一致(4/4)。

**6. 并发**:c=64(8K→128)时 1P1D 受限于 P,P 前面平均排 49 个请求,TTFT 约 27 s;TPOT 仍为 15.7 ms;传输耗时约为 c=1 的 1.5 倍;无 KV 过期、无失败。router 的 CPU 约 4%。

### 1.2 对优化的启示

下面是基于上述数据的**推断**,没有逐条验证。

- **长 prompt 先去掉重复分词**:这是长输入下最大、也最容易消除的一块(32K 约 223 ms)。办法是客户端发 token id(R-I,已验证);或 P 把 id 透传给 D,这条只在 chat 接口上有效(手动编排实测 8K 少约 54 ms,见 [§4.1](#41-自测结果)),completions 接口上 D 不会用,router 目前也不转发。
- **block size 取 128–256**:这是传输上最便宜的优化,8K 下省约 30 ms;更大的 block 没有收益,还有碎片等副作用。
- **固定开销是下一个目标**:传输里约 45–50 ms 的固定部分,block size 调不动;短 prompt 上它占额外时延的大头。
- **理论上还有更大的空间(vLLM 现在没做)**:让 P 在完成时就把首 token 返回客户端,D 阶段(8K 下约 146 ms:传输、queue、重算)就不再进 TTFT。
- **高并发下先看 P:D 配比**:本实验的 8K→128 负载,1P1D 是 P 受限,D 很空。

### 1.3 问题与结论对照

| 编号 | 问题 | 结论 | 实验 |
|---|---|---|---|
| **Q1** | 经 router 的 1P1D,TTFT 比「聚合 + router」多多少?随输入长度怎么变?TPOT、端到端呢? | c=1 时 TTFT 多 **116 ms(1K)/ 254 ms(8K)/ 534 ms(32K)**,即 +145% / +45% / +20%;TPOT 无变化,端到端的差等于 TTFT 的差 | P1 |
| **Q2** | 这笔额外 TTFT 由哪些部分组成?哪些是 PD 固有的,哪些可以优化? | 8K 下的 254 ms:**重复分词 108 ms(43%)、KV 传输 88 ms(35%)、D 侧其余 26 ms(10%)、P 侧与转发 33 ms(13%)**。分词发 token id 即可消除;传输可通过调 block size 缩短约 35 ms | P1、P2 |
| **Q3** | KV cache 有多大?理论值与实测传输字节数是否吻合? | **256 KiB/token**(8K = 2 GiB,32K = 8 GiB),实测传输字节数与理论值**完全一致** | P2 |
| **Q4** | KV 传输的实际速度?离硬件上限多远? | 默认 block 下 8K 为 24.6 GB/s,最好(block 256)38.6 GB/s,32K 为 40 GB/s;NVLink 整块拷贝为 758 GB/s,**只有约 3%–5%**。瓶颈是约 45–50 ms 的固定开销加 descriptor 数,不是带宽 | P2、P4 |
| **Q5** | descriptor 数量由什么决定?影响多大? | 每块每层一个;8K、32K 下合并后实际数为"块数 × 64 层"的 54%–84%(块越大越接近上限,1K 没有合并)。block 64→256 使传输耗时降约 39%,512 反而回升。粗略模型 t ≈ 47.6 ms + 7.2 µs × N | P2 |
| **Q6** | 并发上升后,传输、D 阶段、P 侧 KV 占用怎么变? | c=64 时 1P1D 受限于 P(P 前排队约 27 s);D 侧传输约为 c=1 的 1.5 倍;无 KV 过期、无失败;TPOT 仍为 15.7 ms | P3 |

另:**D 只重算最后 1 个 token**(H7 基本被否定);**KV 经 PD 路径传输后输出与聚合一致**(4/4);**router 在 c=64 下 CPU 约 4%**。

## 2. 背景:PD 路径上多出来哪些时延

### 2.1 请求在 router PD 模式下的流程

```
客户端 ──▶ router ──①──▶ P   (max_tokens=1, kv_transfer_params={do_remote_decode:true})
                 ◀─②─── P   返回首 token 与 kv_transfer_params(块 id、引擎 id、host/port 等)
                 ──③──▶ D   (原始请求 + kv_transfer_params)
                              D ──④── NIXL 从 P 读 KV(点对点,不经 router)
客户端 ◀── 流式 token ──── D(首 token 由 D 产生)
```

要点(依据 `vllm-router.md` §3.2;**已用抓包实测核对,三条都成立**,见 [§4.2](#42-首-token-流程核对)):
- P 与 D 是**串行**的两次完整 HTTP 请求;
- D 收到**完整 prompt**并自己分词(原因见 [§2.3](#23-d-为什么要完整-prompt还要重算最后一个-token));
- P 采样出的首 token 既不返回客户端,也不传给 D;客户端看到的首 token 来自 D,所以 **TTFT ≈ router 转发 + P 阶段 + D 阶段**。

### 2.2 额外时延的构成(与聚合相比)

| 编号 | 来源 | 发生在 | 与什么有关 | 本实验怎么量 |
|---|---|---|---|---|
| ① | **router 转发与解析**:接收、解析请求体、向 P 和 D 各转发一次、回传流 | router | 请求体大小(文本 prompt 越长越大) | 并入"结构开销"(R-I − lab2 的 D-I),不单独分出 |
| ② | **重复分词**:vLLM 的 P 与 D 各对文本 prompt 分词一次,聚合只有一次 | P、D 的 API server | 输入长度 | (R-T − R-I) − lab2 的单次分词耗时(§3.2) |
| ③ | **P 侧连接器与两阶段开销**:带 KV 参数的请求在 P 上多出的处理、响应往返 | P | 基本固定 | 并入"P 侧与转发"的残差(§3.2) |
| ④ | **D 侧固定开销**:一次完整 HTTP 请求的往返、调度、**D 重算最后一个 token 的一次前向**(§2.3)、检测传输完成 | D | 基本固定;若重算按块对齐,则可能随 block size 变化(H7) | D 的 queue 扣掉 xfer 后的部分,加 D 的本地 prefill(§3.2) |
| ⑤ | **KV 传输**:D 经 NIXL 从 P 读取 KV。vLLM 记录两个量:xfer(整次传输,从提交到完成)和 post(其中"提交请求"的一段),见 [§3.4](#34-采集) | P→D | KV 字节数、descriptor 数 | D 侧 NIXL 指标的 xfer(§3.4) |

TPOT 在理论上不受影响(decode 全在 D 上,与聚合同形态);实测确实没有变化,见 [§4.3](#43-p1c1-的额外时延与分解)。首次握手(P、D 第一次通信时交换 NIXL 元数据)只发生在冷启动,由预热的 3 个请求排除。

### 2.3 D 为什么要完整 prompt、还要重算最后一个 token

记 prompt 长度为 N,位置从 0 到 N−1。

**事实与机制**

- **P 传过来的是位置 0 到 N−1 的 KV。** 稠密注意力模型下,P 对全部 N 个 token 做了 prefill(连接器的"尾部回退"`_prefill_backoff()` 只对 Mamba、滑窗重放、多模块 MTP 为非 0,本实验为 0),D 加载这 N 个位置的 KV。
- **D 缺的是位置 N−1 的输出**:最后一层在位置 N−1 的 hidden state,过 LM head 得到 logits,再采样出 t₁。KV 里没有它。P 其实算过并采样出了 t₁,但 router 只取响应里的 `kv_transfer_params`,t₁ 既不返回客户端,也不传给 D。
- **所以 D 把位置 N−1 重算一遍。** vLLM 0.35.0 调度器在远端 KV 收完后,若整个 prompt 都已"命中"(`num_computed_tokens == num_tokens`),就把已算 token 数回退到 `num_tokens - 1`,注释是"a full prompt hit re-computes that token so the next one can be sampled"。D 以位置 N−1 的 token id 为输入完整前向一次:attention 用位置 0 到 N−2 的 KV(来自传输)加上自己新算的 K、V,得到 hidden state,过 LM head,采样出 t₁。
- **这次重算的目的是拿 logits,不是拿 KV。** 它会把位置 N−1 的 K、V 顺带又算一份,与传来的那份数值上应相同,属于冗余计算。实测 D 的本地 prefill 约 18–19 ms([§4.4](#44-p2block-size-对-kv-传输的影响)),略高于一个 decode 步(TPOT 约 11.5 ms)。
- **重算最后一个 token 只需要位置 N−1 的 token id,不需要完整 prompt。** D 要完整 prompt 是另有原因,见下面"D 为什么要完整 prompt"。

**D 为什么要完整 prompt**

D 把这个请求当作一个**普通请求**处理:P 与 D 是两个独立的 vLLM 实例,不共享请求状态,`kv_transfer_params` 只携带 KV 的位置信息。vLLM 的请求模型是围绕 prompt 建立的,具体用到它的地方(只有第一条在源码里看到,其余是按设计的推断,没有逐项核实):

1. **KV 数量与调度**:D 算"要从远端加载多少个 token",用的是 `len(request.prompt_token_ids)`(`base_scheduler.py` 的 `_get_remote_prefill_token_count`);块的分配、已算 token 数、"整个 prompt 是否命中"的判断都依赖 prompt 长度。
2. **采样**:重复惩罚、`presence_penalty` 等要统计 prompt 里出现过的 token;停止词、结构化输出等也可能用到。采样参数、`max_tokens` 等本来就在原始请求里。
3. **用量统计**:返回给用户的 `prompt_tokens`、日志里的 prompt 长度。
4. **KV 加载失败时的回退**:`kv_load_failure_policy=recompute` 时,D 把加载失败的块在本地重算,需要这些位置的 token id;第一个块就失败时,等于把整个 prompt 重新 prefill 一遍。文档提醒这样做效率低,违背了 PD 分离的初衷。默认策略是 `fail`(加载失败直接让请求报错),**本实验配置的就是 `fail`,不会走到这条路径**。
5. **请求接口**:D 对外就是普通的 `/v1/completions` 或 chat 请求,请求体里本来就带 prompt,没有"只传最后一个 token"的请求形式。

所以分两层看:**设计上**,请求要带完整 prompt(第 1–5 条);**本实验实际用到的**是第 1–3 条,第 4 条用不到,最后一个 token 的重算只用到它的 token id。

**为什么这样设计**

- KV cache 只存 K、V,不存 hidden state 或 logits。vLLM 对 prefix caching 的"全部命中"也是同样处理(`kv_cache_manager.py` 注释:"When all tokens hit the cache, we must recompute the last token to obtain logits"):D 把远端 KV 当作一次外部缓存命中,复用同一套调度逻辑,所以各种 connector 都只传 KV。
- 让 P 额外传位置 N−1 的输出,要改协议,还要处理 TP 切分与采样状态同步,而代价只是一次 1 个 token 的前向。这一条是推断,源码没有明说。

**重算的可能不止 1 个 token**

上面那条 `kv_cache_manager.py` 注释还说,这"可能触发整个块的重算,而不只是最后一个 token,因为 `allocate_slots()` 要求 `num_computed_tokens` 按 block size 对齐"。该注释位于 prefix cache 查找路径,**NIXL 路径是否同样整块重算未核实**,列为假设 H7,由 P2 的 block size 扫描检验;**实测基本被否定**(D 的本地 prefill 不随 block size 明显增长,见 [§4.7](#47-假设检验))。

**理论上可行、vLLM 现在都没做的两种设计**

1. **P 把位置 N−1 的输出一并传给 D**:D 直接采样 t₁,省掉这次重算。
2. **把 t₁ 作为已给定的 token 交给 D**:D 的第一次前向以 t₁ 为输入(位置 N),得到 t₂;t₁ 可以在 P 完成时就先返回客户端,TTFT 只剩 router 加 P 阶段,D 的固定开销与 KV 传输不再进 TTFT。D 把 t₁ 当作给定而不重新采样,所以随机采样下也不会不一致。

本实验不实现这两种设计,只量化 ④、⑤ 的大小,也就是它们的潜在收益。

**后果**

文本 prompt 会在 D 再分词一次(②),这是请求模型的要求,不是重算最后一个 token 必须的;直接发 token id 可以避免。vLLM 文档提到一个实验性做法:P 的响应返回 prompt 的 token id,客户端经 `kv_transfer_params["prompt_token_ids"]` 传给 D,让 D 不再分词([文档](https://docs.vllm.ai/en/stable/features/disagg_prefill/))。0.35.0 的源码里这个字段在请求渲染层处理(不在 NIXL 连接器里),**只有 chat 接口会用,completions 接口不会**;实测 8K 时 chat 接口 D 阶段快约 54 ms,见 [§4.1](#41-自测结果) 的"`prompt_token_ids` 透传"。

### 2.4 KV cache 尺寸与 descriptor 的基础公式

**每 token 的 KV 字节数** = 2(K 与 V)× 层数 × KV head 数 × head 维度 × 每元素字节数。Qwen3-32B(BF16)为 2 × 64 × 8 × 128 × 2 = **262,144 B = 256 KiB**(层数、head 数按模型配置,已与实测字节数核对,见 [§4.1](#41-自测结果))。

| 输入长度 | 1K | 4K | 8K | 16K | 32K |
|---|---|---|---|---|---|
| 单请求 KV | 256 MiB | 1 GiB | 2 GiB | 4 GiB | 8 GiB |

交叉验证:lab1 启动日志里 KV 容量为 716,288 token,× 256 KiB ≈ 175 GiB,与单卡 B300 在 `--gpu-memory-utilization 0.92` 下扣除权重后的剩余显存量级相符。传输的字节数以**块**为粒度(输入长度向上取整到 block size 的整数倍),所以非整数倍长度的实测字节数可能略大于理论值,块越大差得越多。本次测的 ISL 都是块大小的整数倍,没有出现差异;非整数倍未测([§5](#5-局限与遗留问题))。

**descriptor**:NIXL 传输时,把"要搬的内存段"组织成 descriptor 列表,一次传输提交一整列。vLLM 的 NIXL 连接器按 KV 块、层、K/V 区域生成 descriptor,所以数量大致随**块数**(= 输入长度 / block size)增加。**block size 越小,descriptor 越多**;每个 descriptor 的提交与搬运有固定开销,所以 descriptor 过碎会拖慢传输。具体的"每块几个 descriptor"、相邻块是否会合并,事先不预设,由 P2 的数据确定。**实测**:合并前每块每层一个(1K 时恰为 16 块 × 64 层),合并后更少,见 [§4.4](#44-p2block-size-对-kv-传输的影响)。

## 3. 实验设计

### 3.1 拓扑与部署

```
客户端 ──▶ vllm-router(:9000,PD 模式) ──▶ P(GPU0,:8100) ─▶ D(GPU1,:8200)
                                          P ══ NIXL / cuda_ipc ══▶ D
```

- **P**:GPU0,`kv_role=kv_producer`;**D**:GPU1,`kv_role=kv_consumer`。两卡同属 NUMA0、NVLink 直连(`NV18`)。传输走单节点内的 `cuda_ipc`,不涉及网卡和 RDMA。
- **引擎参数与 lab1、lab2 一致**:TP1、`--max-model-len 40960`、`--gpu-memory-utilization 0.92`、`--no-enable-prefix-caching`、`--max-num-seqs 1024`,模型 Qwen3-32B。`--block-size` 在 P2 中作为变量,其余场景用默认值。
- **连接器**:`NixlConnector`,`kv_load_failure_policy=fail`;`VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1`,P 的 side channel 端口 5600、D 的 5700;`UCX_TLS=cuda_ipc,cuda_copy,sm,tcp`,并设 `UCX_PROTO_INFO=y` 以确认走的是 `cuda_ipc`。
- **router**:`vllm-router==0.1.18.1`,`--vllm-pd-disaggregation --kv-connector nixl --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 --policy round_robin --disable-retries`;一个 P、一个 D,策略不产生分流。
- **CPU 绑核**:vLLM 的 P、D 默认(CPU 0–111);客户端 `taskset -c 112-167`;router `taskset -c 168-223`,与 lab2 相同。
- **聚合基线不在 lab3 里重测,直接取 lab2 的数据**:R-T(router 普通模式 → 单个 vLLM,c=1 的 1K/8K/32K)、D-T、D-I(直连)。
- **版本**:Pod 内 vLLM 0.35.0、nixl 1.5.2、vllm-router 0.1.18.1(2026-12-20 核对)。

### 3.2 两种 prompt 形式与差分法

| 代号 | prompt 形式 | 说明 |
|---|---|---|
| **R-T** | 文本,服务端分词 | 生产形态 |
| **R-I** | token id 列表,不用分词 | 去掉分词,只剩 PD 结构开销 |

两者都经 router,都走 PD 路径。**全部用 `/v1/completions` 接口**:`prompt` 直接是文本或 token id,提示长度精确(1K 就是 1024 个 token),没有聊天模板多出的 token;chat 接口会套模板(实测 8192 变 8200),做不到精确长度。因此本文结论适用于 completions 接口;chat 接口多一步模板渲染,D 还可以复用 P 返回的 token id(见 [§4.1](#41-自测结果)),分词相关的数字不能直接套用。

**差分**(以 TTFT 为主,端到端、TPOT 同样做),右边的 lab2 量取相同 ISL、c=1:

| 量 | 算法 | 含义 |
|---|---|---|
| **PD + router 相对「聚合 + router」的总额外时延** | lab3 的 R-T − lab2 的 R-T | Q1 |
| 重复分词(②) | (R-T − R-I) − (lab2 的 D-T − D-I) | PD 路径 P、D 各分词一次,聚合只有一次;相减得"多出来的那次" |
| PD 结构开销(③④⑤,含 router 在 PD 模式下的转发) | lab3 的 R-I − lab2 的 D-I | 去掉分词后,只剩 P 侧、D 侧固定开销与 KV 传输。lab2 已测得 router 普通模式在 c=1 时不可分辨(上界约 3–12 ms),这里把 router 开销并入此项 |

**比较口径**:上面的差值有的在 lab3 内部算,有的跨 lab2 与 lab3 算,两类的可靠性不同。lab3 内部的比较在同一次会话、同一批实例里测,噪声小;跨 lab 的比较两端不在同一次会话,有约 2% 的漂移(见表后的"局限")。

| 差值 | 口径 |
|---|---|
| lab3 的 R-T − lab2 的 R-T(总额外时延) | **跨 lab** |
| lab3 的 R-I − lab2 的 D-I(PD 结构开销) | **跨 lab** |
| lab3 的 R-T − R-I(两次分词的总和) | **lab3 内部** |
| 重复分词 = (lab3 的 R-T − R-I) − (lab2 的 D-T − D-I) | **混合**:两个括号分别在 lab3、lab2 内部算,相减是跨 lab |
| 结构开销的拆分(xfer、D 的 queue 与 prefill 等服务端指标) | **lab3 内部** |
| block size、输入长度、并发之间的比较(P2、P1 各点之间、P3 对 P1) | **lab3 内部** |

**局限**:lab2 与 lab3 不在同一次会话,会话漂移约 2%(lab2 与 lab1 对照为 +1.9%,约 10 ms @ 8K),所以小于这个量级的差不下结论;沿用 lab2 的规则:|差| < 2×SE 判"不可分辨"。

**结构开销再往下拆**(用 vLLM 自带指标,不另设测试臂):

| 分项 | 取法 |
|---|---|
| ⑤ KV 传输 | D 侧 NIXL 指标的 `xfer` 均值(post 是 xfer 的一部分,不另加) |
| ④ D 侧其余 | D 的 `request_queue_time` 扣掉 xfer,加上 D 的 `request_prefill_time`(D 在等 KV 的时间计入 queue,prefill 是重算最后一个 token 与采样) |
| P 侧与转发(③ 与 ①) | 残差 = 结构开销 − ⑤ − ④。没有单独的指标,只报告,不强行归因 |

最初设计用"ISL=16 的 R-I 的 TTFT"当固定开销的上界,执行时发现不可用(16 token 的 P prefill 为 58 ms,远高于线性外推的约 5 ms,按它算"其余"会是负数),所以改成上面这种用服务端指标直接拆的做法。

### 3.3 实验点

所有点都经 router(PD 模式),c=1 的点统计规则为预热 3、统计 N、收尾 1;并发点沿用 lab1 的窗口规则。**理论为主、实验验证**:每个量先给出预测(公式、lab2 数据),实验只取少数点校准和验证,不做全面扫描。

| 部分 | 回答什么 | 点 | 说明 |
|---|---|---|---|
| **P1** | Q1、Q2:额外 TTFT 的构成 | 8K 的 R-T、R-I(各统计 100);1K、32K 的 R-T(外推验证);ISL=16 的 R-I(原定的固定开销点,结果不可用,见 [§4.3](#43-p1c1-的额外时延与分解)) | OSL=128,block 64 |
| **P2** | Q3–Q5:KV 尺寸、传输、descriptor | 8K 的 R-I × block size 64(默认)/ 128 / 256 / 512 | OSL=16,统计 50;每换一次 block size 重启 P、D 和 router |
| **P3** | Q6:并发 | 8K→128、c=64、R-T | 场景取 lab1 的 A;窗口 ≥120 s 且 ≥c 个 |
| **P4** | Q4、Q5:传输底座的上限 | 不需要模型,用空闲的 GPU2→GPU3:`torch` 点对点拷贝,总量 2 GiB,块大小从 2 GiB 扫到 32 KiB | 先于 P1–P3 跑,避免干扰 |

共 10 个点加 P4。与最初计划相比:P1 另加了 1K、32K 的 R-T 验证点(原计划只做 8K 与 ISL=16);原计划中的 NIXL 微基准(曾记作 P4b)没有做,t₀、t_d、BW 直接从 P2 估计。

**为什么 P2 只做 8K**:KV 字节数按 256 KiB/token 严格线性,descriptor 数按块数缩放,其余 ISL 由模型外推。

**P3 的口径**:1P1D 占两张卡,聚合基线只占一张,所以**不拿 TTFT、TPOT、goodput 去和聚合比**(闭环并发下 TTFT 取决于 decode 快慢),只看各阶段的耗时、传输耗时、P 侧 KV 占用和 D 侧排队。P 的 KV 块在请求结束后由"租约"保留,等 D 来读(默认 30 秒,D 侧排队期间有心跳自动续租);并发高、D 来不及读时,P 的 KV 占用会被拉长,甚至触发 `num_kv_expired_reqs`,所以要同时看 P 的 KV 使用率和过期计数(H6)。

### 3.4 采集

- **客户端**:每个请求的 TTFT、TPOT、ITL、端到端(沿用 lab2 明细字段)。
- **采集对象**:vLLM 的 `/metrics` 都是直接从 P(`:8100`)和 D(`:8200`)两个实例取的,不经过 router;router 的指标另走自己的 `--prometheus-port`(见下)。
- **vLLM `/metrics` 的 NIXL 指标**(D 侧,每点前后各取一次,用差值算点内均值;P2 同时保留 vLLM 周期日志里的 `Avg xfer time`、`P90 xfer time` 做交叉核对):

  | 指标 | 含义 |
  |---|---|
  | `vllm:nixl_xfer_time_seconds` | **xfer**:一次传输请求从提交到完成的总耗时 |
  | `vllm:nixl_post_time_seconds` | **post**:把传输请求提交给 NIXL 后端花的时间 |
  | `vllm:nixl_bytes_transferred` | 每次传输的字节数 |
  | `vllm:nixl_num_descriptors` | 每次传输的 descriptor 数 |
  | `vllm:nixl_num_failed_transfers` 等 | 失败、过期计数 |

  **xfer 与 post 的关系:post 是 xfer 的一部分,两者不相加。** 这两个量来自 NIXL 的单次传输遥测,vLLM 在 D 侧传输完成时记录。NIXL 的遥测说明([Telemetry Guide](https://docs.nvidia.com/nixl/user-guide/telemetry-guide))这样定义:`startTime` 是传输发起的时刻,`postDuration` 是"从 start 到提交给后端的时间",`xferDuration` 是"从 start 到完成的总传输时间"。两个时长都从同一个 start 起算,所以 post 是 xfer 起头的一段。vLLM 的 NIXL 连接器作者在 [PR #50828](https://github.com/vllm-project/vllm/pull/50828) 的讨论里也明说 `res.xferDuration` 是"包含 post 的总时间"(这是 PR 评论,不是正式文档)。本地数据与此一致:8K 时 post 23.4 ms、xfer 87.7 ms,D 的 queue 时间 94.9 ms 小于两者之和。因此本文把 **xfer 当作整次 KV 传输的耗时**,post 是其中"提交请求"的部分。

  **等效传输吞吐 = 字节数 / xfer 时间**。指标名已按 vLLM 0.35.0 源码和实际 `/metrics` 核对,见 [§4.1](#41-自测结果)。
- **vLLM 服务端阶段耗时**(P、D 各取):`vllm:request_queue_time_seconds`、`vllm:request_prefill_time_seconds`、`vllm:request_decode_time_seconds` 等的差值。D 的 `request_prefill_time` 近似就是 D 的本地重算耗时,用来检验 H7。D 等待 KV 传输的时间应计入 `request_queue_time`(依据:queue 与 xfer 接近,prefill 不随传输变化;没有读源码确认)。
- **router**:router 在 `--prometheus-port`(本实验 `:29100`)上有自己的指标,实际可见的有 `vllm_router_pd_request_duration_seconds`(PD 请求耗时直方图,按路由)、`vllm_router_pd_requests_total`、`vllm_router_pd_prefill_requests_total` / `vllm_router_pd_decode_requests_total`(发给各 P、D 的请求数)、`vllm_router_processed_requests_total`、`vllm_router_policy_decisions_total`、`vllm_router_worker_load`、`vllm_router_worker_health`。没有按阶段拆分的耗时,客户端只能看到总的 TTFT。**lab3 没有采集这些 router 指标**,分解不依赖它们;router 侧只记了 CPU。
- **资源**:沿用 lab2 的 2 s 采样,进程扩展为 router、P、D、客户端;另记两个实例的 KV 使用率、running、waiting。
- **粒度提醒**:传输指标是直方图,按点取均值。

### 3.5 分析规则

- **P1**:一张表,列 8K 下 R-T、R-I 的 TTFT、TPOT、端到端均值与 p50,以及与 lab2 的差分表(§3.2);再给分项占总额外时延的比例(分词、传输、D 侧其余、P 侧与转发)。1K、32K 用 8K 的分解外推出模型值,与各自的 R-T 验证点对照,列"模型值 / 实测 / 偏差"。
- **P2**:列表比较"传输时间 vs descriptor 数"、"等效吞吐 vs block size"、"descriptor 数 vs 无合并上限";D 的本地 prefill 耗时随 block size 的变化,检验 H7。本次没有画图。
- **P2 对 P4**:用 P4 的吞吐上限判断 P2 的传输离硬件上限多远。传输时间按 **t = t₀ + N·t_d + 字节数 / BW** 建模(N 为 descriptor 数):固定字节数、改变 block size 就改变了 N,4 个 block size 的点用来标定 t₀、t_d 和 BW(参数少、点少,只给估计与不确定范围,不做严格拟合);其他 ISL 的传输时间由模型预测。
- **P3**:只报告 P、D 的 running / waiting / KV 使用率、传输指标(xfer、post、descriptor、吞吐)、D 的 queue 与 prefill、失败与过期计数,不与聚合比较(见 [§3.3](#33-实验点) 的口径)。
- 结论里区分实测和推测。

## 4. 结果

环境:1P1D(P=GPU0,D=GPU1),vLLM 0.35.0,Qwen3-32B BF16,`--no-enable-prefix-caching`,传输走 `cuda_ipc`,默认 block size 64。

### 4.1 自测结果

正式运行前在真实实例上做了下列核对,全部通过或已记录结果。

| 项 | 结果 |
|---|---|
| router PD 模式是否接受 token id 的 `prompt`(R-I 能否成立) | **接受**。R-I 的 14 个请求 0 错误,服务端 `prompt_tokens` 与 R-T 相同 |
| 传输是否走 `cuda_ipc` | UCX 协议表为 `cuda_ipc/cuda`,没有退回 tcp |
| 默认 block size | **64**(`/metrics` 的 `cache_config_info`;`_block_size_resolved="True"`,是启动时按模型与后端解析出来的,不是写死的值) |
| 首 token 流程是否与 §2.1 一致 | **一致**,详见 [§4.2](#42-首-token-流程核对) |
| NIXL 与阶段耗时指标的名称 | NIXL 指标、`prompt_tokens_by_source`、阶段耗时指标都存在,且 NIXL 指标记在 D 侧,名称与 §3.4 一致 |
| KV 字节数与理论值 | 1K 为 268,435,456 B、8K 为 2,147,483,648 B,与 256 KiB/token 的理论值**完全一致** |
| D 加载的外部 token 数(§2.3) | D 的 `external_kv_transfer` = ISL(不是 ISL−1),本地计算为 0 |
| 启动时 KV 容量 | block 64/128/256/512 分别为 729,920 / 729,856 / 729,856 / 729,600 token(lab1 为 716,288),几乎不随 block size 变化 |
| 结束条件 | **通过**:P1、P2、P3 全部点 0 失败;`num_failed_transfers`、`num_kv_expired_reqs`、`num_failed_notifications`、`num_declined_expired_reads` 与抢占数全部为 0 |

**`prompt_token_ids` 透传(能否让 D 不再分词)**:R-T 时 P 和 D 各分词一次,PD 比聚合多一次(8K 约 108 ms)。设想的省法是:P 分好词后把 token id 经 `kv_transfer_params["prompt_token_ids"]` 交给 D,D 直接用,不再分词([§2.3](#23-d-为什么要完整-prompt还要重算最后一个-token)提到的实验性做法)。分三步验证:

- **P 能返回 token id:能。** 请求带 `return_token_ids:true` 时,P 的响应里 `choices[0].prompt_token_ids` 返回完整的 prompt token id。1K 的自测返回 1024 个 id,与发送的一致。
- **D 的源码有取用逻辑,但只在 chat 路径。** 查 vLLM 0.35.0 源码:`vllm/renderers/online_renderer.py` 的 `_reused_prompt_token_ids()` 会取出 `kv_transfer_params["prompt_token_ids"]`,让 D 跳过分词(注释写明用于 disaggregated serving 的 decode 端)。调用点只有 chat 渲染和 Harmony 渲染,**completions 的渲染路径(`preprocess_cmpl`)没有调用**。设了 `echo`、`return_prompt_text`,或消息含非文本内容时,会忽略 id、回退为重新渲染。
- **实测(`lab3_ptids.py`,客户端手动编排 P→D,不经 router,8K,每臂 20 个请求,A、B 交替)**:

  | 接口 | 探针:D 文本为 "hello",kv_transfer_params 带 8K 的 id | A:D 只收文本(D 阶段均值) | B:D 收文本 + id | A − B |
  |---|---|---|---|---|
  | `/v1/chat/completions` | `prompt_tokens` = 8200(用了 id) | 224.8 ms | 170.4 ms | **54.4 ms**(SE 5.1) |
  | `/v1/completions` | `prompt_tokens` = 1(没用 id) | 273.3 ms | 251.9 ms | 21.4 ms(SE 7.1),但 B 组离散度大(sd 29 对 13),原因不明,不能当作收益 |

  探针的做法:D 的文本只给一个词,如果 D 用了 id,`usage.prompt_tokens` 会是 id 的个数;没用则是这个词的 token 数。D 阶段指"向 D 发出请求到收到首个数据块",包含分词、等待 KV 传输和本地 prefill;A、B 只差是否带 id,所以差值主要是 D 的分词耗时。chat 接口 8200 = 8192 + 8 个模板 token(P 渲染后的 id 里已带模板)。

结论:
- **chat 接口上,D 会用 P 返回的 token id,8K 时 D 阶段少约 54 ms**,低于 R-T 的重复分词估计(108 ms,completions 接口测得的)。两个数字来自不同接口、不同方式,不能直接相减,这里只能说省得掉一部分。
- **lab3 用的 completions 接口,D 不用这个字段**,所以 lab3 的 R-T 数据不受影响,"重复分词"在 completions 上只能靠 R-I(一开始就发 token id)消除。
- 即使 chat 接口上 D 复用了 id,P 那一次分词仍然存在,省掉的是 D 这一次。
- 目前 router(0.1.18.1)转给 D 的请求里没有这个字段(抓包确认),要用只能由客户端自己编排两阶段,或 router 支持透传。

因此,"重复分词可以被消除"在 lab3 里只有 R-I(一开始就发 token id,P、D 都不分词)这一种已验证的做法;D 复用 P 的 token id 能否省下这 108 ms,没有结论。

**输出一致性**:3 个 1K 的 prompt、1 个 8K 的 prompt,temperature=0 解码 32 个 token,**直连 P 的普通请求与经 router 的 PD 路径输出逐字符一致(4/4)**。样本很少,但 KV 一旦传错,通常头几个 token 就会不同。

### 4.2 首 token 流程核对

要确认的是 [§2.1](#21-请求在-router-pd-模式下的流程) 里的三个断言:

1. router 对一个请求发**两次串行的 HTTP 请求**:先 P,等 P 返回后再 D;
2. D 收到的是**完整的原始 prompt**,**不含 P 采样出的那个 token**;
3. 客户端的**首 token 来自 D**,P 采样出的 token 既不返回客户端,也不传给 D。

做法:在 router 与 P、D 之间各放一个抓包代理(`lab3_proxy.py`),记录 router 实际发出的请求体和收发时刻,然后经 router 发 8K 的 R-I、R-T 请求各一个(贪心解码,OSL=16)。

**① router 发给 P 和 D 的请求有什么不同**(同一个客户端请求)

| 字段 | 发给 P | 发给 D |
|---|---|---|
| `prompt` | 完整原始 prompt(R-I:8192 个 id;R-T:原文本) | **同一个完整 prompt**,服务端 `prompt_tokens` = 8192 |
| `max_tokens` | **1**(router 改的;客户端原值是 16) | 16(客户端原值) |
| `stream` | `false`(router 改的) | `true`(客户端原值) |
| `kv_transfer_params` | `do_remote_decode: true`,其余为空,带 `transfer_id` | `do_remote_prefill: true`,带 `remote_block_ids`、引擎地址等(即 P 响应里返回的那些) |
| `temperature`、`ignore_eos` | 保留 | 保留 |

D 的请求里没有 P 采出的那个 token,只有 prompt 和 KV 的位置信息。

**② 时序**(各一个 8K 请求,单位毫秒,从客户端发出请求算起)

这张表里的两列是 **lab3 内部**的两个测试用例,没有 lab2 的数据:**R-I**(客户端发 token id,服务端**不分词**)和 **R-T**(客户端发文本,P 和 D 各分词一次,共 **2 次**)。每个用例只发了一个请求,所以这是**定性核对,不是统计数据**。

| 事件 | R-I | R-T | 与上一事件的间隔(R-I / R-T) |
|---|---|---|---|
| P 阶段耗时(P 收到 → P 响应结束,取自代理日志) | 473.3 | 583.8 | — |
| P 响应结束 | 497.9 | 590.3 | — |
| D 收到请求 | 501.9 | 593.1 | 4.0 / 2.8 |
| D 的响应第一个字节 | 666.9 | 954.4 | 165.0 / 361.3 |
| 客户端收到第一个流式数据块 | 667.8 | 955.1 | 0.9 / 0.7 |
| 客户端收到最后一个数据块 | 838.2 | 1127.7 | 170.4 / 172.6 |

这张表有两种读法:

- **每一列内部,比相邻事件的先后**(与分词无关,两列结论相同):
  - **P、D 串行**:D 收到请求紧跟在 P 响应结束之后,只隔 3–4 ms(router 转发)。
  - **首块来自 D**:客户端首块紧跟 D 的首字节(不到 1 ms),而比 P 响应结束晚 170 ms(R-I)、365 ms(R-T)。如果 router 在 P 完成时就返回了 P 的 token,客户端首块应该出现在 P 响应结束附近。
- **两列之间,比分词出现在哪个阶段**(R-T 与 R-I 的差):

  | 阶段 | R-T − R-I | 对应 |
  |---|---|---|
  | P 阶段 | +110 ms | P 的 1 次分词(lab2 单次分词为 100 ms) |
  | D 阶段(D 收到 → D 首字节) | +196 ms | D 的 1 次分词 |
  | 客户端首块(总 TTFT) | +287 ms | 两次分词合计 |

  说明分词确实出现在 P、D 两个阶段。**但不要用这张表的数字定量**:每个只有一个样本,又经过抓包代理,D 阶段的 +196 ms 是单次分词耗时(100 ms)的近两倍,原因没有查清。分词耗时以 [§4.3](#43-p1c1-的额外时延与分解) 中 P1 的 100 个样本为准:R-T − R-I = **208 ms**(两次分词)。

**③ 结论**

| 断言 | 结果 |
|---|---|
| 两次串行的 HTTP 请求 | **成立**,见时序表 |
| D 收到完整 prompt、不含 P 的 token | **成立**,见请求对比表 |
| 首 token 来自 D,P 的 token 不返回也不传 | **成立**。证据有三:① 客户端首块的到达时刻紧跟 D 的首字节,远晚于 P 结束;② 客户端 `completion_tokens` = 16,正好是 D 生成的数量,没有多出 P 的那一个;③ D 的请求里没有 P 的 token。贪心下 P 的 token 与 D 的首 token 内容相同(都是 `)?;\n\n`),所以单看内容分不出来源,要靠上面三条 |

随机采样下 P 的 token 与 D 的首 token 是否一致没有测。没有核对 router 是否有"P 完成后先返回首 token"之类的隐藏开关。另外,`remote_block_ids` 的前几项形如 [3,2,1,17,16,…],块号不连续,与"相邻块合并"的猜想相容。

### 4.3 P1:c=1 的额外时延与分解

条件:ISL 8K 为主点(R-T、R-I 各 100 个样本),1K、32K 的 R-T 作外推验证,ISL=16 的 R-I 原定作固定开销点(结果不可用,见下);OSL=128,block 64。lab2 对照取同 ISL 的 R-T(聚合 + router)、D-T、D-I。

**总额外时延 = lab3 R-T − lab2 R-T**

表中"SE"是均值差的**标准误**:SE = √(s₁²/n₁ + s₂²/n₂),s 为各组请求 TTFT 的标准差,n 为样本数,反映差值的随机误差;|差| < 2×SE 判"不可分辨"。它不含 lab2 与 lab3 不在同一次会话带来的系统漂移(约 2%,见 [§3.2](#32-两种-prompt-形式与差分法))。

| ISL | lab3 R-T TTFT | lab2 R-T TTFT | 差 | SE | 相对 lab2 |
|---|---|---|---|---|---|
| 1K | 195.5 ms | 79.9 ms | **+115.6 ms** | 1.4 | +145% |
| 8K | 814.8 ms | 561.3 ms | **+253.5 ms** | 3.8 | +45% |
| 32K | 3165 ms | 2631 ms | **+533.6 ms** | 15.6 | +20% |

- **TPOT 没有变化**:差分别为 +0.020、−0.004、+0.001 ms(SE 约 0.005),相对 11–12 ms 的 TPOT 可以忽略。端到端的差等于 TTFT 的差(118、253、534 ms)。
- 额外时延的**绝对值随输入长度增长**,相对比例随长度下降(prefill 本身变长)。
- 点内全部 0 失败,服务端 `prompt_tokens` 与 ISL 一致。

**8K 的分解(总额外 253.5 ms)**

| 分项 | 值 | 占总额外 | 说明 |
|---|---|---|---|
| ② 重复分词 | 108.1 ms(SE 5.0) | 43% | R-T − R-I = 208.1 ms,是 lab2 单次分词(100.0 ms)的 2.08 倍;扣掉聚合本来就有的一次,多出 1.08 次 |
| PD 结构开销 | 146.0 ms(SE 3.3) | 57% | R-I − lab2 D-I,含 router 在 PD 模式下的转发 |
| 　其中 ⑤ KV 传输(xfer) | 87.7 ms | 35% | D 侧 NIXL 指标,取 8K 的 R-I 点(R-T 点为 87.4 ms,下面的表用 R-T 点,二者差 0.3 ms) |
| 　其中 D 侧其余 | 25.7 ms | 10% | D 的 queue 94.9 ms 扣掉 xfer 后的 7.2 ms,加 D 的本地 prefill 18.5 ms(重算最后一个 token 与采样) |
| 　其中 P 侧与转发等其余 | 32.6 ms | 13% | 残差:router 往返、P 响应处理等,没有单独的指标 |

分项相加 253.7 ms,与实测 253.5 ms 吻合(②与结构开销是按定义拆的,残差在"P 侧与转发"一项里)。

**外推到 1K、32K**(模型值 = lab2 单次分词 + 本点实测的 xfer + 本点实测的 D 侧其余 + 8K 的"P 侧与转发"当常数)

| ISL | lab2 单次分词 | xfer | D 侧其余 | P 侧与转发(取 8K) | 模型值 | 实测 | 偏差 |
|---|---|---|---|---|---|---|---|
| 1K | 17.3 | 51.5 | 23.3 | 32.6 | 124.7 | 115.6 | −9.1 |
| 8K | 100.0 | 87.4 | 25.9 | 32.6 | 245.9 | 253.5 | +7.6 |
| 32K | 223.4 | 214.6 | 29.8 | 32.6 | 500.5 | 533.6 | +33.1 |

- 1K、8K 的偏差在 10 ms 内;32K 低估 33 ms(6%),说明"P 侧与转发"那一项不完全是常数,可能随长度略增,原因未查。
- D 侧其余随 ISL 缓慢增长(23.3 → 25.9 → 29.8 ms)。
- 传输占总额外的比例:1K 45%、8K 约 35%、32K 40%。

**不同输入长度下的 KV 传输**(1K、8K、32K 三个 R-T 点各自的 D 侧 NIXL 指标,点内均值,block 64)

| ISL | KV 字节 | descriptor | xfer | post | 等效吞吐 |
|---|---|---|---|---|---|
| 1K | 256 MiB | 1024 | 51.5 ms | 9.5 ms | 5.2 GB/s |
| 8K | 2 GiB | 5504 | 87.4 ms | 23.5 ms | 24.6 GB/s |
| 32K | 8 GiB | 17856 | 214.6 ms | 97.4 ms | 40.0 GB/s |

- 用 P2 拟合的 t ≈ 47.6 ms + 7.24 µs × N 检验:1K 预测 55 ms(实测 51.5)、8K 预测 87.5 ms(实测 87.4)、**32K 预测 177 ms(实测 214.6,低估 21%)**。
- 字节数随 ISL 严格线性(256 KiB/token);descriptor 数:1K 恰为 16 块 × 64 层 = 1024,8K 为无合并上限 8192 的 67%,32K 为 32768 的 54%。

**ISL=16 的点:不能当固定开销用**

TTFT 104.6 ms,其中 P 的 prefill 58.4 ms、D 的 queue 9.2 ms、D 的 prefill 14.8 ms、xfer 5.2 ms(descriptor 恰为 1 块 × 64 层 = 64)。P 的 prefill 在 1K 为 59.9 ms、8K 为 442.4 ms,线性外推 16 token 应只有约 5 ms,实测高出一个数量级,**原因未查清**。因此设计里"用 ISL=16 的 TTFT 当固定开销上界"的做法失效(按它算,"其余"为 −46 ms),改用 D 侧指标直接拆(见上)。

**服务端核对**:P 的 prefill(8K)为 442.4 ms,与 lab2 聚合 D-I 的 TTFT 460.7 ms 相差 18.3 ms(聚合路径自己的 HTTP、API 处理),所以 P 侧没有明显的额外计算;PD 的额外主要出在 D 阶段(传输 + queue + 重算)和两阶段之间的转发。

### 4.4 P2:block size 对 KV 传输的影响

条件:R-I、ISL 8K(KV 2 GiB)、c=1、OSL 16,每点 54 个请求(统计 50),0 错误。传输指标取 D 侧每点前后的差值。

| block size | descriptor 数(无合并上限) | 传输 xfer | post | 等效吞吐 | D 的 prefill | TTFT |
|---|---|---|---|---|---|---|
| 64(默认) | 5440(8192) | 90.6 ms | 26.4 ms | 23.7 GB/s | 18.6 ms | 603.8 ms |
| 128 | 2912(4096) | 61.9 ms | 18.0 ms | 34.7 GB/s | 18.8 ms | 574.8 ms |
| 256 | 1600(2048) | **55.6 ms** | 12.9 ms | 38.6 GB/s | 19.1 ms | 571.8 ms |
| 512 | 864(1024) | 60.6 ms | **31.7 ms** | 35.4 GB/s | 19.4 ms | 576.3 ms |

另有 1K、block 64 的 smoke 数据(每组只有 10 个样本):传输 51 ms、descriptor 1024、post 9 ms。

假设 H4、H5、H7 的判断见 [§4.7](#47-假设检验)。

**其他观察**

- **descriptor 数少于"块数 × 层数"**:8K 上实测为无合并上限的 66%、71%、78%、84%,block 越大,比例越高;1K(16 块)时恰为 16 × 64 = 1024,没有减少。推测是物理上相邻的块被合并。NIXL 的遥测接口说明里写明 `descCount` 是涉及的 descriptor 数,"例如发生了 descriptor 合并时"会少于提交的个数,与此推测相符;**具体合并规则没有确认**。
- **block size 大于 256 没有收益**:TTFT 在 128、256、512 之间只差几 ms,在噪声量级;传输指标在 512 反而变差。
- **D 的 queue 时间与传输耗时接近**(block 64:98.0 ms 对 90.6 ms),推测 D 等 KV 的时间被计入 queue,**尚未核对**。

**调大 block size 的代价(本实验未测,按机制推断)**

- **末尾块浪费显存**:平均浪费约半个块,每 token KV 256 KiB,block 64/256/512 约为 8/32/64 MiB/请求;对 1K 的短请求分别约占 3%、12.5%、25%,8K 请求分别约 0.4%、1.6%、3.1%。
- **传输字节可能略多**:不足一块的部分推测整块传输;本次 ISL 8192 是各 block size 的整数倍,没有尾块,看不到这个效应,**需补一个非整数倍的点验证**(如 ISL=8193)。
- **prefix cache 命中变粗**:块是复用的最小单位;本实验关闭了缓存,未测。
- **后端对取值可能有限制**:本次 64–512 都能启动,换模型或后端不一定;P 与 D 的 block size 必须一致。

**小结**:以传输为目标,**128 已拿到大部分收益,256 是本次最好的点**;不建议追求 512。这个结论只在 ISL 8K、c=1、1P1D、`cuda_ipc` 下成立。

### 4.5 P3:c=64

条件:8K→128、c=64、R-T,block 64,统计窗口内 265 个请求,0 失败。这个点只看**负载下的 KV 传输**和 **P、D 各自的负载**,不与聚合实例比 TTFT、TPOT 或 goodput:1P1D 占两张卡,聚合只占一张;而且闭环并发(固定 64 个客户端)下,TTFT 取决于 decode 的快慢(decode 越快,请求越快回来重新排 prefill 的队),不能单独比较。

- **瓶颈在 P**:统计窗口内 P 的 waiting 平均 49(最大 57)、running 2(按 `max_num_batched_tokens`=16384 ÷ 8192 推算,每步最多装 2 个 8K 的 prompt;prefill 受算力限制,多装也不会更快);D 的 running 平均 4.3、waiting 平均 0.2,D 的 KV 使用率仅 5%。1P1D 对这个 8K→128 的负载,P 的 prefill 能力是限制,D 很空。窗口内完成约 2.1 个请求/秒,与单请求 prefill 的上限(1/0.443 s ≈ 2.3 个/秒)相当,即 P 已饱和。TTFT 均值 26.9 s(p95 27.1 s),几乎全是在 P 前排队;TPOT 15.7 ms,与 c=1 的 11.5 ms 接近,decode 没有被拖慢。
- **传输在负载下变慢**:xfer 133.1 ms(c=1 时 87.4 ms,约 1.5 倍),post 58.4 ms(c=1:23.5 ms),descriptor 6476(c=1:5504),等效吞吐 16.1 GB/s;D 的 queue 147.4 ms,D 的 prefill 25.0 ms。
- **P 侧 KV 占用不高**:P 的 KV 使用率平均 4.4%、最大 4.5%;**无 `num_kv_expired_reqs`、无失败、无抢占**。H6 担心的"D 来不及读使 P 的 KV 占用被拉长"没有出现,因为这个负载下 D 不是瓶颈。
- **router CPU**:均值约 4%(最大 15%)。
- 这个点只能说明"在 8K→128、c=64 下 1P1D 是 P 受限",**P:D 配比**属于范围外。

### 4.6 P4:GPU 点对点拷贝

GPU2→GPU3,`torch` 拷贝,总量 2 GiB。整块拷贝 **758 GB/s**(2.83 ms),块降到 128 MiB 仍有 667 GB/s,8 MiB 为 255 GB/s。块小于 2 MiB 后,每次拷贝稳定在约 40–80 µs,吞吐降到 34 GB/s 以下,**这一段是 Python 逐块下发的开销**,不代表 NIXL 一次提交整列 descriptor 的行为,只能作趋势参考。

### 4.7 假设检验

下面的预期来自此前对同类环境的**零散观察**,实测前写下,当时**不当作结论**。

| 编号 | 预期(实测前写下) | 判断 | 实测依据 |
|---|---|---|---|
| H1 | 8K 下 R-T 比 lab2 的 R-T 多约 250 ms,1K 下多约 100 ms,KV 传输不是主体(约占 1/3) | **成立** | 8K +253.5 ms、1K +115.6 ms;传输占比 8K 约 35%、1K 45%、32K 40% |
| H2 | 文本 prompt 在 P、D 各分词一次,额外分词 ≈ lab2 的单次分词(1K 约 17 ms、8K 约 100 ms、32K 约 223 ms);发 token id 可全部消除 | **成立** | 8K 上多出 1.08 次分词(108 对 100 ms);R-I 去掉了这部分 |
| H3 | D 侧固定开销约 40 ms,与输入长度基本无关 | **部分** | D 侧其余只有约 23–30 ms(随 ISL 缓慢增长),另有约 33 ms 的"P 侧与转发"残差,两者合计约 58 ms(8K) |
| H4 | 8K 的 2 GiB KV 在默认 block 下传输约 75–100 ms(20–30 GB/s),远低于硬件带宽;block 调大、descriptor 变少后明显变快,但达不到硬件上限 | **成立** | 默认 23.7 GB/s,最好 38.6 GB/s(block 256),约为 P4 整块拷贝的 5%;block 64→128、256,传输耗时少约 29、35 ms,TTFT 少约 29、32 ms |
| H5 | 传输时间符合 t₀ + N·t_d + 字节数/BW;descriptor 数与块数成正比 | **部分** | 固定开销是主体(约 45–50 ms),descriptor 数次要;1K、8K 与模型吻合,32K 低估 21%,block 512 偏离;descriptor 数低于"块数 × 层数",并非严格成正比 |
| H6 | 并发上升后,D 阶段与 P 侧 KV 占用变长;P 的 KV 要等 D 读完才释放 | **部分** | c=64 时传输约为 c=1 的 1.5 倍;P 的 KV 占用没有被拉长(P 是瓶颈,D 不是) |
| H7 | D 重算的不止最后 1 个 token:D 的本地 prefill 耗时随 block size 增大而增大 | **基本被否定** | D 的 prefill 在 block 64–512 间只从 18.6 ms 增到 19.4 ms;按算力估算重算 512 个 token 至少约 30 ms(估算,非直接测量) |

## 5. 局限与遗留问题

**设计上的限制**

- **没有同会话的聚合基线**:聚合数据来自 lab2,与 lab3 不在同一次会话,会话漂移约 2%([§3.2](#32-两种-prompt-形式与差分法));P 实例带着 NIXL 连接器,这里的比较把这一点也算进了 PD 的代价。
- **router 开销没有单独分出**:PD 结构开销里包含 router 在 PD 模式下的转发,没有"绕过 router 直接编排两阶段"的对照;lab2 已证明普通模式下 router 开销很小,"P 侧与转发"约 33 ms 是 router 在 PD 模式下开销的上界。
- **只有 1 个 P、1 个 D、TP1、单节点 NVLink、关闭 prefix cache**:不含多 P 多 D、跨节点、RDMA、TP>1、开缓存;传输速度的结论不能直接外推到跨节点网络。
- **P3 不与聚合比较**:1P1D 占两张卡,闭环并发下 TTFT 取决于 decode 快慢;P:D 配比属于范围外。
- **block size 变大有副作用**:块内碎片增大,传输字节数可能略增,影响 KV 容量利用率;P2 只测传输和 TTFT,不评估容量,也没有测末尾块。
- **传输指标是直方图均值**,单次传输的离散程度只能从桶和日志里粗看。
- **P4 的小块数据**:块小于 2 MiB 时是 Python 逐块下发的开销,只能参考趋势([§4.6](#46-p4gpu-点对点拷贝))。

**遗留问题(没有查清或没有测)**

- ISL=16 的 P prefill 异常(58 ms)、block 512 的 post 耗时异常(31.7 ms)、32K 传输比模型多 21%、"P 侧与转发"在 32K 可能不是常数:原因都没有查清。
- **descriptor 合并**:NIXL 遥测的接口说明提到 `descCount` 会反映合并,实测 descriptor 数也低于上限且随 block 增大更接近上限,但**合并发生在哪一层、规则是什么**没有读源码确认。
- **尾块**:ISL 不是 block size 整数倍时的传输字节数没有测。
- **`prompt_token_ids` 透传只在手动编排下测过**:chat 接口 D 用 id(8K 少约 54 ms),completions 接口不用;没有经 router 测过,也没有测 1K、32K,与 R-T 重复分词 108 ms 的差距没有解释。
- **D 的 queue 与传输耗时**:二者很接近(8K:94.9 对 87.7 ms),推测 D 等 KV 的时间计入 queue,没有核对。
- **随机采样下 P 的 token 与 D 的首 token 的关系**:只测了贪心。

## 6. 脚本与复现

放在 nuc 的 `lab3/` 下,**基于 lab2 的脚本改写**。数据与结果:`results/`(P1–P4 的明细 JSON、`snap/` 的 P、D `/metrics` 点前后快照、`p4a.json`,P4 的数据文件名沿用旧编号)、`ptids.json`、`ptids_chat.json`(`prompt_token_ids` 实测)、`selftest/`、`smoke/`,分析输出在 `analysis/`。

| 文件 | 用途 | 来源 |
|---|---|---|
| `lab3-up.sh` | 起 1P1D(P=GPU0:8100,D=GPU1:8200),可传 `BS`(block size);等待就绪并抽取启动信息 | 改自 lab2-up.sh |
| `lab3-router.sh` | 起 PD 模式的 router(绑核 168-223);检查"是否已运行"时跳过僵尸进程 | 改自 lab2-router.sh |
| `lab3_client.py` | 闭环流式客户端,R-T(文本)与 R-I(token id)两种形式 | 沿用 lab2_client.py |
| `lab3_run.py` | 驱动 P1–P3 逐点运行,点前后抓 P、D 的 `/metrics` 快照;`--smoke`、`--dry-run`、`--extra` | 改自 lab2_run.py |
| `lab3_metrics.py` | 2 s 采样:两个实例的 `/metrics`(KV、running、waiting)与各进程 CPU | 改自 lab2_metrics.py |
| `lab3_p2p.py` | P4:`torch` 点对点拷贝扫描 | 新写 |
| `lab3_proxy.py`、`lab3_selftest.py` | 自测:抓包代理(记录 router 发给 P、D 的请求体与时序),流程核对、输出一致性、`prompt_token_ids` | 新写 |
| `lab3_ptids.py` | 手动编排 P→D(不经 router),检验 D 是否使用 `kv_transfer_params["prompt_token_ids"]` 并比较 D 阶段耗时;`--api chat/completions` | 新写 |
| `lab3_analyze.py` | 与 lab2 的差分、分解、NIXL 指标、并发点资源;输出 `analysis/{summary.md,diffs.md,summary.csv}` | 改自 lab2_analyze.py |
| `pdd-down.sh`、`pdd-status.sh` | 停实例(含 router);看状态 | 沿用 |

**运行方式**(在 `pdd-0` 内,脚本先 `kubectl cp` 到 `/root/lab3/`):

```bash
python3 /root/lab3/lab3_p2p.py --out /root/lab3/results/p4a.json   # P4(GPU2、GPU3)
bash /root/lab3/lab3-up.sh                                         # 起 1P1D
bash /root/lab3/lab3-router.sh                                     # 起 PD 模式 router
python3 /root/lab3/lab3_run.py --smoke                             # 自测
python3 /root/lab3/lab3_run.py --part 1 --extra                    # P1(含 1K、32K 验证点)
BS=128 bash /root/lab3/lab3-up.sh && bash /root/lab3/lab3-router.sh && python3 /root/lab3/lab3_run.py --part 2 --bs 128   # P2 逐个 block size(先 pdd-down.sh)
python3 /root/lab3/lab3_run.py --part 3                            # P3
bash /root/lab3/pdd-down.sh                                        # 结束后停实例
# 在 nuc 上分析:
python3 lab3_analyze.py --results results --lab2 ../lab2/results --out analysis
```

Pod 内的数据是临时的,每个阶段结束后要立即拷回 nuc。

## 7. 范围外

- 「聚合 + router」与「PD + router」的 goodput、SLA、等 GPU 预算对比;
- 绕过 router 的两阶段编排、P 实例直连的聚合对照;
- 多 P 多 D、P:D 配比;
- `cache_aware`、`kv_aware` 策略,prefix 缓存命中下的传输(本实验关闭 prefix caching);
- 跨节点 RDMA、TP>1 的 KV 传输;
- Mooncake 等其他传输后端;
- router 提前返回首 token、分词前移到 router、`prompt_token_ids` 透传、P 传位置 N−1 的输出等优化方案的实现(只量化其潜在收益)。
