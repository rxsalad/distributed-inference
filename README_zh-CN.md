# 分布式推理

[English](README.md) | [简体中文](README_zh-CN.md)

基于 vLLM 的**多节点分布式大模型推理**实战指南、Kubernetes 部署清单、基准测试脚本与流量测量工具 —— 涵盖 Prefill/Decode（PD）分离、KV Cache 共享，以及 RDMA GPU 集群上的专家并行（EP）部署，另有两项单节点实测：Qwen3-32B 上 PD 分离与聚合部署的对比，以及 DeepSeek-V3 并行策略（TP8 / Decode Context Parallelism / DP Attention）的对比。

## 内容概览

### 根目录指南

| 文档 | 主题 |
|---|---|
| [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD) | 在 DOKS（AMD GPU）上使用 vLLM 与 **MooncakeConnector** 的 PD 分离部署：概念讲解、逐步部署，以及 TP1/TP4/TP8 节点内/跨节点配置下的 KV 传输基准测试（含 GPU 与网卡 NUMA 对齐/未对齐的映射） |
| [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD) | 在 DOKS 上使用 vLLM 与 **NixlConnector** 的 PD 分离部署：UCX/NIXL 概念、架构与部署流程 |
| [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD) | 在 DOKS 上使用 vLLM 与 MooncakeStoreConnector 的 KV Cache **共享**：集中式、分布式与混合存储架构 |
| [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md) | 在 **NVIDIA B300×8** 按轨优化（rail-optimized）集群上部署 DeepSeek-V3（FP8）PD 分离，采用 **DEP**（DP Attention + 专家并行）：1 Prefill 节点 + 1 Decode 节点，NIXL KV 传输 —— 包含原理、部署、观测与测量 |
| [pdd-dpa-ep-nvidia(2p2d)-en.md](pdd-dpa-ep-nvidia(2p2d)-en.md) | 同样的 DEP 架构扩展到 **2 Prefill + 2 Decode 节点**（每个池 DP16 + EP16）：进程结构、NVLink/RDMA 上的 EP 集合通信流量、跨节点 KV 传输，以及与 1P1D 的对比 |
| [decode-context-parallelism-en.md](decode-context-parallelism-en.md) | 在单个 **NVIDIA B300×8** 节点上用 vLLM 0.35.0 对比 DeepSeek-V3（FP8）的 **TP8 / DCP / DPA**：KV 容量、单请求延迟，以及四个场景（17 个并发点）下的吞吐 / TTFT / TPOT / ITL，并给出何时选哪种方案的建议。中文版：[dcp/decode-context-parallelism.md](dcp/decode-context-parallelism.md) |

### 单节点 PD 实验（`sn-pdd/`）

在单个 NVIDIA B300 节点上用 Qwen3-32B 和 vLLM 0.35.0 做的一组实验，测量 PD 分离的代价与收益。建议先读总结文章。

| 文档 | 主题 |
|---|---|
| [sn-pdd/sn-pdd.md](sn-pdd/sn-pdd.md) | **PDD 如何提升 goodput**：同样 5 张卡，SLO 为 TTFT ≤ 2 s 且 TPOT ≤ 35 ms（输入 4096 / 输出 512 token）时，3P2D 的可持续 QPS 为 12，5 个聚合实例（缺省参数，未调优）为 9。英文版：[sn-pdd-en.md](sn-pdd-en.md) |
| [sn-pdd/pd-disaggregation-overview.md](sn-pdd/pd-disaggregation-overview.md) | 综述：PD 分离为什么有效、怎么度量（SLA / goodput），以及实验计划 |
| [sn-pdd/lab1.md](sn-pdd/lab1.md) | 单个 vLLM 实例在四种输入/输出长度下的典型行为：延迟、吞吐、KV 占用、排队 |
| [sn-pdd/lab2.md](sn-pdd/lab2.md) | 服务端分词与 vllm-router 引入的时延 |
| [sn-pdd/lab3.md](sn-pdd/lab3.md) | 1P1D + router：多出的 TTFT 由什么组成，KV cache 尺寸与传输速度 |
| [sn-pdd/lab4.md](sn-pdd/lab4.md) | 同卡数下 xPyD 与 N 个聚合实例的 goodput 对比：总结文章的完整数据 |
| [sn-pdd/vllm-router.md](sn-pdd/vllm-router.md)、[sn-pdd/vllm-bench-server.md](sn-pdd/vllm-bench-server.md) | vllm-router 与 `vllm bench serve` 简介 |

### 背景笔记

| 文档 | 主题 |
|---|---|
| [dcp/context-parallel.md](dcp/context-parallel.md) | 上下文并行（CP）综述：概念、技术路线、vLLM 实现（PCP / DCP） |
| [dcp/online-softmax.md](dcp/online-softmax.md) | 在线 softmax：序列切到多卡后结果仍严格成立的数学基础 |
| [code/code.md](code/code.md) | MHA / MLA / DCP / MoE 并行的教学脚本导读 |

### 目录

- **`pdd/`** — Mooncake PD 分离的部署清单与工具：面向多种 TP×rails 组合（1P1D1R、1P3D1R、tp4/tp8、4/8 rails）的 Kubernetes/DOKS YAML、Prefill/Decode 路由脚本（`mc-pdd-router.py`）、点对点带宽测试（`p2p_bw_test.py`），以及吞吐/延迟绘图脚本。
- **`pdd-dpa-ep-nvidia/`** — NVIDIA B300 上的 DEP（DP Attention + EP）PD 部署：`pdd-dep.yaml`、启动脚本，以及 **`traffic-tools/`** —— RDMA/NIXL 流量分析的测量工具（RoCE 字节采样、按请求/按时间窗的流量分析、NVLink/RDMA 计数器、内存注册/端点检查）。
- **`dcp/`** — TP8 / DCP / DPA 对比实验的脚本与图表：Pod 清单（`server.yaml`、`bench.yaml`）、压测脚本（`bench.sh`、`run_scheme.sh`、`run_extra.sh`、`extra_driver.sh`）、进程快照脚本（`snapshot.sh`），以及带画图脚本的 `figures/`。文档中引用的原始结果（`results/`）与汇总 CSV（`csv/`）未包含在仓库中。
- **`sn-pdd/`** — 单节点 PD 实验：上述文档，以及各实验目录（`lab1/`–`lab4/`）中的部署脚本、压测客户端、分析代码与结果。
- **`code/`** — 可直接运行的最小验证脚本，把分布式计算与单卡参考结果对照（MHA + TP、MLA + TP、MLA + DCP + TP、MoE 前向/反向、TP + EP 单层）；以 CPU/gloo 为主，另有一个 GPU/NCCL 版本。
- **`sharing/`** — KV Cache 共享部署：集中式与分布式 Mooncake 存储清单，以及 store/worker 脚本。
- **`nixl/`** — NIXL 相关笔记与辅助文件。
- **`backup/`** — 归档的工作笔记与指南早期版本（不属于正式文档）。

## 核心概念

**PD 分离（Prefill/Decode Disaggregation）** 将提示词处理（prefill，计算受限）与 token 生成（decode，显存带宽受限）拆分到独立的工作池，通过 **KV Cache 连接器**（Mooncake 或 NIXL/UCX）经 RDMA/RoCE 传输已计算的 KV Cache。这能提升 GPU 利用率、减少请求间干扰，并提高整体服务吞吐。

**KV Cache 共享** 让多个 vLLM worker 通过共享的 Mooncake 存储（集中式、分布式或混合）发布与检索缓存的 KV 块，避免对共享前缀的重复 prefill 计算，降低 TTFT。

**DEP（DP Attention + 专家并行）** 在单节点内以 DP attention rank 与专家并行运行 DeepSeek-V3 类 MoE 模型，Prefill 与 Decode 池之间通过 NIXL 传输 KV Cache。

**Decode Context Parallelism（DCP）** 把 DeepSeek-V3 等 MLA 模型的 KV Cache 按 token 切分到 TP 组内的各卡，而不是在每张卡上各存一整份，从而扩大 KV 池（我们的实测中 8 卡为 7.92 倍）。在单个 B300×8 节点上，对 TP8 的 KV 已装满的长上下文、高并发负载，吞吐比 TP8 高 20%~34%，代价是短上下文负载的吞吐低 19%~29%；DP Attention 则在短上下文、并发很高的负载下最快。

## 环境要求

- 支持 GPU worker 与 **RDMA/RoCE** 的 Kubernetes 集群（已在 DOKS 上验证）
- 已安装并配置 [Multus CNI](https://github.com/k8snetworkplumbingwg/multus-cni)、ipvlan CNI 与 Whereabouts IPAM（参见 [amd-mn-k8s-environment](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-environment.MD) 与 [amd-mn-k8s-rdma-sharing.MD](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-rdma-sharing.MD) 环境准备指南）
- 支持 Mooncake / NIXL 的 vLLM（≥ 0.31.0）镜像
- DCP 指南是例外：它只需要一个 8 卡 NVIDIA B300 节点（vLLM 0.35.0），不需要 RDMA 或多节点环境
- `sn-pdd/` 实验同样在单节点上进行（NVIDIA B300，NVLink，最多 5 张卡，vLLM 0.35.0，vllm-router），不需要 RDMA 或多节点环境

## 快速开始

1. 准备支持 RDMA 的 Kubernetes 环境（见上方指南链接）。
2. 根据你的场景选择架构：
   - AMD 上的 PD 分离 → 从 [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD)（Mooncake）或 [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD)（NIXL）开始
   - KV Cache 共享 → [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD)
   - NVIDIA B300 上的 DeepSeek-V3 DEP → [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md)
   - 在单节点上为 DeepSeek-V3 选择并行策略（TP8 / DCP / DPA）→ [decode-context-parallelism-en.md](decode-context-parallelism-en.md)
   - 判断单节点上是否值得做 PD 分离 → [sn-pdd/sn-pdd.md](sn-pdd/sn-pdd.md)
3. 应用对应目录中的部署清单，并按指南的步骤操作。

## 许可证

[MIT](LICENSE)
