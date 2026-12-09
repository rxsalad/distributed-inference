# 分布式推理

[English](README.md) | [简体中文](README_zh-CN.md)

基于 vLLM 的**多节点分布式大模型推理**实战指南、Kubernetes 部署清单、基准测试脚本与流量测量工具 —— 涵盖 Prefill/Decode（PD）分离、KV Cache 共享，以及 RDMA GPU 集群上的专家并行（EP）部署。

## 内容概览

### 根目录指南

| 文档 | 主题 |
|---|---|
| [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD) | 在 DOKS（AMD GPU）上使用 vLLM 与 **MooncakeConnector** 的 PD 分离部署：概念讲解、逐步部署，以及 TP1/TP4/TP8 节点内/跨节点配置下的 KV 传输基准测试 |
| [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD) | 在 DOKS 上使用 vLLM 与 **NixlConnector** 的 PD 分离部署：UCX/NIXL 概念、架构与部署流程 |
| [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD) | 在 DOKS 上使用 vLLM 与 MooncakeStoreConnector 的 KV Cache **共享**：集中式、分布式与混合存储架构 |
| [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md) | 在 **NVIDIA B300×8** 按轨优化（rail-optimized）集群上部署 DeepSeek-V3（FP8）PD 分离，采用 **DEP**（DP Attention + 专家并行）：1 Prefill 节点 + 1 Decode 节点，NIXL KV 传输 —— 包含原理、部署、观测与测量 |
| [pdd-dpa-ep-nvidia(2p2d)-en.md](pdd-dpa-ep-nvidia(2p2d)-en.md) | 同样的 DEP 架构扩展到 **2 Prefill + 2 Decode 节点** |

### 目录

- **`pdd/`** — Mooncake PD 分离的部署清单与工具：面向多种 TP×rails 组合（1P1D1R、1P3D1R、tp4/tp8、4/8 rails）的 Kubernetes/DOKS YAML、Prefill/Decode 路由脚本（`mc-pdd-router.py`）、点对点带宽测试（`p2p_bw_test.py`），以及吞吐/延迟绘图脚本。
- **`pdd-dpa-ep-nvidia/`** — NVIDIA B300 上的 DEP（DP Attention + EP）PD 部署：`pdd-dep.yaml`、启动脚本，以及 **`traffic-tools/`** —— RDMA/NIXL 流量分析的测量工具（RoCE 字节采样、按请求/按时间窗的流量分析、NVLink/RDMA 计数器、内存注册/端点检查）。
- **`sharing/`** — KV Cache 共享部署：集中式与分布式 Mooncake 存储清单，以及 store/worker 脚本。
- **`nixl/`** — NIXL 相关笔记与辅助文件。
- **`backup/`** — 归档的工作笔记与指南早期版本（不属于正式文档）。

## 核心概念

**PD 分离（Prefill/Decode Disaggregation）** 将提示词处理（prefill，计算受限）与 token 生成（decode，显存带宽受限）拆分到独立的工作池，通过 **KV Cache 连接器**（Mooncake 或 NIXL/UCX）经 RDMA/RoCE 传输已计算的 KV Cache。这能提升 GPU 利用率、减少请求间干扰，并提高整体服务吞吐。

**KV Cache 共享** 让多个 vLLM worker 通过共享的 Mooncake 存储（集中式、分布式或混合）发布与检索缓存的 KV 块，避免对共享前缀的重复 prefill 计算，降低 TTFT。

**DEP（DP Attention + 专家并行）** 在单节点内以 DP attention rank 与专家并行运行 DeepSeek-V3 类 MoE 模型，Prefill 与 Decode 池之间通过 NIXL 传输 KV Cache。

## 环境要求

- 支持 GPU worker 与 **RDMA/RoCE** 的 Kubernetes 集群（已在 DOKS 上验证）
- 已安装并配置 [Multus CNI](https://github.com/k8snetworkplumbingwg/multus-cni)、ipvlan CNI 与 Whereabouts IPAM（参见 [amd-mn-k8s-environment](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-environment.MD) 与 [amd-mn-k8s-rdma-sharing.MD](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-rdma-sharing.MD) 环境准备指南）
- 支持 Mooncake / NIXL 的 vLLM（≥ 0.31.0）镜像

## 快速开始

1. 准备支持 RDMA 的 Kubernetes 环境（见上方指南链接）。
2. 根据你的场景选择架构：
   - AMD 上的 PD 分离 → 从 [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD)（Mooncake）或 [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD)（NIXL）开始
   - KV Cache 共享 → [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD)
   - NVIDIA B300 上的 DeepSeek-V3 DEP → [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md)
3. 应用对应目录中的部署清单，并按指南的步骤操作。

## 许可证

[MIT](LICENSE)
