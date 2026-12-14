# Distributed Inference

[English](README.md) | [简体中文](README_zh-CN.md)

Practical guides, Kubernetes manifests, benchmark scripts, and measurement tooling for **multi-node distributed LLM inference with vLLM** — covering Prefill/Decode (PD) Disaggregation, KV cache sharing, and Expert Parallelism (EP) deployments on RDMA-enabled GPU clusters, plus a single-node comparison of parallelism strategies (TP8 / Decode Context Parallelism / DP Attention) for DeepSeek-V3.

## What's Here

### Guides (root)

| Document | Topic |
|---|---|
| [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD) | PD Disaggregation with vLLM and **MooncakeConnector** on DOKS (AMD GPUs): concepts, step-by-step deployment, and KV transfer benchmarks across TP1/TP4/TP8 intra- and inter-node configurations, with NUMA-aligned and NUMA-misaligned GPU-to-NIC mappings |
| [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD) | PD Disaggregation with vLLM and **NixlConnector** on DOKS: UCX/NIXL concepts, architecture, and deployment walkthrough |
| [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD) | KV cache **sharing** with vLLM and MooncakeStoreConnector on DOKS: centralized, distributed, and hybrid store architectures |
| [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md) | DeepSeek-V3 (FP8) PD Disaggregation on **NVIDIA B300×8** rail-optimized clusters with **DEP** (DP Attention + Expert Parallelism): 1 prefill node + 1 decode node, NIXL KV transfer — principles, deployment, observation, and measurement |
| [pdd-dpa-ep-nvidia(2p2d)-en.md](pdd-dpa-ep-nvidia(2p2d)-en.md) | Same DEP architecture scaled to **2 prefill + 2 decode nodes** (DP16 + EP16 per pool): process layout, EP collective traffic over NVLink/RDMA, cross-node KV transfer, and a comparison with 1P1D |
| [decode-context-parallelism-en.md](decode-context-parallelism-en.md) | DeepSeek-V3 (FP8) **TP8 vs DCP vs DPA** on a single **NVIDIA B300×8** node with vLLM 0.35.0: KV capacity, single-request latency, and throughput / TTFT / TPOT / ITL across four scenarios (17 concurrency points), with recommendations on which scheme to use when. Chinese version: [dcp/decode-context-parallelism.md](dcp/decode-context-parallelism.md) |

### Directories

- **`pdd/`** — Deployment manifests and tooling for Mooncake PD Disaggregation: Kubernetes/DOKS YAML for various TP×rails configurations (1P1D1R, 1P3D1R, tp4/tp8, 4/8 rails), a prefill/decode router script (`mc-pdd-router.py`), point-to-point bandwidth test (`p2p_bw_test.py`), and plotting scripts for throughput/latency results.
- **`pdd-dpa-ep-nvidia/`** — DEP (DP Attention + EP) PD deployment on NVIDIA B300: `pdd-dep.yaml`, launch scripts, and **`traffic-tools/`** — measurement tooling for RDMA/NIXL traffic analysis (RoCE byte samplers, per-request and windowed traffic analysis, NVLink/RDMA counters, MR/endpoint inspection).
- **`dcp/`** — Scripts and figures for the TP8 / DCP / DPA benchmark: Pod manifests (`server.yaml`, `bench.yaml`), benchmark scripts (`bench.sh`, `run_scheme.sh`, `run_extra.sh`, `extra_driver.sh`), a process snapshot script (`snapshot.sh`), and `figures/` with the plotting script. The raw results (`results/`) and summary CSVs (`csv/`) referenced by the guide are not included in the repository.
- **`sharing/`** — KV cache sharing deployments: centralized and distributed Mooncake store manifests, plus store/worker scripts.
- **`nixl/`** — NIXL-related notes and helper files.
- **`backup/`** — Archived working notes and earlier versions of the guides (not part of the main documentation).

## Key Concepts

**PD Disaggregation** separates prompt processing (prefill, compute-bound) from token generation (decode, memory-bound) into independent worker pools, connected by a **KV cache connector** (Mooncake or NIXL/UCX) that transfers the computed KV cache over RDMA/RoCE. This improves GPU utilization, reduces request interference, and increases serving throughput.

**KV cache sharing** lets multiple vLLM workers publish and retrieve cached KV blocks through a shared Mooncake store (centralized, distributed, or hybrid), eliminating redundant prefill computation for shared prompt prefixes and lowering TTFT.

**DEP (DP Attention + EP)** runs DeepSeek-V3-style MoE models with DP attention ranks and expert parallelism within each node, with NIXL transferring KV cache between prefill and decode pools.

**Decode Context Parallelism (DCP)** shards the KV cache of MLA models such as DeepSeek-V3 across the TP group by token instead of replicating it on every GPU, which enlarges the KV pool (7.92× on 8 GPUs in our measurements). On a single B300×8 node it gave 20–34% higher throughput than TP8 for long-context, high-concurrency workloads where TP8's KV cache is full, at the cost of 19–29% lower throughput on short-context workloads; DP Attention was fastest for short-context, very-high-concurrency workloads.

## Prerequisites

- Kubernetes cluster (tested on DOKS) with GPU workers and **RDMA/RoCE** support
- [Multus CNI](https://github.com/k8snetworkplumbingwg/multus-cni), ipvlan CNI, and Whereabouts IPAM installed and configured (see the [amd-mn-k8s-environment](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-environment.MD) and [amd-mn-k8s-rdma-sharing.MD](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-rdma-sharing.MD) preparation guides)
- vLLM (≥ 0.31.0) images with Mooncake / NIXL support
- The DCP guide is the exception: it needs only a single 8-GPU NVIDIA B300 node (vLLM 0.35.0) and no RDMA or multi-node setup

## Getting Started

1. Prepare the RDMA-enabled Kubernetes environment (guides linked above).
2. Pick the architecture matching your use case:
   - PD Disaggregation on AMD → start with [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD) (Mooncake) or [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD) (NIXL)
   - KV cache sharing → [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD)
   - DeepSeek-V3 DEP on NVIDIA B300 → [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md)
   - Choosing a parallelism strategy for DeepSeek-V3 on a single node (TP8 vs DCP vs DPA) → [decode-context-parallelism-en.md](decode-context-parallelism-en.md)
3. Apply the manifests from the matching directory and follow the guide's step-by-step instructions.

## License

[MIT](LICENSE)
