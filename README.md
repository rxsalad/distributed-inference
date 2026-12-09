# Distributed Inference

[English](README.md) | [简体中文](README_zh-CN.md)

Practical guides, Kubernetes manifests, benchmark scripts, and measurement tooling for **multi-node distributed LLM inference with vLLM** — covering Prefill/Decode (PD) Disaggregation, KV cache sharing, and Expert Parallelism (EP) deployments on RDMA-enabled GPU clusters.

## What's Here

### Guides (root)

| Document | Topic |
|---|---|
| [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD) | PD Disaggregation with vLLM and **MooncakeConnector** on DOKS (AMD GPUs): concepts, step-by-step deployment, and KV transfer benchmarks across TP1/TP4/TP8 intra- and inter-node configurations |
| [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD) | PD Disaggregation with vLLM and **NixlConnector** on DOKS: UCX/NIXL concepts, architecture, and deployment walkthrough |
| [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD) | KV cache **sharing** with vLLM and MooncakeStoreConnector on DOKS: centralized, distributed, and hybrid store architectures |
| [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md) | DeepSeek-V3 (FP8) PD Disaggregation on **NVIDIA B300×8** rail-optimized clusters with **DEP** (DP Attention + Expert Parallelism): 1 prefill node + 1 decode node, NIXL KV transfer — principles, deployment, observation, and measurement |
| [pdd-dpa-ep-nvidia(2p2d)-en.md](pdd-dpa-ep-nvidia(2p2d)-en.md) | Same DEP architecture scaled to **2 prefill + 2 decode nodes** |

### Directories

- **`pdd/`** — Deployment manifests and tooling for Mooncake PD Disaggregation: Kubernetes/DOKS YAML for various TP×rails configurations (1P1D1R, 1P3D1R, tp4/tp8, 4/8 rails), a prefill/decode router script (`mc-pdd-router.py`), point-to-point bandwidth test (`p2p_bw_test.py`), and plotting scripts for throughput/latency results.
- **`pdd-dpa-ep-nvidia/`** — DEP (DP Attention + EP) PD deployment on NVIDIA B300: `pdd-dep.yaml`, launch scripts, and **`traffic-tools/`** — measurement tooling for RDMA/NIXL traffic analysis (RoCE byte samplers, per-request and windowed traffic analysis, NVLink/RDMA counters, MR/endpoint inspection).
- **`sharing/`** — KV cache sharing deployments: centralized and distributed Mooncake store manifests, plus store/worker scripts.
- **`nixl/`** — NIXL-related notes and helper files.
- **`backup/`** — Archived working notes and earlier versions of the guides (not part of the main documentation).

## Key Concepts

**PD Disaggregation** separates prompt processing (prefill, compute-bound) from token generation (decode, memory-bound) into independent worker pools, connected by a **KV cache connector** (Mooncake or NIXL/UCX) that transfers the computed KV cache over RDMA/RoCE. This improves GPU utilization, reduces request interference, and increases serving throughput.

**KV cache sharing** lets multiple vLLM workers publish and retrieve cached KV blocks through a shared Mooncake store (centralized, distributed, or hybrid), eliminating redundant prefill computation for shared prompt prefixes and lowering TTFT.

**DEP (DP Attention + EP)** runs DeepSeek-V3-style MoE models with DP attention ranks and expert parallelism within each node, with NIXL transferring KV cache between prefill and decode pools.

## Prerequisites

- Kubernetes cluster (tested on DOKS) with GPU workers and **RDMA/RoCE** support
- [Multus CNI](https://github.com/k8snetworkplumbingwg/multus-cni), ipvlan CNI, and Whereabouts IPAM installed and configured (see the [amd-mn-k8s-environment](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-environment.MD) and [amd-mn-k8s-rdma-sharing.MD](https://github.com/rxsalad/multi-node-solutions/blob/main/amd-mn-k8s-rdma-sharing.MD) preparation guides)
- vLLM (≥ 0.31.0) images with Mooncake / NIXL support

## Getting Started

1. Prepare the RDMA-enabled Kubernetes environment (guides linked above).
2. Pick the architecture matching your use case:
   - PD Disaggregation on AMD → start with [mc-pdd-doks-amd.MD](mc-pdd-doks-amd.MD) (Mooncake) or [nixl-pdd-doks-amd.MD](nixl-pdd-doks-amd.MD) (NIXL)
   - KV cache sharing → [mc-kv-cache-sharing.MD](mc-kv-cache-sharing.MD)
   - DeepSeek-V3 DEP on NVIDIA B300 → [pdd-dpa-ep-nvidia(1p1d)-en.md](pdd-dpa-ep-nvidia(1p1d)-en.md)
3. Apply the manifests from the matching directory and follow the guide's step-by-step instructions.

## License

[MIT](LICENSE)
