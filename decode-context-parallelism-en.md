# Decode Context Parallelism (DCP) in Practice: TP8 vs DCP vs DPA on B300×8

> Measured on 2026-12-13, with a supplementary run on 2026-12-14. DeepSeek-V3 FP8, single node with 8× B300, vLLM 0.35.0.
> Companion files (all in the `dcp/` directory next to this file): raw data `results/`, summary CSVs `csv/`, plotting script `figures/plot.py`, benchmark scripts (see Appendix B). This document combines environment, design, results, analysis and reproduction steps, and can be read on its own.
> In this document, **measured** means directly supported by data; **inferred** means consistent with the data but not verified by profiling.
> This is the English version of [`dcp/decode-context-parallelism.md`](dcp/decode-context-parallelism.md) (Chinese).

## Contents

- [0. Summary](#0-summary)
- [1. Background: how the three schemes differ](#1-background-how-the-three-schemes-differ)
- [2. Experiment setup](#2-experiment-setup)
- [3. Results](#3-results): capacity and process layout · single request · throughput · latency · KV usage
- [4. Analysis](#4-analysis): capacity · DCP · DPA · hypotheses · recommendations
- [5. Limitations and next steps](#5-limitations-and-next-steps)
- [Appendix A: process trees](#appendix-a-process-trees-of-the-three-schemes)
- [Appendix B: environment setup and reproduction](#appendix-b-environment-setup-and-reproduction)

## 0. Summary

We compare three parallelism schemes for DeepSeek-V3 (MLA attention + MoE) in terms of performance and where each one fits:

| Scheme | What it does |
|---|---|
| **TP8** | Both attention and MoE run on 8 GPUs (MoE experts are sharded EP8) |
| **DCP** | TP8 plus `--decode-context-parallel-size 8`, which shards the KV cache across the 8 GPUs by token |
| **DPA** | Data-parallel attention (each GPU serves its own requests) plus EP8 for MoE |

Four scenarios (short chat, long document, ultra-long context, long generation), 17 concurrency points × 3 schemes, plus single-request latency, **with zero failures**. Eleven of the points are the main run; six are a supplementary run that pushes KV pressure until DCP and DPA fill up as well.

**Recommendation at a glance** (throughput relative to TP8; details in §4.5)

| Scenario | Low concurrency | High concurrency / after TP8's KV fills |
|---|---|---|
| Short chat 1K/512 | **TP8** | **DPA** (c=1024 +49%); DCP is worst (-25% to -27%) |
| Long document 32K/512 | **TP8** | **DCP** (c=96 +20%, c=384/576 +28% to +29%) |
| Ultra-long context 100K/1K | **TP8** | **DCP** (c=48 +26%, c=128/192 +33% to +34%); DPA only matches TP8 |
| Long generation 1K/4K | TP8 ≈ DPA | **DPA** (c=512 +89%, c=1024 **+181%**) |

**Main conclusions**

1. **TP8 is the default choice**: when concurrency is low and KV is not full, it has the lowest latency and the highest throughput.
2. **DCP enlarges the KV pool by 7.92×** (18.3M vs 2.3M tokens). At the points where TP8's KV is full (long doc c=96, ultra-long c=48), throughput is 20% and 26% higher and the median TTFT is 6.6× and 6.2× lower. The supplementary run pushes the load until DCP itself is nearly full (KV 93% at ultra-long c=192); the advantage does not disappear but grows to **+28% to +34%**. The price is a fixed 2–4 ms extra per decode step, making short-context scenarios 19%–29% slower. The large TTFT drop is mostly waiting being *moved* (queueing turns into decoding slowly alongside more requests); end-to-end latency improves only 12%–25% (§4.2).
3. **DPA is far ahead for "short context + very high concurrency"** (short chat c=1024 +49%; long generation c=512/1024 +89% / +181%), but **prefill for long contexts is very slow** (single-request 100K TTFT is 4.9× TP8's), it is worst at low-concurrency long context (-51%), and decode stalls noticeably (ITL p99 up to 7.7 s, 6–7.6× TP8's). Once DPA's own ranks fill up under long-context high concurrency (busiest rank 100% at ultra-long c=128/192), throughput only matches TP8 (+3% / -1%) and falls clearly behind DCP.
4. **Limitations**: each point was run once, with no noise measurement; the source of DPA's high-concurrency advantage could not be separated from its "independent scheduling budget per rank"; the high-concurrency points are overload stress tests (TTFT often in the minutes), so they are not usable operating points for interactive services and are informative mainly for agent-style long tasks and offline batch; prefix caching was off throughout. See §4.5 and §5.

## 1. Background: how the three schemes differ

### 1.1 The problem

MLA compresses each token's KV into a small latent, which cannot be split across GPUs by head the way ordinary multi-head attention can. Under TP, **every GPU stores the full KV of all requests**, so the KV capacity of 8 GPUs equals that of one. With long contexts and high concurrency, KV fills up first and requests have to queue. DCP and DPA are two different ways to remove this replication.

### 1.2 Mechanisms of the three schemes

All three schemes enable expert parallelism (`--enable-expert-parallel`), with MoE experts sharded EP8 across the 8 GPUs; the difference lies in how **attention and MoE communicate**.

| Scheme | KV placement | Attention communication | MoE communication | Schedulers |
|---|---|---|---|---|
| TP8 | Full copy on each of the 8 GPUs | TP-group all-reduce | No all-to-all; each GPU computes only its local experts, one TP-group all-reduce at the end of the layer | 1 |
| DCP | Sharded by token across 8 GPUs (no replication) | TP-group all-reduce, plus 3 DCP-group collectives per layer: Q all-gather, LSE all-gather, output reduce-scatter | Same as TP8 | 1 |
| DPA | Each request's KV lives on one GPU; attention weights replicated per GPU | None (attention completes on a single GPU) | FlashInfer NVLink one-sided all-to-all | 8 |

The **scheduler** decides at every step which requests run on the GPU and how many tokens each processes. TP8 and DCP have a single scheduler that schedules globally; DPA has one per rank, they do not know each other's load, and the MoE all-to-all requires all ranks to synchronise at every step.

**How this table was verified** (vLLM 0.35.0 startup logs and source code, read-only):

- **MoE in TP8 and DCP**: the log shows `MoEPrepareAndFinalizeNoDPEPMonolithic`; in the source its `prepare` does no communication, and `moe_runner.py` calls `tensor_model_parallel_all_reduce` when the output has not been reduced. This comes from reading the code statically; **communication was not captured at runtime**.
- **DCP**: the log parameters include `dcp_comm_backend=ag_rs` (the default); the default code path is Q all-gather → local partial attention and LSE → `cp_lse_ag_out_rs` (all-gather LSE, then reduce-scatter the output). The source also has a direct symmetric-memory variant; **whether it was enabled in this run was not checked**.
- **DPA**: the log shows `FlashInferNVLinkOneSidedManager`. That backend is picked automatically by `all2all_backend=auto` (the source selects it on a single-node HGX B200/B300 with EP enabled); **we did not choose it ourselves**.

## 2. Experiment setup

### 2.1 Environment

```
 nuc (jump host: kubectl / doctl, scripts and results)
   │ kubectl
   ▼
 DOKS cluster rs-sfo2-dcp-solutions (sfo2, k8s 1.37.2, HA)
   ├─ rs-b300x8-pool ×1 ── Pod server-0: 8× B300, runs vllm serve for TP8 / DCP / DPA in turn
   │                          ▲  Service `server` :8000 (cluster network)
   └─ rs-cpu-pool ×2    ── Pod bench: vllm bench serve load-generation client
```

All load tests ran **within a single B300×8 node**, with no cross-node communication. `server-0` only runs `sleep infinity`; `vllm serve` for each scheme is started inside it in turn, so switching schemes does not require recreating the Pod. `bench` runs on a CPU node and reaches the server through the Service, so it does not consume the server's CPU. Setup commands are in Appendix B.

| Item | Details |
|---|---|
| GPU node | `gpu-b300x8-2304gb-fabric-contracted`: 8× NVIDIA B300 SXM6 AC (275,040 MiB each); 224 vCPU (2× Intel Xeon 6767P, 2 NUMA nodes); about 3.5 TiB RAM; Debian 13, kernel 6.12.113 |
| GPU interconnect | All 8 GPUs pairwise NVLink (`nvidia-smi topo -m` shows NV18); GPU0–3 on NUMA0, GPU4–7 on NUMA1; 16 NICs also present, unused in this single-node experiment |
| Driver / CUDA | Driver 580.196.07, CUDA 13.2 |
| CPU nodes | 2× `s-4vcpu-16gb-320gb-intel` (4 vCPU / 16 GB), one of which runs the load-generation client |
| Inference engine | vLLM 0.35.0 (image `vllm/vllm-openai:v0.35.0`, pinned tag, same image for all schemes), torch 2.14.0+cu132 |
| Model | `deepseek-ai/DeepSeek-V3` (FP8, checkpoint 641.3 GiB); HF cache on a hostPath (642 GB), survives Pod restarts |
| Benchmark tool | `vllm bench serve`, shipped in the same image |
| Other | `NCCL_DEBUG=INFO` (same for all schemes) |

### 2.2 Launch parameters

The three schemes **differ only in their parallelism flags**; everything else is identical:

``` bash
# TP8
vllm serve deepseek-ai/DeepSeek-V3 \
  --trust-remote-code \
  --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 131072 --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 16384 --max-num-seqs 1024 \
  --no-enable-prefix-caching

# DCP: the only difference from TP8 is one extra line
  --decode-context-parallel-size 8

# DPA: the only difference from TP8 is replacing --tensor-parallel-size 8 with
  --data-parallel-size 8
```

Started in the background with `kubectl exec server-0 -- bash -c 'nohup vllm serve ... > /root/vllm-<scheme>.log 2>&1 &'` (the server would be killed if a foreground session disconnected).

**Why `--max-num-batched-tokens 16384` and `--max-num-seqs 1024` are set explicitly**: in the source, the defaults for these two values come from the "≥160 GB memory tier of B200/B300" and may change with hardware or version; pinning them guarantees that all three schemes, and any future rerun, use the same values. 16384 was chosen only to stay consistent with an earlier experiment and is not claimed to be optimal. **The two parameters mean different things for DPA**: for TP8 and DCP they are per machine, for DPA they apply per rank (8× per machine), which is an uncontrolled factor (see §5).

### 2.3 Test design

**Goal**: not to prove that one scheme is better, but to answer "which scenario should pick which scheme". To limit time, only the core questions are covered: no repeated runs, SLO analysis or correctness comparison.

**Layer 1: basic characteristics** (about 10 minutes per scheme)

| What | How |
|---|---|
| Capacity | Read the startup log: weight memory, KV memory per GPU, KV pool size |
| Process layout | After startup and before load, take one snapshot with `snapshot.sh` (process tree, GPU usage, listening ports, key log lines); see Appendix A |
| Single-request latency | Concurrency 1, input 1K / 32K / 100K, output 256, 5 requests each |

**Layer 2: scenario matrix**

| Scenario | Input / output | Represents | Main concurrency points | Supplementary points | Requests |
|---|---|---|---|---|---|
| Short chat | 1K / 512 | Chat, customer service | 16, 256, 1024 | — | 4× concurrency |
| Long-document QA | 32K / 512 | RAG, document analysis | 8, 32, 96 | 384, 576 | 3× concurrency (2× for supplementary) |
| Ultra-long context | 100K / 1K | Whole books, codebases | 2, 16, 48 | 128, 192 | 2× concurrency |
| Long generation | 1K / 4K | Reasoning, chain of thought | 64, 256 | 512, 1024 | 2× concurrency |

**How the concurrency points were chosen**: TP8's KV pool is about 2.3 million tokens; a long-document request is about 33K tokens, so about 70 concurrent requests fill it and c=96 is already beyond that; an ultra-long request is about 100K, so about 23 fill it and c=48 is roughly twice that. Each scenario takes a few points: "low load / near TP8-full / beyond TP8-full". Short chat and long generation have short contexts, TP8's KV is far from full, and they show "the difference without capacity pressure".

**Layer 3: saturation-region supplementary run.** Layer 2 only reaches the point where TP8 fills up; the saturation points of DCP and DPA themselves were not measured. The supplementary run pushes KV pressure further (steps in Appendix B.4) with 6 points, requests = 2 × concurrency, other conventions as in Layer 2. As a result DCP's KV reaches 93% at most (ultra-long c=192) and DPA's busiest rank fills up (100%). Short chat is not extended: c=1024 already hits `max-num-seqs=1024`, and going higher would require changing that parameter, introducing a new variable.

### 2.4 Methodology conventions

- **Fixed output length**: `--ignore-eos`, with the output range-ratio set to 0 (`--random-range-ratio '{"input":x,"output":0}'`). A single decimal would make both input and output vary randomly.
- **Input length** is randomised by ratio (±50% for short chat, long doc and long generation; ±25% for ultra-long), fixed seed=0, and all three schemes receive the same request sequence. Ultra-long uses ±25% because 100K ±50% reaches 150K, above `max-model-len` (131072) and would fail; ±25% reaches at most 125K, 126K with the 1K output.
- **Requests per level** = multiplier × concurrency (at least 8), with 2 warm-up requests before each level; concurrency is controlled by `--max-concurrency`.
- **Closed-loop load**: `bench.sh` uses `--request-rate inf --max-concurrency c`, i.e. requests are issued at infinite rate (no time-based pacing) but at most c requests are in flight; a new request is issued only when one completes, until all are sent. So the server always has c requests in process and the sending cadence is set by "which request finishes first". This differs from "open-loop" load (arrivals at a fixed rate such as `--request-rate 2`, regardless of whether earlier requests have finished), with three consequences:
  1. Requests cannot pile up without bound, so "overload" has a ceiling (the queue is at most about c long), and TTFT reflects a state with "c requests in the system";
  2. The total time each request spends in the system ≈ concurrency ÷ request throughput (Little's law), which §4.2 uses to explain "waiting is moved";
  3. It can only answer "throughput and latency at concurrency c", not "can p99 TTFT meet the target at N requests per second"; the latter needs an open-loop sweep (see §5, next step 1).
- **Metrics**: throughput (output tok/s over the whole level), TTFT p50/p99, TPOT p50/p99, ITL p99, failures, and KV utilisation. KV is sampled every 2 seconds from `/metrics`; at each instant the mean and maximum over engines are taken, then the peak over time. DPA should expose 8 engines, which was confirmed.
- **Throughput is whole-level throughput**, including ramp-up and tail, with the first 10% not removed. Each level has only 2–4 waves, so absolute values are low, but all three schemes use the same convention.
- **`prefill_tok_s` is not used**: it is total input tokens divided by the whole-level duration, essentially a rescaled total throughput rather than an independent prefill rate. Prefill speed is read from single-request TTFT.
- **Differences below about 10% are treated as a tie** (a rule of thumb, not measured noise).
- Each scheme is started once and all tests are run before switching, in the order TP8 → DCP → DPA; results are written to disk immediately after each level.

## 3. Results

### 3.1 Capacity and process layout

![Figure 1 Total KV cache capacity](dcp/figures/fig1_kv_capacity.png)

*Figure 1 Total KV cache capacity*

- TP8 stores a full copy of the MLA KV on each of the 8 GPUs, so the memory of 8 GPUs holds only one copy's worth of KV; the pool is only 2.31M tokens.
- DCP shards KV by token across the 8 GPUs and the pool grows to 18.28M, close to the theoretical 8×.
- DPA also avoids replicating KV, but each GPU's KV pool is smaller (reason in Figure 2), 12.67M in total; moreover the pool is split over 8 ranks and a request can only use the share on its own rank.

![Figure 2 Per-GPU memory breakdown](dcp/figures/fig10_gpu_mem.png)

*Figure 2 Per-GPU memory budget (budget = 0.92 × 267.69 = 246.27 GiB)*

- TP8 and DCP have almost the same overhead (weights 79.7 GiB) and each leaves about 150 GiB for KV, which is why DCP's pool is almost exactly 8×.
- DPA's weights are 16.4 GiB larger (a full copy of attention weights per GPU), activation reserve is about 18 GiB larger and CUDA graphs about 9 GiB larger, so each GPU's KV pool is about 47 GiB smaller than TP8's. DPA's capacity disadvantage comes mainly from "what each GPU must additionally hold", not from replicated KV.

| Item | TP8 | DCP | DPA |
|---|---|---|---|
| KV pool (tokens) | 2,306,496 | **18,276,864 (7.92×)** | 1,583,744/rank × 8 = 12.67M (**5.49×**) |
| Concurrency limit at 131K context | 17.6 | 139.4 | 12.08/rank (a request cannot span ranks) |
| Weight memory per GPU | 79.74 GiB | 79.74 GiB | **96.09 GiB (+16.35)** |
| KV memory per GPU (initial estimate) | 159.98 GiB | 158.85 GiB | 122.35 GiB |
| KV pool per GPU (actual, after warm-up and CUDA graph) | 150.95 GiB | 149.52 GiB | **103.65 GiB** |
| Schedulers (EngineCore) | 1 | 1 | **8** |
| API servers | 1 (main process) | 1 (main process) | 8 (plus 1 DPCoordinator) |
| Workers | 8 | 8 | 8 |
| Startup time | 10.4 min (first run, includes compilation) | 5 min | 7.5 min |

The difference between the two "KV memory per GPU" rows is explained in §4.1. Process trees are in Appendix A.

### 3.2 Single-request latency (concurrency 1, output 256, 5 requests each)

![Figure 3 Single-request TTFT / TPOT vs input length](dcp/figures/fig3_single.png)

*Figure 3 Single-request TTFT / TPOT vs input length (x-axis drawn to scale of input length, y-axis linear)*

| Input | TTFT: TP8 | DCP | DPA | TPOT: TP8 | DCP | DPA |
|---|---|---|---|---|---|---|
| 1K | 0.05 s | 0.05 s | 0.12 s | 7.1 ms | 11.0 ms | 10.1 ms |
| 32K | 0.96 s | 0.96 s | **3.2 s** | 8.0 ms | 11.1 ms | 11.2 ms |
| 100K | 4.50 s | 4.54 s | **22.1 s** | 9.1 ms | 11.2 ms | 12.1 ms |

- At concurrency 1, DCP's TTFT is almost identical to TP8's (100K: 4.54 vs 4.50 s); prefill loses nothing.
- DCP's TPOT is 2–4 ms higher than TP8's (1K: 11.0 vs 7.1 ms), the fixed cost of the 3 extra DCP collectives per layer; the longer the input, the smaller the gap (+3.9 → +3.1 → +2.1 ms).
- DPA's TTFT degrades fastest with length (100K: 22.1 s, 4.9× TP8), consistent with "attention for a single request runs on only one GPU" (**inferred**).

### 3.3 Throughput under concurrency

Four scenarios, 17 concurrency points. ★ marks supplementary points (requests = 2 × concurrency, same convention for all three schemes). Output throughput, with the change relative to TP8 in parentheses:

| Scenario | Concurrency | TP8 | DCP | DPA |
|---|---|---|---|---|
| Short chat | 16 | 1,214 | 859 (-29%) | 987 (-19%) |
| Short chat | 256 | 6,776 | 5,059 (-25%) | 7,646 (+13%) |
| Short chat | 1024 | 10,170 | 7,432 (-27%) | **15,114 (+49%)** |
| Long doc | 8 | 280 | 262 (-6%) | 217 (-22%) |
| Long doc | 32 | 368 | 403 (+9%) | 340 (-8%) |
| Long doc | 96 | 392 | **469 (+20%)** | 437 (+12%) |
| Long doc | 384 ★ | 396 | **508 (+28%)** | 499 (+26%) |
| Long doc | 576 ★ | 398 | **513 (+29%)** | 505 (+27%) |
| Ultra-long | 2 | 109 | 97 (-10%) | 54 (-51%) |
| Ultra-long | 16 | 158 | **179 (+13%)** | 85 (-46%) |
| Ultra-long | 48 | 161 | **204 (+26%)** | 150 (-7%) |
| Ultra-long | 128 ★ | 161 | **214 (+33%)** | 167 (+3%) |
| Ultra-long | 192 ★ | 160 | **215 (+34%)** | 158 (-1%) |
| Long gen | 64 | 3,016 | 2,373 (-21%) | 3,043 (+1%) |
| Long gen | 256 | 7,510 | 6,057 (-19%) | **9,918 (+32%)** |
| Long gen | 512 ★ | 9,000 | 8,013 (-11%) | **17,016 (+89%)** |
| Long gen | 1024 ★ | 9,065 | 9,882 (+9%) | **25,525 (+181%)** |

![Figure 4 Output throughput by scenario](dcp/figures/fig2_throughput.png)

*Figure 4 Output throughput by scenario*

- Note that the four subplots have different y-axis magnitudes: short chat and long generation are in the thousands to tens of thousands, long doc and ultra-long in the hundreds.
- No scheme is best everywhere: at the highest concurrency of short chat and long generation DPA is highest; at mid-to-high concurrency of long doc and ultra-long DCP is highest; TP8 leads only at low concurrency.
- Long-context throughput flattens quickly with concurrency (ultra-long c=16 to c=48: TP8 goes only from 158 to 161), because TP8's KV is already 72% used at c=16 and full at c=48; TP8's long-generation c=512 also hits full KV (100%), and throughput stalls around 9,000.

![Figure 5 Throughput change relative to TP8](dcp/figures/fig5_relative.png)

*Figure 5 Throughput change relative to TP8*

- **DCP**'s gain grows monotonically with concurrency (i.e. KV pressure): long doc goes from -6% to +20% to +28%, ultra-long from -10% to +26% to +34%; on short chat it always trails by 19%–29%. At long-generation c=1024 DCP also overtakes TP8 (+9%), because TP8's KV is full while DCP uses only 30%.
- **DPA** splits into two extremes: it leads by a large margin at short context with high concurrency (long generation c=512/1024: +89% / +181%) and trails by a large margin at long context with low concurrency (-51%, -46%); at long context with high concurrency its own ranks also fill up and throughput only matches TP8 (ultra-long c=128/192: +3% / -1%), while long doc c=384/576 still shows +26% to +27%.
- Differences below about 10% (e.g. +9%, +3%, -1%, -7%) are treated as ties; noise was not measured.

### 3.4 Latency distribution

#### TTFT p50 / p99 (seconds)

| Scenario | Concurrency | TP8 | DCP | DPA |
|---|---|---|---|---|
| Short chat | 256 | 1.4 / 5.8 | 1.1 / 5.9 | 3.1 / 4.9 |
| Short chat | 1024 | 1.5 / 23.0 | 1.6 / 24.7 | 9.4 / 16.7 |
| Long doc | 8 | 4.2 / 7.2 | 4.1 / 5.9 | 8.9 / 13.0 |
| Long doc | 32 | 4.1 / 28.9 | 4.6 / 29.0 | 15.9 / 39.8 |
| Long doc | 96 | **35.3** / 109 | **5.3** / 87 | 24.5 / 88 |
| Long doc | 384 ★ | **405.7** / 478 | 144.2 / 368 | **48.0** / 372 |
| Long doc | 576 ★ | **650.7** / 727 | 331.5 / 554 | **219.9** / 546 |
| Ultra-long | 2 | 5.5 / 10.1 | 5.5 / 10.2 | 19.6 / 35.4 |
| Ultra-long | 16 | 15.9 / 67.9 | 20.7 / 68.2 | 69.5 / 178 |
| Ultra-long | 48 | **166** / 280 | **26.9** / 198 | 91.7 / 301 |
| Ultra-long | 128 ★ | **664.5** / 762 | **37.2** / 557 | 145.8 / 729 |
| Ultra-long | 192 ★ | **1068.5** / 1185 | **138.5** / 861 | 518.6 / 1103 |
| Long gen | 1024 ★ | 20.6 / 195 | **2.0** / 24.8 | 8.9 / 16.5 |

![Figure 6 TTFT p50 and p99](dcp/figures/fig6_ttft.png)

*Figure 6 TTFT p50 and p99 (log axis; visual differences between bars are smaller than the real ratios)*

- TP8 queues longest once KV is full: TTFT p50 is 35.3 s at long doc c=96 and 166 s at ultra-long c=48, and it keeps worsening to 651 s at long doc c=576 and 1069 s at ultra-long c=192. DCP is at 332 s at long doc c=576 and 138 s at ultra-long c=192; at ultra-long c=128 it is only 37 s (vs TP8's 664 s).
- At long doc c=384/576, DPA's TTFT p50 is actually the lowest (48 s / 220 s, vs DCP's 144 s / 332 s) (possibly because 8 ranks share the requests and prefill parallelism is high, **inferred**); but its p99 is comparable to DCP's, and the slowest requests are equally slow.
- DPA's TTFT is high even without capacity pressure (long doc c=8: 8.9 vs 4.2 s; ultra-long c=2: 19.6 vs 5.5 s), consistent with slow single-request prefill.
- Long gen c=1024: TP8's KV is full, TTFT p50 is 20.6 s (p99 195 s); DCP 2.0 s and DPA 8.9 s, DCP being the lowest.

#### TPOT p50 / p99 (milliseconds)

| Scenario | Concurrency | TP8 | DCP | DPA |
|---|---|---|---|---|
| Short chat | 16 | 12.5 / 13.2 | 18.0 / 18.5 | 15.4 / 16.3 |
| Short chat | 1024 | 97 / 99 | 134 / 136 | **49 / 66** |
| Long doc | 32 | 79 / 84 | 71 / 77 | 59 / 96 |
| Long doc | 96 | 166 / 170 | 196 / 204 | 173 / 217 |
| Long doc | 384 ★ | 166 / 179 | 480 / 490 | 683 / 739 |
| Ultra-long | 16 | 89 / 96 | 71 / 84 | 130 / 176 |
| Ultra-long | 48 | 129 / 135 | 215 / 234 | 214 / 301 |
| Ultra-long | 128 ★ | 130 / 137 | 563 / 582 | 625 / 686 |
| Ultra-long | 192 ★ | 130 / 141 | 742 / 758 | 652 / 756 |
| Long gen | 256 | 33.7 / 34.0 | 41.9 / 42.1 | **25.1 / 25.7** |
| Long gen | 1024 ★ | 79.6 / 131 | 102.6 / 103.1 | **37.8 / 40.2** |

![Figure 7 TPOT p50 and p99](dcp/figures/fig7_tpot.png)

*Figure 7 TPOT p50 and p99*

- DCP's TPOT is higher than TP8's at most points (short chat c=16: 18.0 vs 12.5 ms), the fixed communication cost. But read the long-context high-concurrency points carefully: ultra-long c=48 shows 215 vs 129 ms, partly because DCP runs more requests at the same time with larger batches, while TP8's remaining requests are queueing; this cannot be read directly as DCP being slower. The supplementary run pushes this to the extreme: at ultra-long c=128/192 DCP serves the most simultaneous requests and TPOT reaches 563 / 742 ms (TP8 about 130 ms).
- DPA has the lowest TPOT at short context with high concurrency (long gen c=1024: 38 vs 80 ms; short chat c=1024: 49 vs 97 ms), and clearly the highest at long context (ultra-long c=128: 625 ms). Again, this should not be read without looking at throughput.
- At most points p50 and p99 are close, which indicates stable decode step times; DPA's p99 differs more from its p50.

#### ITL p99 (milliseconds; the tail of inter-token gaps, reflecting decode stalls)

| Scenario | Concurrency | TP8 | DCP | DPA |
|---|---|---|---|---|
| Short chat | 1024 | 361 | 397 | **188** |
| Long doc | 32 | 544 | 533 | **2,176** |
| Long doc | 96 | 597 | 585 | **3,485** |
| Long doc | 384 ★ | 597 | 618 | **3,864** |
| Ultra-long | 16 | 966 | 966 | **4,866** |
| Ultra-long | 48 | 1,010 | 1,067 | **6,663** |
| Ultra-long | 128 ★ | 1,013 | 1,164 | **7,701** |
| Ultra-long | 192 ★ | 1,018 | 1,185 | **7,707** |
| Long gen | 1024 ★ | 337 | 375 | **128** |

![Figure 8 ITL p99](dcp/figures/fig8_itl.png)

*Figure 8 ITL p99*

- In scenarios containing long prefills, DPA's inter-token tail reaches seconds: 3.5 s at long doc c=96, 6.7 s at ultra-long c=48, and 7.7 s at ultra-long c=128/192, about 5.8–7.6× TP8's; TP8 and DCP are essentially the same (about 0.5–1.2 s).
- A **hypothesis** consistent with the data: the MoE all-to-all requires all ranks to synchronise at every step, so while one rank runs a long prefill it holds back the decode of the other ranks. DPA's ITL p99 keeps worsening with concurrency (3.9 s at long doc c=384) while TP8/DCP stay at 0.6–1.2 s, which further supports this explanation.
- Only at points where prefill is very short (short chat c=1024, long gen c=1024) does DPA have the lowest ITL p99 (188 ms, 128 ms), which also supports this explanation.

### 3.5 Peak KV usage

KV usage is the peak over time; for DPA it is "mean / busiest rank".

| Point | TP8 | DCP | DPA (mean / busiest rank) |
|---|---|---|---|
| Short chat c=1024 | 68.2% | 9.8% | 12.5% / 13.0% |
| Long doc c=32 | 47.5% | 6.0% | 8.6% / 18.8% |
| Long doc c=96 | **99.9%** | 18.3% | 26.4% / 33.0% |
| Long doc c=384 ★ | **100%** | 46.4% | 99.1% / **100%** |
| Ultra-long c=16 | 71.8% | 9.1% | 13.1% / 37.8% |
| Ultra-long c=48 | **98.5%** | 27.5% | 39.6% / 52.3% |
| Ultra-long c=128 ★ | **100%** | 71.8% | 98.3% / **100%** |
| Ultra-long c=192 ★ | **100%** | 92.6% | 98.3% / **100%** |
| Long gen c=1024 ★ | **100%** | 29.9% | 41.5% / 42.5% |

![Figure 9 Long-context high-concurrency points: TTFT p50, ITL p99, KV peak](dcp/figures/fig4_saturation.png)

*Figure 9 Long-context high-concurrency points (including the saturation-region supplement): TTFT p50, ITL p99, KV peak*

The three metrics are shown together for comparison but mean different things: **TTFT reflects queueing, ITL reflects decode stalls, and the two are not causally related**. TP8's TTFT rises from 35 s to 1069 s with concurrency while its ITL p99 stays at 0.6–1.0 s; DPA's high ITL p99 comes from long prefills holding back the decode of the other ranks (§4.3), not from queueing.

- At the five points in the figure, TP8's KV is 99%–100% used throughout and TTFT p50 rises with concurrency: 35 s (long doc c=96) → 406 s (c=384); 166 s (ultra-long c=48) → 665 s (c=128) → 1069 s (c=192).
- DCP's KV usage rises with concurrency from 18% / 28% to 46% / 72% / 93%, and TTFT p50 from 5.3 s / 26.9 s to 144 s / 37 s / 138 s, still only 1/2.8 to 1/17.9 of TP8's; ITL stays on par with TP8's (about 0.6–1.2 s). See §4.2 for interpretation.
- At c=96 and c=48 DPA's KV usage is not high (26%, 40%) yet its ITL p99 already reaches 3.5 s and 6.7 s (middle panel); at the supplementary points its busiest rank is full (right panel) and ITL p99 reaches 7.7 s. See §4.3 for interpretation.

![Figure 10 Peak KV usage at each point](dcp/figures/fig9_kv_peak.png)

*Figure 10 Peak KV usage at each point*

- Under the same load, DCP's usage is only about 1/4 to 1/8 of TP8's (long doc c=96: 18% vs 100%; ultra-long c=16: 9% vs 72%), because its pool is 7.92× larger.
- DPA's usage is unbalanced across ranks: at ultra-long c=16 the mean is 13% and the busiest rank 38%, about 2.9×; short chat is very balanced.
- Long gen c=1024 (short prompts, long outputs, KV pressure from output length): only TP8 is full, DCP uses 30% and DPA 41%.
- TP8 is already at 48% at long doc c=32 and 72% at ultra-long c=16, and full at c=96 / c=48, consistent with the long-context throughput growth flattening there in §3.3.

## 4. Analysis

### 4.1 Capacity: DCP is close to the theoretical 8×, DPA only 5.5×

The size of the KV pool is determined by the KV memory each GPU finally gets. The startup log contains two numbers: the **initial estimate** after weights are loaded (`Available KV cache memory`: 159.98 / 158.85 / 122.35 GiB), and the **actual pool** re-determined from measurements after warm-up and CUDA graph capture (`Extended KV cache`: 150.95 / 149.52 / 103.65 GiB, 64 tokens per block). The token count of the pool is determined by the latter: 36,039 blocks × 64 = 2,306,496 (TP8); DPA 24,746 blocks × 64 = 1,583,744 per rank.

The per-GPU memory budget is 246.27 GiB for all schemes (`gpu_memory_utilization` 0.92 × 267.69); after subtracting each overhead, what remains is the KV pool:

| Per GPU, GiB | TP8 | DCP | DPA | DPA minus TP8 |
|---|---|---|---|---|
| Weights | 79.74 | 79.74 | 96.09 | **+16.35** |
| Other non-torch | 1.97 | 3.10 | 5.25 | +3.3 |
| Activation reserve | 7.20 | 6.98 | 25.62 | **+18.4** |
| CUDA graphs | 5.84 | 6.10 | 14.82 | **+9.0** |
| **KV pool** | **150.95** | **149.52** | **103.65** | **−47.3** |

(The items sum to 0.6–0.8 GiB less than the budget; that remainder is unclassified.)

- **DCP 7.92×** (theoretical 8×): its overhead is almost the same as TP8's and each GPU's KV pool is 149.52 vs 150.95 GiB; since KV is no longer replicated, the pool is almost exactly 8×: 35,697 blocks × 8 ÷ 36,039 blocks = 7.92.
- **DPA 5.49×**: it also avoids replicating KV, but each GPU's KV pool is only 103.65 GiB, 69% of TP8's, and 8 × 0.69 = 5.49. The missing 47.3 GiB comes from four items:
  1. **Replicated weights +16.35**: attention weights are a full copy on every GPU instead of being split 8 ways (96.09 vs 79.74 GiB loaded).
  2. **Activation reserve +18.4**: peak activation actually allocated is 22.58 vs 4.58 GiB. The reason is **inferred**: DPA's MoE uses all-to-all, so each GPU handles its own tokens and also receives tokens routed to its experts from the other 7 ranks, which needs larger buffers; TP8/DCP have no all-to-all.
  3. **CUDA graphs +9.0**: capture takes 14.82 vs 5.84 GiB; the reason was not investigated.
  4. **non-torch +3.3**: may include FlashInfer one-sided NVLink buffers; the log does not label this directly.
- **Why the initial estimate cannot be used for the ratio**: using the initial estimate, DPA would be about 6.1× (122.35 vs 159.98 GiB), about 10% off the measured 5.49×. The gap comes from the initial estimate itself: it is taken before warm-up and CUDA graphs and under-counts DPA by about 18.7 GiB (what activations and CUDA graphs later take) but TP8 by only 9 GiB, so it overestimates DPA. Using the final actual pool gives exactly 5.49×.
- DPA's pool is **per rank**: a request cannot span ranks, so the "12.08× concurrency limit" is per rank.

### 4.2 DCP: when it gains and when it costs

**Cost: a fixed per-step communication overhead** (measured)

Single-request TPOT is 3.9 / 3.1 / 2.1 ms slower than TP8 (input 1K / 32K / 100K) while prefill speed equals TP8's, consistent with the 3 extra DCP-group collectives per layer. In scenarios with short context and no capacity pressure this is pure overhead: short chat is 25%–29% slower, and long generation is 19%–21% slower while TP8 is not full (narrowing to 11% at c=512). The longer the context and the higher the KV pressure, the smaller the gap.

**Gain 1: when TP8's KV is full, DCP largely avoids KV queueing** (usage and TTFT are measured; "no queueing" is inferred from them)

| Point | TP8 KV peak | TTFT p50: TP8 → DCP | Throughput |
|---|---|---|---|
| Long doc c=96 | 99.9% | 35.3 s → 5.3 s (6.6×) | +20% |
| Ultra-long c=48 | 98.5% | 166 s → 26.9 s (6.2×) | +26% |

DCP's KV usage here is only 18%–28%; requests can be scheduled almost as soon as they arrive and no longer wait for lack of KV, which is why TTFT p50 drops so much. Note that:

1. "No queueing" only means not queueing for lack of KV. DCP's p99 TTFT is still 87 s and 198 s (TP8: 109 s and 280 s), so some requests still wait; it is only at p50 that they no longer wait for KV.
2. This experiment did not measure the waiting-queue length directly (e.g. `num_requests_waiting`); it is inferred from "TP8's KV is full and TTFT is very high, while DCP's KV has plenty of room and TTFT is low".
3. DCP does not never queue: when concurrency is pushed until DCP's own KV is nearly full (about 93%) it also queues; see Gain 2.

**Gain 2: pushed to where DCP itself is nearly full, the advantage grows** (supplementary run)

The supplementary run pushes concurrency to 4–8× the point where TP8 fills up and DCP's KV reaches 93% at most, yet its advantage over TP8 not only holds but grows from +20%–26% to +28%–34%:

| Point | TP8 KV | DCP KV | Throughput | TTFT p50: TP8 → DCP |
|---|---|---|---|---|
| Long doc c=384 | 100% | 46% | +28% | 406 s → 144 s |
| Long doc c=576 | 100% | 46% | +29% | 651 s → 332 s |
| Ultra-long c=128 | 100% | 72% | +33% | 664 s → 37 s |
| Ultra-long c=192 | 100% | 93% | +34% | 1069 s → 138 s |

Reason (**inferred**): DCP's pool is 7.92× larger, so many more requests can run at once and each step has a larger batch (at the cost of higher TPOT: 563 vs 130 ms at ultra-long c=128), which raises whole-machine throughput. At long-gen c=1024 DCP also overtakes TP8 (+9%): TP8's KV is full already at c=512 and its throughput is capped, while DCP uses only 30%.

**Gain 3: DCP can be faster even before TP8's KV is full** (measured phenomenon, inferred mechanism)

At long doc c=32 and ultra-long c=16, TP8's KV is only 47.5% and 71.8% used, not full, yet DCP's TPOT is already lower (71 vs 79 ms, 71 vs 89 ms), with throughput +9% and +13%. On short chat and long generation, DCP's TPOT is worse. A **hypothesis** consistent with the data:

- DCP's benefit is that each GPU reads only 1/8 of the KV per step, so **the saving grows with the total number of tokens in flight**;
- DCP's cost depends on the **number of sequences** per step (the communication volume of Q and outputs), not on context length.

So the longer the average context and the fewer the sequences, the more DCP pays off; with short context and many sequences (short chat c=1024) the overhead dominates. This explanation was not verified by profiling.

**Crossover points**: for long doc it lies between c=8 (-6%) and c=32 (+9%), for ultra-long between c=2 (-10%) and c=16 (+13%), i.e. roughly where TP8's KV is about half used; for long generation it lies after TP8 fills up (between c=512 and c=1024). Some of these differences are below 10% and should not be taken as exact boundaries.

**How to read these TTFT numbers: waiting is moved, requests do not become 6× faster overall**

TTFT drops 6× while throughput rises only 20%, for three reasons:

1. **TTFT = queueing + prefill itself.** A single 32K long-doc prefill takes about 1 s (§3.2), while TP8's TTFT p50 is 35.3 s at c=96 and 166 s at ultra-long c=48 (a single 100K prefill takes about 4.5 s); the difference is mostly queueing, mainly because new requests cannot enter once the KV pool is full. But queueing is not all due to KV: the per-step token budget (16384) is limited, so prefill compute also queues when concurrent requests arrive together (TP8 at long doc c=32 uses only 48% KV, yet TTFT p50 is already 4.1 s, which KV does not explain). How much each contributes was not separated; "mainly KV" is an inference.
2. **Both have hit their own throughput ceiling.**

   | Long-doc concurrency | TP8 | DCP |
   |---|---|---|
   | 96 | 392 | 469 |
   | 384 ★ | 396 | 508 |
   | 576 ★ | 398 | 513 |

   TP8 stalls at about 396; at c=384 and 576 DCP uses only 46% KV and throughput no longer grows either, stalling at about 510, so the limit is not KV; at c=96 it is already at about 91% of its ceiling. Whether the ceiling is compute, memory bandwidth or per-step overhead was not profiled; all we can say is "a per-step processing capacity limit" (**inferred**).
3. **Total time differs only slightly; what differs is where it is spent.** This experiment is closed-loop with always c requests in the system, so the total time each request spends ≈ concurrency ÷ request throughput (Little's law). At long doc c=96: TP8 is 96 ÷ 0.765 ≈ 125 s, DCP is 96 ÷ 0.915 ≈ 105 s, only about 17% apart.

   | | TTFT p50 | TPOT p50 | Rough composition |
   |---|---|---|---|
   | TP8 | 35.3 s | 166 ms | Queue about 35 s first, then decode at a faster pace |
   | DCP | 5.3 s | 196 ms | Almost no queueing, but many requests run together so each decodes more slowly |

DCP's KV pool is large and can run more requests at once, so waiting changes from "queueing" to "decoding slowly alongside more requests". The 6× TTFT drop therefore mainly reflects **waiting being moved**. Adding TTFT and TPOT × output length gives a rough end-to-end estimate (p50 only, order-of-magnitude reference):

| Point | TP8 | DCP | DPA |
|---|---|---|---|
| Long doc c=96 (output 512) | about 120 s | about 106 s | about 113 s |
| Long doc c=384 (output 512, supplementary) | about 491 s | about 390 s | about 398 s |
| Ultra-long c=48 (output 1024) | about 298 s | about 247 s | about 311 s |
| Ultra-long c=128 (output 1024, supplementary) | about 797 s | about 614 s | about 786 s |
| Ultra-long c=192 (output 1024, supplementary) | about 1202 s | about 899 s | about 1186 s |

![Figure 11 Estimated end-to-end latency](dcp/figures/fig11_e2e.png)

*Figure 11 Estimated end-to-end latency (TTFT p50 + TPOT p50 × output length, order-of-magnitude reference only)*

The end-to-end improvement is far smaller than the TTFT improvement: at the two Layer-2 points DCP is only 12% and 17% better than TP8, and at the three supplementary points it grows to 21%, 23% and 25%. The throughput gain mainly comes from "letting more requests run at the same time", not from individual requests becoming faster. DPA is close to TP8 at the supplementary points (only 1%–2% better at ultra-long c=128/192); only at long doc c=384 does its low TTFT bring it level with DCP (398 vs 390 s).

### 4.3 DPA: two faces

**Strength: short context, high concurrency, decode-dominated** (measured)

- Short chat c=1024: throughput 15,114 tok/s (1.49× TP8), TPOT 49 ms (TP8: 97 ms), and also the lowest ITL p99.
- Long gen c=256: throughput +32%, TPOT 25 vs 34 ms.
- Long gen c=512/1024: TP8's KV is full at c=512 and its throughput stalls around 9,000; DPA keeps growing almost linearly to 25,525 tok/s (**+181%**) with TPOT still only 38 ms (TP8: 80 ms) and ITL p99 of 128 ms (TP8: 337 ms).

This is the most unexpected result of the experiment. Possible reasons (**inferred, not separated**):

1. DPA has no attention-layer TP all-reduce, so the only per-layer communication left is the MoE all-to-all;
2. Each rank has its own `max-num-batched-tokens` (16384) and `max-num-seqs` (1024) budget, so the machine-wide budget is 8× TP8's;
3. TP8 at short chat c=1024 exactly hits the `max-num-seqs=1024` limit, which may depress its number; long gen c=1024 is constrained by the same limit.

The last two points make the comparison **not fully like-for-like**, so "DPA is 49% to 181% faster at high-concurrency short context" should be read as "under each scheme's default scheduling budget" rather than a pure difference in parallelism.

**Weakness: slow long-context prefill (measured) and decode stalls (measured)**

- Single-request prefill: 1K is 2.3× slower, 32K 3.4× slower, 100K **4.9×** slower (22.1 vs 4.5 s). The gap grows with length, consistent with "attention for a single request runs on one GPU only (TP1)" (**inferred**; the other 7 GPUs have nothing to do at that moment).
- Worst at low-concurrency long context: ultra-long c=2 throughput is only half of TP8's; c=16 is still -46%. As concurrency rises the gap narrows (c=48: -7%) because all 8 ranks have work; but beyond that (c=128/192, busiest rank already 100%) DPA runs out of room: throughput only matches TP8 (+3% / -1%), clearly behind DCP (+33% / +34%). Long doc c=384/576 still shows +26% to +27% even though the busiest rank is also full there, without the "only matches TP8" behaviour seen on ultra-long; the cause was not investigated.
- **ITL p99 degrades sharply**: 3.5 s at long doc c=96, 6.7 s at ultra-long c=48, and 7.7 s at ultra-long c=128/192, about 5.8–7.6× TP8's. Consistent with "the MoE all-to-all requires ranks to synchronise, so a rank doing a long prefill holds back the others" (**inferred**).
- **Unbalanced load across ranks** (measured): at ultra-long c=16 KV averages 13.1% with the busiest rank at 37.8% (about 2.9×); at long doc c=32 it is 8.6% vs 18.8% (2.2×). Short chat is well balanced (12.5% vs 13.0%).

**Capacity is not DPA's bottleneck at low concurrency, but it is in the saturation region**: at long doc c=96 and ultra-long c=48 the busiest rank is only at 33% and 52%, and the disadvantage comes from prefill speed and synchronisation; but at long doc c=384 and ultra-long c=128/192 the busiest rank is already 100%, and the per-rank pool (a request cannot span ranks) becomes a hard limit that is reached before DCP's.

### 4.4 The three hypotheses from the plan

| Hypothesis | Conclusion | Evidence |
|---|---|---|
| H1: with short context and no capacity pressure, TP8 is fastest | **Mostly holds**: at low concurrency TP8 is best or tied in all four scenarios; **but DPA overtakes it at high-concurrency short chat and long generation** | §3.3 |
| H2: DCP and DPA only have a chance with high-concurrency long context once TP8's KV is full | **Holds for DCP and its advantage grows with concurrency; partly holds for DPA** | Long doc c=96: DCP +20%, DPA +12%; ultra-long c=48: DCP +26%, DPA -7%; saturation region: DCP +28% to +34%, DPA only matches TP8 at ultra-long c=128/192 |
| H3: DPA's single-request long-context latency is poor | **Holds, and worse than expected** | 100K single-request TTFT 22.1 s vs 4.5 s |

### 4.5 Recommendations

First look at the **average context length** and **whether concurrency is high enough for TP8's KV to fill up**:

| Condition | Choice | Notes |
|---|---|---|
| Low concurrency, or KV will not fill | **TP8** | Lowest latency; DCP/DPA not needed |
| Long context (≥32K) + concurrency high enough that TP8's KV is about to fill or is full | **DCP** | Throughput +20% to +34%, much less queueing; 2–4 ms extra per step for a single request; advantage still holds at KV 93% in measurements |
| Short context (≤ a few K) + very high concurrency, or decode-dominated | **DPA** | Throughput up to +32% to +181%; TTFT p50 gets longer; **do not use for long context at low concurrency** |
| Long context, low concurrency | TP8 (or DCP) | DPA is worst here |
| Long context, concurrency beyond a single DPA rank's capacity | DCP | DPA's busiest rank fills first and throughput falls back to TP8's level |
| Sensitive to inter-token jitter and long prefills are mixed in | Avoid DPA | ITL p99 can reach seconds (measured up to 7.7 s) |

**A second layer, by the workload's latency tolerance.** The high-concurrency points of this experiment are overload stress tests, with TTFT often in the hundreds or even thousands of seconds; these points mean different things for different kinds of workloads:

| Workload type | What matters | How to use this experiment's data |
|---|---|---|
| Interactive (chat, real-time RAG) | p99 TTFT in seconds | For short chat with c≤256, p99 TTFT is about 5–6 s for all three schemes, which is acceptable, and DPA's throughput is higher there (c=256 +13%); for long-context scenarios only the lowest-concurrency points (long doc c=8, ultra-long c=2) come close, all others miss the target and cannot be used as operating points; within that range TP8 is best |
| Agent / long tasks | Task completion time, tasks completed per unit time; TTFT in the minutes is acceptable | High-concurrency points are informative (DCP +20% to +34% at long context, DPA leads at short context with high concurrency). But they **cannot be applied directly**: prefix caching was off throughout and the inputs are random, whereas real agents reuse long contexts repeatedly; agent steps are sequential so per-step latency accumulates, and multi-step tasks were not measured |
| Offline batch | Throughput only | Directly applicable, choose from the table above |

One more caveat: **DCP's 7.92× larger KV pool does not mean it can carry about 8× the concurrency.** At long doc c=384 DCP's KV is only 46% used and TTFT p50 is already 144 s; the bottleneck there is prefill compute and per-step processing capacity, not KV.

## 5. Limitations and next steps

**Limitations**

- **Each point was run once, with no noise measurement.** Differences below about 10% are treated as ties: DCP at long doc c=32 (+9%), DPA at long gen c=64 (+1%), DPA at ultra-long c=48 (-7%), DPA at ultra-long c=128/192 (+3% / -1%), DCP at long gen c=1024 (+9%), and so on all fall in this range.
- **Each level has only 2–4 waves**, so ramp-up and tail take a large share of the whole-level throughput and absolute values are low; all three schemes use the same convention so the comparison holds, but these are not steady-state limits.
- **The concurrency points now cover each scheme's saturation region (long context and long generation)**: DCP reaches KV 93% at most (ultra-long c=192), DPA's busiest rank 100%, TP8 100%. Short chat was not extended (limited by `max-num-seqs=1024`), so DCP's and DPA's saturation points on short chat are still unmeasured; DCP's true 100% level on long doc and ultra-long was not reached either.
- **DPA's comparison is not fully like-for-like**: the independent `max-num-batched-tokens` / `max-num-seqs` budget per rank makes the machine-wide budget 8× TP8's, which may inflate DPA's high-concurrency advantage; no control experiment was run.
- **Most mechanism analysis is inferred**: no profiling; whether DCP's direct symmetric-memory variant is enabled was not checked; DPA's MoE backend was chosen by `auto` and not compared with other backends; the MoE communication path of TP8/DCP comes from static code reading. The cause of DPA's larger activation reserve (all-to-all buffers) is inferred, and why CUDA graphs take 9 GiB more was not investigated.
- **The high-concurrency points are overload stress tests and no SLO analysis was done**: TTFT is often in the hundreds of seconds and does not represent the range usable online; the maximum throughput that still meets a latency target (goodput) was not measured. These points are informative for agent-style long tasks and offline batch but not applicable to interactive workloads (see §4.5).
- **Prefix caching was off throughout and inputs are random text**: real agents reuse long contexts repeatedly; with it on, prefill cost and KV usage would differ and the gaps between the three schemes may change. Agent-style multi-step sequential tasks were not measured.
- **The load-generation client may be a bottleneck**: `bench` runs on a 4-vCPU CPU node, and at c=1024 or with 100K prompts the client itself may limit throughput; this experiment did not verify that specifically (the plan only included a smoke test).
- Single node, single model, single version; output length is fixed and EOS is ignored, so real length distributions may differ; no output-correctness comparison was done.

**Suggested next steps** (in order of value)

1. **Sweep by latency target**: use a fixed request rate (`--request-rate`) instead of fixed concurrency, and measure each scheme's maximum throughput while p99 TTFT / TPOT meet the target (goodput), to answer which scheme to choose for interactive use.
2. **Enable prefix caching and simulate agents**: rerun with multi-turn requests that share prefixes, and measure task completion time and tasks completed per unit time as "multi-step sequential tasks".
3. Fix `--max-num-seqs` and the per-step token budget to make DPA and TP8 comparable, and rerun short chat c=1024 and long gen c=512/1024 to separate "parallelism scheme" from "scheduling budget".
4. Repeat key points (long doc c=32/96/384, ultra-long c=16/48/192) 3 times each to quantify noise.
5. Extend short chat into its saturation region and draw a complete curve.
6. Profile DCP's per-step time and DPA's rank synchronisation waits to verify the inferences in §4.2 and §4.3, and confirm what the bottleneck is for DCP at long doc c=384 (prefill compute / per-step overhead / bandwidth).

## Appendix A: process trees of the three schemes

Taken from the `snapshot.sh` snapshots after startup and before load (`results/<scheme>/process-*/ps.txt`, `ps --forest`). Leftover `<defunct>` zombie processes from earlier rounds, the `resource_tracker` helper process and the collection command itself have been removed.

**TP8**: 1 API server (main process), 1 scheduler, 8 workers

```
vllm serve ...                          # API server (main process)
└─ VLLM::EngineCore                     # scheduler, 1
   ├─ VLLM::Worker_TP0_EP0              # 1 worker per GPU, TP and EP both 8-way
   ├─ VLLM::Worker_TP1_EP1
   ├─ ...
   └─ VLLM::Worker_TP7_EP7
```

**DCP**: same as TP8, except that worker names carry a DCP index

```
vllm serve ... --decode-context-parallel-size 8
└─ VLLM::EngineCore
   ├─ VLLM::Worker_TP0_DCP0_EP0
   ├─ ...
   └─ VLLM::Worker_TP7_DCP7_EP7
```

**DPA**: 8 schedulers with 1 worker each, plus 8 API servers and 1 DPCoordinator

```
vllm serve ... --data-parallel-size 8   # main process
├─ VLLM::DPCoordinator                  # DP coordinator (inferred: distributes requests and syncs state across ranks)
├─ VLLM::EngineCore_DP0                 # scheduler, one per rank
│  └─ VLLM::Worker_DP0_EP0              # each rank has just 1 worker (1 GPU)
├─ VLLM::EngineCore_DP1
│  └─ VLLM::Worker_DP1_EP1
├─ ...
├─ VLLM::EngineCore_DP7
│  └─ VLLM::Worker_DP7_EP7
├─ VLLM::APIServer_0                    # 8 API servers, all listening on the same port
├─ ...
└─ VLLM::APIServer_7
```

| | TP8 | DCP | DPA |
|---|---|---|---|
| API server | 1 (main process) | 1 (main process) | 8 (+1 DPCoordinator) |
| EngineCore (scheduler) | 1 | 1 | 8 |
| Worker | 8 | 8 | 8 |

## Appendix B: environment setup and reproduction

### B.1 Create the cluster and deploy

The commands are reconstructed from the existing cluster's properties (the output of `doctl kubernetes cluster get`) and are **not a record of what was actually run at the time**; `--ha` was added because the cluster has `ha: true`, and the GPU size requires the account to have the corresponding quota.

``` bash
doctl kubernetes cluster create rs-sfo2-dcp-solutions \
  --region sfo2 --version 1.37.2-do.0 --ha \
  --node-pool "name=rs-cpu-pool;size=s-4vcpu-16gb-320gb-intel;count=2" \
  --node-pool "name=rs-b300x8-pool;size=gpu-b300x8-2304gb-fabric-contracted;count=1" \
  --tag "rs-test"

doctl kubernetes cluster kubeconfig save rs-sfo2-dcp-solutions   # context: do-sfo2-rs-sfo2-dcp-solutions
kubectl get nodes -o wide                                        # 3 nodes Ready

kubectl apply -f server.yaml      # Service `server` (8000) + StatefulSet `server` (1 replica)
kubectl apply -f bench.yaml       # load-generation Pod `bench`
kubectl get pods -o wide          # server-0 on the GPU node, bench on a CPU node
```

The GPU node carries an `nvidia.com/gpu:NoSchedule` taint, so `bench`, which has no toleration, naturally lands on a CPU node. `bench.yaml` is a Pod from the same image with 2–3 vCPU and 6–8 GiB, writing results to the hostPath `/root/bench`.

### B.2 File list

Scripts, yaml files, `csv/`, `figures/` and `results/` all sit in the same experiment directory (`dcp/`); this document is the English version of the `decode-context-parallelism.md` in it:

| File | Purpose |
|---|---|
| `server.yaml`, `bench.yaml` | Deploy the base Pod and the load-generation Pod |
| `snapshot.sh` | Collect a process snapshot: `./snapshot.sh <tp8\|dcp\|dpa> [pod] [log path]`; results go to `results/<scheme>/process-<timestamp>/` |
| `bench.sh`, `run_scheme.sh` | Load test: `./bench.sh <scheme> <single\|chat\|doc\|long\|gen> [points...]`; `./run_scheme.sh <scheme> [scenarios...]` runs the full matrix |
| `run_extra.sh`, `extra_driver.sh` | Saturation-region supplement: `./run_extra.sh <scheme>` runs long gen c=512/1024, long doc c=384/576, ultra-long c=128/192; `extra_driver.sh` is a relay script that, once the DCP supplement finishes, syncs results, switches to DPA and runs the DPA supplement |
| `figures/plot.py` | Generates all figures (`figures/fig*.png`) from `csv/*.csv` |
| `results/{tp8,dcp,dpa}/` | Raw data: `startup.log`, process snapshots, per-scenario `summary.csv` (including supplementary points), `c*.json`, `c*.kv`, `c*.raw.log`, `run.log`; `results/extra_driver.log` is the overall supplementary-run log |

### B.3 Manual steps (repeat for each scheme)

The commands below run on a machine that can reach the cluster (in this experiment, the jump host nuc); `<scheme>` is `tp8`, `dcp` or `dpa`, and you `cd` into the experiment directory. Each scheme is started once and all tests are run before switching, in the order TP8 → DCP → DPA.

**Step 0: make sure the environment is clean**

``` bash
kubectl get pod server-0 bench                       # both should be Running
kubectl exec server-0 -- nvidia-smi --query-gpu=index,memory.used --format=csv
# the 8 GPUs should show close to 0 MiB; if not, an old service is running, do step 6 first
```

PID 1 of `server-0` is `sleep infinity`, which does not reap child processes, so many `<defunct>` zombies accumulate. They are harmless and the scripts exclude them; a Pod restart clears them.

**Step 1: start the service** (parameters in §2.2; the three schemes differ only in parallelism flags)

``` bash
kubectl exec server-0 -- bash -c 'nohup vllm serve deepseek-ai/DeepSeek-V3 \
  --trust-remote-code --tensor-parallel-size 8 --enable-expert-parallel \
  --max-model-len 131072 --gpu-memory-utilization 0.92 \
  --max-num-batched-tokens 16384 --max-num-seqs 1024 --no-enable-prefix-caching \
  > /root/vllm-<scheme>.log 2>&1 & echo started'
# the above uses the tp8 flags; for dcp add --decode-context-parallel-size 8;
# for dpa replace --tensor-parallel-size 8 with --data-parallel-size 8
```

It must be started in the background (`nohup … &`); a foreground `exec` session that disconnects would kill the service. The log is written inside the Pod at `/root/vllm-<scheme>.log` (lost when the Pod restarts; step 5 copies it out).

**Step 2: wait until ready** (the log shows `Application startup complete.`; in this experiment TP8 took about 10 minutes the first time including compilation, DCP about 5 minutes, DPA about 7.5 minutes)

``` bash
kubectl exec server-0 -- bash -c 'until grep -q "Application startup complete" /root/vllm-<scheme>.log; do sleep 10; done; echo ready'
# if still not ready after 15 minutes, look at the end of the log:
kubectl exec server-0 -- tail -30 /root/vllm-<scheme>.log
```

**Step 3: take the process snapshot**

``` bash
./snapshot.sh <scheme> server-0 /root/vllm-<scheme>.log
cat results/<scheme>/process-*/summary.txt   # check that process counts match Appendix A
```

If `summary.txt` says no running vLLM process was found, the service has not come up or has exited; go back to step 2 and check.

**Step 4: collect the capacity numbers** (read from the startup log, for the capacity table in §3.1)

``` bash
kubectl exec server-0 -- grep -a -E "Model loading took|Available KV cache memory|GPU KV cache size" /root/vllm-<scheme>.log | cut -c1-200 | sort -u
```

**Step 5: copy the startup log out for archiving**

``` bash
mkdir -p results/<scheme>
kubectl exec server-0 -- cat /root/vllm-<scheme>.log > results/<scheme>/startup.log
```

**Step 6: stop the service and confirm release** (required before switching to the next scheme)

``` bash
kubectl exec server-0 -- pkill -f "vllm serve"
sleep 20
kubectl exec server-0 -- nvidia-smi --query-gpu=index,memory.used --format=csv   # should return to near 0 MiB
```

**Step 7: deploy the load scripts to the bench Pod** (redo after every script change)

``` bash
for f in bench.sh run_scheme.sh; do
  kubectl exec -i bench -- bash -c "cat > /root/$f && chmod +x /root/$f" < $f
done
kubectl exec bench -- curl -sf http://server:8000/health && echo "server reachable"
```

**Step 8: single-request latency**

``` bash
kubectl exec bench -- /root/bench.sh <scheme> single      # input 1K / 32K / 100K, 5 requests each, concurrency 1
kubectl exec bench -- cat /root/bench/<scheme>/single/summary.csv
```

**Step 9: scenario matrix** (takes long, run in the background)

``` bash
kubectl exec bench -- bash -c 'nohup /root/run_scheme.sh <scheme> chat doc long gen > /dev/null 2>&1 &'
kubectl exec bench -- tail -f /root/bench/<scheme>_run.log          # watch progress
# rerun a single point only: kubectl exec bench -- /root/bench.sh <scheme> doc 64 128
# print the command without running it: kubectl exec bench -- env DRY_RUN=1 /root/bench.sh <scheme> doc
```

When finished, look at each scenario's `summary.csv`; failed points are not written, and the log carries `!!!` markers.

**Step 10: copy results back** (before or after stopping the service; results are on the hostPath of the node running the bench Pod)

``` bash
kubectl exec bench -- tar -C /root/bench -cf - <scheme> | tar -C results -xf -
```

### B.4 Saturation-region supplementary run (Layer 3, repeat for each scheme)

After Layer 2 has finished, do this once more for each scheme (in the order TP8 → DCP → DPA):

``` bash
# 0) deploy the script (once; redo after changing the script)
kubectl exec -i bench -- bash -c "cat > /root/run_extra.sh && chmod +x /root/run_extra.sh" < run_extra.sh

# 1~2) start the service and wait until ready: same as B.3 steps 1~2 (no process snapshot needed for the supplement)

# 3) run the supplement in the background and watch progress
kubectl exec bench -- bash -c 'nohup /root/run_extra.sh <scheme> > /dev/null 2>&1 &'
kubectl exec bench -- tail -f /root/bench/<scheme>_extra.log

# 4) copy results (overwrites same-named files; the original c2/c16/c48 etc. are unaffected; points are appended to each scenario's existing summary.csv)
kubectl exec bench -- tar -C /root/bench -cf - <scheme> | tar -C results -xf -

# 5) stop the service: same as B.3 step 6
```

In this experiment the TP8 and DCP supplements were started by hand following the steps above; after the DCP supplement finished, `extra_driver.sh` took over (wait for DCP to finish → sync results → stop the service → start DPA → run the DPA supplement → sync results), logging to `results/extra_driver.log`: the DCP supplement finished at 2026-12-13 19:01, and the DPA supplement ran from 19:09 to 21:33 (about 2.4 hours).

### B.5 Tunable parameters of the load scripts and timing notes

- `MULT=`: requests per level = MULT × concurrency (defaults: chat 4 / doc 3 / long 2 / gen 2, at least 8); `NUM_PROMPTS=` sets the number of requests per level directly.
- `SAVE_DETAILED=1`: save per-request details (on by default for the single-request scenario, off otherwise; the files are large); use it for steady-state analysis.
- `DRY_RUN=1`: print the commands that would run without sending requests.
- Total prefill volume = requests × average input length: about 13 million tokens for long doc and about 14 million for ultra-long. **DPA's long-context prefill is noticeably slower**, so the same points take several times longer; to shorten, lower the number of requests with `NUM_PROMPTS` and note it in the conclusions; do not drop points.
- The load-generation client runs on a CPU node; for c=1024 or 100K prompts, smoke-test first and then scale up.
