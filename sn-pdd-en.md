# How PDD Raises Goodput: Trading a Little TTFT for Stable TPOT

> A same-GPU-count comparison of single-node prefill/decode disaggregation (PDD) and aggregated serving. Data comes from [lab4.md](sn-pdd/lab4.md) (in Chinese; measured 2026-12-21).

**In one sentence**: on the same 5 GPUs, PDD sustains 12 QPS and aggregated serving sustains 9 QPS. PDD shields decode from most prefill interruptions, so TPOT is more stable; the price is a somewhat later first token.

Setup: Qwen3-32B, TP1, single-node NVLink, 4096 input / 512 output tokens, Poisson arrivals, prefix cache disabled. **The aggregated deployment used default parameters and was not tuned.**

## Metrics used here

| Metric | Meaning |
|---|---|
| TTFT | Time from sending a request to receiving its first token |
| TPOT | Average time per token after the first one, within a request |
| ITL | Gap between two consecutive tokens; its p99 exposes occasional stalls |
| SLO | Performance target. Here every request needs TTFT ≤ 2 s **and** TPOT ≤ 35 ms |
| Goodput | Requests per second that meet the SLO |
| Sustainable QPS | The highest tested request rate at which at least 90% of requests meet the SLO |

## The mechanism: prefill interrupts decode

A request goes through two phases:

- **Prefill**: processes the whole input at once, with a large amount of compute per step.
- **Decode**: produces one token per request per step, for hundreds of steps.

In aggregated serving, both run on the same GPU. When a new request arrives, its prefill is packed into the same step as the ongoing decodes. That step takes longer, and **every request in it has to wait for its next token**.

PDD puts prefill on P GPUs and decode on D GPUs, and transfers the KV cache from P to D.

```text
Illustration (not to scale):

Aggregated  GPU  : [D][D][D + whole P][D][D][D + whole P][D]
                          └─ this step is much longer; all decoding requests wait

PDD         P GPU: [ P ][ P ][ P ]          prefill only
                        └── KV ──┐
            D GPU: [D][D][D][D][D][D][D]     almost entirely decode
```

- "P" in the diagram is the entire prefill of one request. By default one step handles up to 16384 tokens (`max_num_batched_tokens`), so a 4096-token prompt fits and normally does not need to be split. This is inferred from the parameters; we did not record individual steps.
- D GPUs are not completely free of prefill: they recompute the last token of each request, but that is very little work.

## Results

### 1. No difference at low load; the gap is in how far each can go

| | Aggregated (5 instances) | PDD (3P + 2D) |
|---|---|---|
| Sustainable QPS | 9 | **12** (+33%) |
| Goodput per GPU (requests/s) | 1.80 | **2.38** |

![Sustainable QPS and goodput per GPU](sn-pdd/lab4/figures/F5_summary.png)

![Goodput](sn-pdd/lab4/figures/F1_goodput.png)

At 8 QPS and below, every request meets the SLO in both deployments, so goodput is the same. **PDD does not improve goodput at low load; it pushes back the point where the SLO starts to fail.**

![SLO attainment](sn-pdd/lab4/figures/F2_attainment.png)

A deployment can no longer sustain the load once attainment drops below the 90% line. Aggregated serving falls to 0.82 at 10 QPS. PDD stays close to 1.00 at 12 QPS and falls to 0.67 at 13 QPS. The short dashes are individual repeated runs; near the knee, two runs can differ considerably.

### 2. The advantage is in TPOT, the cost is in TTFT

| QPS | TPOT p50, Agg / PDD (ms) | ITL p99, Agg / PDD (ms) | TTFT p50, Agg / PDD (s) |
|---|---|---|---|
| 4 | 16.5 / 16.2 | 218 / 31 | 0.32 / 0.49 |
| 8 | 25.8 / 20.9 | 228 / 47 | 0.33 / 0.52 |
| 10 | 31.8 / 24.5 | 237 / 63 | 0.35 / 0.56 |
| 12 | 46.8 / 29.6 | 247 / 93 | 0.37 / 0.71 |

![TPOT and TTFT](sn-pdd/lab4/figures/F3_F4_tpot_ttft.png)

- **Averages hide the interference.** At 4 QPS the two have almost the same TPOT, yet ITL p99 differs by 7x. The stalls in aggregated serving are always there; they are just diluted by many normal steps.
- **Aggregated serving fails on TPOT.** Its TTFT is very low: even at 12 QPS, p99 is under 0.6 s.
- **PDD's TPOT is not flat either.** It rises from 16.2 to 29.6 ms because more requests decode at the same time on the D GPUs. Disaggregation reduces prefill interference, but decode still slows down as its batch grows.

![Running requests per instance](sn-pdd/lab4/figures/F7_instances.png)

Instances of the same type follow nearly identical curves, so requests are evenly distributed. The division of labor in PDD is also clear: each P GPU holds only about 1 request, while most requests sit on the D GPUs. Note that the two panels use different QPS (10 for aggregated, 12 for PDD) and different y-axis scales.

### 3. KV transfer is the extra cost of PDD

Each 4K request transfers **1.00 GiB** of KV. On a single node the transfer takes about 79–106 ms. At low load, PDD's TTFT is about 170–190 ms higher than aggregated serving in total.

At 12 QPS this is an estimated 12 GiB/s from P to D. Across nodes this cost could be noticeably higher; we did not test it.

### 4. The number of P and D GPUs has to match

After disaggregation, P and D each have their own limit, and overall capacity is the smaller of the two. We first measured both on a single GPU:

- P: about 4.66 requests/s
- D: about 6.3 requests/s with TPOT ≤ 35 ms

![Single-GPU calibration](sn-pdd/lab4/figures/F8_calibration.png)

A larger batch on a D GPU gives higher throughput but also longer TPOT, so D capacity depends on where the TPOT threshold is set.

| Split of 5 GPUs | P capacity | D capacity | Overall |
|---|---|---|---|
| 4P1D | 18.6 | 6.3 | 6.3 |
| **3P2D** | 14.0 | 12.6 | **12.6** |
| 2P3D | 9.3 | 18.9 | 9.3 |

Only 3P2D was tested: predicted 12.6, measured sustainable 12 (interpolated 12.3). Beyond capacity, the D GPUs are the main ones to saturate first. The other two rows are estimates: 4P1D is well below the 9 of aggregated serving, and 2P3D is only on par with it. **With the wrong split, PDD's advantage may disappear.**

### 5. A different SLO changes the conclusion

Sustainable QPS (aggregated / PDD):

| TTFT \ TPOT threshold | 30 ms | 35 ms | 50 ms |
|---|---|---|---|
| 1 s | 8 / 10 | 9 / 10 | **10 / 10** |
| 2 s | 8 / 10 | 9 / 12 | 10 / 12 |
| 4 s | 8 / 10 | 9 / 12 | 10 / 14* |

\* 14 is the highest rate tested; the true value may be higher.

![SLO sensitivity](sn-pdd/lab4/figures/F6_sensitivity.png)

With TTFT required to be 1 s, PDD's extra TTFT limits it to 10 QPS. If TPOT is also relaxed to 50 ms, the advantage disappears.

## What PDD really is

**PDD does not reduce model compute. It separates two kinds of compute that behave very differently.** It even does some extra work (transferring KV, tokenizing once more, recomputing 1 token on D), in exchange for decode no longer being frequently interrupted by prefill.

| What you gain | What you pay |
|---|---|
| Steadier TPOT and ITL tail | Higher TTFT |
| P and D GPUs can be provisioned separately | The split has to match the workload |
| Higher goodput when TPOT is the constraint | KV transfer bandwidth and a more complex deployment |

**When it is worth considering** (inferred from these results; other scenarios need their own measurements):

- TPOT or ITL requirements are strict and there is headroom on TTFT;
- both inputs and outputs are long, so prefill and decode are both substantial;
- load is high enough that aggregated serving already shows interference;
- the workload is stable, so the split is easy to choose.

Conversely, if TTFT requirements are tight and load is low, aggregated serving is simpler and has lower TTFT.

## Scope of these numbers

- Only one scenario, one GPU count (5) and one split (3P2D) were tested.
- `max_num_batched_tokens` was not tuned for aggregated serving. Lowering it might narrow the TPOT gap.
- The QPS grid has a step of 1 near the knee, so sustainable QPS has a resolution of about ±1. The two repeated runs near the knee vary considerably.
- This is single-node NVLink; the results cannot be directly extrapolated to multi-node setups.

For the full experiment design, per-point data and scripts, see [lab4.md](sn-pdd/lab4.md) (in Chinese).
