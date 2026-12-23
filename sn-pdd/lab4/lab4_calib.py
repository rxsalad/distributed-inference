#!/usr/bin/env python3
"""lab4 C0 校准:对**单个聚合实例**(直连,不经 router)测两件事,用来估计 P、D 的单卡能力,确定 P:D 配比与 SLO 阈值。

  prefill:  ISL、OSL=1。c=1 得单请求 prefill 耗时(TTFT);c=PC(默认 8)得 prefill 的请求吞吐(完成请求数 / 秒)。
  decode:   ISL、OSL 很长(默认 2048),并发 c ∈ {1,8,32,64,128},c 个请求同时发出。
            等所有请求都过了 prefill、且还没有请求结束的那一段(稳态 decode)里,取逐 token 间隔的中位数与均值,
            得到"并发 c 时的 TPOT"和 decode 吞吐 = c / TPOT(token/s)与 / OSL_serving 折成请求/秒(按 --serve-osl,默认 512)。
            这一段没有 prefill 干扰,代表 D 实例上的 decode 速度。
            若某个 c 的稳态段太短(所有请求 prefill 完成时已有请求结束),该 c 标记为 invalid。

用法(pdd-0 内,先起一个聚合实例,如 MODE=agg GPUS="0" bash lab4-up.sh):
  python3 lab4_calib.py --url http://127.0.0.1:8000 --out /root/lab4/results/calib.json
"""
import argparse, asyncio, json, os, statistics as st, sys, time

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab3_client import HDR, build_body, gen_prompts, load_tokenizer
from lab4_client import one


async def burst(url, bodies, timeout, stagger=0.0):
    """同时发出 len(bodies) 个请求,返回记录列表。"""
    recs = [{} for _ in bodies]
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=timeout)) as s:
        t0 = time.perf_counter()
        await asyncio.gather(*(one(s, url, b, r) for b, r in zip(bodies, recs)))
        dur = time.perf_counter() - t0
    return recs, dur


async def closed(url, bodies, c, timeout):
    """闭环:并发 c,发完 bodies。返回 (记录, 总时长)。"""
    sem = asyncio.Semaphore(c)
    recs = [{} for _ in bodies]

    async def go(b, r, s):
        async with sem:
            await one(s, url, b, r)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=timeout)) as s:
        t0 = time.perf_counter()
        await asyncio.gather(*(go(b, r, s) for b, r in zip(bodies, recs)))
        return recs, time.perf_counter() - t0


def steady_itls(recs):
    """所有请求同时发出。稳态段 = [max(各请求首 token 时刻), min(各请求结束时刻)]。返回该段内的逐 token 间隔列表。"""
    ok = [r for r in recs if "ttft" in r]
    if len(ok) < len(recs):
        return None, "有请求失败"
    t_start = max(r["start"] + r["ttft"] for r in ok)
    t_end = min(r["start"] + r["latency"] for r in ok)
    if t_end - t_start < 2.0:
        return None, f"稳态段只有 {t_end - t_start:.1f} s"
    vals = []
    for r in ok:
        t = r["start"] + r["ttft"]
        for d in r["itls"]:
            t += d
            if t_start <= t <= t_end:
                vals.append(d)
    return vals, f"稳态段 {t_end - t_start:.1f} s,{len(vals)} 个样本"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-32B")
    ap.add_argument("--isl", type=int, default=4096)
    ap.add_argument("--decode-osl", type=int, default=2048)
    ap.add_argument("--serve-osl", type=int, default=512, help="换算请求/秒时用的服务 OSL")
    ap.add_argument("--concs", default="1,8,32,64,128")
    ap.add_argument("--pc", type=int, default=8, help="prefill 吞吐测试的并发")
    ap.add_argument("--prompt-cache", default="/root/lab4/prompts")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    url = a.url.rstrip("/") + "/v1/completions"
    tok = load_tokenizer(a.tokenizer)
    pool = gen_prompts(tok, a.tokenizer, a.isl, 160, 0, a.prompt_cache)
    out = {"isl": a.isl, "decode_osl": a.decode_osl, "serve_osl": a.serve_osl}

    if not a.skip_prefill:
        bodies = [build_body(a.model, p["text"], 1) for p in pool[:4]]
        asyncio.run(closed(url, bodies, 1, a.timeout))                      # 预热
        recs, _ = asyncio.run(closed(url, [build_body(a.model, p["text"], 1) for p in pool[:20]], 1, a.timeout))
        t1 = sorted(r["ttft"] for r in recs if "ttft" in r)
        recs, dur = asyncio.run(closed(url, [build_body(a.model, p["text"], 1) for p in pool[:64]], a.pc, a.timeout))
        n_ok = sum(1 for r in recs if "ttft" in r)
        out["prefill"] = {"c1_ttft_ms_mean": 1000 * st.mean(t1), "c1_ttft_ms_p90": 1000 * t1[int(0.9 * (len(t1) - 1))],
                          "pc": a.pc, "req_per_s": n_ok / dur}
        print(f"prefill ISL={a.isl}: c=1 TTFT 均值 {out['prefill']['c1_ttft_ms_mean']:.1f} ms;"
              f" c={a.pc} 吞吐 {out['prefill']['req_per_s']:.2f} 请求/秒")

    if not a.skip_decode:
        out["decode"] = []
        for c in [int(x) for x in a.concs.split(",")]:
            bodies = [build_body(a.model, pool[i % len(pool)]["text"], a.decode_osl) for i in range(c)]
            recs, dur = asyncio.run(burst(url, bodies, a.timeout))
            vals, note = steady_itls(recs)
            row = {"c": c, "note": note, "wall_s": dur}
            if vals:
                row.update(valid=True, tpot_ms_median=1000 * st.median(vals), tpot_ms_mean=1000 * st.mean(vals),
                           tpot_ms_p99=1000 * sorted(vals)[int(0.99 * (len(vals) - 1))])
                row["tok_per_s"] = c / st.mean(vals)
                row["req_per_s_at_serve_osl"] = row["tok_per_s"] / a.serve_osl
                print(f"decode c={c:3d}: TPOT 均值 {row['tpot_ms_mean']:.1f} ms,中位 {row['tpot_ms_median']:.1f} ms;"
                      f" {row['tok_per_s']:.0f} token/s ≈ {row['req_per_s_at_serve_osl']:.2f} 请求/秒(OSL {a.serve_osl});{note}")
            else:
                row["valid"] = False
                print(f"decode c={c:3d}: invalid({note})")
            out["decode"].append(row)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)
        print("写入", a.out)


if __name__ == "__main__":
    main()
