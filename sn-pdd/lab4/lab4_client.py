#!/usr/bin/env python3
"""lab4 开环客户端:按泊松过程发请求,与系统是否处理完无关。

和 lab3_client.py(闭环)的区别:到达时刻由 QPS 和随机种子事先决定,请求发出后不等前一个完成。
每个请求都记录,**包括失败、超时和被丢弃的**,达标判断留给分析脚本(事后按阈值统计)。

保护:
  --max-inflight  在途请求数达到上限时,新到达的请求记为 dropped(不发送),避免过载时无限堆积
  --timeout       单个请求的总超时(秒),超时记为失败
一次运行 = 预热段 warm_s + 统计段 stat_s;到达时刻 sched 相对本次运行开始。分析时只取 sched ∈ [warm_s, warm_s+stat_s) 的请求。
最后一个到达之后继续等在途请求结束(最多再等 timeout 秒)。

prompt:从长度为 ISL 的文本池里循环取(池大小 --pool,生成后缓存,与 lab3 的生成方式相同;关闭 prefix cache,重复使用不影响结果)。
输出 JSON(逐请求列表,下标 = 到达顺序):
  sched        计划到达时刻(秒,相对运行开始)
  start_times  实际发出时刻(time.perf_counter(),与 lab4_metrics.py 同一时钟);dropped 为 0
  lag          实际发出 − 计划到达(秒),反映客户端自身是否跟得上
  ttfts, latencies, itls, input_lens, output_lens, errors  与 lab3_client.py 相同(errors 为 "dropped" 表示未发送)
  meta         qps、warm_s、stat_s、t0(运行开始的 perf_counter)等
"""
import argparse, asyncio, json, math, os, random, sys, time

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab3_client import HDR, build_body, gen_prompts, load_tokenizer   # 沿用 lab3 的 prompt 生成与请求体


async def one(session, url, body, rec):
    """发一个请求并记录时间点(与 lab3_client.one 相同,但不占并发名额)。"""
    t0 = time.perf_counter()
    rec["start"] = t0
    ts, usage = [], None
    try:
        async with session.post(url, data=body, headers=HDR) as r:
            if r.status != 200:
                rec["error"] = f"HTTP {r.status}: {(await r.text())[:200]}"
                return
            async for raw in r.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                p = line[5:].strip()
                if p == b"[DONE]":
                    break
                now = time.perf_counter()
                obj = json.loads(p)
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("choices"):
                    ts.append(now)
    except asyncio.TimeoutError:
        rec["error"] = "timeout"
        return
    except Exception as e:
        rec["error"] = repr(e)[:200]
        return
    if not ts:
        rec["error"] = "no tokens"
        return
    rec["ttft"] = ts[0] - t0
    rec["latency"] = ts[-1] - t0
    rec["itls"] = [b - a for a, b in zip(ts, ts[1:])]
    rec["in_len"] = usage["prompt_tokens"] if usage else 0
    rec["out_len"] = usage["completion_tokens"] if usage else len(ts)


def arrivals(qps, total_s, seed):
    """泊松到达:间隔服从指数分布,种子固定,同一 (qps, 总时长, seed) 在不同方案间到达时刻一致。"""
    rng = random.Random(seed)
    t, out = 0.0, []
    while True:
        t += rng.expovariate(qps)
        if t >= total_s:
            return out
        out.append(t)


async def run(a, bodies):
    url = a.base_url.rstrip("/") + "/v1/completions"
    sched = arrivals(a.qps, a.warm_s + a.stat_s, a.seed)
    recs = [{} for _ in sched]
    tasks, inflight = [], {"n": 0}

    async def wrapped(body, rec):
        inflight["n"] += 1
        try:
            await one(session, url, body, rec)
        finally:
            inflight["n"] -= 1

    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=a.timeout)) as session:
        t0 = time.perf_counter()
        for i, ts in enumerate(sched):
            delay = t0 + ts - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            recs[i]["sched"] = ts
            if inflight["n"] >= a.max_inflight:
                recs[i]["error"] = "dropped"
                continue
            tasks.append(asyncio.create_task(wrapped(bodies[i % len(bodies)], recs[i])))
        if tasks:
            await asyncio.wait(tasks, timeout=a.timeout + 30)   # 在途请求最多再等 timeout 秒(自身另有 aiohttp 超时)
    return recs, t0, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="router 地址,或单个实例地址(校准时)")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-32B", help="none=假 token,仅自测")
    ap.add_argument("--isl", type=int, default=4096)
    ap.add_argument("--osl", type=int, default=512)
    ap.add_argument("--qps", type=float, required=True)
    ap.add_argument("--warm-s", type=float, default=30.0)
    ap.add_argument("--stat-s", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0, help="到达过程的随机种子")
    ap.add_argument("--pool", type=int, default=600, help="prompt 池大小(循环使用)")
    ap.add_argument("--prompt-cache", default="/root/lab4/prompts")
    ap.add_argument("--max-inflight", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--meta", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    pool = gen_prompts(tok, a.tokenizer, a.isl, a.pool, 0, a.prompt_cache)
    bodies = [build_body(a.model, p["text"], a.osl) for p in pool]
    recs, t0, dur = asyncio.run(run(a, bodies))

    res = {"sched": [r.get("sched", 0.0) for r in recs],
           "start_times": [r.get("start", 0.0) for r in recs],
           "lag": [(r["start"] - t0 - r["sched"]) if "start" in r else 0.0 for r in recs],
           "ttfts": [r.get("ttft", 0.0) for r in recs],
           "latencies": [r.get("latency", 0.0) for r in recs],
           "itls": [r.get("itls", []) for r in recs],
           "input_lens": [r.get("in_len", 0) for r in recs],
           "output_lens": [r.get("out_len", 0) for r in recs],
           "errors": [r.get("error", "") for r in recs],
           "duration": dur,
           "meta": dict(json.loads(a.meta), base_url=a.base_url, isl=a.isl, osl=a.osl, qps=a.qps, warm_s=a.warm_s,
                        stat_s=a.stat_s, seed=a.seed, t0=t0, max_inflight=a.max_inflight, timeout=a.timeout)}
    n_err = sum(1 for e in res["errors"] if e)
    n_drop = sum(1 for e in res["errors"] if e == "dropped")
    lag = sorted(res["lag"])
    print(f"done: qps={a.qps} {len(recs)} requests, {n_err} errors ({n_drop} dropped), {dur:.1f} s, "
          f"lag p99={lag[int(0.99 * (len(lag) - 1))] * 1000 if lag else 0:.1f} ms")
    if n_err:
        print("first error:", next(e for e in res["errors"] if e), file=sys.stderr)
    if a.out:
        json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
