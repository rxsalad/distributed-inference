#!/usr/bin/env python3
"""lab3 压测客户端(沿用 lab3_client.py,仅改默认路径与说明;lab3 全部经 PD router,形式 R-T / R-I):闭环、流式,prompt 可以是文本或 token id 列表,可直连 vLLM 也可经 router。

为什么不用 `vllm bench serve`:它只能发文本 prompt,而 lab2 要对比"文本 vs token id"来量分词时延。
三种臂(D-T / D-I / R-T)都用这个客户端,避免客户端差异混进差值。

两种 prompt 对应**同一串 token**:先生成 ISL 个随机 token id,解码成文本,再把文本重新编码得到 id 序列
(必要时调整到恰好 ISL 个)。文本臂发这段文本,id 臂发重新编码后的 id,服务端 prefill 的内容完全一致。

输出 JSON 的字段与 `vllm bench serve --save-detailed` 一致(逐请求列表,下标 = 发送顺序):
  start_times  请求真正发出的时刻(time.perf_counter(),拿到并发名额之后),与 lab3_metrics.py 同一时钟
  ttfts        发出到第一个 token 的秒数(失败为 0)
  latencies    发出到最后一个 token 的秒数
  itls         每个请求的 token 间隔列表(秒)
  input_lens   服务端报告的 prompt token 数(usage.prompt_tokens)
  output_lens  服务端报告的输出 token 数(usage.completion_tokens)
  errors       失败原因,成功为空串
另有 meta(运行参数与预热/统计/收尾个数),分析脚本据此选统计段。
TTFT 取"第一个带 choices 的流式数据块"的到达时刻,ITL 取相邻数据块的到达间隔(bench 在文本为空的块上的处理可能不同,
自测时与 `vllm bench serve` 对照确认)。

用法示例(直连、文本、c=1):
  python3 lab3_client.py --base-url http://127.0.0.1:8000 --isl 8192 --osl 128 --c 1 \
      --num-prompts 204 --form text --out /root/lab3/results/P1_8K_D-T.json \
      --meta '{"mode":"count","n_warm":3,"n_stat":200,"n_cool":1}'
"""
import argparse, asyncio, hashlib, json, os, random, sys, time

import aiohttp

HDR = {"Content-Type": "application/json"}


def load_tokenizer(name):
    """加载分词器;name 为 none 时返回 None(仅用于脚本自测,用假 token)。"""
    if name == "none":
        return None
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)


def gen_prompts(tok, tok_name, isl, n, seed, cache_dir):
    """生成 n 个 prompt,每个是 {"text":..., "ids":[...]},二者对应同一串 token。结果缓存到磁盘,
    同参数再跑直接读(32K 的生成较慢,且三种臂要用同一批 prompt)。"""
    tag = hashlib.md5(tok_name.encode()).hexdigest()[:6]
    path = os.path.join(cache_dir, f"prompts_isl{isl}_n{n}_seed{seed}_{tag}.json") if cache_dir else None
    if path and os.path.exists(path):
        return json.load(open(path))
    out, bad = [], 0
    for i in range(n):
        rng = random.Random(seed * 1000003 + i)          # 第 i 个 prompt 只由 (seed, i) 决定
        if tok is None:                                  # 自测用:假 token,文本是空格分隔的词
            ids = [rng.randrange(1000, 50000) for _ in range(isl)]
            out.append({"text": " ".join(f"t{x}" for x in ids), "ids": ids})
            continue
        vocab = tok.vocab_size
        special = set(tok.all_special_ids)

        def draw(k):
            xs = []
            while len(xs) < k:
                x = rng.randrange(vocab)
                if x not in special:
                    xs.append(x)
            return xs
        ids = draw(isl)
        for _ in range(10):                              # 解码再编码,长度对不上就调整后重试
            text = tok.decode(ids)
            enc = tok.encode(text, add_special_tokens=False)
            if len(enc) == isl:
                break
            ids = enc[:isl] if len(enc) > isl else enc + draw(isl - len(enc))
        if len(enc) != isl:
            bad += 1                                     # 极少数对不上:接受,长度以服务端 usage 为准
        out.append({"text": text, "ids": enc})
    if bad:
        print(f"WARNING: {bad}/{n} 个 prompt 的重新编码长度不等于 {isl}", file=sys.stderr)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(out, open(path + ".tmp", "w"))
        os.replace(path + ".tmp", path)
    return out


def build_body(model, prompt, osl):
    """请求体(提前序列化好,发送时不再占客户端 CPU)。ignore_eos 让输出长度固定为 osl。"""
    return json.dumps({"model": model, "prompt": prompt, "max_tokens": osl, "temperature": 0.0,
                       "ignore_eos": True, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()


async def one(session, url, body, rec, sem):
    """发一个请求并记录时间点。先拿到并发名额再记 start,保证闭环下始终有 c 个在飞。"""
    async with sem:
        t0 = time.perf_counter()
        rec["start"] = t0
        ts, usage = [], None                              # ts:每个带 choices 的数据块的到达时刻
        try:
            async with session.post(url, data=body, headers=HDR) as r:
                if r.status != 200:
                    rec["error"] = f"HTTP {r.status}: {(await r.text())[:200]}"
                    return
                async for raw in r.content:               # SSE:每行 "data: {...}"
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
        except Exception as e:                            # 连接错误、超时等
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


async def run(a, prompts):
    url = a.base_url.rstrip("/") + "/v1/completions"
    bodies = [build_body(a.model, p["text"] if a.form == "text" else p["ids"], a.osl) for p in prompts]
    recs = [{} for _ in bodies]
    sem = asyncio.Semaphore(a.c)
    conn = aiohttp.TCPConnector(limit=0)                  # 不限连接数,并发由 sem 控制
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=a.timeout)) as s:
        t0 = time.perf_counter()
        await asyncio.gather(*(one(s, url, b, r, sem) for b, r in zip(bodies, recs)))
        dur = time.perf_counter() - t0
    return recs, dur


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True, help="直连 http://127.0.0.1:8000;经 router 则是 router 的地址")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-32B", help="none=假 token,仅自测")
    ap.add_argument("--isl", type=int, required=True)
    ap.add_argument("--osl", type=int, required=True)
    ap.add_argument("--c", type=int, required=True, help="闭环并发数")
    ap.add_argument("--num-prompts", type=int, required=True)
    ap.add_argument("--form", choices=["text", "ids"], required=True, help="prompt 形式:文本 / token id 列表")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-cache", default="/root/lab3/prompts")
    ap.add_argument("--timeout", type=int, default=1500, help="单个请求的总超时(秒)")
    ap.add_argument("--meta", default="{}", help="JSON:写进结果文件的 meta(mode、n_warm、n_stat、n_cool 等)")
    ap.add_argument("--out", default=None, help="结果 JSON;不给则不保存(预热用)")
    a = ap.parse_args()

    tok = load_tokenizer(a.tokenizer)
    prompts = gen_prompts(tok, a.tokenizer, a.isl, a.num_prompts, a.seed, a.prompt_cache)
    recs, dur = asyncio.run(run(a, prompts))

    res = {"start_times": [r.get("start", 0.0) for r in recs],
           "ttfts": [r.get("ttft", 0.0) for r in recs],
           "latencies": [r.get("latency", 0.0) for r in recs],
           "itls": [r.get("itls", []) for r in recs],
           "input_lens": [r.get("in_len", 0) for r in recs],
           "output_lens": [r.get("out_len", 0) for r in recs],
           "errors": [r.get("error", "") for r in recs],
           "duration": dur,
           "meta": dict(json.loads(a.meta), base_url=a.base_url, isl=a.isl, osl=a.osl, c=a.c,
                        form=a.form, num_prompts=a.num_prompts, seed=a.seed)}
    n_err = sum(1 for e in res["errors"] if e)
    print(f"done: {len(recs)} requests, {n_err} errors, {dur:.1f} s")
    if n_err:
        print("first error:", next(e for e in res["errors"] if e), file=sys.stderr)
    if a.out:
        json.dump(res, open(a.out, "w"))
    sys.exit(1 if n_err == len(recs) else 0)


if __name__ == "__main__":
    main()
