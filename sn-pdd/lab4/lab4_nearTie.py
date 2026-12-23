#!/usr/bin/env python3
"""检查 PD 与聚合输出分歧处是否为近似平局:对分歧的提示,在 PD 上取 logprobs=5,
找到包含分歧字符位置的 token,打印该位置的 top-5(logprob 与概率),看聚合选的 token 是否在其中、与 PD 所选的差距多大。
用法: python3 lab4_nearTie.py --agg results/consistency_agg5.json --pd results/consistency_pd3p2d.json"""
import argparse, json, math, os, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab3_client import gen_prompts, load_tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--agg", required=True); ap.add_argument("--pd", required=True)
ap.add_argument("--base-url", default="http://127.0.0.1:9000"); ap.add_argument("--isl", type=int, default=4096)
ap.add_argument("--osl", type=int, default=64); ap.add_argument("--prompt-cache", default="/root/lab4/prompts")
a = ap.parse_args()
agg, pd = json.load(open(a.agg)), json.load(open(a.pd))
pool = gen_prompts(load_tokenizer("Qwen/Qwen3-32B"), "Qwen/Qwen3-32B", a.isl, 600, 0, a.prompt_cache)
for i, (x, y) in enumerate(zip(agg, pd)):
    if x == y:
        continue
    d = next(k for k in range(min(len(x), len(y))) if x[k] != y[k])
    body = json.dumps({"model": "Qwen/Qwen3-32B", "prompt": pool[i]["text"], "max_tokens": a.osl, "temperature": 0.0,
                       "ignore_eos": True, "logprobs": 5}).encode()
    r = urllib.request.Request(a.base_url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    ch = json.load(urllib.request.urlopen(r, timeout=300))["choices"][0]
    toks, tops, pos = ch["logprobs"]["tokens"], ch["logprobs"]["top_logprobs"], 0
    same_as_first = ch["text"] == y
    for j, t in enumerate(toks):
        if pos + len(t) > d:
            break
        pos += len(t)
    print(f"提示 {i}: 分歧在第 {d} 个字符,约第 {j} 个 token;本次 PD 输出与上次 PD 输出相同={same_as_first}")
    alts = sorted(tops[j].items(), key=lambda kv: -kv[1])
    print("  PD 在该位置的 top-5:", [(k, round(v, 3), f"{math.exp(v):.3f}") for k, v in alts])
    print("  聚合在该位置的输出片段:", repr(x[max(0, d - 6): d + 10]), "| PD:", repr(y[max(0, d - 6): d + 10]))
    if len(alts) >= 2:
        print(f"  第一名与第二名的 logprob 差 = {alts[0][1] - alts[1][1]:.3f}")
