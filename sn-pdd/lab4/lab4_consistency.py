#!/usr/bin/env python3
"""lab4 C1 一致性检查:经 router 发几条贪心请求(temperature=0),保存输出文本;再对另一种部署(聚合 / PD)重跑并对照。
用法: python3 lab4_consistency.py --out results/consistency_agg5.json
      python3 lab4_consistency.py --out results/consistency_pd3p2d.json --compare results/consistency_agg5.json"""
import argparse, json, os, sys, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab3_client import gen_prompts, load_tokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:9000")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--isl", type=int, default=4096)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--osl", type=int, default=64)
    ap.add_argument("--prompt-cache", default="/root/lab4/prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare", default=None)
    a = ap.parse_args()
    tok = load_tokenizer("Qwen/Qwen3-32B")
    pool = gen_prompts(tok, "Qwen/Qwen3-32B", a.isl, 600, 0, a.prompt_cache)[:a.n]
    outs = []
    for p in pool:
        body = json.dumps({"model": a.model, "prompt": p["text"], "max_tokens": a.osl, "temperature": 0.0, "ignore_eos": True}).encode()
        r = urllib.request.Request(a.base_url + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
        outs.append(json.load(urllib.request.urlopen(r, timeout=300))["choices"][0]["text"])
    json.dump(outs, open(a.out, "w"), ensure_ascii=False)
    print(f"saved {len(outs)} outputs -> {a.out}")
    if a.compare:
        ref = json.load(open(a.compare))
        same = sum(1 for x, y in zip(outs, ref) if x == y)
        print(f"与 {a.compare} 逐字符一致: {same}/{len(outs)}")
        sys.exit(0 if same == len(outs) else 2)


if __name__ == "__main__":
    main()
