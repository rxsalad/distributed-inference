#!/usr/bin/env python3
"""验证 D 是否使用 kv_transfer_params["prompt_token_ids"] 跳过分词(客户端手动编排 P→D,不经 router)。
探针:D 的 prompt 给一句很短的文本,但 kv_transfer_params 带 8K 的 ids;若 usage.prompt_tokens==8192,说明 D 用了 ids。
计时:A 臂 D 只收文本;B 臂 D 收文本 + prompt_token_ids;交替执行。记录 D 阶段(发出到首 chunk)耗时。"""
import argparse, glob, json, os, statistics as st, time, urllib.request
MODEL = "Qwen/Qwen3-32B"

def post(url, obj):
    r = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(r, timeout=600)

def d_first(url, body):
    t0 = time.perf_counter(); tf = None; usage = None
    with post(url, dict(body, stream=True, stream_options={"include_usage": True})) as r:
        for raw in r:
            l = raw.strip()
            if not l.startswith(b"data:"): continue
            p = l[5:].strip()
            if p == b"[DONE]": break
            o = json.loads(p)
            if o.get("usage"): usage = o["usage"]
            if o.get("choices") and tf is None: tf = time.perf_counter()
    return (tf - t0) * 1000, usage

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", default="http://127.0.0.1:8100"); ap.add_argument("--d", default="http://127.0.0.1:8200")
    ap.add_argument("--cache", default="/root/lab3/prompts"); ap.add_argument("--n", type=int, default=20); ap.add_argument("--api", default="completions", choices=["completions","chat"])
    ap.add_argument("--out", default="/root/lab3/results/ptids.json")
    a = ap.parse_args()
    f = sorted(glob.glob(os.path.join(a.cache, "prompts_isl8192_n*_seed0_*.json")))[-1]
    prompts = json.load(open(f)); print("prompt keys:", sorted(prompts[0].keys()))
    chat = a.api == "chat"
    ep = "/v1/chat/completions" if chat else "/v1/completions"
    def inp(text):
        return {"messages": [{"role": "user", "content": text}]} if chat else {"prompt": text}
    def stage_p(text):
        pb = {"model": MODEL, **inp(text), "max_tokens": 1, "temperature": 0.0,
              "kv_transfer_params": {"do_remote_decode": True}, "return_token_ids": True}
        pr = json.load(post(a.p + ep, pb))
        return pr.get("prompt_token_ids") or pr["choices"][0]["prompt_token_ids"], pr["kv_transfer_params"]
    res = {"probe": None, "A": [], "B": []}
    # 探针
    ids, kv = stage_p(prompts[0]["text"])
    kvb = dict(kv, prompt_token_ids=ids)
    ms, u = d_first(a.d + ep, {"model": MODEL, **inp("hello"), "max_tokens": 4, "temperature": 0.0,
                                              "ignore_eos": True, "kv_transfer_params": kvb})
    res["probe"] = {"ids_len": len(ids), "usage": u, "ms": ms}
    print("探针: D 文本='hello',带 8K ids → usage:", u)
    # 计时
    for i in range(a.n):
        for arm in ("A", "B"):
            pr = prompts[1 + 2 * i + (arm == "B")]
            ids, kv = stage_p(pr["text"])
            kvd = dict(kv, prompt_token_ids=ids) if arm == "B" else kv
            ms, u = d_first(a.d + ep, {"model": MODEL, **inp(pr["text"]), "max_tokens": 16, "temperature": 0.0,
                                                      "ignore_eos": True, "kv_transfer_params": kvd})
            res[arm].append({"ms": ms, "prompt_tokens": (u or {}).get("prompt_tokens")})
    for arm in ("A", "B"):
        v = [x["ms"] for x in res[arm]]
        print(arm, "n=%d mean=%.1f sd=%.1f" % (len(v), st.mean(v), st.stdev(v)), "prompt_tokens:", sorted({x["prompt_tokens"] for x in res[arm]}))
    va = [x["ms"] for x in res["A"]]; vb = [x["ms"] for x in res["B"]]
    d = st.mean(va) - st.mean(vb); se = (st.variance(va) / len(va) + st.variance(vb) / len(vb)) ** .5
    print("A-B = %.1f ms, SE %.1f" % (d, se)); res["diff_ms"] = d; res["se"] = se
    json.dump(res, open(a.out, "w"), indent=1)
main()
