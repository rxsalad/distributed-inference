#!/usr/bin/env python3
"""自测 §5 第 2、3 项与输出一致性。要求 router 的 P、D 后端指向 lab3_proxy.py 的代理(8101 / 8201)。

A 流程核对:经 router 发 8K 的 R-I 与 R-T 各一个流式请求,读代理日志:
   发给 P / D 的请求体字段、P 的响应、D 的流式首块时刻、与客户端首块时刻的先后。
B 输出一致性:同一批 prompt,temperature=0,直连 P(普通请求 = 聚合)与经 router(PD)各发一次,逐字符比对输出文本。
C prompt_token_ids:手动两阶段(P 带 return_token_ids,再发 D),看 P 响应是否返回 prompt 的 token id;
   并用这次手动两阶段把 P 上保留的 KV 消耗掉(避免产生"KV 过期"计数)。
用法: python3 lab3_selftest.py [--logdir /root/lab3/selftest]
"""
import argparse, glob, json, os, sys, time, urllib.request

MODEL = "Qwen/Qwen3-32B"


def post(url, obj, stream=False):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=600)


def stream_first(url, obj):
    """流式请求,返回(首个带 choices 的数据块到达时刻, 结束时刻, usage)。"""
    t_first, usage = None, None
    with post(url, dict(obj, stream=True, stream_options={"include_usage": True})) as r:
        for raw in r:
            line = raw.strip()
            if not line.startswith(b"data:"):
                continue
            p = line[5:].strip()
            if p == b"[DONE]":
                break
            o = json.loads(p)
            if o.get("usage"):
                usage = o["usage"]
            if o.get("choices") and t_first is None:
                t_first = time.perf_counter()
    return t_first, time.perf_counter(), usage


def load_prompts(cache, isl, n):
    f = sorted(glob.glob(os.path.join(cache, f"prompts_isl{isl}_n*_seed0_*.json")))[-1]
    return json.load(open(f))[:n]


def read_log(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", default="http://127.0.0.1:9000")
    ap.add_argument("--p", default="http://127.0.0.1:8100")
    ap.add_argument("--d", default="http://127.0.0.1:8200")
    ap.add_argument("--cache", default="/root/lab3/prompts")
    ap.add_argument("--logdir", default="/root/lab3/selftest")
    a = ap.parse_args()
    pl, dl = os.path.join(a.logdir, "proxy_p.jsonl"), os.path.join(a.logdir, "proxy_d.jsonl")
    out = {}

    # ---------- A 流程核对 ----------
    p8 = load_prompts(a.cache, 8192, 2)
    for form, prompt in (("R-I", p8[0]["ids"]), ("R-T", p8[1]["text"])):
        n_p, n_d = len(read_log(pl)), len(read_log(dl))
        body = {"model": MODEL, "prompt": prompt, "max_tokens": 16, "temperature": 0.0, "ignore_eos": True}
        t0 = time.perf_counter()
        t_cfirst, t_cend, usage = stream_first(a.router + "/v1/completions", body)
        time.sleep(1.5)                       # 代理在响应结束之后才写日志,等一下再读
        lp, ld = read_log(pl)[n_p:], read_log(dl)[n_d:]
        rec = {"client_t0": t0, "client_first": t_cfirst, "client_end": t_cend, "usage": usage,
               "P_requests": lp, "D_requests": ld}
        out["A_" + form] = rec
        print(f"=== A {form}:P 收到 {len(lp)} 个请求,D 收到 {len(ld)} 个请求,客户端 usage={usage}")
        for who, ls in (("P", lp), ("D", ld)):
            for r in ls:
                rq = r["req"]
                keep = {k: rq.get(k) for k in ("max_tokens", "stream", "prompt", "kv_transfer_params", "temperature",
                                              "ignore_eos", "return_token_ids") if k in rq}
                print(f"  {who} {r['path']} req={json.dumps(keep, ensure_ascii=False)[:600]}")
                print(f"     status={r['status']} 收到→首字节 {1000 * (r['t_first'] - r['t_recv']):.1f} ms,"
                      f"收到→结束 {1000 * (r['t_end'] - r['t_recv']):.1f} ms,chunks={r['chunks']}")
                print(f"     resp_head={r['resp_head'][:500]!r}")
        if lp and ld:
            print(f"  时序(相对客户端发出,ms):P 收到 {1000 * (lp[0]['t_recv'] - t0):.1f}  P 响应结束 {1000 * (lp[0]['t_end'] - t0):.1f}"
                  f"  D 收到 {1000 * (ld[0]['t_recv'] - t0):.1f}  D 首字节 {1000 * (ld[0]['t_first'] - t0):.1f}"
                  f"  客户端首块 {1000 * (t_cfirst - t0):.1f}  客户端结束 {1000 * (t_cend - t0):.1f}")

    # ---------- B 输出一致性 ----------
    print("=== B 输出一致性(temperature=0,直连 P 的普通请求 vs 经 router 的 PD)")
    cases = [("1K", i, p) for i, p in enumerate(load_prompts(a.cache, 1024, 3))] + [("8K", 0, p8[0])]
    n_same = 0
    for lab, i, p in cases:
        body = {"model": MODEL, "prompt": p["ids"], "max_tokens": 32, "temperature": 0.0, "ignore_eos": True}
        agg = json.load(post(a.p + "/v1/completions", body))["choices"][0]["text"]
        pd = json.load(post(a.router + "/v1/completions", body))["choices"][0]["text"]
        same = agg == pd
        n_same += same
        print(f"  {lab}#{i}: {'相同' if same else '不同'}  agg={agg[:40]!r} pd={pd[:40]!r}")
    out["B"] = {"n": len(cases), "same": n_same}

    # ---------- C 手动两阶段 + prompt_token_ids ----------
    print("=== C 手动两阶段(P 带 return_token_ids)")
    ids = load_prompts(a.cache, 1024, 1)[0]["ids"]
    pbody = {"model": MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0.0,
             "kv_transfer_params": {"do_remote_decode": True}, "return_token_ids": True}
    pr = json.load(post(a.p + "/v1/completions", pbody))
    print("  P 响应顶层字段:", sorted(pr.keys()))
    ch = pr["choices"][0]
    print("  choices[0] 字段:", sorted(ch.keys()))
    ptids = ch.get("prompt_token_ids")
    print("  choices[0].prompt_token_ids 的值:", None if ptids is None else f"列表,长度 {len(ptids)},与发送的 ids 相同={ptids == ids}")
    print("  含 prompt_token_ids:", "prompt_token_ids" in ch or "prompt_token_ids" in pr,
          "| kv_transfer_params 键:", sorted((pr.get("kv_transfer_params") or {}).keys()))
    ptok = ch.get("token_ids")
    out["C"] = {"resp_keys": sorted(pr.keys()), "choice_keys": sorted(ch.keys()),
                "has_prompt_token_ids": ptids is not None, "prompt_token_ids_equal_sent": ptids == ids,
                "kv_keys": sorted((pr.get("kv_transfer_params") or {}).keys()), "p_token": ptok}
    dbody = {"model": MODEL, "prompt": ids, "max_tokens": 4, "temperature": 0.0, "ignore_eos": True,
             "kv_transfer_params": pr.get("kv_transfer_params")}
    dr = json.load(post(a.d + "/v1/completions", dbody))
    print("  D 返回:", repr(dr["choices"][0]["text"]), "usage:", dr.get("usage"), "| P 的 token_ids:", ptok)
    out["C"]["d_text"] = dr["choices"][0]["text"]
    out["C"]["d_usage"] = dr.get("usage")
    os.makedirs(a.logdir, exist_ok=True)
    json.dump(out, open(os.path.join(a.logdir, "selftest.json"), "w"), indent=1)
    print("写入", os.path.join(a.logdir, "selftest.json"))


if __name__ == "__main__":
    main()
