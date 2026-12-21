#!/usr/bin/env python3
"""lab3 离线分析:各点时延指标、与 lab2 的差分分解、NIXL 传输指标、并发点的资源情况。

用法:
  python3 lab3_analyze.py --results results --lab2 ../lab2/results --out analysis

输入:
  results   lab3_run.py 的产出:<点>.json、snap/<点>.{pre,post}.{p,d}.txt、metrics.csv(只保留最后一次运行)
  lab2      lab2 的结果目录(D-T、D-I、R-T 三种臂的 c=1 点,以及 8K c=64 的 R-T)
输出: summary.md、summary.csv、diffs.md
统计段、均值差与标准误 SE 的算法沿用 lab2_analyze.py(|差| < 2×SE 判"不可分辨")。
"""
import argparse, csv, glob, json, math, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab2_analyze import point_stats, diff, fmt, sd
from lab1_analyze import mean

LINE = re.compile(r"^(vllm:[A-Za-z0-9_]+)\{([^}]*)\}\s+([-+0-9.eE]+|NaN|nan|inf|\+Inf)\s*$")


def scrape_file(path):
    """读 /metrics 文本快照:{指标名[|source]: 值}(多行求和)。"""
    d = {}
    if not os.path.exists(path):
        return d
    for ln in open(path):
        m = LINE.match(ln.strip())
        if not m:
            continue
        try:
            v = float(m.group(3))
        except ValueError:
            continue
        s = re.search(r'source="([a-z_]+)"', m.group(2))
        k = m.group(1) + ("|" + s.group(1) if s else "")
        d[k] = d.get(k, 0.0) + v
    return d


def server_stats(snapdir, name):
    """点前后快照的差:NIXL 与阶段耗时的点内均值。"""
    a_d, b_d = (scrape_file(os.path.join(snapdir, f"{name}.{w}.d.txt")) for w in ("pre", "post"))
    a_p, b_p = (scrape_file(os.path.join(snapdir, f"{name}.{w}.p.txt")) for w in ("pre", "post"))
    kd = lambda k: b_d.get(k, 0.0) - a_d.get(k, 0.0)
    kp = lambda k: b_p.get(k, 0.0) - a_p.get(k, 0.0)
    n = kd("vllm:nixl_xfer_time_seconds_count")
    r = {"n_xfer": n}
    if n:
        r["xfer_ms"] = 1000 * kd("vllm:nixl_xfer_time_seconds_sum") / n
        r["post_ms"] = 1000 * kd("vllm:nixl_post_time_seconds_sum") / n
        r["bytes"] = kd("vllm:nixl_bytes_transferred_sum") / n
        r["desc"] = kd("vllm:nixl_num_descriptors_sum") / n
        r["gbps"] = r["bytes"] / (r["xfer_ms"] / 1000) / 1e9
        r["ext_tok"] = kd("vllm:prompt_tokens_by_source_total|external_kv_transfer") / n
        r["loc_tok"] = kd("vllm:prompt_tokens_by_source_total|local_compute") / n
    for who, k in (("d", kd), ("p", kp)):
        for ph in ("queue", "prefill", "decode"):
            c = k(f"vllm:request_{ph}_time_seconds_count")
            if c:
                r[f"{who}_{ph}_ms"] = 1000 * k(f"vllm:request_{ph}_time_seconds_sum") / c
    for k in ("vllm:nixl_num_failed_transfers_total", "vllm:nixl_num_kv_expired_reqs_total",
              "vllm:nixl_num_failed_notifications_total", "vllm:nixl_num_declined_expired_reads_total"):
        r["bad_" + k.split("nixl_num_")[1]] = b_d.get(k, 0) + b_p.get(k, 0)
    r["preempt"] = b_d.get("vllm:num_preemptions_total", 0) + b_p.get("vllm:num_preemptions_total", 0)
    return r


def window_metrics(path, t_a, t_b):
    """P3:统计窗口内 P、D 的 KV 使用率、running、waiting 和各进程 CPU 的均值/最大值。"""
    if not os.path.exists(path):
        return {}
    rows = []
    for r in csv.DictReader(open(path)):
        try:
            rows.append({k: float(v) for k, v in r.items()})
        except ValueError:
            pass
    win = [r for r in rows if t_a <= r["perf_t"] <= t_b]
    out = {}
    for k in win[0].keys() if win else []:
        if k in ("perf_t", "epoch_t"):
            continue
        vs = [r[k] for r in win if r[k] == r[k]]
        out[k] = (sum(vs) / len(vs), max(vs)) if vs else (float("nan"), float("nan"))
    return out


def se_of(xs):
    return sd(xs) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--lab2", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    snap = os.path.join(a.results, "snap")

    pts = {}
    for path in sorted(glob.glob(os.path.join(a.results, "P[123]_*.json"))):
        name = os.path.basename(path)[:-5]
        d = json.load(open(path))
        meta = d.get("meta", {})
        r = point_stats(path, meta.get("c", 1), [])
        r.update(name=name, arm=meta.get("arm"), isl=meta.get("isl"), c=meta.get("c"), **server_stats(snap, name))
        pts[name] = r
    l2 = {}
    for path in sorted(glob.glob(os.path.join(a.lab2, "P*.json"))):
        name = os.path.basename(path)[:-5]
        meta = json.load(open(path)).get("meta", {})
        l2[name] = point_stats(path, meta.get("c", 1), [])

    L = []                                                 # summary.md
    L.append("# lab3 各点指标\n")
    L.append("| 点 | n | TTFT 均值 (ms) | SE | TTFT p50 | TPOT 均值 (ms) | 端到端均值 (ms) | 输入 tok | 失败/备注 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for n, r in pts.items():
        L.append(f"| {n} | {r.get('n_ok')} | {fmt(r.get('ttft_mean'))} | {fmt(se_of(r.get('_ttft', [])))} | "
                 f"{fmt(r.get('ttft_p50'))} | {fmt(r.get('tpot_mean'))} | {fmt(r.get('e2e_mean'))} | "
                 f"{fmt(r.get('in_len'))} | {r.get('flags', '')} |")
    L.append("\n## lab2 对照点\n")
    L.append("| 点 | n | TTFT 均值 (ms) | SE | TPOT 均值 (ms) | 端到端均值 (ms) |")
    L.append("|---|---|---|---|---|---|")
    for n, r in l2.items():
        L.append(f"| {n} | {r.get('n_ok')} | {fmt(r.get('ttft_mean'))} | {fmt(se_of(r.get('_ttft', [])))} | "
                 f"{fmt(r.get('tpot_mean'))} | {fmt(r.get('e2e_mean'))} |")
    L.append("\n## 服务端与 NIXL 指标(点内均值)\n")
    L.append("| 点 | 传输次数 | xfer (ms) | post (ms) | 字节 | descriptor | 吞吐 (GB/s) | D 外部 tok | D 本地 tok | D queue (ms) | D prefill (ms) | P prefill (ms) | 失败/过期计数 | 抢占 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n, r in pts.items():
        bad = sum(v for k, v in r.items() if k.startswith("bad_"))
        L.append(f"| {n} | {fmt(r.get('n_xfer'))} | {fmt(r.get('xfer_ms'))} | {fmt(r.get('post_ms'))} | {fmt(r.get('bytes'))} | "
                 f"{fmt(r.get('desc'))} | {fmt(r.get('gbps'))} | {fmt(r.get('ext_tok'))} | {fmt(r.get('loc_tok'))} | "
                 f"{fmt(r.get('d_queue_ms'))} | {fmt(r.get('d_prefill_ms'))} | {fmt(r.get('p_prefill_ms'))} | {fmt(bad)} | {fmt(r.get('preempt'))} |")

    # ---------- 差分 ----------
    D = ["# lab3 与 lab2 的差分\n", "差 = 前者 − 后者;SE 为均值差的标准误,|差| < 2×SE 判不可分辨。\n"]
    D.append("## 总额外时延:lab3 R-T − lab2 R-T(同 ISL、c=1)\n")
    D.append("| ISL | lab3 R-T | lab2 R-T | 差 (ms) | SE | 相对 lab2 R-T |")
    D.append("|---|---|---|---|---|---|")
    tot = {}
    for lab in ("1K", "8K", "32K"):
        x, y = pts.get(f"P1_{lab}_R-T"), l2.get(f"P1_{lab}_R-T")
        if x and y:
            dd, se = diff(y, x, "_ttft")
            tot[lab] = (dd, se)
            D.append(f"| {lab} | {fmt(x['ttft_mean'])} | {fmt(y['ttft_mean'])} | {fmt(dd)} | {fmt(se)} | {100 * dd / y['ttft_mean']:.1f}% |")
    D.append("\n## 同样的差,TPOT 与端到端\n")
    D.append("| ISL | TPOT 差 (ms) | SE | 端到端差 (ms) | SE |")
    D.append("|---|---|---|---|---|")
    for lab in ("1K", "8K", "32K"):
        x, y = pts.get(f"P1_{lab}_R-T"), l2.get(f"P1_{lab}_R-T")
        if x and y:
            t, ts = diff(y, x, "_tpot")
            e, es = diff(y, x, "_e2e")
            D.append(f"| {lab} | {fmt(t)} | {fmt(ts)} | {fmt(e)} | {fmt(es)} |")

    D.append("\n## 8K 的分解\n")
    rt, ri = pts.get("P1_8K_R-T"), pts.get("P1_8K_R-I")
    l2dt, l2di = l2.get("P1_8K_D-T"), l2.get("P1_8K_D-I")
    r16 = pts.get("P1_16_R-I")
    rest8 = None
    if rt and ri and l2dt and l2di:
        a1, s1 = diff(ri, rt, "_ttft")                  # R-T − R-I
        t2, s2 = diff(l2di, l2dt, "_ttft")              # lab2 单次分词
        dup, sdup = a1 - t2, math.sqrt(s1 ** 2 + s2 ** 2)
        st, sst = diff(l2di, ri, "_ttft")               # R-I − lab2 D-I
        xf = ri["xfer_ms"]
        d_other = ri["d_queue_ms"] - xf + ri["d_prefill_ms"]     # D 的 queue 里扣掉传输 + D 的本地 prefill(重算最后一个 token 等)
        rest8 = st - xf - d_other                                # P 侧与转发等,残差
        D.append("| 量 | 值 (ms) | SE | 说明 |")
        D.append("|---|---|---|---|")
        D.append(f"| R-T − R-I | {fmt(a1)} | {fmt(s1)} | PD 路径上文本比 token id 多出的时间 |")
        D.append(f"| lab2 单次分词(D-T − D-I) | {fmt(t2)} | {fmt(s2)} | |")
        D.append(f"| **重复分词(②)** = 前两行之差 | {fmt(dup)} | {fmt(sdup)} | 与 lab2 单次分词的比值 {dup / t2:.2f};R-T − R-I 是 lab2 单次的 {a1 / t2:.2f} 倍 |")
        D.append(f"| **PD 结构开销** = R-I − lab2 D-I | {fmt(st)} | {fmt(sst)} | 含 router 在 PD 模式下的转发 |")
        D.append(f"| 其中 ⑤ KV 传输 xfer(D 侧指标) | {fmt(xf)} | | 占结构开销 {100 * xf / st:.0f}% |")
        D.append(f"| 其中 D 侧其余 = D queue − xfer + D prefill | {fmt(d_other)} | | D queue {fmt(ri['d_queue_ms'])} − xfer + D prefill {fmt(ri['d_prefill_ms'])};占 {100 * d_other / st:.0f}% |")
        D.append(f"| 其中 P 侧与转发等其余(残差) | {fmt(rest8)} | | 占 {100 * rest8 / st:.0f}%;含 router 往返、P 响应处理等,没有单独的指标 |")
        D.append(f"\n服务端核对:P 的 prefill {fmt(ri['p_prefill_ms'])} ms,对比 lab2 聚合 D-I 的 TTFT {fmt(l2di['ttft_mean'])} ms。")
    if r16:
        D.append(f"\nISL=16 的 R-I:TTFT {fmt(r16['ttft_mean'])} ms,P prefill {fmt(r16['p_prefill_ms'])} ms,D queue {fmt(r16['d_queue_ms'])} ms,"
                 f"D prefill {fmt(r16['d_prefill_ms'])} ms,xfer {fmt(r16['xfer_ms'])} ms(descriptor {fmt(r16['desc'])})。"
                 "**16 token 的 P prefill 远高于线性外推,不能当固定开销用**(见 lab3.md §9)。")
    D.append("\n## 各 ISL 的总额外时延:模型值与实测\n")
    D.append("模型值 = lab2 单次分词 + 本点的 xfer + 本点的 D 侧其余 + 8K 的\"P 侧与转发等其余\"(当常数)。xfer 与 D 侧其余取本点实测,所以这是半预测,检验的是分词与\"其余\"能否外推。\n")
    D.append("| ISL | lab2 单次分词 | xfer | D 侧其余 | P 侧与转发(取 8K) | 模型值 | 实测总额外 | 偏差 |")
    D.append("|---|---|---|---|---|---|---|---|")
    if rest8 is not None:
        for lab in ("1K", "8K", "32K"):
            x = pts.get(f"P1_{lab}_R-T")
            dt, di = l2.get(f"P1_{lab}_D-T"), l2.get(f"P1_{lab}_D-I")
            if not (x and dt and di and lab in tot):
                continue
            tk, _ = diff(di, dt, "_ttft")
            dq = x["d_queue_ms"] - x["xfer_ms"] + x["d_prefill_ms"]
            pred = tk + x["xfer_ms"] + dq + rest8
            D.append(f"| {lab} | {fmt(tk)} | {fmt(x['xfer_ms'])} | {fmt(dq)} | {fmt(rest8)} | {fmt(pred)} | "
                     f"{fmt(tot[lab][0])} | {fmt(tot[lab][0] - pred)} |")

    D.append("\n## P3:c=64、8K(R-T)\n")
    p3, l2c = pts.get("P3_8K_c64_R-T"), l2.get("P2_8K_c64_R-T")
    if p3 and l2c:
        dd, se = diff(l2c, p3, "_ttft")
        e, es = diff(l2c, p3, "_e2e")
        D.append("| 量 | lab3 PD+router | lab2 聚合+router | 差 | SE |")
        D.append("|---|---|---|---|---|")
        D.append(f"| TTFT 均值 (ms) | {fmt(p3['ttft_mean'])} | {fmt(l2c['ttft_mean'])} | {fmt(dd)} | {fmt(se)} |")
        D.append(f"| TTFT p50 / p95 (ms) | {fmt(p3['ttft_p50'])} / {fmt(p3['ttft_p95'])} | {fmt(l2c['ttft_p50'])} / {fmt(l2c['ttft_p95'])} | | |")
        D.append(f"| TPOT 均值 (ms) | {fmt(p3['tpot_mean'])} | {fmt(l2c['tpot_mean'])} | | |")
        D.append(f"| 端到端均值 (ms) | {fmt(p3['e2e_mean'])} | {fmt(l2c['e2e_mean'])} | {fmt(e)} | {fmt(es)} |")
        D.append(f"\nP3 传输:xfer {fmt(p3.get('xfer_ms'))} ms,post {fmt(p3.get('post_ms'))} ms,descriptor {fmt(p3.get('desc'))},"
                 f"吞吐 {fmt(p3.get('gbps'))} GB/s;D queue {fmt(p3.get('d_queue_ms'))} ms,D prefill {fmt(p3.get('d_prefill_ms'))} ms,"
                 f"P prefill {fmt(p3.get('p_prefill_ms'))} ms;失败/过期计数合计 {fmt(sum(v for k, v in p3.items() if k.startswith('bad_')))},抢占 {fmt(p3.get('preempt'))}。")
        d3 = json.load(open(os.path.join(a.results, "P3_8K_c64_R-T.json")))
        ok = [i for i, e in enumerate(d3["errors"]) if not e]
        t_a = min(d3["start_times"][i] for i in ok)
        t_b = max(d3["start_times"][i] + d3["latencies"][i] for i in ok)
        w = window_metrics(os.path.join(a.results, "metrics.csv"), t_a, t_b)
        if w:
            D.append("\n| 窗口内指标(均值 / 最大) | 值 |")
            D.append("|---|---|")
            for k, (m, mx) in w.items():
                D.append(f"| {k} | {fmt(m)} / {fmt(mx)} |")

    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    open(os.path.join(out, "diffs.md"), "w").write("\n".join(D) + "\n")
    keys = ["name", "arm", "isl", "c", "n_ok", "ttft_mean", "ttft_p50", "ttft_p95", "tpot_mean", "e2e_mean", "in_len",
            "xfer_ms", "post_ms", "bytes", "desc", "gbps", "d_queue_ms", "d_prefill_ms", "p_prefill_ms"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in pts.values():
            w.writerow([r.get(k, "") for k in keys])
    print("\n".join(L)); print(); print("\n".join(D))


if __name__ == "__main__":
    main()
