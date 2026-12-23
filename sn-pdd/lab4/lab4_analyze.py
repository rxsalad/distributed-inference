#!/usr/bin/env python3
"""lab4 分析:读 lab4_run.py 的结果,事后按 SLO 阈值统计 goodput、达标率、可持续 QPS 与 SLO 敏感性。

达标判断全部在这里做(客户端只记录):一个请求达标 = 成功(无错误)且 TTFT ≤ --slo-ttft 且 TPOT ≤ --slo-tpot。
  TPOT(请求) = (端到端 − TTFT) / (输出 token 数 − 1)。
统计窗口 = 到达时刻 sched ∈ [warm_s, warm_s + stat_s) 的请求;窗口内失败、超时、被丢弃的请求都算在分母里。
  goodput    = 窗口内达标请求数 / stat_s
  达标率     = 达标请求数 / 窗口内到达的请求数
  可持续 QPS = 按 QPS 从小到大,达标率均 ≥ --attain 的最大 QPS(遇到第一个不达标的点就停);另给在该点与下一点之间按达标率线性插值的交点
  p99 口径   = TTFT p99 ≤ 阈值 且 TPOT p99 ≤ 阈值 的点才算通过,同样取"连续通过"的最大 QPS
同一 (配置, QPS) 有多次重复时,指标取均值,并保留每次的达标率。

用法: python3 lab4_analyze.py --results /root/lab4/results --out analysis [--gpus 5] [--slo-ttft 2 --slo-tpot 0.035]
输出: summary.csv(每点)、summary.md、sensitivity.md、analysis.json(给 lab4_plot.py)
"""
import argparse, csv, json, math, os, statistics as st
from collections import defaultdict


def pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def load_points(results):
    pts = {}
    p = os.path.join(results, "points.jsonl")
    if not os.path.exists(p):
        return []
    for ln in open(p):
        r = json.loads(ln)
        pts[r["name"]] = r                      # 同名取最后一次
    return list(pts.values())


def window_requests(res):
    """返回窗口内逐请求列表 [(ok, ttft, tpot, dropped)],以及 itl 列表、lag。"""
    m = res["meta"]
    lo, hi = m["warm_s"], m["warm_s"] + m["stat_s"]
    reqs, itls = [], []
    for i, s in enumerate(res["sched"]):
        if not (lo <= s < hi):
            continue
        err = res["errors"][i]
        if err:
            reqs.append((False, 0.0, 0.0, err == "dropped"))
            continue
        ttft, lat, n = res["ttfts"][i], res["latencies"][i], res["output_lens"][i]
        tpot = (lat - ttft) / (n - 1) if n > 1 else 0.0
        reqs.append((True, ttft, tpot, False))
        itls.extend(res["itls"][i])
    return reqs, itls


def attain(reqs, ttft_thr, tpot_thr):
    good = sum(1 for ok, t, p, _ in reqs if ok and t <= ttft_thr and p <= tpot_thr)
    return good, (good / len(reqs) if reqs else float("nan"))


def analyze_point(pt, results, slo):
    res = json.load(open(os.path.join(results, pt["name"] + ".json")))
    reqs, itls = window_requests(res)
    ok = [r for r in reqs if r[0]]
    ttfts = [r[1] for r in ok]
    tpots = [r[2] for r in ok]
    good, att = attain(reqs, *slo)
    stat_s = res["meta"]["stat_s"]
    lag = sorted(res["lag"])
    return dict(name=pt["name"], config=pt["config"], qps=pt["qps"], rep=pt["rep"], status=pt["status"], stat_s=stat_s,
                n_window=len(reqs), n_ok=len(ok), n_drop=sum(1 for r in reqs if r[3]),
                n_fail=sum(1 for r in reqs if (not r[0]) and not r[3]),
                qps_actual=len(reqs) / stat_s, attain=att, goodput=good / stat_s,
                ttft_p50=pct(ttfts, .5), ttft_p90=pct(ttfts, .9), ttft_p99=pct(ttfts, .99),
                tpot_p50=pct(tpots, .5), tpot_p90=pct(tpots, .9), tpot_p99=pct(tpots, .99),
                itl_p99=pct(itls, .99), lag_p99=pct(lag, .99), _reqs=reqs, t_start_perf=pt.get("t_start_perf"),
                t_end_perf=pt.get("t_end_perf"), warm_s=res["meta"]["warm_s"])


def merge_reps(rows):
    """同一 (配置, QPS) 的多次重复取均值。"""
    keys = ("qps_actual", "attain", "goodput", "ttft_p50", "ttft_p90", "ttft_p99", "tpot_p50", "tpot_p90", "tpot_p99",
            "itl_p99", "n_window", "n_ok", "n_drop", "n_fail")
    out = {k: st.mean(r[k] for r in rows) for k in keys}
    out.update(qps=rows[0]["qps"], config=rows[0]["config"], n_reps=len(rows), attain_reps=[r["attain"] for r in rows],
               goodput_reps=[r["goodput"] for r in rows], reqs=[r["_reqs"] for r in rows], names=[r["name"] for r in rows])
    return out


def point_attain(pt, ttft_thr, tpot_thr):
    """多次重复的达标率均值。"""
    return st.mean(attain(rq, ttft_thr, tpot_thr)[1] for rq in pt["reqs"])


def sustainable(points, ttft_thr, tpot_thr, mode="attain", thr_attain=0.9):
    """按 QPS 升序,连续通过的最大 QPS;返回 (最大通过 QPS, 插值交点)。第一个点就不通过则为 (0, 0)。"""
    last_ok, cross = 0.0, 0.0
    for i, pt in enumerate(points):
        if mode == "attain":
            a = point_attain(pt, ttft_thr, tpot_thr)
            passed = a >= thr_attain
        else:
            reqs_ok = [[r for r in rq if r[0]] for rq in pt["reqs"]]
            t99 = st.mean(pct([r[1] for r in ro], .99) for ro in reqs_ok)
            p99 = st.mean(pct([r[2] for r in ro], .99) for ro in reqs_ok)
            passed = t99 <= ttft_thr and p99 <= tpot_thr
            a = None
        if passed:
            last_ok = pt["qps"]
            cross = last_ok
        else:
            if mode == "attain" and i > 0 and last_ok:
                prev = points[i - 1]
                a0 = point_attain(prev, ttft_thr, tpot_thr)
                if a0 > a:
                    cross = prev["qps"] + (a0 - thr_attain) / (a0 - a) * (pt["qps"] - prev["qps"])
            break
    return last_ok, cross


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default="analysis")
    ap.add_argument("--gpus", type=int, default=5, help="每个配置用的 GPU 数(同卡数比较)")
    ap.add_argument("--slo-ttft", type=float, default=2.0)
    ap.add_argument("--slo-tpot", type=float, default=0.035)
    ap.add_argument("--attain", type=float, default=0.9)
    ap.add_argument("--ttft-grid", default="1,2,4")
    ap.add_argument("--tpot-grid", default="0.030,0.035,0.050")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    slo = (a.slo_ttft, a.slo_tpot)

    rows = [analyze_point(p, a.results, slo) for p in load_points(a.results)
            if os.path.exists(os.path.join(a.results, p["name"] + ".json")) and p["status"] != "fail"]
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["config"]][r["qps"]].append(r)
    merged = {c: [merge_reps(by[c][q]) for q in sorted(by[c])] for c in sorted(by)}

    # summary.csv:每个 (配置, QPS) 一行
    cols = ["config", "qps", "n_reps", "qps_actual", "n_window", "n_ok", "n_drop", "n_fail", "attain", "goodput",
            "goodput_per_gpu", "ttft_p50", "ttft_p90", "ttft_p99", "tpot_p50", "tpot_p90", "tpot_p99", "itl_p99"]
    with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for c, pts in merged.items():
            for p in pts:
                p["goodput_per_gpu"] = p["goodput"] / a.gpus
                w.writerow([p.get(k, c if k == "config" else "") if k != "config" else c for k in cols])

    L = [f"# lab4 汇总\n", f"SLO:TTFT ≤ {a.slo_ttft:g} s 且 TPOT ≤ {a.slo_tpot * 1000:g} ms;可持续 QPS = 达标率 ≥ {a.attain:.0%} 的最大 QPS(连续通过);每配置 {a.gpus} 张 GPU\n"]
    L.append("## 可持续 QPS 与 goodput\n")
    L.append("| 配置 | 可持续 QPS | 插值交点 | 该点 goodput | 每卡 goodput | p99 口径的可持续 QPS | 峰值 goodput(QPS) |")
    L.append("|---|---|---|---|---|---|---|")
    summ = {}
    for c, pts in merged.items():
        q, cross = sustainable(pts, *slo, thr_attain=a.attain)
        q99, _ = sustainable(pts, *slo, mode="p99")
        at = next((p for p in pts if p["qps"] == q), None)
        gp = at["goodput"] if at else 0.0
        peak = max(pts, key=lambda p: p["goodput"])
        summ[c] = dict(sustainable=q, cross=cross, goodput=gp, p99=q99, peak=peak["goodput"], peak_qps=peak["qps"])
        L.append(f"| {c} | {q:g} | {cross:.1f} | {gp:.2f} | {gp / a.gpus:.2f} | {q99:g} | {peak['goodput']:.2f}({peak['qps']:g}) |")
    for c, pts in merged.items():
        L.append(f"\n## {c}\n")
        L.append("| QPS | 重复 | 实际到达 | 达标率 | goodput | TTFT p50 / p90 / p99 (s) | TPOT p50 / p99 (ms) | ITL p99 (ms) | 失败 / 丢弃 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for p in pts:
            reps = "/".join(f"{x:.2f}" for x in p["attain_reps"]) if p["n_reps"] > 1 else ""
            L.append(f"| {p['qps']:g} | {p['n_reps']} | {p['qps_actual']:.2f} | {p['attain']:.2f}"
                     f"{(' (' + reps + ')') if reps else ''} | {p['goodput']:.2f} | "
                     f"{p['ttft_p50']:.2f} / {p['ttft_p90']:.2f} / {p['ttft_p99']:.2f} | "
                     f"{p['tpot_p50'] * 1000:.1f} / {p['tpot_p99'] * 1000:.1f} | {p['itl_p99'] * 1000:.1f} | "
                     f"{p['n_fail']:.0f} / {p['n_drop']:.0f} |")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(L) + "\n")

    # 敏感性:TTFT × TPOT 阈值网格 → 各配置的可持续 QPS
    tg = [float(x) for x in a.ttft_grid.split(",")]
    pg = [float(x) for x in a.tpot_grid.split(",")]
    S = ["# lab4 SLO 敏感性:可持续 QPS(达标率 ≥ %.0f%%)\n" % (a.attain * 100),
         "用同一份明细重算,不重跑实验。\n", "| TTFT 阈值 | TPOT 阈值 | " + " | ".join(merged) + " |",
         "|---|---|" + "---|" * len(merged)]
    sens = []
    for t in tg:
        for p in pg:
            vals = {c: sustainable(pts, t, p, thr_attain=a.attain)[0] for c, pts in merged.items()}
            S.append(f"| {t:g} s | {p * 1000:g} ms | " + " | ".join(f"{vals[c]:g}" for c in merged) + " |")
            sens.append(dict(ttft=t, tpot=p, **vals))
    open(os.path.join(a.out, "sensitivity.md"), "w").write("\n".join(S) + "\n")

    dump = {"slo": slo, "gpus": a.gpus, "summary": summ, "sensitivity": sens, "attain_thr": a.attain,
            "configs": {c: [{k: v for k, v in p.items() if k not in ("reqs",)} for p in pts] for c, pts in merged.items()},
            "points": [{k: r[k] for k in ("name", "config", "qps", "rep", "t_start_perf", "t_end_perf", "warm_s", "stat_s")} for r in rows]}
    json.dump(dump, open(os.path.join(a.out, "analysis.json"), "w"), indent=1)
    print("\n".join(L[:14]))
    print("写入", a.out)


if __name__ == "__main__":
    main()
