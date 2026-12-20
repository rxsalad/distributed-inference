#!/usr/bin/env python3
"""lab2 离线分析:各点的时延指标、臂与臂之间的差(分词时延、router 时延),以及各进程 CPU。

用法:
  python3 lab2_analyze.py --results lab2/results [--baseline lab2/lab1_baseline] [--out lab2/results/analysis] [--no-plots]

输入:
  results 目录   lab2_run.py 的产出:<点名>.json、metrics.csv、points.jsonl
  baseline 目录  从 lab1 拷来的 A_c1.json(一致性检查)、A_c64.json(第二部分的 D-T);没有就跳过相关部分
输出: summary.csv、summary.md(各点指标)、diffs.md(差值与判定)、fig_diffs.png

统计段:点的 meta.mode == "count" 时,取预热 n_warm 个之后的 n_stat 个请求;
        否则(mode == "window",以及 lab1 的文件)用 lab1 的规则:预热 max(c,2) 个,之后窗口 ≥120 s 且 ≥ max(5,c) 个。
差值 = 后者减前者的均值,附标准误 SE = sqrt(var_a/n_a + var_b/n_b);|差| < 2×SE 判"不可分辨",不写数字。
吞吐用 Little 定律(c ÷ 平均端到端)。
"""
import argparse, csv, glob, json, math, os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab1_analyze import pct, mean, select_phases       # 复用 lab1 的分位数、均值和统计段选取

CPU_KEYS = ("cpu_router", "cpu_api", "cpu_engine", "cpu_client")


def load_metrics(path):
    """读 lab2_metrics.py 的 CSV(含 CPU 列);文件不存在返回空列表。"""
    rows = []
    if not os.path.exists(path):
        return rows
    for r in csv.DictReader(open(path)):
        try:
            rows.append({k: float(v) for k, v in r.items() if k in ("perf_t", "running", "waiting", "kv", *CPU_KEYS)})
        except ValueError:
            continue
    return rows


def sd(xs):
    """样本标准差。"""
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def phases(d, c):
    """按 meta 选统计段,返回 (counted 下标列表, flags)。"""
    st, meta = d["start_times"], d.get("meta", {})
    if meta.get("mode") == "count":
        order = sorted(range(len(st)), key=lambda i: st[i])
        w, n = meta["n_warm"], meta["n_stat"]
        counted = order[w:w + n]
        return counted, ([] if len(counted) == n else ["请求数不足"])
    _, counted, _, flags = select_phases(st, c, 120.0)
    return counted, flags


def point_stats(path, c, metrics):
    """分析一个点,返回指标字典;逐请求的列表放在以下划线开头的键里,供算差值用。"""
    d = json.load(open(path))
    counted, flags = phases(d, c)
    ok = [i for i in counted if not d["errors"][i] and d["ttfts"][i] > 0 and d["latencies"][i] > 0]
    r = dict(n_ok=len(ok), flags=";".join(flags + ([f"{len(counted) - len(ok)} 个请求失败"] if len(ok) < len(counted) else [])))
    if not ok:
        return r
    ttft = [d["ttfts"][i] * 1000 for i in ok]
    e2e = [d["latencies"][i] * 1000 for i in ok]                       # 毫秒
    tpot = [(d["latencies"][i] - d["ttfts"][i]) * 1000 / (d["output_lens"][i] - 1) for i in ok if d["output_lens"][i] > 1]
    itl = [x * 1000 for i in ok for x in d["itls"][i]]
    r.update(ttft_mean=mean(ttft), ttft_p50=pct(ttft, 50), ttft_p95=pct(ttft, 95),
             tpot_mean=mean(tpot), tpot_p50=pct(tpot, 50),
             itl_p50=pct(itl, 50), itl_p99=pct(itl, 99),
             e2e_mean=mean(e2e), e2e_p50=pct(e2e, 50),
             thr_req_s=c / (mean(e2e) / 1000),
             in_len=mean([d["input_lens"][i] for i in ok]), out_len=mean([d["output_lens"][i] for i in ok]),
             _ttft=ttft, _tpot=tpot, _e2e=e2e)
    # 统计段内各进程的 CPU(均值与最大值)
    t_a = d["start_times"][counted[0]]
    t_b = max(d["start_times"][i] + d["latencies"][i] for i in ok)
    win = [m for m in metrics if t_a <= m["perf_t"] <= t_b]
    for k in CPU_KEYS:
        vs = [m[k] for m in win if k in m]
        r[k + "_mean"] = mean(vs) if vs else float("nan")
        r[k + "_max"] = max(vs) if vs else float("nan")
    return r


def diff(a, b, key):
    """b 减 a 的均值差与标准误;返回 (差, SE)。"""
    xa, xb = a.get(key), b.get(key)
    if not xa or not xb:
        return float("nan"), float("nan")
    return mean(xb) - mean(xa), math.sqrt(sd(xa) ** 2 / len(xa) + sd(xb) ** 2 / len(xb))


def fmt(v, k=4):
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.{k}g}" if abs(v) < 1000 else f"{v:.0f}"
    return "" if v is None else str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    metrics = load_metrics(os.path.join(a.results, "metrics.csv"))
    if not metrics:
        print("WARNING: 没有 metrics.csv,CPU 列将缺失", file=sys.stderr)

    # ---- 各点指标 ----
    pts = {}                                              # 点名 -> 指标字典
    for path in sorted(glob.glob(os.path.join(a.results, "P*.json"))):
        name = os.path.basename(path)[:-5]
        d = json.load(open(path))
        meta = d.get("meta", {})
        r = point_stats(path, meta.get("c", 1), metrics)
        r.update(name=name, part=meta.get("part"), arm=meta.get("arm"), isl=meta.get("isl"), c=meta.get("c"))
        pts[name] = r
    base = {}                                             # lab1 基线(用 lab1 的统计规则)
    if a.baseline:
        for fn, c in (("A_c1.json", 1), ("A_c64.json", 64)):
            p = os.path.join(a.baseline, fn)
            if os.path.exists(p):
                base[fn[:-5]] = point_stats(p, c, [])
                base[fn[:-5]].update(name="lab1:" + fn[:-5], arm="D-T", isl=8192, c=c, part="lab1")

    cols = ["name", "arm", "isl", "c", "n_ok", "ttft_mean", "ttft_p50", "ttft_p95", "tpot_mean", "tpot_p50", "itl_p50", "itl_p99",
            "e2e_mean", "thr_req_s", "in_len", "out_len", *[k + s for k in CPU_KEYS for s in ("_mean", "_max")], "flags"]
    allrows = list(pts.values()) + list(base.values())
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in allrows:
            w.writerow([fmt(r.get(k)) for k in cols])
    show = ["name", "n_ok", "ttft_mean", "ttft_p50", "ttft_p95", "tpot_mean", "itl_p99", "e2e_mean", "thr_req_s",
            "cpu_router_mean", "cpu_api_mean", "cpu_engine_mean", "cpu_client_mean", "flags"]
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("时间单位毫秒;CPU 单位 100 = 一个核。\n\n| " + " | ".join(show) + " |\n|" + "---|" * len(show) + "\n")
        for r in allrows:
            f.write("| " + " | ".join(fmt(r.get(k)) for k in show) + " |\n")

    # ---- 差值与判定 ----
    lines = ["差 = 后者 − 前者(毫秒),SE 为均值差的标准误;|差| < 2×SE 判\"不可分辨\"。", "",
             "| 部分 | ISL | c | 比较 | 指标 | 前者均值 | 后者均值 | 差 | SE | 判定 |", "|---|---|---|---|---|---|---|---|---|---|"]
    diffrows = []                                         # 画图用:(isl, c, 比较, 差, SE)
    groups = {}
    for r in pts.values():
        groups.setdefault((r["part"], r["isl"], r["c"]), {})[r["arm"]] = r
    # 第二部分的 D-T 用 lab1 的 A_c64
    if "A_c64" in base:
        groups.setdefault((2, 8192, 64), {})["D-T"] = base["A_c64"]
    for (part, isl, c), arms in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
        for label, x, y in (("分词(D-T − D-I)", "D-I", "D-T"), ("router(R-T − D-T)", "D-T", "R-T")):
            # 分词差 = D-T − D-I:前者取 D-I、后者取 D-T,得到"D-T 比 D-I 多多少"
            if x not in arms or y not in arms:
                continue
            for key, nm in (("_ttft", "TTFT"), ("_tpot", "TPOT"), ("_e2e", "端到端")):
                dv, se = diff(arms[x], arms[y], key)
                if math.isnan(dv):
                    continue
                verdict = "不可分辨" if abs(dv) < 2 * se else "显著"
                lines.append(f"| {part} | {isl} | {c} | {label} | {nm} | {fmt(mean(arms[x][key]))} | {fmt(mean(arms[y][key]))} | "
                             f"{fmt(dv)} | {fmt(se)} | {verdict} |")
                if key == "_ttft":
                    diffrows.append((isl, c, label, dv, se))
    # 一致性检查:第一部分 8K 直连文本 vs lab1 的 A_c1
    chk = pts.get("P1_8K_D-T")
    if chk and "A_c1" in base:
        d_pct = (chk["ttft_p50"] - base["A_c1"]["ttft_p50"]) / base["A_c1"]["ttft_p50"] * 100
        lines += ["", f"**一致性检查**:本次 8K、c=1、直连文本 TTFT p50 = {fmt(chk['ttft_p50'])} ms,"
                      f"lab1 的 A_c1 = {fmt(base['A_c1']['ttft_p50'])} ms,相差 {d_pct:+.1f}%"
                      f"({'在 5% 以内,lab1 基线可用' if abs(d_pct) <= 5 else '超过 5%,第二部分的 D-T 需要补跑'})。"]
    open(os.path.join(out, "diffs.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    if diffrows and not a.no_plots:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for label, color in (("分词(D-T − D-I)", "#1f77b4"), ("router(R-T − D-T)", "#d62728")):
            pts1 = sorted((i, dv, se) for i, c, lb, dv, se in diffrows if lb == label and c == 1)
            if pts1:
                ax.errorbar([p[0] for p in pts1], [p[1] for p in pts1], yerr=[2 * p[2] for p in pts1], marker="o", capsize=3,
                            color=color, label=label.replace("分词", "tokenization").replace("(", " (").replace(")", ")"))
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Input length (tokens), c=1")
        ax.set_ylabel("TTFT increment (ms), error bar = 2 SE")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_diffs.png"), dpi=140)
    print(f"{len(allrows)} 个点 → {out}")


if __name__ == "__main__":
    main()
