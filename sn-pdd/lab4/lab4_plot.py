#!/usr/bin/env python3
"""lab4 画图:读 lab4_analyze.py 的 analysis.json(及 metrics_*.csv、calib.json),输出 F1–F8 到 --out。

图中文字用英文(Pod 里没有中文字体)。配色固定:聚合红色,PDD 绿色(多个 PDD 配置用不同深浅),SLO 线灰色虚线。
  F1 goodput vs QPS(带 y=x)        F2 达标率 vs QPS        F3_F4 TPOT / TTFT vs QPS(并排,标 SLO 线)
  F5 可持续 QPS 与每卡 goodput 柱状图   F6 SLO 敏感性   F7 各实例 running 随时间   F8 校准(--calib)
用法: python3 lab4_plot.py --analysis analysis --results results --calib results/calib.json --out figures
"""
import argparse, csv, json, math, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED = "#c0392b"
GREENS = ["#1e8449", "#82c99a", "#0b5345"]
OTHER = ["#2471a3", "#7d3c98", "#b9770e"]


def colors(configs):
    out, g, o = {}, 0, 0
    for c in configs:
        if c.startswith("agg"):
            out[c] = RED
        elif c.startswith("pd"):
            out[c] = GREENS[g % len(GREENS)]; g += 1
        else:
            out[c] = OTHER[o % len(OTHER)]; o += 1
    return out


def savefig(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=140)
    plt.close(fig)
    print("wrote", os.path.join(out, name))


def f1_f2(an, out, col):
    cfgs = an["configs"]
    qmax = max(p["qps"] for pts in cfgs.values() for p in pts)
    # F1
    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot([0, qmax], [0, qmax], color="#aaaaaa", ls=":", lw=1.2, label="y = x (all requests good)")
    for c, pts in cfgs.items():
        ax.plot([p["qps"] for p in pts], [p["goodput"] for p in pts], "-o", color=col[c], lw=2.4, ms=5, label=c)
        sq = an["summary"][c]["sustainable"]
        if sq:
            gp = an["summary"][c]["goodput"]
            ax.plot([sq], [gp], "s", color=col[c], ms=10, mfc="white", mew=2)
            ax.axvline(sq, color=col[c], ls=":", lw=1)
    ax.set_xlabel("Offered load (QPS)")
    ax.set_ylabel("Goodput (good requests / s)")
    ax.set_title("Goodput vs offered load (squares: sustainable QPS)\nSLO: TTFT <= %g s and TPOT <= %g ms" % (an["slo"][0], an["slo"][1] * 1000))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, out, "F1_goodput.png")
    # F2
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for c, pts in cfgs.items():
        ax.plot([p["qps"] for p in pts], [p["attain"] for p in pts], "-o", color=col[c], lw=2.4, ms=5, label=c)
        for p in pts:
            if p["n_reps"] > 1:
                ax.plot([p["qps"]] * len(p["attain_reps"]), p["attain_reps"], "_", color=col[c], ms=12, alpha=.6)
    ax.axhline(an["attain_thr"], color="#555555", ls="--", lw=1.4)
    ax.text(0.01, an["attain_thr"] + 0.015, "%.0f%% attainment" % (an["attain_thr"] * 100), color="#555555", transform=ax.get_yaxis_transform())
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Offered load (QPS)")
    ax.set_ylabel("SLO attainment (TTFT and TPOT)")
    ax.set_title("SLO attainment vs offered load")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, out, "F2_attainment.png")


def f3_f4(an, out, col):
    cfgs = an["configs"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6))
    for c, pts in cfgs.items():
        q = [p["qps"] for p in pts]
        a1.plot(q, [p["tpot_p50"] * 1000 for p in pts], "-o", color=col[c], lw=2.2, ms=4, label=f"{c} p50")
        a1.plot(q, [p["tpot_p99"] * 1000 for p in pts], "--s", color=col[c], lw=1.8, ms=4, label=f"{c} p99")
        a1.plot(q, [p["itl_p99"] * 1000 for p in pts], ":", color=col[c], lw=1.6, label=f"{c} ITL p99")
        a2.plot(q, [p["ttft_p50"] for p in pts], "-o", color=col[c], lw=2.2, ms=4, label=f"{c} p50")
        a2.plot(q, [p["ttft_p90"] for p in pts], "--s", color=col[c], lw=1.8, ms=4, label=f"{c} p90")
    a1.axhline(an["slo"][1] * 1000, color="#555555", ls="--", lw=1.4)
    a1.text(0.01, an["slo"][1] * 1000, " TPOT SLO", color="#555555", va="bottom", transform=a1.get_yaxis_transform())
    a2.axhline(an["slo"][0], color="#555555", ls="--", lw=1.4)
    a2.text(0.01, an["slo"][0], " TTFT SLO", color="#555555", va="bottom", transform=a2.get_yaxis_transform())
    a1.set_yscale("log"); a2.set_yscale("log")
    a1.set_ylabel("TPOT / ITL (ms, log)"); a2.set_ylabel("TTFT (s, log)")
    a1.set_title("TPOT / ITL vs offered load"); a2.set_title("TTFT vs offered load")
    for ax in (a1, a2):
        ax.set_xlabel("Offered load (QPS)")
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, out, "F3_F4_tpot_ttft.png")


def f5(an, out, col):
    cfgs = list(an["configs"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, lab in ((a1, "sustainable", "Sustainable QPS"), (a2, "goodput", "Goodput at sustainable QPS")):
        vals = [an["summary"][c][key] for c in cfgs]
        if key == "goodput":
            vals = [v / an["gpus"] for v in vals]
            lab += " (per GPU)"
        bars = ax.bar(cfgs, vals, color=[col[c] for c in cfgs])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if key == "goodput" else f"{v:g}", ha="center", va="bottom")
        ax.set_ylabel(lab)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Same {an['gpus']} GPUs: summary")
    savefig(fig, out, "F5_summary.png")


def f6(an, out, col):
    sens = an["sensitivity"]
    cfgs = list(an["configs"])
    ttfts = sorted({s["ttft"] for s in sens})
    fig, axs = plt.subplots(1, len(ttfts), figsize=(4.2 * len(ttfts), 4), sharey=True)
    axs = [axs] if len(ttfts) == 1 else list(axs)
    for ax, t in zip(axs, ttfts):
        rows = sorted((s for s in sens if s["ttft"] == t), key=lambda s: s["tpot"])
        for c in cfgs:
            ax.plot([r["tpot"] * 1000 for r in rows], [r[c] for r in rows], "-o", color=col[c], lw=2.2, label=c)
        ax.set_title(f"TTFT <= {t:g} s")
        ax.set_xlabel("TPOT threshold (ms)")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Sustainable QPS")
    axs[0].legend(frameon=False)
    fig.suptitle("SLO sensitivity (recomputed from the same per-request data)")
    savefig(fig, out, "F6_sensitivity.png")


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def f7(an, results, out, col, qps):
    cfgs = list(an["configs"])
    fig, axs = plt.subplots(len(cfgs), 1, figsize=(9, 2.8 * len(cfgs)), squeeze=False)
    for ax, c in zip(axs[:, 0], cfgs):
        pts = [p for p in an["points"] if p["config"] == c]
        if not pts:
            continue
        path = os.path.join(results, f"metrics_{c}.csv")
        if not os.path.exists(path):
            ax.set_title(f"{c}: no metrics csv"); continue
        allrows = read_csv(path)
        pt, rows = None, []
        for cand in sorted(pts, key=lambda p: (abs(p["qps"] - qps), p["rep"])):     # 取最接近目标 QPS、且有采样数据的点
            rows = [r for r in allrows if cand["t_start_perf"] <= float(r["perf_t"]) <= cand["t_end_perf"]]
            if rows:
                pt = cand
                break
        if pt is None:
            ax.set_title(f"{c}: no metrics samples in any point"); continue
        names = sorted({k[:-8] for k in rows[0] if k.endswith("_running")}) if rows else []
        for n in names:
            ax.plot([float(r["perf_t"]) - pt["t_start_perf"] for r in rows], [float(r[n + "_running"]) for r in rows], lw=1.6, label=n)
        ax.axvline(pt["warm_s"], color="#999999", ls=":", lw=1)
        ax.set_title(f"{c}: running requests per instance at QPS {pt['qps']:g}")
        ax.set_ylabel("running")
        ax.legend(frameon=False, ncol=len(names), fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axs[-1, 0].set_xlabel("time since point start (s); dotted = end of warm-up")
    savefig(fig, out, "F7_instances.png")


def f8(calib, out):
    d = [r for r in calib.get("decode", []) if r.get("valid")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    if d:
        a1.plot([r["c"] for r in d], [r["tpot_ms_mean"] for r in d], "-o", color="#1e8449", lw=2.2)
        a1.set_xscale("log", base=2)
        a1.set_xlabel("Decode batch (concurrent requests)")
        a1.set_ylabel("TPOT (ms), decode-only steady state")
        a1.set_title("Single-GPU decode: TPOT vs batch (ISL %d)" % calib["isl"])
        a2.plot([r["c"] for r in d], [r["req_per_s_at_serve_osl"] for r in d], "-o", color="#1e8449", lw=2.2)
        a2.set_xscale("log", base=2)
        a2.set_xlabel("Decode batch (concurrent requests)")
        a2.set_ylabel("Requests / s (OSL %d)" % calib["serve_osl"])
        pf = calib.get("prefill")
        t = "Single-GPU decode capacity"
        if pf:
            t += "\nprefill: %.0f ms (c=1), %.2f req/s (c=%d)" % (pf["c1_ttft_ms_mean"], pf["req_per_s"], pf["pc"])
        a2.set_title(t)
    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
    savefig(fig, out, "F8_calibration.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", default="analysis")
    ap.add_argument("--results", default="results")
    ap.add_argument("--calib", default=None)
    ap.add_argument("--f7-qps", type=float, default=8.0)
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    an = json.load(open(os.path.join(a.analysis, "analysis.json")))
    col = colors(list(an["configs"]))
    f1_f2(an, a.out, col)
    f3_f4(an, a.out, col)
    f5(an, a.out, col)
    f6(an, a.out, col)
    f7(an, a.results, a.out, col, a.f7_qps)
    if a.calib and os.path.exists(a.calib):
        f8(json.load(open(a.calib)), a.out)


if __name__ == "__main__":
    main()
