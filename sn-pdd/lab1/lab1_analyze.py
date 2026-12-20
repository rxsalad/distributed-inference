#!/usr/bin/env python3
"""lab1 离线分析:从 `vllm bench serve --save-detailed` 的逐请求明细算指标,配合 metrics.csv,出汇总表和图。

用法: python3 lab1_analyze.py --results lab1/results [--out lab1/results/analysis] [--window 120] [--no-plots]
输入(results 目录): <场景>_c<并发>.json(如 A_c16.json)、metrics.csv(可选)
输出: summary.csv、summary.md、fig1_throughput.png、fig2_latency.png、fig3_server.png

统计段的选取(见 lab1.md §3.1),按 start_times(请求真正发出的时刻)排序:
  预热 = 前 max(c,2) 个;统计 = 其后发出时间在 --window 秒内、且个数不少于 max(5,c) 的请求;其余 = 收尾。
指标只用统计段里成功的请求算。吞吐用"统计窗口内完成的请求"算(见 throughput())。
"""
import argparse, csv, glob, json, math, os, re, sys

# 场景: (ISL, OSL),与 lab1_run.py 一致;用来核对实际输入输出长度
SCEN = {"A": (8192, 128), "B": (1024, 4096), "C": (1024, 1024), "D": (32768, 128)}
# 图例名
SCEN_LABEL = {"A": "A 8K→128", "B": "B 1K→4K", "C": "C 1K→1K", "D": "D 32K→128"}
# 样本数少于它时不报 p99(p99 在样本太少时只是最大值,不可靠)
P99_MIN_SAMPLES = 100


def pct(xs, q):
    """线性插值分位数(q 取 0~100);空列表返回 NaN。"""
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def mean(xs):
    """均值;空列表返回 NaN。"""
    return sum(xs) / len(xs) if xs else float("nan")


def load_metrics(path):
    """读 lab1_metrics.py 写的 metrics.csv;文件不存在或某行损坏就跳过,返回字典列表。"""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                rows.append({k: float(r[k]) for k in ("perf_t", "running", "waiting", "kv", "preempt")})
            except (ValueError, KeyError, TypeError):
                continue
    return rows


def select_phases(start, c, window):
    """返回 (warm, counted, cool, flags);均为请求下标列表(按发送先后)。"""
    # 按"真正发出的时刻"排序,得到发送顺序(bench 明细里的下标不一定按发送顺序)
    order = sorted(range(len(start)), key=lambda i: start[i])
    w = max(c, 2)           # 预热个数
    nmin = max(5, c)        # 统计段至少多少个请求
    flags = []
    warm, rest = order[:w], order[w:]
    if not rest:
        return warm, [], [], ["无统计请求"]
    t0 = start[rest[0]]     # 统计段起点:预热之后第一个请求的发出时刻
    # 统计请求数 = 两个条件的较大者:个数 >= nmin;发出时间落在 t0 起 window 秒内
    k = max(nmin, sum(1 for i in rest if start[i] - t0 <= window))
    if k > len(rest):
        flags.append("请求数不足(--num-prompts 偏小)")
        k = len(rest)
    counted, cool = rest[:k], rest[k:]
    # 实际窗口明显短于设定值:--num-prompts 估少了,或吞吐比预估高(留 10% 容差)
    if start[counted[-1]] - t0 < window * 0.9:
        flags.append(f"窗口<{window}s")
    # 收尾请求少于 c 个:最后一批统计请求完成时并发已经下降,延迟会偏小
    if len(cool) < c:
        flags.append("收尾不足")
    return warm, counted, cool, flags


def throughput(d, idx_all, t_a, t_b):
    """稳态吞吐:统计窗口 [t_a, t_b](第一个与最后一个统计请求的发出时刻)内完成的所有请求。"""
    if t_b - t_a < 1:
        return float("nan"), float("nan"), float("nan")
    n = tok_out = tok_in = 0
    for i in idx_all:          # 注意:预热、收尾的请求只要在窗口内完成也算(窗口内系统始终有 c 个在飞)
        if d["errors"][i]:
            continue
        end = d["start_times"][i] + d["latencies"][i]
        if t_a <= end <= t_b:
            n += 1
            tok_out += d["output_lens"][i]
            tok_in += d["input_lens"][i]
    span = t_b - t_a
    return n / span, tok_out / span, tok_in / span


def analyze_point(path, scen, c, metrics, window):
    """分析一个点:返回一行指标(字典)。path 是 bench 保存的 JSON,metrics 是全程采样。"""
    d = json.load(open(path))
    need = ("start_times", "ttfts", "latencies", "itls", "input_lens", "output_lens", "errors")
    miss = [k for k in need if k not in d]
    if miss:
        raise ValueError(f"{path} 缺少字段 {miss}(是否加了 --save-detailed?)")
    n_total = len(d["start_times"])
    isl, osl = SCEN[scen]
    # 划分预热 / 统计 / 收尾
    warm, counted, cool, flags = select_phases(d["start_times"], c, window)
    # 只用统计段里成功的请求算指标;失败的计入 n_err 并在 flags 里提示
    ok = [i for i in counted if not d["errors"][i] and d["ttfts"][i] > 0 and d["latencies"][i] > 0]
    n_err = len(counted) - len(ok)
    if n_err:
        flags.append(f"{n_err} 个统计请求失败")
    row = dict(scenario=scen, c=c, isl=isl, osl=osl, n_total=n_total, n_warm=len(warm),
               n_counted=len(counted), n_ok=len(ok), n_cool=len(cool), n_err=n_err)
    if not ok:
        row["flags"] = ";".join(flags)
        return row
    st = d["start_times"]
    t_a, t_b = st[counted[0]], st[counted[-1]]
    row["window_s"] = round(t_b - t_a, 1)
    # 单位:TTFT、TPOT、ITL 用毫秒,端到端用秒
    ttft = [d["ttfts"][i] * 1000 for i in ok]
    e2e = [d["latencies"][i] for i in ok]
    # TPOT = (端到端 - TTFT) / (输出 token 数 - 1),与 vLLM bench 的定义一致;输出 <= 1 个 token 的请求不算
    tpot = [(d["latencies"][i] - d["ttfts"][i]) * 1000 / (d["output_lens"][i] - 1) for i in ok if d["output_lens"][i] > 1]
    # ITL:把统计段所有请求的 token 间隔合在一起算分位数
    itl = [x * 1000 for i in ok for x in d["itls"][i]]
    for name, xs in (("ttft", ttft), ("tpot", tpot), ("itl", itl)):
        row[f"{name}_mean_ms"] = mean(xs)
        for q in (50, 95, 99):
            row[f"{name}_p{q}_ms"] = pct(xs, q) if (q < 99 or len(xs) >= P99_MIN_SAMPLES) else float("nan")
    for q in (50, 95, 99):
        row[f"e2e_p{q}_s"] = pct(e2e, q) if (q < 99 or len(e2e) >= P99_MIN_SAMPLES) else float("nan")
    if len(ok) < P99_MIN_SAMPLES:
        flags.append(f"样本数 {len(ok)}<{P99_MIN_SAMPLES},p99 不报")
    # 吞吐用 Little 定律:闭环下系统里始终有 c 个请求在飞,吞吐 = c / 平均端到端延迟。
    # 不用"窗口内完成数/窗口长度":请求按波同步发送时(如 B,OSL=4096)统计段可能只落在一波的发送时刻内,窗口被算得极短,吞吐虚高。
    e2e_mean = mean(e2e)
    r = c / e2e_mean
    row.update(thr_req_s=r,
               thr_out_tok_s=r * mean([d["output_lens"][i] for i in ok]),
               thr_in_tok_s=r * mean([d["input_lens"][i] for i in ok]))
    row["thr_win_req_s"] = throughput(d, list(range(n_total)), t_a, t_b)[0]   # 旧算法,仅作对照
    # 核对实际输入/输出长度:文本 prompt 经服务端重新分词,长度可能与目标略有出入
    il, ol = mean([d["input_lens"][i] for i in ok]), mean([d["output_lens"][i] for i in ok])
    row.update(in_len_mean=il, out_len_mean=ol)
    if abs(il - isl) / isl > 0.02:
        flags.append(f"输入长度偏差 {il:.0f}≠{isl}")
    if abs(ol - osl) / osl > 0.01:
        flags.append(f"输出长度偏差 {ol:.1f}≠{osl}")
    # 服务端状态:取 metrics.csv 中落在 [第一个统计请求发出, 最后一个统计请求完成] 内的采样点
    # (bench 的 start_times 与采样的 perf_t 同为 time.perf_counter(),可直接比较)
    t_end = max(st[i] + d["latencies"][i] for i in ok)
    win = [m for m in metrics if t_a <= m["perf_t"] <= t_end]
    if win:
        row.update(kv_max=max(m["kv"] for m in win), kv_mean=mean([m["kv"] for m in win]),
                   running_max=max(m["running"] for m in win), waiting_max=max(m["waiting"] for m in win))
        # 抢占是累计计数器:用窗口末值减去窗口开始前最后一个采样点的值
        before = [m for m in metrics if m["perf_t"] <= t_a]
        base = before[-1]["preempt"] if before else win[0]["preempt"]
        row["preempt_delta"] = win[-1]["preempt"] - base
        row["n_samples"] = len(win)
    else:
        flags.append("无 /metrics 采样点")
    row["flags"] = ";".join(flags)
    return row


# summary.csv 的列顺序
COLS = ["scenario", "c", "isl", "osl", "n_total", "n_warm", "n_counted", "n_ok", "n_cool", "window_s",
        "thr_req_s", "thr_out_tok_s", "thr_in_tok_s", "thr_win_req_s",
        "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "ttft_p99_ms",
        "tpot_mean_ms", "tpot_p50_ms", "tpot_p95_ms", "tpot_p99_ms", "itl_p50_ms", "itl_p99_ms",
        "e2e_p50_s", "e2e_p95_s", "e2e_p99_s", "in_len_mean", "out_len_mean",
        "kv_max", "kv_mean", "running_max", "waiting_max", "preempt_delta", "n_samples", "n_err", "flags"]


def fmt(v):
    """数值格式化:NaN 变空;小于 1000 的保留 4 位有效数字,大于等于 1000 取整。"""
    if isinstance(v, float):
        if math.isnan(v):
            return ""
        return f"{v:.4g}" if abs(v) < 1000 else f"{v:.0f}"
    return "" if v is None else str(v)


def write_tables(rows, outdir):
    """写 summary.csv(全部列)和 summary.md(常看的几列,便于直接贴进文档)。"""
    with open(os.path.join(outdir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for r in rows:
            w.writerow([fmt(r.get(k)) for k in COLS])
    show = ["scenario", "c", "n_ok", "window_s", "thr_req_s", "thr_out_tok_s", "ttft_p50_ms", "ttft_p95_ms",
            "tpot_p50_ms", "tpot_p95_ms", "e2e_p50_s", "kv_max", "running_max", "waiting_max", "preempt_delta", "flags"]
    with open(os.path.join(outdir, "summary.md"), "w") as f:
        f.write("| " + " | ".join(show) + " |\n|" + "---|" * len(show) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r.get(k)) for k in show) + " |\n")


def plots(rows, outdir):
    """出 3 张图(英文标签);matplotlib 只在这里才导入,不出图时不需要装。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    colors = {"A": "#1f77b4", "B": "#d62728", "C": "#2ca02c", "D": "#9467bd"}

    def series(scen, key):
        # 取某场景某指标随并发变化的点,按并发排序;缺失值(NaN)跳过
        pts = sorted((r["c"], r[key]) for r in rows if r["scenario"] == scen and key in r and not math.isnan(r[key]))
        return [p[0] for p in pts], [p[1] for p in pts]

    def panel(ax, key, ylabel, title, logy=False, dashed_key=None):
        # 画一个子图:每个场景一条实线;dashed_key 给出时,同色虚线画另一个指标(例如 p95)
        for s in "ABCD":
            x, y = series(s, key)
            if x:
                ax.plot(x, y, marker="o", color=colors[s], label=SCEN_LABEL[s])
            if dashed_key:
                x2, y2 = series(s, dashed_key)
                if x2:
                    ax.plot(x2, y2, marker="s", ls="--", color=colors[s], alpha=0.6)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 16, 32, 64, 128, 256])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
        if logy:
            ax.set_yscale("log")
        ax.set_xlabel("Concurrency (c)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.3)

    # 图 1:吞吐随并发
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    panel(axs[0], "thr_req_s", "Requests / s", "Request throughput")
    panel(axs[1], "thr_out_tok_s", "Output tokens / s", "Output token throughput")
    axs[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig1_throughput.png"), dpi=140); plt.close(fig)

    # 图 2:延迟随并发(TTFT、TPOT、端到端、ITL p99)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    panel(axs[0][0], "ttft_p50_ms", "ms", "TTFT (solid p50, dashed p95)", True, "ttft_p95_ms")
    panel(axs[0][1], "tpot_p50_ms", "ms", "TPOT (solid p50, dashed p95)", True, "tpot_p95_ms")
    panel(axs[1][0], "e2e_p50_s", "s", "End-to-end latency (solid p50, dashed p95)", True, "e2e_p95_s")
    panel(axs[1][1], "itl_p99_ms", "ms", "Inter-token latency p99", True)
    axs[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig2_latency.png"), dpi=140); plt.close(fig)

    # 图 3:服务端状态随并发(KV 使用率、running、waiting、抢占)
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5))
    panel(axs[0][0], "kv_max", "fraction (1 = 100%)", "KV cache usage (max in window)")
    panel(axs[0][1], "running_max", "requests", "Running requests (max)")
    panel(axs[1][0], "waiting_max", "requests", "Waiting requests (max)")
    panel(axs[1][1], "preempt_delta", "count", "Preemptions in window")
    axs[0][0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(outdir, "fig3_server.png"), dpi=140); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--window", type=float, default=120.0)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    outdir = a.out or os.path.join(a.results, "analysis")
    os.makedirs(outdir, exist_ok=True)
    metrics = load_metrics(os.path.join(a.results, "metrics.csv"))
    if not metrics:
        print("WARNING: 没有 metrics.csv 或为空,服务端状态列将缺失", file=sys.stderr)
    rows = []
    # 逐个点分析:文件名形如 A_c16.json
    for path in sorted(glob.glob(os.path.join(a.results, "*_c*.json"))):
        m = re.match(r"^([A-D])_c(\d+)\.json$", os.path.basename(path))
        if not m:
            continue
        try:
            rows.append(analyze_point(path, m.group(1), int(m.group(2)), metrics, a.window))
        except Exception as e:
            print(f"跳过 {path}: {e}", file=sys.stderr)
    order = "ACBD"             # 汇总表按执行顺序排
    rows.sort(key=lambda r: (order.index(r["scenario"]), r["c"]))
    write_tables(rows, outdir)
    if not a.no_plots:
        plots(rows, outdir)
    print(f"{len(rows)} 个点 → {outdir}")


if __name__ == "__main__":
    main()
