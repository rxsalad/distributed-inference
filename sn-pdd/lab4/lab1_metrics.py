#!/usr/bin/env python3
"""定时读取 vLLM /metrics,写 CSV(与 `vllm bench serve` 的 start_times 同一个时钟)。

列: perf_t   time.perf_counter()(Linux 上是 CLOCK_MONOTONIC,同机各进程可比,
              与 bench 明细里的 start_times 同一时钟,用于把采样点对齐到统计窗口)
    epoch_t  time.time(),仅供人看
    running / waiting / kv(最大值,1=100%) / preempt(累计抢占数)

用法: python3 lab1_metrics.py --out /root/lab1/results/metrics.csv [--url http://127.0.0.1:8000] [--interval 2]
用 SIGTERM / Ctrl-C 停止(lab1_run.py 结束时会自动停掉它)。
"""
import argparse, re, signal, sys, time, urllib.request

# 匹配 Prometheus 文本里的一行指标: 名字 [{标签}] 数值
LINE = re.compile(r'^(vllm:[A-Za-z0-9_]+)(?:\{[^}]*\})?\s+([-+0-9.eE]+|NaN|nan|inf|\+Inf)\s*$')
# 要采集的 4 个指标: CSV 列名 -> vLLM 指标名
WANT = {
    "running": "vllm:num_requests_running",     # 正在被调度运行的请求数
    "waiting": "vllm:num_requests_waiting",     # 在等待队列里的请求数
    "kv": "vllm:kv_cache_usage_perc",           # KV 使用率,1 表示 100%
    "preempt": "vllm:num_preemptions_total",    # 累计抢占次数(计数器,分析时用差值)
}


def scrape(url):
    """读一次 /metrics,返回 {running, waiting, kv, preempt}。取不到的指标为 NaN。"""
    txt = urllib.request.urlopen(url + "/metrics", timeout=5).read().decode()
    acc = {}                                    # 指标名 -> 所有数值(可能有多行,例如多个引擎)
    for ln in txt.splitlines():
        m = LINE.match(ln)
        if not m:
            continue
        try:
            v = float(m.group(2))
        except ValueError:
            continue
        acc.setdefault(m.group(1), []).append(v)
    out = {}
    for k, name in WANT.items():
        vs = acc.get(name)
        if vs is None:                          # 个别版本计数器不带 _total
            vs = acc.get(name.replace("_total", ""))
        # KV 使用率取最大值,其余求和;没有这个指标就是 NaN
        out[k] = (max(vs) if k == "kv" else sum(vs)) if vs else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    stop = {"v": False}                         # 收到 SIGTERM/SIGINT 后置位,循环自然退出
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("v", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("v", True))
    with open(a.out, "w", buffering=1) as f:    # 行缓冲:中途被杀也不丢已采样的行
        f.write("perf_t,epoch_t,running,waiting,kv,preempt\n")
        while not stop["v"]:
            t0 = time.perf_counter()
            try:
                d = scrape(a.url)
                f.write(f"{time.perf_counter():.3f},{time.time():.3f},{d['running']},{d['waiting']},{d['kv']},{d['preempt']}\n")
            except Exception as e:              # 服务暂时不可达不终止采样,只打印
                print("scrape error:", e, file=sys.stderr)
            # 扣掉本次采样耗时,让采样间隔尽量稳定
            dt = a.interval - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
