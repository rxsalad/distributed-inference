#!/usr/bin/env python3
"""lab4 采样:每隔几秒记录所有实例的 /metrics(running、waiting、KV、累计抢占)和 router、客户端的 CPU%,写宽表 CSV。

实例清单来自 lab4-up.sh 写的 instances.tsv(名字 角色 GPU 端口)。列:
  perf_t, epoch_t, <名字>_running, <名字>_waiting, <名字>_kv, <名字>_preempt (每个实例四列), cpu_router, cpu_client
CPU 单位:100 = 一个核。perf_t 是 time.perf_counter(),与 lab4_client.py 的 start_times 同一时钟。

用法: python3 lab4_metrics.py --out results/metrics.csv [--instances /root/lab4/instances.tsv] [--interval 2]
用 SIGTERM / Ctrl-C 停止(lab4_run.py 结束时会自动停掉它)。
"""
import argparse, os, signal, sys, time

import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab1_metrics import scrape


def read_instances(path):
    out = []
    for ln in open(path):
        f = ln.rstrip("\n").split("\t")
        if len(f) == 4:
            out.append(dict(name=f[0], role=f[1], gpu=int(f[2]), port=int(f[3])))
    return out


def role_of(p):
    try:
        name = p.info["name"] or ""
        cmd = " ".join(p.info["cmdline"] or [])
    except Exception:
        return None
    if name == "vllm::router" or "launch_router" in cmd:
        return "router"
    if "lab4_client.py" in cmd and "taskset" not in name:
        return "client"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default="/root/lab4/instances.tsv")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    inst = read_instances(a.instances)
    stop = {"v": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("v", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("v", True))
    procs, nan = {}, float("nan")
    cols = [f"{i['name']}_{k}" for i in inst for k in ("running", "waiting", "kv", "preempt")]
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", buffering=1) as f:           # 追加:同一配置多次运行(第二轮)不覆盖第一轮的采样
        if new:
            f.write("perf_t,epoch_t," + ",".join(cols) + ",cpu_router,cpu_client\n")
        while not stop["v"]:
            t0 = time.perf_counter()
            seen = set()
            for p in psutil.process_iter(["pid", "name", "cmdline"]):
                r = role_of(p)
                if r:
                    seen.add(p.pid)
                    if p.pid not in procs:
                        p.cpu_percent(None)
                        procs[p.pid] = (p, r)
            for pid in list(procs):
                if pid not in seen:
                    del procs[pid]
            cpu = {"router": 0.0, "client": 0.0}
            for pid, (p, r) in procs.items():
                try:
                    cpu[r] += p.cpu_percent(None)
                except psutil.Error:
                    pass
            vals = []
            for i in inst:
                try:
                    d = scrape(f"http://{a.host}:{i['port']}")
                    vals += [d["running"], d["waiting"], d["kv"], d["preempt"]]
                except Exception as e:
                    print("scrape error:", i["name"], e, file=sys.stderr)
                    vals += [nan] * 4
            f.write(f"{time.perf_counter():.3f},{time.time():.3f}," + ",".join(str(v) for v in vals)
                    + f",{cpu['router']:.1f},{cpu['client']:.1f}\n")
            dt = a.interval - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
