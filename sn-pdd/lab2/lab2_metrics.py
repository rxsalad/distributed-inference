#!/usr/bin/env python3
"""lab2 采样:每隔几秒记录 vLLM 的 /metrics(running、waiting、KV、抢占)和各角色进程的 CPU%,写 CSV。

在 lab1_metrics.py 的基础上多了 4 列进程 CPU(单位:占用的核数×100,即 100 = 满一个核):
  cpu_router   router 进程(进程名 vllm::router 或命令行含 launch_router)
  cpu_api      vLLM API server(`vllm serve` 主进程,分词发生在这里)
  cpu_engine   vLLM 引擎进程(进程名以 VLLM:: 开头,含 EngineCore)
  cpu_client   压测客户端(命令行含 lab2_client.py)
同一角色有多个进程时求和;角色不存在时为 0。
时间戳 perf_t 是 time.perf_counter(),与 lab2_client.py 的 start_times 同一时钟。

用法: python3 lab2_metrics.py --out /root/lab2/results/metrics.csv [--url http://127.0.0.1:8000] [--interval 2]
用 SIGTERM / Ctrl-C 停止(lab2_run.py 结束时会自动停掉它)。
"""
import argparse, os, signal, sys, time

import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab1_metrics import scrape        # 复用 lab1 的 /metrics 读取

ROLES = ("router", "api", "engine", "client")


def role_of(p):
    """判断进程属于哪个角色;都不是返回 None。"""
    try:
        name = p.info["name"] or ""
        cmd = " ".join(p.info["cmdline"] or [])
    except Exception:
        return None
    if name == "vllm::router" or "launch_router" in cmd:
        return "router"
    if name.startswith("VLLM::"):
        return "engine"
    if "lab2_client.py" in cmd and "taskset" not in name:
        return "client"
    if "vllm" in cmd and " serve " in (" " + cmd + " "):
        return "api"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    stop = {"v": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("v", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("v", True))
    procs = {}                                   # pid -> (psutil.Process, 角色);保留对象才能算两次采样间的 CPU
    with open(a.out, "w", buffering=1) as f:
        f.write("perf_t,epoch_t,running,waiting,kv,preempt," + ",".join("cpu_" + r for r in ROLES) + "\n")
        while not stop["v"]:
            t0 = time.perf_counter()
            # 每次重新扫描进程,发现新进程(客户端每个点都是新进程)
            seen = set()
            for p in psutil.process_iter(["pid", "name", "cmdline"]):
                r = role_of(p)
                if r:
                    seen.add(p.pid)
                    if p.pid not in procs:
                        p.cpu_percent(None)      # 第一次调用只建立基准
                        procs[p.pid] = (p, r)
            for pid in list(procs):
                if pid not in seen:
                    del procs[pid]
            cpu = dict.fromkeys(ROLES, 0.0)
            for pid, (p, r) in procs.items():
                try:
                    cpu[r] += p.cpu_percent(None)     # 自上次调用以来的平均 CPU%
                except psutil.Error:
                    pass
            try:
                d = scrape(a.url)
                f.write(f"{time.perf_counter():.3f},{time.time():.3f},{d['running']},{d['waiting']},{d['kv']},{d['preempt']},"
                        + ",".join(f"{cpu[r]:.1f}" for r in ROLES) + "\n")
            except Exception as e:
                print("scrape error:", e, file=sys.stderr)
            dt = a.interval - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
