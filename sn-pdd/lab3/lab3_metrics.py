#!/usr/bin/env python3
"""lab3 采样:每隔几秒记录 P、D 两个实例的 /metrics(running、waiting、KV)和各角色进程的 CPU%,写 CSV。

列(CPU 单位:100 = 一个核):
  p_running,p_waiting,p_kv,d_running,d_waiting,d_kv
  cpu_router, cpu_api_p, cpu_engine_p, cpu_api_d, cpu_engine_d, cpu_client
API server 靠命令行里的 --port 区分 P、D;引擎进程(VLLM::*)靠父进程(API server)区分。
时间戳 perf_t 是 time.perf_counter(),与 lab3_client.py 的 start_times 同一时钟。

用法: python3 lab3_metrics.py --out /root/lab3/results/metrics.csv [--p-url ..:8100] [--d-url ..:8200] [--interval 2]
用 SIGTERM / Ctrl-C 停止(lab3_run.py 结束时会自动停掉它)。
"""
import argparse, os, re, signal, sys, time

import psutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab1_metrics import scrape        # 复用 lab1 的 /metrics 读取

ROLES = ("router", "api_p", "engine_p", "api_d", "engine_d", "client")


def port_of(cmd):
    m = re.search(r"--port[ =](\d+)", cmd)
    return m.group(1) if m else None


def role_of(p, ports):
    """判断进程角色;ports = {"p": "8100", "d": "8200"}。都不是返回 None。"""
    try:
        name = p.info["name"] or ""
        cmd = " ".join(p.info["cmdline"] or [])
    except Exception:
        return None
    if name == "vllm::router" or "launch_router" in cmd:
        return "router"
    if name.startswith("VLLM::"):
        try:
            pc = " ".join(p.parent().cmdline())
        except Exception:
            return None
        pt = port_of(pc)
        return "engine_p" if pt == ports["p"] else "engine_d" if pt == ports["d"] else None
    if "lab3_client.py" in cmd and "taskset" not in name:
        return "client"
    if "vllm" in cmd and " serve " in (" " + cmd + " "):
        pt = port_of(cmd)
        return "api_p" if pt == ports["p"] else "api_d" if pt == ports["d"] else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-url", default="http://127.0.0.1:8100")
    ap.add_argument("--d-url", default="http://127.0.0.1:8200")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    a = ap.parse_args()
    ports = {"p": a.p_url.rsplit(":", 1)[1], "d": a.d_url.rsplit(":", 1)[1]}
    stop = {"v": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("v", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("v", True))
    procs = {}                                   # pid -> (psutil.Process, 角色)
    nan = float("nan")
    with open(a.out, "w", buffering=1) as f:
        f.write("perf_t,epoch_t,p_running,p_waiting,p_kv,d_running,d_waiting,d_kv,"
                + ",".join("cpu_" + r for r in ROLES) + "\n")
        while not stop["v"]:
            t0 = time.perf_counter()
            seen = set()
            for p in psutil.process_iter(["pid", "name", "cmdline"]):
                r = role_of(p, ports)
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
                    cpu[r] += p.cpu_percent(None)
                except psutil.Error:
                    pass
            vals = []
            for url in (a.p_url, a.d_url):
                try:
                    d = scrape(url)
                    vals += [d["running"], d["waiting"], d["kv"]]
                except Exception as e:
                    print("scrape error:", e, file=sys.stderr)
                    vals += [nan, nan, nan]
            f.write(f"{time.perf_counter():.3f},{time.time():.3f}," + ",".join(str(v) for v in vals) + ","
                    + ",".join(f"{cpu[r]:.1f}" for r in ROLES) + "\n")
            dt = a.interval - (time.perf_counter() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
