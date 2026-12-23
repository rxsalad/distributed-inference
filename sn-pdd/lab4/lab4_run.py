#!/usr/bin/env python3
"""lab4 驱动:对当前部署(聚合 或 xPyD,经 router)逐个 QPS 点运行开环客户端,每点前后抓所有实例与 router 的 /metrics 快照,并后台采样。

在 pdd-0 内运行(需先 lab4-up.sh、lab4-router.sh):
  python3 lab4_run.py --config agg5 --dry-run                 # 只打印每个点的命令
  python3 lab4_run.py --config agg5 --smoke                   # 自测:QPS 2、预热 5 s、统计 20 s、OSL 32
  python3 lab4_run.py --config agg5 --qps 2,4,6,8,10,12       # 第一轮(每点 1 次)
  python3 lab4_run.py --config agg5 --qps 7,9 --reps 2        # 第二轮:拐点附近的点各跑 2 次
  python3 lab4_run.py --config pd3p2d --qps ... --skip-existing

--config 只是标签(写进点名与 meta):聚合如 agg5,PDD 如 pd3p2d。点名 = <config>_q<QPS>_r<重复序号>。
每点统计段 = max(--stat-min, ceil(--min-requests / QPS)) 秒;重复序号 r 同时作为到达过程的随机种子,
所以同一 QPS 的第 r 次在不同方案间到达时刻一致。

产出(--out,默认 /root/lab4/results):
  <点名>.json                   逐请求明细 + meta(lab4_client.py 的输出)
  snap/<点名>.{pre,post}.<实例名>.txt 及 .router.txt   点前后的 /metrics 全文
  metrics_<config>.csv          2 s 采样的所有实例与 CPU
  points.jsonl                  每点的起止时刻与状态
"""
import argparse, json, math, os, re, signal, subprocess, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lab4_metrics import read_instances


def fetch(url, timeout=10):
    return urllib.request.urlopen(url, timeout=timeout).read().decode()


def val(txt, name):
    return sum(float(m.group(1)) for m in re.finditer(rf'^{name}(?:\{{[^}}]*\}})?\s+([-+0-9.eE]+)\s*$', txt, re.M))


def idle(a, inst, timeout=300):
    """所有实例都没有在飞请求(running=0 且 waiting=0)才开始下一个点。"""
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            ok = True
            for i in inst:
                txt = fetch(f"http://{a.host}:{i['port']}/metrics")
                ok &= val(txt, "vllm:num_requests_running") == 0 and val(txt, "vllm:num_requests_waiting") == 0
            if ok:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def snapshot(a, inst, name, when):
    targets = [(i["name"], f"http://{a.host}:{i['port']}/metrics") for i in inst]
    if a.router_prom:
        targets.append(("router", f"http://{a.host}:{a.router_prom}/metrics"))
    for who, url in targets:
        try:
            txt = fetch(url)
        except Exception as e:
            txt = f"# scrape error: {e}\n"
        with open(os.path.join(a.out, "snap", f"{name}.{when}.{who}.txt"), "w") as f:
            f.write(txt)


def client_cmd(a, p, out):
    cmd = ["taskset", "-c", a.cpus] if a.cpus else []
    cmd += [sys.executable, os.path.join(a.here, "lab4_client.py"),
            "--base-url", f"http://{a.host}:{a.router_port}", "--tokenizer", a.tokenizer,
            "--isl", str(a.isl), "--osl", str(p["osl"]), "--qps", str(p["qps"]),
            "--warm-s", str(p["warm_s"]), "--stat-s", str(p["stat_s"]), "--seed", str(p["rep"]),
            "--max-inflight", str(a.max_inflight), "--timeout", str(a.timeout), "--prompt-cache", a.prompt_cache,
            "--meta", json.dumps(dict(config=a.config, name=p["name"], rep=p["rep"]))]
    if out:
        cmd += ["--out", out]
    return cmd


def make_points(a):
    pts = []
    if a.smoke:
        return [dict(name=f"{a.config}_smoke", qps=2.0, rep=0, warm_s=5.0, stat_s=20.0, osl=32)]
    for q in [float(x) for x in a.qps.split(",")]:
        for r in range(a.reps):
            stat = max(a.stat_min, math.ceil(a.min_requests / q))
            pts.append(dict(name=f"{a.config}_q{q:g}_r{r}", qps=q, rep=r, warm_s=a.warm_s, stat_s=float(stat), osl=a.osl))
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="配置标签,如 agg5、pd3p2d")
    ap.add_argument("--qps", default="2,4,6,8,10,12")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--warm-s", type=float, default=30.0)
    ap.add_argument("--stat-min", type=float, default=120.0)
    ap.add_argument("--min-requests", type=int, default=300)
    ap.add_argument("--isl", type=int, default=4096)
    ap.add_argument("--osl", type=int, default=512)
    ap.add_argument("--max-inflight", type=int, default=512)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--router-port", type=int, default=9000)
    ap.add_argument("--router-prom", type=int, default=29100, help="router 的 prometheus 端口;0=不抓")
    ap.add_argument("--instances", default="/root/lab4/instances.tsv")
    ap.add_argument("--out", default="/root/lab4/results")
    ap.add_argument("--prompt-cache", default="/root/lab4/prompts")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-32B")
    ap.add_argument("--cpus", default="112-167", help="客户端 taskset 绑核;空字符串=不绑")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.here = os.path.dirname(os.path.abspath(__file__))
    if a.smoke:
        a.out = a.out.rstrip("/") + "_smoke"
    inst = read_instances(a.instances)
    pts = make_points(a)

    if a.dry_run:
        for p in pts:
            print(f"{p['name']:22s} qps={p['qps']:g} warm={p['warm_s']:g}s stat={p['stat_s']:g}s osl={p['osl']} 约 {p['qps'] * (p['warm_s'] + p['stat_s']):.0f} 个请求")
            print("   ", " ".join(client_cmd(a, p, os.path.join(a.out, p["name"] + ".json"))))
        print("实例:", ", ".join(f"{i['name']}({i['role']},:{i['port']})" for i in inst))
        return

    for i in inst:
        try:
            fetch(f"http://{a.host}:{i['port']}/health")
        except Exception:
            sys.exit(f"{i['name']} 不可达,先运行 lab4-up.sh")
    try:
        fetch(f"http://{a.host}:{a.router_port}/health")
    except Exception:
        sys.exit("router 不可达,先运行 lab4-router.sh")
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "snap"), exist_ok=True)

    sampler = subprocess.Popen([sys.executable, os.path.join(a.here, "lab4_metrics.py"), "--instances", a.instances,
                                "--host", a.host, "--interval", str(a.interval),
                                "--out", os.path.join(a.out, f"metrics_{a.config}.csv")])
    print(f"[{time.strftime('%T')}] sampler pid={sampler.pid}")
    plog = open(os.path.join(a.out, "points.jsonl"), "a", buffering=1)
    try:
        if not a.no_warmup:                      # 小预热:低 QPS 约 10 s,同时完成 NIXL 首次握手与 prompt 缓存加载
            print(f"[{time.strftime('%T')}] 预热小测试(不保存)")
            w = dict(name="warm", qps=2.0, rep=99, warm_s=0.0, stat_s=10.0, osl=32)
            subprocess.run(client_cmd(a, w, None), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            idle(a, inst, 120)
        for p in pts:
            out = os.path.join(a.out, p["name"] + ".json")
            if a.skip_existing and os.path.exists(out):
                print(f"[{time.strftime('%T')}] skip {p['name']}")
                continue
            if not idle(a, inst):
                print(f"[{time.strftime('%T')}] WARNING: 实例未空闲,继续", file=sys.stderr)
            print(f"[{time.strftime('%T')}] {p['name']}: qps={p['qps']:g} warm={p['warm_s']:g}s stat={p['stat_s']:g}s")
            snapshot(a, inst, p["name"], "pre")
            t0p, t0e = time.perf_counter(), time.time()
            status, rc = "ok", None
            budget = p["warm_s"] + p["stat_s"] + a.timeout + 90
            with open(os.path.join(a.out, "logs", p["name"] + ".log"), "w") as lf:
                pr = subprocess.Popen(client_cmd(a, p, out), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = pr.wait(timeout=budget)
                    if rc != 0:
                        status = "fail"
                except subprocess.TimeoutExpired:
                    os.killpg(pr.pid, signal.SIGTERM)          # 只停我们自己启动的客户端进程组
                    try:
                        pr.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(pr.pid, signal.SIGKILL)
                    status = "timeout"
            t1p, t1e = time.perf_counter(), time.time()
            time.sleep(1)
            snapshot(a, inst, p["name"], "post")
            rec = dict(name=p["name"], config=a.config, qps=p["qps"], rep=p["rep"], warm_s=p["warm_s"], stat_s=p["stat_s"],
                       isl=a.isl, osl=p["osl"], t_start_perf=t0p, t_end_perf=t1p, t_start_epoch=t0e, t_end_epoch=t1e,
                       status=status, rc=rc, wall_s=round(t1p - t0p, 1))
            plog.write(json.dumps(rec) + "\n")
            print(f"[{time.strftime('%T')}] {p['name']}: {status}, {rec['wall_s']} s")
            time.sleep(3)
    finally:
        sampler.terminate()                      # 只停我们自己启动的采样进程
        try:
            sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.kill()
        plog.close()
    print(f"[{time.strftime('%T')}] LAB4_RUN_DONE  结果在 {a.out}(Pod 内数据是临时的,请立即拷回 nuc)")


if __name__ == "__main__":
    main()
