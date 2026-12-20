#!/usr/bin/env python3
"""lab2 驱动:逐点运行 lab2_client.py(闭环),同时采样 /metrics 和各进程 CPU。

在 pdd-0 内运行(需先 lab2-up.sh 起 vLLM、lab2-router.sh 起 router):
  python3 lab2_run.py --dry-run             # 只打印每个点的命令
  python3 lab2_run.py --smoke               # 自测:只跑 1K 的三种臂,各 10 个请求,结果写 /root/lab2/smoke
  python3 lab2_run.py                       # 正式:11 个点
  python3 lab2_run.py --only P1_8K P2       # 只跑名字里含这些子串的点
  python3 lab2_run.py --skip-existing

点的命名:P<部分>_<输入长度>[_c<并发>]_<臂>,臂 = D-T / D-I / R-T(见 lab2.md §2.2)。
  第一部分 P1:c=1,ISL 1K/8K/32K × 三种臂,统计段 = 预热 3 个之后的 N 个(N=200,32K 为 100),收尾 1 个。
  第二部分 P2:8K→128、c=64,只跑 D-I 和 R-T(D-T 用 lab1 的 A_c64),统计规则与 lab1 相同
              (预热 max(c,2) 个,之后窗口 ≥120 s 且 ≥c 个,收尾 c 个),--num-prompts 的公式也与 lab1 相同。

产出(--out,默认 /root/lab2/results):
  <点名>.json    逐请求明细 + meta
  logs/<点名>.log
  metrics.csv    /metrics 与进程 CPU 采样
  points.jsonl   每点的起止时刻、状态
"""
import argparse, json, math, os, re, signal, subprocess, sys, time, urllib.request

MODEL = "Qwen/Qwen3-32B"
# 臂: 代号 -> (路径, prompt 形式)
ARMS = {"D-T": ("direct", "text"), "D-I": ("direct", "ids"), "R-T": ("router", "text")}
# 第一部分:输入长度标签 -> (ISL, 统计请求数 N)
P1 = {"1K": (1024, 200), "8K": (8192, 200), "32K": (32768, 100)}
OSL = 128
N_WARM_C1, N_COOL_C1 = 3, 1
# 第二部分的 N 预估与 lab1 的 A_c64 相同(220),--num-prompts = ceil((64+220+64)*1.2) = 418
P2_N_EST = 220


def make_points(smoke, margin):
    """生成点的列表。每点一个字典:名字、臂、ISL、OSL、并发、统计规则、--num-prompts。"""
    pts = []
    for lab, (isl, n) in P1.items():
        if smoke and lab != "1K":
            continue
        n = 10 if smoke else n
        for arm in ARMS:
            pts.append(dict(name=f"P1_{lab}_{arm}", part=1, arm=arm, isl=isl, osl=OSL, c=1,
                            meta=dict(mode="count", n_warm=N_WARM_C1, n_stat=n, n_cool=N_COOL_C1),
                            num_prompts=N_WARM_C1 + n + N_COOL_C1))
    if not smoke:
        for arm in ("D-I", "R-T"):
            c = 64
            pts.append(dict(name=f"P2_8K_c64_{arm}", part=2, arm=arm, isl=8192, osl=OSL, c=c,
                            meta=dict(mode="window"),
                            num_prompts=math.ceil((max(c, 2) + P2_N_EST + c) * margin)))
    return pts


def client_cmd(a, p, out):
    """拼一个点的客户端命令。"""
    path, form = ARMS[p["arm"]]
    port = a.vllm_port if path == "direct" else a.router_port
    cmd = ["taskset", "-c", a.cpus] if a.cpus else []
    cmd += [sys.executable, os.path.join(a.here, "lab2_client.py"),
            "--base-url", f"http://{a.host}:{port}", "--model", MODEL, "--tokenizer", a.tokenizer,
            "--isl", str(p["isl"]), "--osl", str(p["osl"]), "--c", str(p["c"]),
            "--num-prompts", str(p["num_prompts"]), "--form", form,
            "--seed", "0", "--prompt-cache", a.prompt_cache,
            "--meta", json.dumps(dict(p["meta"], arm=p["arm"], part=p["part"], name=p["name"]))]
    if out:
        cmd += ["--out", out]
    return cmd


def http_ok(url):
    try:
        urllib.request.urlopen(url, timeout=5)
        return True
    except Exception:
        return False


def metrics_idle(a, timeout=180):
    """等 vLLM 没有在飞请求(running=0 且 waiting=0)。每点开始前调用,保证点与点互不影响。"""
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            txt = urllib.request.urlopen(f"http://{a.host}:{a.vllm_port}/metrics", timeout=5).read().decode()

            def val(name):
                return sum(float(m.group(1)) for m in re.finditer(rf'^{name}(?:\{{[^}}]*\}})?\s+([-+0-9.eE]+)\s*$', txt, re.M))
            if val("vllm:num_requests_running") == 0 and val("vllm:num_requests_waiting") == 0:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--vllm-port", type=int, default=8000)
    ap.add_argument("--router-port", type=int, default=9000)
    ap.add_argument("--out", default=None, help="结果目录;默认 /root/lab2/results(--smoke 时为 /root/lab2/smoke)")
    ap.add_argument("--prompt-cache", default="/root/lab2/prompts")
    ap.add_argument("--tokenizer", default=MODEL)
    ap.add_argument("--cpus", default="112-167", help="客户端 taskset 绑核;空字符串=不绑")
    ap.add_argument("--margin", type=float, default=1.2)
    ap.add_argument("--timeout", type=int, default=1500, help="单点超时(秒),超时则该点作废")
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--only", nargs="*", default=None, help="点名包含任一子串才跑")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.here = os.path.dirname(os.path.abspath(__file__))
    a.out = a.out or ("/root/lab2/smoke" if a.smoke else "/root/lab2/results")

    pts = [p for p in make_points(a.smoke, a.margin)
           if not a.only or any(o in p["name"] for o in a.only)]
    if not pts:
        sys.exit("没有匹配的点")
    if a.dry_run:
        for p in pts:
            print(f"{p['name']:18s} ISL={p['isl']:5d} OSL={p['osl']} c={p['c']:2d} num_prompts={p['num_prompts']} meta={p['meta']}")
            print("   ", " ".join(client_cmd(a, p, os.path.join(a.out, p["name"] + ".json"))))
        return

    if not http_ok(f"http://{a.host}:{a.vllm_port}/health"):
        sys.exit("vLLM 不可达,先运行 lab2-up.sh")
    if any(ARMS[p["arm"]][0] == "router" for p in pts) and not http_ok(f"http://{a.host}:{a.router_port}/health"):
        sys.exit("router 不可达,先运行 lab2-router.sh")
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)

    # 后台采样(整个运行期间一个 CSV)
    sampler = subprocess.Popen([sys.executable, os.path.join(a.here, "lab2_metrics.py"),
                                "--url", f"http://{a.host}:{a.vllm_port}", "--interval", str(a.interval),
                                "--out", os.path.join(a.out, "metrics.csv")])
    print(f"[{time.strftime('%T')}] sampler pid={sampler.pid}")
    plog = open(os.path.join(a.out, "points.jsonl"), "a", buffering=1)
    try:
        if not a.no_warmup:                      # 小预热:直连、1K、c=4,不保存(预热分词器与内核)
            print(f"[{time.strftime('%T')}] 预热小测试(不保存)")
            w = dict(name="warm", part=0, arm="D-T", isl=1024, osl=16, c=4, meta={}, num_prompts=12)
            subprocess.run(client_cmd(a, w, None), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            metrics_idle(a, 60)
        for p in pts:
            out = os.path.join(a.out, p["name"] + ".json")
            if a.skip_existing and os.path.exists(out):
                print(f"[{time.strftime('%T')}] skip {p['name']}")
                continue
            if not metrics_idle(a):
                print(f"[{time.strftime('%T')}] WARNING: vLLM 未空闲,继续", file=sys.stderr)
            print(f"[{time.strftime('%T')}] {p['name']}: ISL={p['isl']} OSL={p['osl']} c={p['c']} num_prompts={p['num_prompts']}")
            t0p, t0e = time.perf_counter(), time.time()
            status, rc = "ok", None
            with open(os.path.join(a.out, "logs", p["name"] + ".log"), "w") as lf:
                pr = subprocess.Popen(client_cmd(a, p, out), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = pr.wait(timeout=a.timeout)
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
            rec = dict(name=p["name"], part=p["part"], arm=p["arm"], isl=p["isl"], osl=p["osl"], c=p["c"],
                       num_prompts=p["num_prompts"], meta=p["meta"], t_start_perf=t0p, t_end_perf=t1p,
                       t_start_epoch=t0e, t_end_epoch=t1e, status=status, rc=rc, wall_s=round(t1p - t0p, 1))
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
    print(f"[{time.strftime('%T')}] LAB2_RUN_DONE  结果在 {a.out}(Pod 内数据是临时的,请立即拷回 nuc)")


if __name__ == "__main__":
    main()
