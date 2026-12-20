#!/usr/bin/env python3
"""lab1 驱动:按场景/并发逐点调用 `vllm bench serve`(闭环),同时采样 /metrics。

在 pdd-0 内运行(需先 lab1-up.sh 起好实例):
  python3 lab1_run.py                       # 跑全部 21 个点
  python3 lab1_run.py --only A_c16 B       # 只跑指定点 / 整个场景
  python3 lab1_run.py --dry-run             # 只打印每个点的命令与 --num-prompts
  python3 lab1_run.py --skip-existing       # 已有结果文件的点跳过

每点: num_prompts = ceil((预热 + N + 收尾) * margin),预热 = max(c,2),收尾 = c,N 为预估的统计请求数。
统计段在跑完后由 lab1_analyze.py 按 start_times 离线选取,这里只负责把足够多的请求发出去。

产出(--out 目录,默认 /root/lab1/results):
  <场景>_c<并发>.json  每点的 bench 结果(含逐请求明细)
  logs/<点>.log        每点 bench 的标准输出
  metrics.csv          /metrics 采样(全程一个文件)
  points.jsonl         每点的起止时刻、状态(ok / fail / timeout)
"""
import argparse, json, math, os, signal, subprocess, sys, time, urllib.request

MODEL = "Qwen/Qwen3-32B"
# 场景: (输入长度 ISL, 输出长度 OSL)
SCEN = {"A": (8192, 128), "B": (1024, 4096), "C": (1024, 1024), "D": (32768, 128)}
# 执行顺序:快的先跑,尽早看到结果
ORDER = ["A", "C", "B", "D"]
# 每个场景测的并发点(D 的 KV 只够约 20 个请求,更高并发只是排队,不测)
CONC = {"A": [1, 16, 32, 64, 128, 256], "B": [1, 16, 32, 64, 128, 256],
        "C": [1, 16, 32, 64, 128, 256], "D": [1, 16, 32]}
# 预估的统计请求数 N(见 lab1.md §3.1):个数条件 max(5,c) 与 120 秒窗口取较大者。
# 它们是依据吞吐预估算出来的,只用来决定 --num-prompts;实际统计段在分析时离线选取。
N_EST = {
    "A": {1: 60, 16: 200, 32: 220, 64: 220, 128: 220, 256: 256},
    "B": {1: 5, 16: 37, 32: 67, 64: 108, 128: 168, 256: 256},
    "C": {1: 10, 16: 144, 32: 264, 64: 444, 128: 672, 256: 840},
    "D": {1: 28, 16: 44, 32: 44},
}


def num_prompts(c, n, margin):
    """--num-prompts = 预热(max(c,2)) + 统计(N) + 收尾(c),再乘余量系数(预估吞吐可能偏差)。"""
    return math.ceil((max(c, 2) + n + c) * margin)


def bench_cmd(a, isl, osl, c, m, fname):
    """拼出一个点的 `vllm bench serve` 命令。fname 为 None 时不保存结果(用于预热小测试)。"""
    cmd = []
    if a.cpus:                                   # 客户端绑到另一个 NUMA 节点的核,避免和 vLLM 争抢
        cmd += ["taskset", "-c", a.cpus]
    cmd += ["vllm", "bench", "serve", "--host", a.host, "--port", str(a.port), "--model", MODEL,
            "--dataset-name", "random",                      # 随机文本,定长
            "--random-input-len", str(isl), "--random-output-len", str(osl),
            "--ignore-eos",                                  # 不因结束符提前停,输出长度才固定为 OSL
            "--seed", "0",
            "--request-rate", "inf", "--max-concurrency", str(c),   # 这两个合起来就是闭环:始终 c 个在飞
            "--num-prompts", str(m),
            "--disable-tqdm"]                                # 关进度条,日志更干净
    if fname:
        # --save-detailed:保存逐请求明细(start_times、ttfts、itls、...),指标全部离线算
        cmd += ["--save-result", "--save-detailed", "--result-dir", a.out, "--result-filename", fname]
    return cmd


def metrics_idle(a, timeout=180):
    """等待服务端无在飞请求(running=0 且 waiting=0),返回是否在超时内空闲。
    每个点开始前调用,保证点与点之间互不影响。"""
    import re
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            txt = urllib.request.urlopen(f"http://{a.host}:{a.port}/metrics", timeout=5).read().decode()
            def val(name):                       # 同名指标可能有多行,求和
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
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--out", default="/root/lab1/results")
    ap.add_argument("--cpus", default="112-223", help="taskset 绑核(pdd-0:GPU0 靠近 NUMA 节点 0 的 CPU 0-111,客户端放 112-223);空字符串=不绑")
    ap.add_argument("--margin", type=float, default=1.2, help="--num-prompts 的余量系数")
    ap.add_argument("--timeout", type=int, default=1200, help="单点超时(秒),超时则该点作废")
    ap.add_argument("--interval", type=float, default=2.0, help="/metrics 采样间隔(秒)")
    ap.add_argument("--only", nargs="*", default=None, help="只跑这些点(如 A_c16)或整个场景(如 B)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-warmup", action="store_true", help="跳过开头的小预热测试")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    # ---- 选出要跑的点(按 ORDER 与 CONC 的顺序;--only 可按点名或场景过滤)----
    points = []
    for s in ORDER:
        for c in CONC[s]:
            name = f"{s}_c{c}"
            if a.only and not any(o == name or o == s for o in a.only):
                continue
            points.append((s, c, name))
    if not points:
        sys.exit("没有匹配的点")

    # ---- dry-run:只打印命令,不碰服务 ----
    if a.dry_run:
        for s, c, name in points:
            isl, osl = SCEN[s]
            m = num_prompts(c, N_EST[s][c], a.margin)
            print(f"{name:8s} ISL={isl:5d} OSL={osl:4d} c={c:3d} N_est={N_EST[s][c]:4d} num_prompts={m}")
            print("   ", " ".join(bench_cmd(a, isl, osl, c, m, name + ".json")))
        return

    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    try:                                         # 先确认服务端在线
        urllib.request.urlopen(f"http://{a.host}:{a.port}/health", timeout=5)
    except Exception as e:
        sys.exit(f"服务端不可达({e}),先运行 lab1-up.sh")

    # ---- 启动 /metrics 采样(后台子进程,整个运行期间一个 CSV)----
    here = os.path.dirname(os.path.abspath(__file__))
    sampler = subprocess.Popen([sys.executable, os.path.join(here, "lab1_metrics.py"),
                                "--url", f"http://{a.host}:{a.port}", "--interval", str(a.interval),
                                "--out", os.path.join(a.out, "metrics.csv")])
    print(f"[{time.strftime('%T')}] sampler pid={sampler.pid}")
    plog = open(os.path.join(a.out, "points.jsonl"), "a", buffering=1)
    try:
        # ---- 开头的小预热:预热 cudagraph 和内核,不保存结果 ----
        if not a.no_warmup:
            print(f"[{time.strftime('%T')}] 预热小测试(不保存)")
            subprocess.run(bench_cmd(a, 1024, 16, 4, 12, None) + ["--num-warmups", "3"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            metrics_idle(a, 60)
        # ---- 逐点运行 ----
        for s, c, name in points:
            fname = name + ".json"
            if a.skip_existing and os.path.exists(os.path.join(a.out, fname)):
                print(f"[{time.strftime('%T')}] skip {name}(已有结果)")
                continue
            isl, osl = SCEN[s]
            m = num_prompts(c, N_EST[s][c], a.margin)
            if not metrics_idle(a):              # 上一个点的请求还没清完,警告但继续
                print(f"[{time.strftime('%T')}] WARNING: 服务端未空闲,继续", file=sys.stderr)
            cmd = bench_cmd(a, isl, osl, c, m, fname)
            print(f"[{time.strftime('%T')}] {name}: ISL={isl} OSL={osl} c={c} num_prompts={m}")
            # 起止时刻用 perf_counter(与 start_times 同一时钟)和 epoch(给人看)各记一份
            t0p, t0e = time.perf_counter(), time.time()
            rc, status = None, "ok"
            with open(os.path.join(a.out, "logs", name + ".log"), "w") as lf:
                # start_new_session:让 bench 自成进程组,超时时可以整组终止
                p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    rc = p.wait(timeout=a.timeout)
                    if rc != 0:
                        status = "fail"
                except subprocess.TimeoutExpired:
                    # 超时:该点作废(bench 只在跑完才写结果,杀掉就没有数据)
                    os.killpg(p.pid, signal.SIGTERM)       # 只停我们自己启动的 bench 进程组
                    try:
                        p.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid, signal.SIGKILL)
                    status = "timeout"
            t1p, t1e = time.perf_counter(), time.time()
            rec = dict(name=name, scenario=s, c=c, isl=isl, osl=osl, num_prompts=m, n_est=N_EST[s][c],
                       t_start_perf=t0p, t_end_perf=t1p, t_start_epoch=t0e, t_end_epoch=t1e,
                       status=status, rc=rc, wall_s=round(t1p - t0p, 1))
            plog.write(json.dumps(rec) + "\n")
            print(f"[{time.strftime('%T')}] {name}: {status}, {rec['wall_s']} s")
            if status == "timeout":
                print(f"    超时,该点作废,调小 --num-prompts(或 --margin)后重跑: --only {name}", file=sys.stderr)
            time.sleep(5)                        # 点与点之间留一点间隔
    finally:
        # 无论正常结束还是中途出错,都停掉采样进程(只停我们自己启动的)
        sampler.terminate()
        try:
            sampler.wait(timeout=10)
        except subprocess.TimeoutExpired:
            sampler.kill()
        plog.close()
    print(f"[{time.strftime('%T')}] LAB1_RUN_DONE  结果在 {a.out}(Pod 内数据是临时的,请立即拷回 nuc)")


if __name__ == "__main__":
    main()
