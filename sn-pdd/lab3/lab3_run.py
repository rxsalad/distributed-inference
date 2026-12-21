#!/usr/bin/env python3
"""lab3 驱动:逐点运行 lab3_client.py(全部经 PD router),每点前后抓 P、D 的 /metrics 全文快照,并后台采样。

在 pdd-0 内运行(需先 lab3-up.sh、lab3-router.sh):
  python3 lab3_run.py --dry-run                 # 只打印每个点的命令
  python3 lab3_run.py --smoke                   # 自测:1K 的 R-T / R-I 各 10 个请求,写 /root/lab3/smoke
  python3 lab3_run.py --part 1                  # P1(3 个点);--extra 另加 1K、32K 的 R-T 验证点
  BS=128 ... python3 lab3_run.py --part 2 --bs 128   # P2:当前实例的 block size 标签(实例要先用 BS=128 lab3-up.sh 重启)
  python3 lab3_run.py --part 3                  # P3(1 个点)
  python3 lab3_run.py --only P1_8K --skip-existing

点的命名:P<部分>_<ISL 或场景>[_bs<块大小>][_c<并发>]_<形式>,形式 = R-T(文本)/ R-I(token id)。
  P1:c=1,8K 的 R-T、R-I,ISL=16 的 R-I;预热 3、统计 100、收尾 1。
  P2:c=1,8K、OSL=16、R-I;预热 3、统计 50、收尾 1;--bs 只是标签(默认 default),写进点名与 meta。
  P3:8K→128、c=64、R-T;统计规则与 lab1/lab2 相同(窗口 ≥120 s 且 ≥c 个)。

产出(--out,默认 /root/lab3/results):
  <点名>.json          逐请求明细 + meta(与 lab2 同格式)
  snap/<点名>.{pre,post}.{p,d}.txt   点前后 P、D 的 /metrics 全文(NIXL 指标取差值用)
  logs/<点名>.log、metrics.csv、points.jsonl
"""
import argparse, json, math, os, re, signal, subprocess, sys, time, urllib.request

MODEL = "Qwen/Qwen3-32B"
ARMS = {"R-T": "text", "R-I": "ids"}                    # 形式;路径固定为 router
OSL_P1, OSL_P2 = 128, 16
P3_N_EST = 220                                          # 与 lab1 的 A_c64 相同


def pt(name, part, arm, isl, osl, c, meta, n):
    return dict(name=name, part=part, arm=arm, isl=isl, osl=osl, c=c, meta=meta, num_prompts=n)


def count_meta(n_stat, n_warm=3, n_cool=1):
    return dict(mode="count", n_warm=n_warm, n_stat=n_stat, n_cool=n_cool), n_warm + n_stat + n_cool


def make_points(a):
    pts = []
    if a.smoke:
        m, n = count_meta(10)
        for arm in ("R-T", "R-I"):
            pts.append(pt(f"SMOKE_1K_{arm}", 0, arm, 1024, OSL_P2, 1, m, n))
        return pts
    if a.part in (None, 1):
        m, n = count_meta(100)
        pts += [pt("P1_8K_R-T", 1, "R-T", 8192, OSL_P1, 1, m, n),
                pt("P1_8K_R-I", 1, "R-I", 8192, OSL_P1, 1, m, n),
                pt("P1_16_R-I", 1, "R-I", 16, OSL_P1, 1, m, n)]       # 固定开销点
        if a.extra:                                                   # 外推验证点
            pts += [pt("P1_1K_R-T", 1, "R-T", 1024, OSL_P1, 1, m, n),
                    pt("P1_32K_R-T", 1, "R-T", 32768, OSL_P1, 1, *count_meta(100))]
    if a.part in (None, 2):
        m, n = count_meta(50)
        tag = f"bs{a.bs}"
        pts.append(pt(f"P2_8K_{tag}_R-I", 2, "R-I", 8192, OSL_P2, 1, dict(m, bs=a.bs), n))
        if a.extra:
            for isl, lab in ((1024, "1K"), (32768, "32K")):
                pts.append(pt(f"P2_{lab}_{tag}_R-I", 2, "R-I", isl, OSL_P2, 1, dict(m, bs=a.bs), n))
    if a.part in (None, 3):
        c = 64
        pts.append(pt("P3_8K_c64_R-T", 3, "R-T", 8192, OSL_P1, c, dict(mode="window"),
                      math.ceil((max(c, 2) + P3_N_EST + c) * a.margin)))
    return pts


def client_cmd(a, p, out):
    cmd = ["taskset", "-c", a.cpus] if a.cpus else []
    cmd += [sys.executable, os.path.join(a.here, "lab3_client.py"),
            "--base-url", f"http://{a.host}:{a.router_port}", "--model", MODEL, "--tokenizer", a.tokenizer,
            "--isl", str(p["isl"]), "--osl", str(p["osl"]), "--c", str(p["c"]),
            "--num-prompts", str(p["num_prompts"]), "--form", ARMS[p["arm"]],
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


def fetch(url):
    return urllib.request.urlopen(url + "/metrics", timeout=10).read().decode()


def idle(a, timeout=180):
    """P、D 都没有在飞请求(running=0 且 waiting=0)才开始下一个点。"""
    def val(txt, name):
        return sum(float(m.group(1)) for m in re.finditer(rf'^{name}(?:\{{[^}}]*\}})?\s+([-+0-9.eE]+)\s*$', txt, re.M))
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            ok = True
            for port in (a.p_port, a.d_port):
                txt = fetch(f"http://{a.host}:{port}")
                ok &= val(txt, "vllm:num_requests_running") == 0 and val(txt, "vllm:num_requests_waiting") == 0
            if ok:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def snapshot(a, name, when):
    """保存 P、D 的 /metrics 全文。"""
    for role, port in (("p", a.p_port), ("d", a.d_port)):
        try:
            txt = fetch(f"http://{a.host}:{port}")
        except Exception as e:
            txt = f"# scrape error: {e}\n"
        with open(os.path.join(a.out, "snap", f"{name}.{when}.{role}.txt"), "w") as f:
            f.write(txt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--p-port", type=int, default=8100)
    ap.add_argument("--d-port", type=int, default=8200)
    ap.add_argument("--router-port", type=int, default=9000)
    ap.add_argument("--out", default=None, help="默认 /root/lab3/results(--smoke 时 /root/lab3/smoke)")
    ap.add_argument("--prompt-cache", default="/root/lab3/prompts")
    ap.add_argument("--tokenizer", default=MODEL)
    ap.add_argument("--cpus", default="112-167", help="客户端 taskset 绑核;空字符串=不绑")
    ap.add_argument("--margin", type=float, default=1.2)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--interval", type=float, default=2.0)
    ap.add_argument("--part", type=int, choices=[1, 2, 3], default=None)
    ap.add_argument("--bs", default="default", help="P2 的 block size 标签(实例需已按此值启动)")
    ap.add_argument("--extra", action="store_true", help="加 1K、32K 的外推验证点")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.here = os.path.dirname(os.path.abspath(__file__))
    a.out = a.out or ("/root/lab3/smoke" if a.smoke else "/root/lab3/results")

    pts = [p for p in make_points(a) if not a.only or any(o in p["name"] for o in a.only)]
    if not pts:
        sys.exit("没有匹配的点")
    if a.dry_run:
        for p in pts:
            print(f"{p['name']:18s} ISL={p['isl']:5d} OSL={p['osl']} c={p['c']:2d} num_prompts={p['num_prompts']} meta={p['meta']}")
            print("   ", " ".join(client_cmd(a, p, os.path.join(a.out, p["name"] + ".json"))))
        return

    for port, who in ((a.p_port, "P"), (a.d_port, "D"), (a.router_port, "router")):
        if not http_ok(f"http://{a.host}:{port}/health"):
            sys.exit(f"{who} 不可达,先运行 lab3-up.sh / lab3-router.sh")
    os.makedirs(os.path.join(a.out, "logs"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "snap"), exist_ok=True)

    sampler = subprocess.Popen([sys.executable, os.path.join(a.here, "lab3_metrics.py"),
                                "--p-url", f"http://{a.host}:{a.p_port}", "--d-url", f"http://{a.host}:{a.d_port}",
                                "--interval", str(a.interval), "--out", os.path.join(a.out, "metrics.csv")])
    print(f"[{time.strftime('%T')}] sampler pid={sampler.pid}")
    plog = open(os.path.join(a.out, "points.jsonl"), "a", buffering=1)
    try:
        if not a.no_warmup:                      # 小预热:经 router、1K、c=4;同时完成 P、D 首次 NIXL 握手
            print(f"[{time.strftime('%T')}] 预热小测试(不保存)")
            w = pt("warm", 0, "R-I", 1024, 16, 4, {}, 12)
            subprocess.run(client_cmd(a, w, None), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            idle(a, 60)
        for p in pts:
            out = os.path.join(a.out, p["name"] + ".json")
            if a.skip_existing and os.path.exists(out):
                print(f"[{time.strftime('%T')}] skip {p['name']}")
                continue
            if not idle(a):
                print(f"[{time.strftime('%T')}] WARNING: P/D 未空闲,继续", file=sys.stderr)
            print(f"[{time.strftime('%T')}] {p['name']}: ISL={p['isl']} OSL={p['osl']} c={p['c']} num_prompts={p['num_prompts']}")
            snapshot(a, p["name"], "pre")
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
            time.sleep(1)                         # 等最后一次传输的统计落进 /metrics
            snapshot(a, p["name"], "post")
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
    print(f"[{time.strftime('%T')}] LAB3_RUN_DONE  结果在 {a.out}(Pod 内数据是临时的,请立即拷回 nuc)")


if __name__ == "__main__":
    main()
