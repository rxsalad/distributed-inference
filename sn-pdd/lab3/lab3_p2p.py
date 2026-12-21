#!/usr/bin/env python3
"""P4a:GPU 点对点拷贝带宽随块粒度的变化(不需要模型;用空闲的 GPU2 → GPU3)。

总量固定(默认 2 GiB,约等于 Qwen3-32B 8K 的 KV),切成不同大小的块,逐块 copy_;
块越小,块数越多(类比 descriptor 越多),单次拷贝的固定开销占比越大。
这是 torch 的拷贝,不是 NIXL:给的是"与 vLLM 无关的上限和粒度趋势"。
注意:块很小时,Python 逐块发起拷贝的启动开销会进入结果,所以小块区的吞吐是"逐块下发"的吞吐,
不等同于 NIXL 把整列 descriptor 一次提交的吞吐;结果里据此注明。

用法: python3 lab3_p2p.py [--src 2 --dst 3 --total-gib 2 --repeat 7 --out /root/lab3/results/p4a.json]
"""
import argparse, json, statistics, sys, time

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=int, default=2)
    ap.add_argument("--dst", type=int, default=3)
    ap.add_argument("--total-gib", type=float, default=2.0)
    ap.add_argument("--repeat", type=int, default=7)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    total = int(a.total_gib * (1 << 30))
    n_gpu = torch.cuda.device_count()
    if max(a.src, a.dst) >= n_gpu:
        sys.exit(f"需要 GPU{a.src} 和 GPU{a.dst},但只有 {n_gpu} 张")
    can = torch.cuda.can_device_access_peer(a.src, a.dst)
    print(f"GPU{a.src} -> GPU{a.dst},peer access={can},总量 {total / (1 << 30):.2f} GiB")
    src = torch.empty(total, dtype=torch.uint8, device=f"cuda:{a.src}")
    dst = torch.empty(total, dtype=torch.uint8, device=f"cuda:{a.dst}")
    src.random_(0, 255)
    torch.cuda.synchronize(a.src); torch.cuda.synchronize(a.dst)

    # 块大小:从整块到 32 KiB,每次缩小 4 倍,再补 64 KiB 附近的常用粒度
    sizes = []
    b = total
    while b >= 32 * 1024:
        sizes.append(b)
        b //= 4
    sizes = sorted(set(sizes + [1 << 20, 256 << 10, 64 << 10, 32 << 10]), reverse=True)

    rows = []
    stream = torch.cuda.Stream(device=a.dst)
    for bs in sizes:
        n = total // bs
        ts = []
        for r in range(a.repeat + 1):                        # 第 0 次预热
            torch.cuda.synchronize(a.src); torch.cuda.synchronize(a.dst)
            t0 = time.perf_counter()
            with torch.cuda.stream(stream):
                for i in range(n):
                    dst[i * bs:(i + 1) * bs].copy_(src[i * bs:(i + 1) * bs], non_blocking=True)
            stream.synchronize()
            torch.cuda.synchronize(a.src)
            if r:
                ts.append(time.perf_counter() - t0)
        med = statistics.median(ts)
        row = dict(block_bytes=bs, n_blocks=n, median_s=med, min_s=min(ts), max_s=max(ts),
                   gbps=total / med / 1e9)
        rows.append(row)
        print(f"block={bs / 1024:>10.0f} KiB  n={n:>7d}  median={med * 1e3:8.2f} ms  {row['gbps']:7.1f} GB/s  "
              f"(min {min(ts) * 1e3:.2f} / max {max(ts) * 1e3:.2f} ms)")
    # 校验最后一次拷贝的正确性
    ok = bool(torch.equal(src.cpu()[:1 << 20], dst.cpu()[:1 << 20]))
    print("拷贝内容校验(前 1 MiB):", "OK" if ok else "MISMATCH")
    if a.out:
        json.dump(dict(src=a.src, dst=a.dst, total_bytes=total, peer_access=can, rows=rows, verify=ok),
                  open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
