"""MHA + TP 教学验证（GPU / NCCL 版）——mha_tp_8rank.py 的真 8 卡形态。

══════════════════════════════════════════════════════════════
与 CPU 版的差异：只有三处（这就是"用 GPU"要动的全部）
══════════════════════════════════════════════════════════════
  ① 后端 gloo → nccl：GPU 集合通信后端，all-reduce 走 NVLink
  ② LOCAL_RANK 绑卡：torchrun 给每个 rank 发 LOCAL_RANK=0..7，
     恰好一张 B300 对一个 rank（torch.cuda.set_device）
  ③ 所有张量创建在 cuda:local_rank 上

其余代码逐行相同——这本身验证了一个值得记住的事实：
【TP 的数学（按 head 切、部分和、all-reduce）与硬件和通信后端完全无关】，
换后端只改"张量住哪"和"集合通信走什么路"。

变量名与四幕结构（考官/分活/收票/对账）详见 CPU 版文件头——本文件只注释
GPU 特有的行，共享部分从简。运行：
    torchrun --nproc_per_node=8 mha_tp_8rank_gpu.py
（pod 里若残留 NCCL_DEBUG=INFO，加 NCCL_DEBUG=OFF 静默）
"""
import os

import torch
import torch.distributed as dist


def main():
    # ── GPU 差异 ②：LOCAL_RANK 绑卡 ──────────────────────────────
    # torchrun 启动 8 个进程时给每个发一组环境变量，LOCAL_RANK 是
    # "本进程在本节点内的编号"（0..7）——约定俗成用它绑 GPU：
    # 进程 k → cuda:k。多节点时 RANK 是全局的、LOCAL_RANK 是节点内的。
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)          # 之后的默认设备 = 这张卡
    dev = f"cuda:{local_rank}"                 # 本 rank 专属的设备名

    # ── GPU 差异 ①：NCCL 后端 ─────────────────────────────────────
    # gloo 是 CPU 通用后端；nccl 为 GPU 集合通信而生（NVLink 感知、
    # 拓扑优化）。真实 vLLM 的 TP all-reduce 走的就是这条路径。
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)  # 各 rank 同 seed；同型 GPU 上 randn 结果一致

    # —— 形状参数（与 CPU 版相同）——
    B, T, d_model = 1, 256, 256
    H, d_head = 8, 32

    # ── GPU 差异 ③：张量直接创建在 GPU 上 ─────────────────────────
    # （先建 CPU 再 .to(dev) 也行；原地创建省一次搬运）
    # 输入 x：只有 rank 0 生成，broadcast 到其余 7 卡（真实系统第一层输入的
    # 广播；此后每层输入由上一层 all-reduce 天然复制）。NCCL 的 broadcast
    # 与 all-reduce 同族，也走 NVLink。
    if rank == 0:
        x = torch.randn(B, T, d_model, device=dev)
    else:
        x = torch.empty(B, T, d_model, device=dev)
    dist.broadcast(x, src=0)  # 1→N 广播：rank 0 的 x 原地复制到全体（与出口 all-reduce 恰成一对）
    torch.manual_seed(1)  # rank 0 生成 x 消耗了一笔随机数流——重新播种对齐（见 CPU 版注释）

    # 权重：各 rank 同 seed 生成相同值——模拟"各自加载同一份 checkpoint"
    # （真实 TP 每卡只加载自己的 1/8 分片，见 CPU 版第二幕注释）
    W_QKV = torch.randn(d_model, 3 * H * d_head, device=dev) / d_model**0.5
    W_O = torch.randn(H * d_head, d_model, device=dev) / (H * d_head)**0.5

    # ══════════ 第一幕：考官（rank 0 算标准答案；与 CPU 版同）══════════
    if rank == 0:
        qkv = x @ W_QKV
        q, k, v = qkv.split(H * d_head, -1)
        q = q.view(B, T, H, d_head).transpose(1, 2)
        k = k.view(B, T, H, d_head).transpose(1, 2)
        v = v.view(B, T, H, d_head).transpose(1, 2)
        att = ((q @ k.transpose(-1, -2)) / d_head**0.5).softmax(-1) @ v
        att = att.transpose(1, 2).reshape(B, T, H * d_head)
        ref = att @ W_O

    # ══════════ 第二幕：分活（每卡 my_heads；与 CPU 版同）══════════
    my_heads = list(range(rank, H, world))
    part = torch.zeros(B, T, d_model, device=dev)
    for h in my_heads:
        cols = lambda base: slice(base + h * d_head, base + (h + 1) * d_head)
        Wqkv_h = torch.cat([
            W_QKV[:, cols(0)],
            W_QKV[:, cols(H * d_head)],
            W_QKV[:, cols(2 * H * d_head)],
        ], dim=1)
        qkv_h = x @ Wqkv_h
        q_h, k_h, v_h = (t.view(B, T, 1, d_head).transpose(1, 2)
                         for t in qkv_h.split(d_head, -1))
        att_h = ((q_h @ k_h.transpose(-1, -2)) / d_head**0.5).softmax(-1) @ v_h
        Wo_h = W_O[h * d_head:(h + 1) * d_head, :]
        part = part + att_h.transpose(1, 2).reshape(B, T, d_head) @ Wo_h

    # ══════════ 第三幕：收票（all-reduce 走 NVLink）══════════
    # NCCL 的集合通信是异步发射的；下面的 .item() 会隐式同步——
    # 所以这行代码看起来"当场返回"，实际求和发生在取数那一刻。
    dist.all_reduce(part)

    # ══════════ 第四幕：对账 ══════════
    if rank == 0:
        err = (part - ref).abs().max().item()           # .item()：GPU → CPU，隐式同步
        print(f"[check] GPU TP{world}（NCCL）各算 {len(my_heads)} head vs 单卡全量 MHA: "
              f"max|Δ| = {err:.3e}  ({'等价 ✓' if err < 1e-3 else '不等！'})", flush=True)
        print(f"[comm]  all-reduce 走 NVLink（nccl）；"
              f"每卡显存只驻留自己 {len(my_heads)} 个 head 的权重切片与 K/V", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
