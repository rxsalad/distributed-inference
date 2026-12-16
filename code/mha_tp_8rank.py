"""MHA + TP 教学验证：把"按 head 分活给 8 张卡"和"一张卡全算"各跑一遍，证明分毫不差。

══════════════════════════════════════════════════════════════
这份代码在模拟什么
══════════════════════════════════════════════════════════════
一个 MHA 层的【一次 forward】，用两种方式各算一遍：

  参考段（只有 rank 0 执行）——"一张虚拟大卡"独立算全量：
      x → 全量 W_QKV 投影出 8 个 head 的 Q/K/V → 8 head 各自 attention
      → 拼接 × W_O → ref（标准答案）

  TP 段（所有 rank 都执行）——"8 张卡分着干"：
      卡 k 只拿 head k 的权重列块 → 只算 head k 的 attention
      → 乘 W_O 的第 k 行块 → part（部分和）
      → all-reduce 把 8 个部分和加起来 → 必须 == ref

它验证的命题：TP 的数学（按 head 切、部分和、all-reduce 归约）与单卡全算严格等价。
它演示的三件事：
  ① head 维同时切了权重、算力、KV cache（MHA+TP 的"免费午餐"，零复制）
  ② head 之间天然独立——softmax 从不跨 head，这是能切的前提
  ③ 唯一的跨卡通信是把"部分和"加起来（传 activation，cache 从不移动）

它【不】模拟：多层堆叠、跨步的 KV cache 积累、token 生成——就是一层的一次实验。

══════════════════════════════════════════════════════════════
运行与调试
══════════════════════════════════════════════════════════════
  8 卡形态（CPU/gloo）：  torchrun --nproc_per_node=8 mha_tp_8rank.py
  GPU/NCCL 版：          mha_tp_8rank_gpu.py
  单进程调试（无需 torchrun——init_process_group 直接读环境变量，
  world=1 时本"卡"包揽 8 个 head、all-reduce 退化为 no-op，数学路径不变）：
      MASTER_ADDR=127.0.0.1 MASTER_PORT=29699 RANK=0 WORLD_SIZE=1 python3 mha_tp_8rank.py
  调试 8 卡中的 rank0：代码里加 `if rank == 0: breakpoint()`，
  其余 7 卡会停在集合通信处等它（kubectcl exec -it 交互执行）。

══════════════════════════════════════════════════════════════
变量名速查
══════════════════════════════════════════════════════════════
  B, T      batch 数、序列长度（token 数）
  d_model   hidden 维（教学里 =256 = H×d_head，是设计惯例不是数学要求；V3 已打破）
  H         head 总数（8）；d_head 每 head 维度（32）
  x         输入 hidden [B, T, d_model]——一整个 batch 的 token 向量
  W_QKV     QKV 三矩阵横拼：[d_model, 3 段]（Q 全部 | K 全部 | V 全部，每段 H·d_head 列）
  W_O       输出投影：head 意见的"混合器"（拼接只是摆位、零参数，混合全靠它）
  rank/world 本卡编号 / 卡数；my_heads 本卡分到的 head（分工表）
  ref       参考答案：单卡全量 MHA 的完整输出 [B, T, d_model]
  part      本卡的"部分和"：本卡各 head 的 attention 输出【先乘各自 W_O 行块】再累加
  att_h     单个 head 的 attention 输出（head 空间，32 维——"意见"）
"""
import os

import torch
import torch.distributed as dist


def main():
    dist.init_process_group("gloo")                    # CPU 集合通信后端（GPU 版用 nccl）
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)  # 各 rank 生成相同权重（同 seed 同型硬件结果一致）

    # —— 形状参数（教学缩小版）——
    B, T, d_model = 1, 256, 256
    H, d_head = 8, 32

    # 输入 x：只有 rank 0 生成（模拟"数据从外部进来"——tokenizer 的 embedding），
    # broadcast 送到其余 7 卡——真实系统第一层的 x 正是这样广播的；
    # 此后每层的输入由上一层的 all-reduce 天然复制，不再需要广播（见 code.md 数据流）。
    if rank == 0:
        x = torch.randn(B, T, d_model)
    else:
        x = torch.empty(B, T, d_model)            # 先占位，内容由 broadcast 填入
    dist.broadcast(x, src=0)  # 1→N 广播：rank 0 的 x 原地复制到全体（与出口的 all-reduce N 融合→N 恰成一对）
    # 细节：rank 0 生成 x 消耗了一笔随机数流、其他 rank 没有——两边的流从此错位，
    # 后续 randn 不会再相同。重新播种对齐（模拟"8 卡加载同一份 checkpoint"）
    torch.manual_seed(1)

    # 权重：各 rank 同 seed 生成相同值——模拟"各自加载同一份 checkpoint"。
    # （偷懒之处：真实 TP 每卡只加载自己的 1/8 分片，见第二幕 Wqkv_h 的注释）
    W_QKV = torch.randn(d_model, 3 * H * d_head) / d_model**0.5  # 初始化除 √fan_in：方差守恒
    W_O = torch.randn(H * d_head, d_model) / (H * d_head)**0.5

    # ══════════ 第一幕：考官——单卡全量 MHA（rank 0 算标准答案）══════════
    # 真实 TP 系统里不存在这段；它是验证脚手架——没有它，part 无从对账。
    # 写法是"教科书 MHA"：8 个 head 摆进 batch 维一起算，没有任何切片。
    if rank == 0:
        qkv = x @ W_QKV                       # 一次 GEMM 出全部 head 的 Q/K/V
        q, k, v = qkv.split(H * d_head, -1)    # 按 Q/K/V 三段切开（零拷贝视图）
        q = q.view(B, T, H, d_head).transpose(1, 2)   # [B, H, T, d_head] head 摆进 batch 维
        k = k.view(B, T, H, d_head).transpose(1, 2)
        v = v.view(B, T, H, d_head).transpose(1, 2)
        # attention 核心一行，实为三步：
        # ① q @ kᵀ：打分/对齐 → score [B,H,T,T]（O(T²) 的全部所在；decode 时退化为 1 行）
        # ② / √d_head：防分数随维度增长导致 softmax 饱和（与初始化的 √ 是两回事）
        # ③ softmax(-1)：按行归一成权重（总和 1）——行独立正是行切可分的支点
        # ④ @ v：按权重混合 v → [B, H, T, d]
        att = ((q @ k.transpose(-1, -2)) / d_head**0.5).softmax(-1) @ v
        att = att.transpose(1, 2).reshape(B, T, H * d_head)  # 拼接：8 head 首尾相接（免费摆位）
        ref = att @ W_O                       # 混合 → 完整输出 [B, T, d_model]

    # ══════════ 第二幕：分活——每卡只干 my_heads 里的 head ══════════
    # 分工表：H 个 head 按 rank 交错分（rank, rank+world, ...），每卡 H/world 个。
    # head 之间完全等价（softmax 不跨 head、W_O 求和可任意分组），怎么分都行；
    # 真实系统常按连续段分（权重文件布局友好），数学无区别。
    # 这张表是所有切分的源头：选了哪个 head，就切哪块权重、算哪份 attention、
    # 存哪份 cache——"MHA+TP 零复制"的分工就发生在这里。
    my_heads = list(range(rank, H, world))

    # part 的两个阶段：① 循环内填入本卡贡献（每 head 先乘 W_O 行块再累加——
    # 必须先乘后加，W_O 行块每 head 不同，8 个 32 维向量无法先加再乘，
    # "concat·W_O == Σ a_h·W_O^(h)"恒等式规定的顺序）；
    # ② all-reduce 时被原地替换为全卡之和。zeros：求和的单位元。
    part = torch.zeros(B, T, d_model)

    for h in my_heads:
        # 列切：输出第 j 列只由权重第 j 列决定，"要 head h 的输出" == "要它的列块"。
        # cols(段起点) = 段起点 + head h 的 32 列（Q 段 0 起、K 段 256 起、V 段 512 起）
        cols = lambda base: slice(base + h * d_head, base + (h + 1) * d_head)
        # 抽出本 head 专属的 Q/K/V 三个列块拼成 [d_model, 96]（全量 768 的 1/8）。
        # ★ 教学偷懒 vs 真实系统：本脚本每 rank 持全量、每次 forward 现切；
        #   真实 TP 在启动加载时就分片落盘（每卡只存 1/8，显存同省）——
        #   本行对应的是真实系统的启动期权重加载。
        Wqkv_h = torch.cat([
            W_QKV[:, cols(0)],
            W_QKV[:, cols(H * d_head)],
            W_QKV[:, cols(2 * H * d_head)],
        ], dim=1)
        qkv_h = x @ Wqkv_h                   # 只算自己 head 的 QKV [B, T, 3*d_head]
        q_h, k_h, v_h = (t.view(B, T, 1, d_head).transpose(1, 2)   # head 维=1，同构于 [B,H,T,d]
                         for t in qkv_h.split(d_head, -1))

        # ★ cache 视角：本卡只需持久化 k_h / v_h——自己 head 的份，8 卡合计
        # 恰好 1 份全量、零复制。attention 三步同上，只是 head 维=1、卡内完整——
        # softmax 从不跨 head，这正是能按 head 切给 8 张卡的数学前提。
        att_h = ((q_h @ k_h.transpose(-1, -2)) / d_head**0.5).softmax(-1) @ v_h

        # 行切，与上面 QKV 列切配对：本卡的 att_h 只有 32 维，乘它变回 d_model 宽，
        # attention 整段留在卡内。两头各切一半、中间不动——TP 的全部秘密。
        Wo_h = W_O[h * d_head:(h + 1) * d_head, :]
        part = part + att_h.transpose(1, 2).reshape(B, T, d_head) @ Wo_h  # 加进"本卡的一票"

    # ══════════ 第三幕：收票——唯一的跨卡通信 ══════════
    # all-reduce 原地执行后【每张卡】的 part 都等于全体之和——activation 从此
    # 变成 8 份复制。这份复制是故意的：下一层每卡都要拿【全量 hidden】做自己的
    # QKV 投影，"人人有完整的层输出"是下一层"人人可开工"的入场券。
    # 一张卡上三种数据的驻留形态：
    #   权重切片（分片，1/8）| KV cache（分片，零复制）| 层输出（8 份复制）
    # world=1 时这里退化为 no-op——"什么都没发生"本身就是个学习点。
    dist.all_reduce(part)

    # ══════════ 第四幕：对账 ══════════
    if rank == 0:
        err = (part - ref).abs().max().item()
        per_card_cache = d_head * 2 * T * 4 / 1024
        full_cache = H * d_head * 2 * T * 4 / 1024
        print(f"[check] TP{world} 各算 {len(my_heads)} head + all-reduce vs 单卡全量 MHA: "
              f"max|Δ| = {err:.3e}  ({'等价 ✓' if err < 1e-3 else '不等！'})", flush=True)
        print(f"[cache] 每卡持久化 {per_card_cache:.0f} KB（自己 head 的 K/V）；"
              f"8 卡合计 = {per_card_cache * 8:.0f} KB = 1 份全量（{full_cache:.0f} KB），"
              f"零复制——head 维把 cache 也切了", flush=True)
        print(f"[comm]  唯一通信 = 输出的 all-reduce（activation "
              f"{part.numel() * 4 / 1024:.0f} KB），cache 从不移动", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
