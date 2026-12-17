"""完整一层的 8 进程验证：MHA+TP attention → all-reduce → MoE+EP——首尾相接成一层。

══════════════════════════════════════════════════════════════
它模拟什么：生产部署 TP8+EP8 里【完整的一个 Transformer block】——
  第一段 attention（TP，mha_tp 的机制）：每卡只算自己 head 的 attention，
      part 累加 → all-reduce → 每卡拿到【全部 32 个 token 的完整输出】
      ——"入场券"：activation 全量复制、每卡一份（mha_tp 数据流的终点）
  第二段 MoE（EP，moe_ep 的机制）：从复制 activation 里按段认领（每卡 4 个
      token）→ router 本地 → 两次 all-to-all（dispatch/回收）→ 家卡 combine
      ——moe_ep 的入口恰好是第一段的产物：**交界天然干净**（context-parallel
      §4.2："o_proj + all-reduce 后已是完整复制，MoE 照旧"）
两个 check：① all-reduce 后的 attention vs 单卡全量（入场券逐位验证）
            ② 端到端（attention+MoE）vs 单卡全量
══════════════════════════════════════════════════════════════
教学偷懒（与兄弟脚本同款）：权重同 seed 全量持有（真实：TP 切列/行、EP 只存
自己 2 个专家）；省略 causal mask / rope / LayerNorm（不影响被验证的命题）。

本系列四条教训已预置（各在其位）：广播后重播种（★#4）｜ref 每卡都算（#3）｜
专家分工 range(rank,N,world) 不写死（#2'）｜T_loc 由 world 算出（#2'）。

运行：
    torchrun --nproc_per_node=8 layer_tp_ep_8rank.py
    MASTER_ADDR=127.0.0.1 MASTER_PORT=29693 RANK=0 WORLD_SIZE=1 python3 layer_tp_ep_8rank.py
"""
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)

    # —— 形状（教学缩小版；不写死 world——T_loc/heads/experts 全部由 world 推出）——
    T, D = 32, 32                  # 32 个 token / hidden 32
    H_attn = 8
    d_head = D // H_attn          # 4 维/head（8 head 拼接恰 = D）
    N, K, H_f = 16, 2, 64           # MoE：16 专家 / top-2 / 专家内部 64
    T_loc = T // world              # EP 段认领：world=8→4；world=1→32（全归它）
    C = T_loc * K                   # dispatch 每对容量上界：4 token × top-2 = 8 行
                                     # ★ 8×8 通信矩阵：all-to-all 的 64 个 (src→dst)
                                     #   对每一对的量都不同（本卡 4 token × top-2 中
                                     #   选中家在 dst 的专家的对数）——可能 0~8 行。
                                     #   行和恒为 8（4 token × top-2），但分布不均：
                                     #   同一 token 的两个专家可能都落在同一张 dst
                                     #   （→ a[src,dst]=8），也可能散到两张不同的卡。
                                     #   本教学版用定长 [C,D+2] + -1 padding 兜底
                                     #   （all-to-all 要求各卡发送形状一致）；
                                     #   生产版用"容量+丢 token"或"动态容量"两种路线。

    # 输入：rank 0 生成、广播（★#4 教训：广播后必须重播种，否则各卡权重不同）
    if rank == 0:
        x = torch.randn(T, D)
    else:
        x = torch.empty(T, D)
    dist.broadcast(x, src=0)
    torch.manual_seed(1)            # rank 0 生成 x 消耗了随机数流——重新对齐

    # 权重（同 seed 同值；真实系统：TP 切列/行、EP 只存自己 2 个专家的分片）
    W_QKV = torch.randn(D, 3 * H_attn * d_head) / D**0.5
    W_O = torch.randn(H_attn * d_head, D) / (H_attn * d_head)**0.5
    Wr = torch.randn(D, N) / D**0.5
    W1 = torch.randn(N, D, H_f) / D**0.5
    W2 = torch.randn(N, H_f, D) / H_f**0.5

    # ══════════ 第一段：attention（TP）——每卡只算自己 head ══════════
    my_heads = list(range(rank, H_attn, world))     # head 分工表（mha_tp 同款）
    part = torch.zeros(T, D)                          # 本卡的部分和（先乘后加）
    for h in my_heads:
        cols = lambda base: slice(base + h * d_head, base + (h + 1) * d_head)
        Wqkv_h = torch.cat([W_QKV[:, cols(0)], W_QKV[:, cols(H_attn * d_head)],
                            W_QKV[:, cols(2 * H_attn * d_head)]], dim=1)
        qkv_h = x @ Wqkv_h                            # [T, 3*d_head]
        q, k, v = (t.reshape(T, 1, d_head) for t in qkv_h.split(d_head, -1))
        att_h = ((q.reshape(T, d_head) @ k.reshape(T, d_head).T)
                 / d_head**0.5).softmax(-1) @ v.reshape(T, d_head)   # [T, 4] 卡内完整
        Wo_h = W_O[h * d_head:(h + 1) * d_head, :]
        part = part + att_h @ Wo_h                     # 本卡一票 [T, D]

    dist.all_reduce(part)     # ★ 入场券：all-reduce 后每卡有全部 32 token 的完整
                              #   attention 输出（8 份复制、逐位相同）——MoE 的输入

    # ══════════ 第二段：MoE（EP）——从复制 activation 里认领段 ══════════
    # ★ 数据权属："持有全量、只管一段"——这一层最核心的模式。
    #   part [32, 32] 全量在 8 卡逐位相同（all-reduce 白送），但没有任何一行代码
    #   替别人管 token——路由/打包/发件/收件/combine 全部只对本段的 4 个 token 做。
    #   其他 28 个 token 的 activation 在显存里躺着但无人碰。
    #   "持有"是免费的（all-reduce 副产品），"管"是分工的——两条分工表决定：
    #     token 表（按 rank 切段——管通信代理）+ 专家表（e % world——管计算归属）
    #   两表合起来：8 卡各管 4 个 token 的通信 + 2 个专家的计算，并起来 = 全局
    X_loc = part[rank * T_loc:(rank + 1) * T_loc]    # 从全量里切出本段 token（EP 的发件区）
    gate = torch.softmax(X_loc @ Wr, -1)              # router 本地零通信
    p, idx = gate.topk(K, -1)
    mask = torch.zeros_like(gate).scatter_(1, idx, p)

    # dispatch 打包：每行 (expert_id, tok_local, feats) → 医生所在卡（e % world）
    send = [torch.full((C, D + 2), -1.0) for _ in range(world)]
    cnt = [0] * world
    for t in range(T_loc):
        for k in range(K):
            e = int(idx[t, k])
            send[e % world][cnt[e % world], 0] = e
            send[e % world][cnt[e % world], 1] = t
            send[e % world][cnt[e % world], 2:] = X_loc[t]
            cnt[e % world] += 1
    recv = [torch.empty_like(send[0]) for _ in range(world)]
    # ★ all-to-all 是全组同步的集合通信——8 卡必须全部到齐才能一起走：
    #   任何一张卡没到，其余 7 张原地等待（busy-wait）。这不是 GPU 空转，
    #   是 NCCL 的等待原语。同步点本身不慢——慢的是"等最慢的那张卡到"：
    #   TP8 的 attention 出口大家算同样的活，等待窗口窄；
    #   DPA 各卡独立调度（有的长 prefill、有的短 decode），到了这里差很远——
    #   **通信把计算的不均放大了**（实测 ITL p99 7.7s 的机制现场）。
    dist.all_to_all(recv, send)                       # all-to-all #1（挂号单）

    back = [torch.full((C, D + 2), -1.0) for _ in range(world)]
    cur = [0] * world                                 # 写游标（防两专家互相覆盖）
    for j in range(world):
        rows = recv[j][recv[j][:, 0] >= 0]
        for e in range(rank, N, world):               # 本卡名下专家（不写死！）
            m = rows[rows[:, 0] == e]
            if len(m) == 0:
                continue
            out = F.silu(m[:, 2:] @ W1[e]) @ W2[e]    # 谁家专家谁看病
            sl = slice(cur[j], cur[j] + len(m))
            back[j][sl, 0] = e
            back[j][sl, 1] = m[:, 1]
            back[j][sl, 2:] = out
            cur[j] += len(m)
    recv2 = [torch.empty_like(back[0]) for _ in range(world)]
    dist.all_to_all(recv2, back)                      # all-to-all #2（回执）——同样全组同步

    # ══════════ 家卡 combine（前向五步第 ⑤ 步的分布式版）══════════
    # 概念与 moe_min.py ⑤ 完全相同（概率加权求和），但执行方式从"单卡全宽乘加"
    # 换成了"家卡逐行查表"——因为概率 mask 在家卡手里（从未寄出去），
    # 而诊断从 8 张卡寄回来。走完循环：y_loc[t] = p₁·o₁ + p₂·o₂
    y_loc = torch.zeros(T_loc, D)                     # 本卡 4 个 token 的最终输出
    for j in range(world):                            # 遍历 8 张来源卡
        rows = recv2[j][recv2[j][:, 0] >= 0]          # 去掉 -1 padding 的有效行
        for r in range(len(rows)):                     # 逐行：每行 = 一位专家的诊断
            e, t = int(rows[r, 0]), int(rows[r, 1])   # e=哪位专家；t=本卡第几号 token
            y_loc[t] += mask[t, e] * rows[r, 2:]      # ★信任度查本地 mask、乘诊断、累加
                                                       #  （概率不离开家卡——同一条原则
                                                       #   在 dispatch/回收/combine 三处兑现）

    # ══════════ 第三段：考官——纯验证脚手架，不参与任何计算 ══════════
    # 身份：模拟"一张虚拟大卡独立算全量"的标准答案——真实系统里没有这张卡
    # 三个要点：① torch.no_grad()（考官不进梯度图，旁路计算）
    #           ② 产出 ref_attn/ref_y 只被 check 读——后续无任何行用它们做输入
    #           ③ 每卡都算（不是只 rank 0——#3 教训：只让 rank 0 算，
    #              其余 7 卡拿零在对账；每卡都算则同 seed 同值逐位相同）
    # 对照：mha_tp/mla_tp 的考官同身份——考官独立作答、主路径不知道考官存在
    with torch.no_grad():
        # —— attention 全量（与第一段同机制、head 全开 8 个）——
        ref_attn = torch.zeros(T, D)
        qkv_all = x @ W_QKV                           # [32, 3×32] 全部 head 的 QKV
        q_full, k_full, v_full = qkv_all.split(H_attn * d_head, -1)  # 按 Q/K/V 三段切
        for h in range(H_attn):                       # 逐 head：不分工，全部自己算
            q = q_full[:, h * d_head:(h + 1) * d_head]   # 本 head 的 Q [32, 4]
            k = k_full[:, h * d_head:(h + 1) * d_head]   # 本 head 的 K
            v = v_full[:, h * d_head:(h + 1) * d_head]   # 本 head 的 V
            att = ((q @ k.T) / d_head**0.5).softmax(-1) @ v  # 本 head 完整 attention
            ref_attn += att @ W_O[h * d_head:(h + 1) * d_head, :]  # o_proj 行块 + 累加
        # —— MoE 全量（与第二段同机制、专家全开 16 个）——
        # ★ 输入是 ref_attn（不是 x！）——MoE 接的是 attention 的输出，
        #   这正是"完整一层"的含义：上一段的出口 = 下一段的入口
        gate_f = torch.softmax(ref_attn @ Wr, -1)      # router [32, 16]
        p_f, idx_f = gate_f.topk(K, -1)               # top-2 [32, 2]
        mask_f = torch.zeros_like(gate_f).scatter_(1, idx_f, p_f)  # 加权系数表
        ref_y = torch.zeros(T, D)                    # 全部 32 个 token 的 MoE 输出
        for e in range(N):                            # 逐专家：不分工，全部自己算
            sel = (idx_f == e).any(-1).nonzero().squeeze(-1)  # 选中本专家的 token
            if len(sel):                              # 0 个 → 不算（★稀疏不变）
                ref_y[sel] += F.silu(ref_attn[sel] @ W1[e]) @ W2[e] * mask_f[sel, e:e+1]
                #                          └─FFN──┘  └─FFN─┘   └─ 概率加权 ─┘

    # ══════════ 第四段：对账 ══════════
    err_attn = (part - ref_attn).abs().max()           # check 1：入场券逐位
    err_e2e = (y_loc - ref_y[rank * T_loc:(rank + 1) * T_loc]).abs().max()
    e = torch.tensor([err_attn, err_e2e])
    dist.all_reduce(e, op=dist.ReduceOp.MAX)
    if rank == 0:
        ok1, ok2 = e[0] < 1e-4, e[1] < 1e-4
        print(f"[check 1] attention all-reduce vs 单卡全量: max|Δ| = {e[0]:.3e}"
              f"  ({'入场券 ✓' if ok1 else '不等！'})", flush=True)
        print(f"[check 2] 端到端 TP(attn)+EP(MoE) vs 单卡全量: max|Δ| = {e[1]:.3e}"
              f"  ({'严格等价 ✓' if ok2 else '不等！'})", flush=True)
        print(f"[story] 完整一层的通信账：attention TP all-reduce ×1（入场券）"
              f"+ EP dispatch/回收 all-to-all ×2 = 每层 3 笔集合通信", flush=True)
        print(f"[story] 交界即交接：all-reduce 把 activation 复制给每卡，"
              f"EP 从这份复制里按段认领——TP 与 EP 之间不需要任何额外转换"
              f"（context-parallel §4.2：'MoE 的路由/all-to-all 照旧'）", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
