"""MLA + TP + DCP 的 8 进程验证——三部的收官：病理（mla_tp）的完整药方。

══════════════════════════════════════════════════════════════
它模拟什么：真实 vLLM DCP 的完整形态——
  外层 = mla_tp 的骨架（TP：head 切权重、o_proj 出口 head 切、all-reduce 收票）
  内层 = attention 换成 DCP（latent 按 token 轮转切 1/8、谁存谁算、
         各卡对【全部 head × 自己的 token 列】算 partial + LSE，归并拼回精确结果）
验证与"单卡全量 MLA"严格相等——改的只有 attention 内部，
这正是 context-parallel.md 4.2"只动 attention 层内部，其余照旧"的逐行版。
══════════════════════════════════════════════════════════════
维度与 mla_tp_8rank.py 完全相同（d_model=256、H=8、d_latent=128、d_nope=d_v=32）
——两文件可逐行对照。省略 rope 通道（同 mla_tp，聚焦 DCP 增量）。

与 mla_tp_8rank.py 的完整 diff（四处，全部在第二幕）：
  ① 新增  my_tokens 轮转表（head 分工表之外的第二张分工表）
  ② 替换  c_kv = x @ W_DKV（整份）→ c_s = x[:, my_tokens] @ W_DKV
          ★ 谁存谁算：只投影/只存自己名下 1/8 的 latent（全量从未在任何卡上存在）
  ③ 变化  Q：mla_tp 每卡只算自己 head 份 → 本文件每卡算【全部 head 的 Q】
          ——"Q 全员算"的准确含义：自己的 token 列要被【所有 head】打分，
          每卡必须有完整 Q——真实实现里这正是每层 AG Q 那笔通信的来源
  ④ 新增  attention 从"对整份 latent 直算"→"全部 head × 本地列的 partial + LSE 归并"
head 切分退到出口：o_proj 仍取自己 head 份（行切、先乘后加）——与 mla_tp 相同。
第一幕（考官）、第三幕（all-reduce 收票）与 mla_tp 一字不差。

★ 一个调试时真踩过的坑（为何 Q 必须全员算全部 head）：若每卡只算自己 head ×
  自己 token 列，all-gather 归并会把【不同 head】的部分和加到一起——垃圾。
  归并要求"同一 head 跨卡求和"，所以每卡必须全部 head × 自己的列。
  （教训：DCP 的分工网格是 head × token 的【外积】——head 在归并前不切、
   在 o_proj 才切；token 先切。）

══════════════════════════════════════════════════════════════
变量速查（★ 为本文件相对 mla_tp 新增/变化的量）
══════════════════════════════════════════════════════════════
  my_heads    head 分工表（只在 o_proj 出口用——mla_tp 里它在 attention 也用）
  my_tokens ★ token 分工表（t mod 8 == rank）——DCP 的第二张分工表
  c_s       ★ 本卡 1/8 latent [B,T/8,128]——谁存谁算的产物（mla_tp 是整份 c_kv）
  q_abs      全部 head 的 Q 吸收后 [B,T,H,128]——Q 全员算（★变化：mla_tp 是自己 head 份）
  score_s  ★ 全部 head × 本地 token 列 [B,H,T,T/8]（mla_tp 是 [B,T,T] 整份、单 head）
  m/lse_s  ★ 本地 max / 本地 LSE [B,H,T]——LSE 是 softmax 的分母取对数（mla-dcp.md §3）
  o_s      ★ 按本地分母归一的输出 [B,H,T,128]——分母不完整，单独看是错的
  L/alpha  ★ 全局 LSE（"LSE 的 LSE"：max_i L_i + log Σ e^{L_i−max}）与 α_i = l_i/Σl_k
  merged   ★ Σ α_i·o_i [B,H,T,128]——归并产物（同一 head 跨卡求和的结果）
  o_all_h   merged 上投影 V → [B,H,T,32]——全部 head 的完整 attention 输出
  part       本卡的一票：自己 head 份的 o_all_h × Wo_h 累加 → all-reduce

运行：
    torchrun --nproc_per_node=8 mla_dcp_tp_8rank.py
    MASTER_ADDR=127.0.0.1 MASTER_PORT=29695 RANK=0 WORLD_SIZE=1 python3 mla_dcp_tp_8rank.py
"""
import os

import torch
import torch.distributed as dist


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)

    # —— 形状参数（与 mla_tp_8rank.py 完全相同，便于逐行对照）——
    B, T, d_model = 1, 256, 256
    H, d_latent, d_nope, d_v = 8, 128, 32, 32

    # 输入：rank 0 生成、广播（同 mla_tp）
    if rank == 0:
        x = torch.randn(B, T, d_model)
    else:
        x = torch.empty(B, T, d_model)
    dist.broadcast(x, src=0)
    torch.manual_seed(1)

    # 权重（与 mla_tp 完全相同的清单与切法：下行复制、上行切）
    W_Q = torch.randn(d_model, H * d_nope) / d_model**0.5
    W_DKV = torch.randn(d_model, d_latent) / d_model**0.5
    W_UK = torch.randn(d_latent, H * d_nope) / d_latent**0.5
    W_UV = torch.randn(d_latent, H * d_v) / d_latent**0.5
    W_O = torch.randn(H * d_v, d_model) / (H * d_v)**0.5

    # ══════════ 第一幕：考官——单卡全量 MLA（与 mla_tp 的考官一字不差）══════════
    # 双重职责：check 1 验证"吸收"等价（朴素恢复 K/V vs 吸收路径，mla.md §4.2）；
    #           o_ref 作为 check 2 的标准答案（单卡全量）
    if rank == 0:
        c_kv = x @ W_DKV
        q = (x @ W_Q).view(B, T, H, d_nope)
        # 吸收路径（推理真实走的）：Q 吸收 W_UK，直接对 latent 打分
        q_abs = torch.einsum("bthd,lhd->bthl", q, W_UK.view(d_latent, H, d_nope))
        score = torch.einsum("bthl,bsl->bhts", q_abs, c_kv)
        p = score.softmax(-1)
        o = torch.einsum("bhts,bsl->bthl", p, c_kv)
        o = torch.einsum("bthl,lhd->bthd", o, W_UV.view(d_latent, H, d_v))
        ref = o.reshape(B, T, H * d_v) @ W_O
        # 朴素路径（仅本检查用）：真把 K/V 恢复出来，head 空间打分
        k_nope = (c_kv @ W_UK).view(B, T, H, d_nope)
        v = (c_kv @ W_UV).view(B, T, H, d_v)
        s_naive = torch.einsum("bthd,bshd->bhts", q, k_nope)
        p2 = s_naive.softmax(-1)
        o_naive = torch.einsum("bhts,bshd->bhtd", p2, v)   # [B,H,T,d_v]
        # 布局注意：o_naive 是 head 在前 [B,H,T,d]，o 是 token 在前 [B,T,H,d]——
        # transpose 对齐后再比（reshape 会把 H/T 两维打乱）
        err1 = (o_naive.transpose(1, 2) - o).abs().max().item()
        print(f"[check 1] 权重吸收 vs 朴素恢复 K/V: max|Δ| = {err1:.3e}"
              f"  ({'等价 ✓' if err1 < 1e-3 else '不等！'})", flush=True)

    # ══════════ 第二幕：分活——TP 外层同 mla_tp，attention 内部是 DCP 增量 ══════════
    my_heads = list(range(rank, H, world))                  # head 分工表（只在出口用）
    my_tokens = torch.arange(rank, T, world)                # ★ token 分工表
    # ★ 谁存谁算：只对本卡名下的 token 投影 latent、只存这份——
    #   全量 latent 不存在于任何卡（mla_tp 里这行是 c_kv = x @ W_DKV 整份）
    c_s = x[:, my_tokens] @ W_DKV                           # [B, T/8, 128]

    # ③ Q 全员算【全部 head】：自己的 token 列要被所有 head 打分——每卡必须有完整 Q
    #   （真实实现：各卡先算自己 hidden 份，all-gather 拼完整——AG Q 那笔通信的来源；
    #    教学简化：直接全量投影，同 seed 各卡同值）
    q = (x @ W_Q).view(B, T, H, d_nope)
    q_abs = torch.einsum("bthd,lhd->bthl", q, W_UK.view(d_latent, H, d_nope))  # [B,T,H,128]

    # ④ attention（DCP）：全部 head × 自己的 token 列——partial + 本地 LSE
    score_s = torch.einsum("bthl,bsl->bhts", q_abs, c_s)     # [B,H,T,T/8] 分母被切散
    m = score_s.max(-1, keepdim=True).values                 # 本地 max [B,H,T,1]
    lse_s = (m + (score_s - m).exp().sum(-1, keepdim=True).log()).squeeze(-1)  # [B,H,T]
    # 尺度配对（两课之一）：分子 e^{s−m}，除数 exp(L_i−m)——不是 exp(L_i)
    o_s = torch.einsum("bhts,bsl->bhtl", (score_s - m).exp(), c_s) \
        / (lse_s - m.squeeze(-1)).exp().unsqueeze(-1)        # [B,H,T,128] 本地归一

    # ★ 归并：all-gather 交换 {o_i, L_i}（同一 head 跨卡求和——Q 全员算保证了这一点）
    o_all = [torch.empty_like(o_s) for _ in range(world)]
    l_all = [torch.empty_like(lse_s) for _ in range(world)]
    dist.all_gather(o_all, o_s.contiguous())
    dist.all_gather(l_all, lse_s.contiguous())
    l_stack = torch.stack(l_all)
    l_max = l_stack.max(0).values
    L = l_max + (l_stack - l_max).exp().sum(0).log()         # LSE 的 LSE（两课之二）
    alpha = (l_stack - L).exp()                              # α_i = 本地分母/全局分母
    merged = (torch.stack(o_all) * alpha[..., None]).sum(0)   # Σ α_i·o_i [B,H,T,128]

    # 出口：W_UV 上投影 → 全部 head 的完整输出 → 自己 head 份过 Wo_h（行切、先乘后加）
    o_all_h = torch.einsum("bhtl,lhd->bhtd", merged, W_UV.view(d_latent, H, d_v))  # [B,H,T,32]
    part = torch.zeros(B, T, d_model)
    for h in my_heads:
        Wo_h = W_O[h * d_v:(h + 1) * d_v, :]
        part = part + o_all_h[:, h] @ Wo_h                   # 加进本卡的一票

    # ══════════ 第三幕：收票（与 mha_tp/mla_tp 一字不差）══════════
    dist.all_reduce(part)

    # ══════════ 第四幕：对账 ══════════
    if rank == 0:
        err = (part - ref).abs().max().item()
        kb = 4 / 1024
        shard_kb = c_s.numel() * kb
        print(f"[check 2] TP8+DCP（token 分片+LSE 归并）vs 单卡全量: max|Δ| = {err:.3e}"
              f"  ({'严格等价 ✓' if err < 1e-3 else '不等！'})", flush=True)
        print(f"[cache] 本卡 latent = {shard_kb:.0f} KB（自己名下 {len(my_tokens)}/{T} token）；"
              f"8 卡合计 {shard_kb * 8:.0f} KB = 1 份、零复制"
              f"（mla_tp 病理版 = 每卡 {shard_kb * 8:.0f} KB、合计 8 份）", flush=True)
        print(f"[comm] 每层三笔：Q 拼装（真实=AG Q）+ all-gather 归并 ×2（货+分母摘要）"
              f"+ all-reduce 收票——对应真实 ag_rs 后端的 AG Q/AG LSE/RS 输出", flush=True)
        print(f"[diff] 与 mla_tp 的全部差异在第二幕：①token 轮转表 ②c_s 谁存谁算 "
              f"③Q 全员算全部 head（AG Q 的来源）④partial+归并取代整份直算——"
              f"第一/三幕一字不差", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
