"""MLA + TP8 教学验证——"免费午餐没了"的病理切片。

══════════════════════════════════════════════════════════════
它模拟什么：MLA 的 Q 侧照旧按 head 切给 8 卡（权重/算力 ÷8 正常），
但 KV latent 没有 head 维可切——【每卡被迫持整份拷贝】，
8 卡 cache 总量 = 8 份（对照 mha_tp_8rank.py 的 1 份零复制）。
这正是 mla.md §5.2 谱系表的最后一行、也是 DCP 被发明的动机。
══════════════════════════════════════════════════════════════
结构与 mha_tp_8rank.py 完全同构（考官/分活/收票/对账，通用范式见 code.md），
attention 用"权重吸收"形态（W_UK 吸进 Q、直接对 latent 打分，见 mla.md §4.2）。

简化说明：省略 RoPE 通道（它同样被 8 卡复制，省略不改变"cache 不可切"的论点）；
Q 侧的 latent 压缩也省略（不影响 TP 切分行为）。

运行：
    torchrun --nproc_per_node=8 mla_tp_8rank.py
    MASTER_ADDR=127.0.0.1 MASTER_PORT=29697 RANK=0 WORLD_SIZE=1 python3 mla_tp_8rank.py

══════════════════════════════════════════════════════════════
变量名速查（维度为教学值；V3 真实维度见文末一行）
══════════════════════════════════════════════════════════════
  d_model   hidden 维度（256）——x 的宽度，与 cache 大小无直接关系
  H         head 总数（8）
  d_latent  KV 联合压缩后的宽度（128）：c_kv 一个向量【同时承载 K 和 V
            两个视图】（W_UK/W_UV 从中各取所需），无 head 维——切不动的根源
  d_nope    单 head 的 query 宽度（32）："内容"部分，无位置编码
            （nope = no position encoding；位置相关的 rope 通道本脚本省略）
  d_v       单 head 的 value 输出宽度（32）
  x         输入 hidden [B, T, d_model]
  c_kv      ★ latent cache [B, T, d_latent]——每 token 一份、全体 head 共享、
            K+V 压在一起；本脚本中【每卡持整份拷贝】（病灶）
  W_DKV     下投影：hidden → latent（"压"）
  W_UK/W_UV 上投影：latent → 各 head 的 K / V（"恢复"；推理时被吸收，见下）
  W_Q/W_O   Q 投影（列可按 head 切）/ 输出投影（行可按 head 切）——同 MHA 版
  q_abs     Q 吸收 W_UK 后的形态 [.., d_latent]——与 c_kv 同宽，直接对 latent 打分
  o_lat     attention 结果落在 latent 空间 [B, T, d_latent]，再经 W_UV 落回 head 维
  ref/part  同 MHA 版：考官的标准答案 / 本卡的部分和

看形状识位置（调试时）：256=hidden 空间；128=latent 空间（MLA 特有）；32=单 head 空间。
（V3 真实维度与压缩比见 mla.md §3，本文件一律用教学值。）

三个脚本的对照（同一 cache 的三种待遇）：
  mha_tp_8rank.py    k_h/v_h  按 head 切（每卡 1/8）→ 8 卡合计 1 份   ← 免费午餐
  mla_tp_8rank.py    c_kv     不切（每卡整份）   → 8 卡合计 8 份   ← 本脚本：病理
  mla_dcp_tp_8rank.py c_s      按 token 切（每卡 1/8）→ 8 卡合计 1 份 ← 药方（DCP）

══════════════════════════════════════════════════════════════
MLA vs MHA（都在 TP8 下）的逐项对照——排除所有嫌疑后，病只剩一项
══════════════════════════════════════════════════════════════
  输入/输出：不变（x 进、hidden 出）
  每层通信：不变——两者都恰好 1 次 all-reduce；MLA 没省也没加
            （"冗余计算换零通信"省的是【假想广播方案】的通信，不是 MHA 的
             ——MHA 本来就不为 K/V 花通信，各卡就地算自己 head 的份）
  每卡算力：近似不变——KV 方向投影量 2×（MHA 自己 head 的 K+V=64 维 vs
            MLA 整份 latent=128 维），但都是小投影，相对 attention 的
            T×T 打分是零头；"算 8 遍"是并行发生的同一份小 GEMM，
            浪费 7 份微小算力，不占显存不增延迟
  attention 车间：搬进 latent 空间（吸收，进出各一次变换）——等价不变
  cache：从"每卡 head 份、合计一份"变成"每卡整份、合计八份" ★ 唯一的病

  排除了"通信变差"与"算力浪费"两个嫌疑之后，问题清单上只剩 KV 复制——
  这就是为什么对症的两个方案都动得极少：DCP 只改"谁存哪段 KV"，
  DPA 只改"谁服务哪些请求"，别的全不碰。
"""
import os

import torch
import torch.distributed as dist


def main():
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)

    # —— 形状参数（教学缩小版；真实模型的维度见 mla.md §3）——
    B, T, d_model = 1, 256, 256
    H, d_latent, d_nope, d_v = 8, 128, 32, 32

    # 输入：只有 rank 0 生成，广播到全体（与 mha_tp_8rank.py 同）
    if rank == 0:
        x = torch.randn(B, T, d_model)
    else:
        x = torch.empty(B, T, d_model)
    dist.broadcast(x, src=0)
    torch.manual_seed(1)  # rank 0 生成 x 消耗了一笔随机数流——重新播种对齐

    # 权重清单与 TP 分片规则——判断标准只有一条：权重的一侧维度是否【按 head 组织】。
    #   W_Q    hidden → 各 head 的 Q       输出按 head → 列切（每卡自己 head 的 1/8）
    #   W_UK   latent → 各 head 的 K        输出按 head → 列切（1/8）★上投影也照切！
    #   W_UV   latent → 各 head 的 V        输出按 head → 列切（1/8）
    #   W_O    各 head 拼接 → hidden        输入按 head → 行切（1/8）
    #   W_DKV  hidden → latent             输出是 latent 维（无 head）→ 整份复制
    # 一句话规律：**下行复制、上行切**——"压下去"的投影（W_DKV/W_DQ/W_KR）复制
    # （小，复制便宜），"升上来"的投影（W_UK/W_UV/W_UQ/W_O）按 head 切。
    # 真实系统在启动加载时就按此分片（每卡只读自己 head 的块，显存同省）；
    # 本教学脚本偷懒：每 rank 持全量、每次 forward 现切（见循环里的 cols/Wo_h）。
    # 权重侧的"免费午餐"在 MLA 下几乎完好（四个大头全切），坏的真的只有 cache 一格。
    W_Q = torch.randn(d_model, H * d_nope) / d_model**0.5   # 列切 ✓
    W_DKV = torch.randn(d_model, d_latent) / d_model**0.5   # 复制（唯一整份的权重）
    W_UK = torch.randn(d_latent, H * d_nope) / d_latent**0.5  # 列切 ✓
    W_UV = torch.randn(d_latent, H * d_v) / d_latent**0.5     # 列切 ✓
    W_O = torch.randn(H * d_v, d_model) / (H * d_v)**0.5      # 行切 ✓

    # ══════════ 第一幕：考官——单卡全量 MLA（吸收形态）══════════
    # 吸收链：Q 不与恢复出的 K 打分，而是把 W_UK 并进 Q（q_abs 与 c_kv 同宽，
    # 直接点积）——K 从未 materialize。输出同理先落 latent 空间再上投影。
    if rank == 0:
        c_kv = x @ W_DKV                                   # latent [B,T,128]（全量一份，无 head 维）
        q = (x @ W_Q).view(B, T, H, d_nope)                # 全部 head 的 Q [B,T,8,32]
        q_abs = torch.einsum("bthd,lhd->bthl", q, W_UK.view(d_latent, H, d_nope))  # [B,T,8,128] 吸收 W_UK
        score = torch.einsum("bthl,bsl->bhts", q_abs, c_kv)  # [B,8,256,256] 对 latent 直接打分
        p = score.softmax(-1)                              # 按行归一（行独立，同 MHA）
        o = torch.einsum("bhts,bsl->bthl", p, c_kv)        # latent 空间加权求和 [B,T,8,128]
        o = torch.einsum("bthl,lhd->bthd", o, W_UV.view(d_latent, H, d_v))  # 上投影 V → [B,T,8,32]
        ref = o.reshape(B, T, H * d_v) @ W_O              # 拼接 × W_O → [B,T,256] 完整输出

    # ══════════ 第二幕：分活——Q 按 head 切；latent 【复制】不切 ══════════
    my_heads = list(range(rank, H, world))
    part = torch.zeros(B, T, d_model)

    # ★ 病灶：latent 没有 head 维，【每卡都持整份拷贝】。
    # 本行为什么是"8 卡各自冗余计算同一份"而不是"1 卡算好再 broadcast"？
    #   账在"recompute vs communicate"——能便宜重算的数据，不值得通信：
    #   ① W_DKV 是全模型最小的投影之一（真身 7168×512，比主力投影小一个数量级），
    #      冗余 7 份是总算力的零头；且 8 份 GEMM【并行】跑完——
    #   ② 广播省了计算却引入同步点：7 卡停下等 1 卡算完再分发，并行变串行。
    #   同一原则的三张面孔：activation 重计算（§2 的"~30% 开销"）、DCP 的
    #   "KV 谁存谁算"——计算并行又便宜、通信串行又贵，宁可重复劳动，不要排队传话。
    # 注意：冗余的是【计算】，浪费的根源是【存储】——算 8 遍不占显存（算完即弃），
    # 占显存的是落进 cache 的 8 份拷贝。对照 mha_tp_8rank.py：那里 k_h/v_h 只有
    # 自己 head 的 1/8、8 卡合计一份——本卡独占变全员复制，坏的是这一格。
    c_kv = x @ W_DKV          # 本卡的整份 latent（8 卡同值各算各存一份）
    # 记账行（不参与计算，只喂第四幕的 [cache] 打印）：
    #   元素个数 32,768（[1,256,128]）× 4 字节（fp32）÷ 1024 = 128 KB = 本卡 cache 尺寸。
    #   口径说明：×4 是 fp32；真实 cache 常用 bf16(×2)/fp8(×1)——实测报告的
    #   "每层 ~1.15 KB" 就是 576 维 × 2 字节的 bf16 账。删掉此行 check 照样过。
    kv_cache_kb = c_kv.numel() * 4 / 1024

    for h in my_heads:
        # ★ 以下五行是"attention 全程住在 latent 空间"的完整演出：
        #   入口（1 次变换）：q_h(32) --吸收 W_UK--> q_abs(128)，进入 latent 空间
        #   alignment：q_abs·c_kv —— 在 latent 空间点积（结合律保证 == q·K，但 K 从未还原：
        #             (q·W_UK)·c == q·(W_UK·c) == q·K；变换挪到行数少的 Q 侧，
        #             省掉 T 次"还原 K"的升维投影——空间是免费的，投影次数要付）
        #   softmax：逐行归一，对 token 的分布——与在哪个空间无关
        #   加权求和：o_lat 仍在 latent 空间（先求和后投影，W_UV 线性可穿过求和）
        #   出口（1 次变换）：o_lat --W_UV--> o_h(32)，回 head 空间
        # 从 c_kv 到 o_lat 中间没有任何一步离开 latent 空间——FlashMLA 这类专用
        # kernel 的收缩维因此是 latent 维而非 head 维（mla.md §5.1"kernel 变形"的根源）。
        cols = slice(h * d_nope, (h + 1) * d_nope)        # W_Q 列切（同 MHA 版）
        q_h = (x @ W_Q[:, cols]).view(B, T, 1, d_nope)     # head h 的 Q [B,T,1,32]
        q_abs = torch.einsum("btd,ld->btl", q_h[..., 0, :], W_UK[:, cols])  # 入口：吸收 → latent 视角 [B,T,128]
        score = torch.einsum("btl,bsl->bts", q_abs, c_kv)  # alignment 在 latent 空间 [B,256,256]【全量 latent 都在本卡】——无从切
        o_lat = score.softmax(-1) @ c_kv                  # 加权求和仍在 latent 空间 [B,T,128]
        o_h = o_lat @ W_UV[:, h * d_v:(h + 1) * d_v]      # 出口：唯一一次"还原"，且在求和之后 [B,T,32]
        Wo_h = W_O[h * d_v:(h + 1) * d_v, :]              # 行切（同 MHA 版）
        part = part + o_h @ Wo_h                          # 加进"本卡的一票" [B,T,256]

    # ══════════ 第三幕：收票（all-reduce 同 MHA 版）══════════
    dist.all_reduce(part)

    # ══════════ 第四幕：对账 ══════════
    if rank == 0:
        err = (part - ref).abs().max().item()
        print(f"[check] TP{world} MLA（latent 复制）vs 单卡全量: max|Δ| = {err:.3e}"
              f"  ({'等价 ✓' if err < 1e-3 else '不等！'})", flush=True)
        mha_per_card = d_nope * 2 * T * 4 / 1024   # MHA 版每卡 cache（自己 head 的 K/V）
        print(f"[cache] 本卡 latent cache = {kv_cache_kb:.0f} KB【整份拷贝，复制 8×】；"
              f"8 卡合计 {kv_cache_kb * 8:.0f} KB = 8 份复制", flush=True)
        print(f"[对照] MHA+TP 每卡只存 {mha_per_card:.0f} KB（1/8 份，零复制）；"
              f"MLA 每卡持整份——复制倍数 = tp ÷ KV head 数 = 8（不变量）", flush=True)
        print(f"[note]  本尺寸下 latent 压缩 4×（128KB vs MHA 全量 512KB）< 复制 8×，"
              f"8 卡 MLA 反而更占；真实模型压缩 55× ≫ 8× 所以净省——"
              f"但相对'理想的一份'仍浪费 8×，这正是 DCP 要收回的", flush=True)
        print(f"[comm]  Q 侧切分照常（权重/算力 ÷{world}），all-reduce 同 MHA——"
              f"破的只有 cache 那一格（mla.md §5.2 谱系表最后一行）", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
