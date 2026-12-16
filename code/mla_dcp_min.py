"""MLA + DCP 的最小演示：DCP 怎么避免 KV 复制？——一个文件、50 行、单进程看懂。

问题（mla_tp 的病理）：MLA 的 latent 无 head 维，TP8 下每卡被迫整份拷贝 → 8 卡 8 份。
DCP 的答案只有两条：
  ① 存储：cache 按 token 轮转切片，每卡只写只存自己名下的 1/8（写入即分片）
  ② 计算：每卡对自己的 1/8 算 partial attention + 本地 LSE（摘要），
          一次交换 {o_i, L_i} 按 LSE 加权归并 → 与全量结果严格相等

本文件用最简形态演示：单 head、无 rope、无分布式（用循环模拟卡）、且每卡的 cache
只从自己的 token 构建——分布式视角下【没有任何一张卡需要全量 KV】
（全量仅在末尾为对账临时构建，对应真实系统中不存在的"考官"）。

运行：python3 mla_dcp_min.py
"""
import torch

torch.manual_seed(0)

# —— 最小形状：8 个 token，2 张"卡"，单 head，latent 4 维 ——
T, WORLD, D = 8, 2, 4

x = torch.randn(T, 8)                 # 8 个 token 的 hidden
W_DKV = torch.randn(8, D) / 8**0.5    # 下投影：hidden → latent（"压"）
W_Q = torch.randn(8, D) / 8**0.5      # Q 投影（为最简，让 Q 直接落在 latent 宽）

c_all = x @ W_DKV                     # （仅为了讲解打出来的中间量；下面每卡并不用它）
q = x @ W_Q                           # 最后一个 token 的 query 去看全部历史
q = q[-1]                             # [D] —— decode 一步：1 行 query

print("── ① 存储：每卡只写只存自己名下的 token（写入即分片）──")
caches = []                           # 每张"卡"的 cache——里面只有自己的 token
for s in range(WORLD):
    my = [t for t in range(T) if t % WORLD == s]      # 轮转表：t mod 2 == s
    c_s = (x[my] @ W_DKV)                             # ★ 只投影、只存自己名下的 1/2
    caches.append(c_s)
    print(f"  卡 {s} 的 cache：token {my}，latent 形状 {tuple(c_s.shape)}"
          f"——注意它从未见过另外 4 个 token 的 KV")

print(f"  8 个 token 的 KV 分散在 {WORLD} 张卡上、合计 1 份、零复制"
      f"（病理版 = 每卡 8/8 整份 ×{WORLD} = {WORLD} 份）\n")

print("── ② 计算：每卡对自己的 1/WORLD 份算 partial + 本地 LSE（摘要）──")
partials, lses = [], []
for s in range(WORLD):
    score = q @ caches[s].T                            # 1 行 query × 本地 4 个 token
    m = score.max()                                    # 本地 max（online softmax 锚点）
    l_i = (score - m).exp().sum()                      # 本地分母
    L_i = m + l_i.log()                                # 本地 LSE——交给归并的"摘要"
    o_i = (score - m).exp() @ caches[s] / l_i         # 本地归一输出——交给归并的"货"
    partials.append(o_i); lses.append(L_i)
    print(f"  卡 {s}：本地 LSE = {L_i:.4f}（只算了 4 个 token 的部分答案）")

print("\n── ③ 归并：全局 LSE = LSE 的 LSE，加权求和拼回精确结果 ──")
L = torch.logsumexp(torch.stack(lses), 0)              # ★ 不是 max——是 log(Σ e^{L_i})
alpha = (torch.stack(lses) - L).exp()                  # 各卡摘要的相对权重
merged = sum(a * o for a, o in zip(alpha, partials))   # out = Σ α_i · o_i

# 对账：与"一张卡持全量"的结果比
score_full = q @ c_all.T
full = score_full.softmax(0) @ c_all
print(f"  归并 vs 单卡全量: max|Δ| = {(merged - full).abs().max():.2e}（严格相等）")
print(f"  每卡通信量：1 个 LSE 标量 + {D} 维输出行——不搬 cache")
