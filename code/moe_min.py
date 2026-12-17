"""MoE 前向的最小演示——router → top-k → dispatch → expert → combine。

══════════════════════════════════════════════════════════════
MoE 解决什么：想让模型"大"（参数多）但不想让每个 token 的计算跟着大。
办法：FFN 换成 N 个并列的"专家"，每个 token 只激活其中 top-k 个——
  参数量 ≈ N 份专家（全在显存里），算力 ≈ k 份（每个 token 只走 k 条路）。
教学形状：8 个专家、top-2 → 参数 8 份、每 token 算力 2/8（省 4×）。
══════════════════════════════════════════════════════════════
前向五步（本文件的主线）：
  ① router：每个 token 打 8 个分（softmax 成概率）——"该找哪位专家"
  ② top-k：只留最高的 2 个，其余概率清零——稀疏性的全部来源
  ③ dispatch：按专家分组 token（"排队叫号"）
  ④ expert：每个专家只对自己名下的 token 跑 FFN（别的 token 不碰它）
  ⑤ combine：router 概率加权把 k 位专家的意见混合——输出
观察点：负载不均（有的专家 0 个 token、有的爆满）——aux loss 的动机（下个脚本）。

运行：python3 moe_min.py（CPU 即可；概念先行，性能无关）

══════════════════════════════════════════════════════════════
变量名速查（形状/含义）
══════════════════════════════════════════════════════════════
  T, D, N, K, H   token 数(16) / hidden(32) / 专家数(8) / top-k(2) / 专家内部 hidden(64)
  x [T, D]        输入 hidden——一整个 batch 的 token
  W_r [D, N]      ★router（路由器/打分器）：【一份】线性层，不是 N 份！
                  输出 N 列 = 给每位专家的打分表；权重本身全体专家共用。
                  类比 W_QKV：输出按 head 分列 ≠ 每 head 一份权重。真正的专家权重是 W1/W2。
                  路由器必须小（每个 token 都要过它、不能稀疏）；并行下它也复制不切。
  gate [T, N]     router 概率（每行加起来 = 1）——"该找每位专家的概率"
  topk_i [T, K]   每个 token 被选中的专家编号——"排队叫号"的结果
  mask [T, N]     概率掩码：选中处 = gate 值、其余 = 0（combine 的加权系数表）
  tokens_per [N]  每个专家名下的 token 数——负载表（不均的显形处）
  W1 [N, D, H]    每个专家的升维 ×N 份——参数全在显存（MoE 的"大"所在）
  W2 [N, H, D]    每个专家的降维 ×N 份
  outs [N, T, D]  ★每个专家的输出单独一份——combine 按"哪位专家"加权，
                  不能先累加（会丢失归属——与 DCP 归并"先乘后加"同族）
  y [T, D]        最终输出：y_t = Σ_e p_{t,e} · outs[e, t]
"""
import torch

torch.manual_seed(0)

# —— 形状（教学缩小版；真实模型的量级见 moe.md §7 参考文献——本文一律用教学值）——
T, D, N, K, H = 16, 32, 8, 2, 64   # token 数 / hidden / 专家数 / top-k / 专家内部 hidden

x = torch.randn(T, D)                                # 输入 hidden [16, 32]
W_r = torch.randn(D, N) / D**0.5                     # ★router 权重——【一份】线性层，不是 N 份！
                                                    #  输出 N 列只是"给每位专家的打分表"，
                                                    #  权重本身所有专家共用（考官不下场干活）
# / D**0.5 = 方差守恒初始化：score 是 D 项之和，方差 ×D → 除 √D 压回 1（平方根来自
#   "方差相加、标准差开根"）。若不除：分数 std ≈ √32 ≈ 5.7 倍 → softmax 饱和成
#   近似 one-hot → top-2 没有选择意义、aux 没有梯度空间——初始化决定训练能否起步
W1 = torch.randn(N, D, H) / D**0.5                   # 专家升维 ×8 份——真正的 N 份专家权重
W2 = torch.randn(N, H, D) / H**0.5                   # 专家降维 ×8 份（除数=各自的 fan-in：D/H/D）
# 账：路由器参数 D×N = 32×8 = 256 个  vs  专家参数 (D×H+H×D)×8 = 4,096×8 = 32,768 个（1:128）
#     ——路由器必须小：每个 token 都要过它（不能稀疏），MoE 的省全靠它便宜
#     （两个数字都是"参数的个数"；专家本身是 8 个。256 与真实模型"256 个专家"撞数纯属巧合）

# ① router：打分 + 归一——两步藏在同一行
#   x@W_r → 8 个【原始分数】(logits，任意实数，和不为 1)；softmax 才给出【概率】
#   dim=-1 是独立性的声明：逐【行】归一，token 之间零交互——EP 里 router 零通信的地基
#   （每卡只见自己 16 个 token 就能算完 router，layer_tp_ep_8rank.py 第三段）
gate = torch.softmax(x @ W_r, dim=-1)                # [T, N]——每行 N 个概率、和为 1
print(f"① router：每 token 8 个概率（第一个 token：{gate[0].tolist()}）")

# ② top-k：只留最高 K 个，其余清零——稀疏性的全部来源
#   返回（值, 编号）一对，降序，正好分工后路：
topk_p, topk_i = gate.topk(K, dim=-1)                # [T, K]——topk_i=【去哪】(dispatch/EP 找家卡用)
                                                    #           topk_p=【信多少】(combine 加权用)
                                                    #   softmax 单调 → 在分数或概率上选，结果相同；
                                                    #   但梯度经 softmax 能传给【所有】专家（aux 的前提）
# ★ scatter 把选中的概率摆回原位（topk 的逆操作：K 个 ←→ 全宽 N 个）
mask = torch.zeros_like(gate).scatter_(1, topk_i, topk_p)   # 加权系数表：选中处=p、其余=0
# ★ mask 是【combine 的加权系数表】，不是"跳过计算"的开关——
#   真正让计算只算选中专家的是 ④ 的循环结构（if len(sel)==0: continue）；
#   mask 全宽稠密 [T,N]，不省任何 GEMM。dense 变体（训练常用）反着来：
#   全部专家都算 + mask 清零加权——那时它才兼任计算过滤器
print(f"② top-{K}：token 0 只激活专家 {topk_i[0].tolist()}"
      f"（概率 {topk_p[0].tolist()}）——其余 6 个专家不参与它的计算")

# ③ dispatch：按专家分组 token（"排队叫号"）——负载就在这一步显形。
#   两种负载度量并存：质量（可微）/ 人头（不可微——aux 的 f 必须 stop-grad 的根源）
print("③ dispatch（负载表）：")
counts = mask.sum(0)  # 【质量】= 该专家收到的概率总和（可微——经选中概率）
tokens_per = torch.zeros(N, dtype=torch.int)
for t in range(T):
    for e in topk_i[t]:
        tokens_per[e] += 1
for e in range(N):
    bar = "█" * int(tokens_per[e])
    print(f"   专家 {e}：{tokens_per[e]:2d} 个 token {bar}")
print(f"   ← 负载不均：最忙 {int(tokens_per.max())} 个、最闲 {int(tokens_per.min())} 个"
      f"——若持续恶化，忙专家成瓶颈、闲专家白占显存（aux loss 的动机，见训练脚本）")

# ④ expert：每个专家只对自己名下的 token 跑 FFN（w2(silu(w1(x)))）
# ★ 本循环是 EP 的语义核心：专家之间零依赖 → 天然可分布。8 卡版
#   （layer_tp_ep_8rank.py 第三段）循环体几乎不变，变的只是数据从哪来：
#   for e in (rank, rank+8) 只跑自己的 2 个；特征是 all-to-all 寄来的；算完寄回原卡。
#   生产版的演化方向：Python 循环 → grouped GEMM（同卡专家拼批一次算）。
# 每个专家的输出单独存一份 [N,T,D]——combine 要按"哪位专家"加权，不能先混起来
outs = torch.zeros(N, T, D)
for e in range(N):
    my_tokens = (topk_i == e).any(dim=-1).nonzero().squeeze(-1)   # 该专家名下的 token
    if len(my_tokens) == 0:
        continue                                       # 0 个 token：完全不计算（★稀疏）
    h = torch.nn.functional.silu(x[my_tokens] @ W1[e])  # 升维+激活 [n, H]（只算自己的）
    outs[e, my_tokens] = h @ W2[e]                       # 降维 [n, D]——填回自己的行

# ⑤ combine：概率【加权求和】（不是平均）——y_t = Σ_e p_{t,e}·o_e
#   权重和 < 1（落选的 6 个专家分走其余，实测本 token ~0.58）——输出天然偏小，
#   由下一层 LayerNorm 吸收；有的实现把 top-k 概率重归一到 1（设计选择，反向略不同）
#   反向是【双向】的：dp = dY·o（意见定信任）、do = p·dY（信任定意见）——
#   意见好的专家概率被推高、下次更多 token 来找它，专家"专业化"的长出点
y = (outs * mask.T.unsqueeze(-1)).sum(0)                 # [T, D]
print(f"⑤ combine：输出形状 {tuple(y.shape)}"
      f"（token 0 = {mask[0, topk_i[0][0]]:.2f}·专家{topk_i[0][0]} + "
      f"{mask[0, topk_i[0][1]]:.2f}·专家{topk_i[0][1]} 的意见）")

# —— 稀疏性的账（对照基准是【等参数量的 dense】：N 份专家的参数若做成一层 dense，每 token 全算）——
dense_flops = T * N * (D * H + H * D) * 2              # 等参数 dense：每 token 走全部 N 份
moe_flops = int(tokens_per.sum()) * (D * H + H * D) * 2   # MoE：只有被路由的 (token,专家) 对才算
print(f"\n[账] 参数：{N} 个专家全在显存（D×H×2×{N} = {N*D*H*2:,} 个）——若做成 dense 同参数量，每 token 要全算")
print(f"[账] 算力：每 token 只走 {K}/{N} 条路 → "
      f"{moe_flops / dense_flops:.0%} 的等参数 dense 计算量（省 {1 - moe_flops / dense_flops:.0%}）")
print("[账] MoE 的立身之本：参数随 N 涨、算力随 K/N 涨——两根线解耦了"
      f"（本例 K/N = {K}/{N} = {K/N:.0%}）")
