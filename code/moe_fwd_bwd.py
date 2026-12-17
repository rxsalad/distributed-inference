"""MoE 前向 + 反向的教学验证——手写三段梯度 vs autograd 对账 + aux loss 训练。

══════════════════════════════════════════════════════════════
反向为什么值得手写一遍：MoE 的梯度路径藏着它全部的设计秘密——
  ① combine 段：y = Σ_e p_e · o_e → dp_e = dY·o_e（概率的梯度来自"专家意见"），
     do_e = p_e · dY（专家的梯度被"信任度"缩放）
  ② expert 段：普通 FFN 反向，只对被路由的 (token,expert) 对存在——稀疏性的反向形态
  ③ router 段：softmax + top-k mask 的梯度——【路由不可微问题】的现场：
     未选中专家的 gate 概率也收到梯度（softmax 把全体耦合：dS_j = g_j(dḡ_j − Σg·dḡ)）
     ——top-k 的"选择"本身没有梯度（1/0 是离散的），只有"被选中者的概率"有梯度；
     于是训练有可能塌缩（少数专家吃掉所有 token）→ aux loss 的动机
══════════════════════════════════════════════════════════════
check 1：手写 {dWr, dW1, dW2} vs autograd——严格对账（考官范式）
part 2：加 aux loss 训练几百步——看负载表从"不均"到"均衡"（router 学会分流）

运行：python3 moe_fwd_bwd.py（CPU 即可（8 卡完整一层见 layer_tp_ep_8rank.py））

══════════════════════════════════════════════════════════════
变量名速查（反向专属的量；前向部分同 moe_min.py）
══════════════════════════════════════════════════════════════
  dY [T, D]     假的上游梯度（loss 对本层输出的导数）——反向三段的起点
  cache[e]      每个专家的反向中间量 (sel, u, h)：
                 sel——名下 token 编号；u——前激活 [n,H]（★silu' 的取值点，坑 1）；
                 h——激活后输出 [n,H]（dW2 要用）
  dOuts [N,T,D] expert 段的 dO：dO_e[t] = p_{t,e}·dY_t（信任度缩放的上游）
  dGate [T,N]   combine 段的 dP：dP[t,e] = Σ_d o_e[t]·dY_t——对 outs 缩并，★不带 p
  dS [T,N]     router 段：softmax 反向把全体专家耦合——未选中者 dḡ=0 但 dS≠0
  dWr/dW1/dW2/dX  四项交付梯度，逐一与 autograd 对账
  f_e / p̄_e    aux loss 两因子：token 计数占比【常数 stop-grad】/ 平均概率【可微】
"""
import torch

torch.manual_seed(0)
T, D, N, K, H = 16, 64, 8, 2, 64   # token / hidden / 专家数 / top-k / 专家内部 hidden


def moe_forward(x, Wr, W1, W2, need_cache=False):
    """前向五步（moe_min.py 的标准式；need_cache=True 时额外存反向要用的中间量）"""
    gate = torch.softmax(x @ Wr, -1)                       # ① router [T,N] 每行和=1
    p, idx = gate.topk(K, -1)                              # ② top-k [T,K]
    mask = torch.zeros_like(gate).scatter_(1, idx, p)      #   加权系数表 [T,N]：选中=p 其余=0
    outs = torch.zeros(N, T, D)                            #   每专家一份（不能先混，见 moe_min §2）
    cache = {}
    for e in range(N):                                     # ③④ dispatch + expert
        sel = (idx == e).any(-1).nonzero().squeeze(-1)     #   名下 token 编号 [n]
        if len(sel) == 0:
            continue                                       #   0 个 = 不算（稀疏）
        u = x[sel] @ W1[e]                                 #   前激活 [n,H]（★坑1：silu' 取值点）
        h = torch.nn.functional.silu(u)                    #   激活后 [n,H]（dW2 要用）
        outs[e, sel] = h @ W2[e]                           #   专家输出 [n,D]
        if need_cache:
            cache[e] = (sel, u, h)
    y = (outs * mask.T.unsqueeze(-1)).sum(0)               # ⑤ combine [T,D] = Σ_e p·o_e
    return (y, gate, mask, outs, cache) if need_cache else y


def moe_backward(dY, x, Wr, W1, W2, gate, mask, outs, cache):
    """手写反向三段——对照前向五步逐段倒推"""
    dWr = torch.zeros_like(Wr)
    dW1, dW2 = torch.zeros_like(W1), torch.zeros_like(W2)
    dX = torch.zeros_like(x)

    # ① combine 段反向：y_t = Σ_e p_{t,e}·o_{t,e}
    #    dP[t,e] = Σ_d dY·o_e  （概率的梯度 = 上游×专家意见）
    #    dO_e[t] = p_{t,e}·dY  （专家的梯度被信任度缩放）
    dOuts = mask.T.unsqueeze(-1) * dY.unsqueeze(0)          # [N,T,D]  ← dO（含信任度 p）
    # ★ dP[t,e] = Σ_d o_e[t]·dY_t——对 outs 直接缩并（不带 p！dOuts 已含 p，
    #   若用它算 dP 会把概率乘两次——本脚本调试时真踩过：5.26 被算成 3.64=5.26×p）
    dGate = torch.einsum("etd,td->te", outs, dY)            # [T,N]    ← dP

    # ② expert 段反向（只对被路由的 (token,expert) 对——稀疏的反向形态）
    # ★ 反向传播的经典陷阱：激活函数的导数要在【前激活 u】上取值，不是输出 h——
    #   dL/du = dL/dh ⊙ silu'(u)，其中 silu'(u) = σ(u)·(1 + u(1−σ(u)))
    #   （本脚本调试时真踩过：在 h 上取导数 → dW2 严格相等（不过激活）而 dW1 全错）
    for e, (sel, u, h) in cache.items():
        dO = dOuts[e, sel]                                  # 本专家名下的 dO
        dW2[e] += h.T @ dO                                  # 降维权重（h=激活后）
        dh = dO @ W2[e].T
        sig = torch.sigmoid(u)                             # ★ 在前激活 u 上取导数
        da = dh * sig * (1 + u * (1 - sig))
        dW1[e] += x[sel].T @ da                             # 升维权重
        dX[sel] += da @ W1[e].T                             # 输入（多专家累加）

    # ③ router 段反向：gate = softmax(s)，p = gate 被 mask
    #    softmax 的梯度把全体专家耦合：dS = g⊙(dḡ − Σ_e g_e·dḡ_e)
    #    （未选中专家 dḡ=0 但 dS≠0——它们收到"负的平均梯度"，softmax 在重新分配）
    dg = dGate                                              # 未选中处天然为 0（outs 为零 → dP 为零）
    dS = gate * (dg - (gate * dg).sum(-1, keepdim=True))
    dWr += x.T @ dS
    dX += dS @ Wr.T
    return dWr, dW1, dW2, dX


# ══════════ 第一幕：考官——手写反向 vs autograd ══════════
x = torch.randn(T, D)
Wr = torch.randn(D, N) / D**0.5
W1 = torch.randn(N, D, H) / D**0.5
W2 = torch.randn(N, H, D) / H**0.5
dY = torch.randn(T, D)                                     # 假的上游梯度

# autograd 路径（同一个前向函数，让 autograd 自己倒推）
Wr_a = Wr.clone().requires_grad_(True)
W1_a = W1.clone().requires_grad_(True)
W2_a = W2.clone().requires_grad_(True)
x_a = x.clone().requires_grad_(True)
y_a = moe_forward(x_a, Wr_a, W1_a, W2_a)
(y_a * dY).sum().backward()

# 手写路径
y, gate, mask, outs, cache = moe_forward(x, Wr, W1, W2, need_cache=True)
dWr, dW1, dW2, dX = moe_backward(dY, x, Wr, W1, W2, gate, mask, outs, cache)

for name, mine, auto in [("dWr", dWr, Wr_a.grad), ("dW1", dW1, W1_a.grad),
                         ("dW2", dW2, W2_a.grad), ("dX", dX, x_a.grad)]:
    err = (mine - auto).abs().max().item()
    print(f"[check] 手写 {name} vs autograd: max|Δ| = {err:.3e}"
          f"  ({'等价 ✓' if err < 1e-4 else '不等！'})")
print("[note] 路由不可微：top-k 的选择（1/0）无梯度，只有被选中者的概率收梯度；"
      "未选中专家的 router 分数也收梯度（softmax 耦合）——训练可能塌缩，见下")

# ══════════ 第二幕：aux loss 训练——看 router 学会分流 ══════════
# 任务：固定数据集回归一个随机目标；辅助损失（Switch-Transformer 式）：
#   aux = N · Σ_e f_e · p̄_e，f_e = 被路由到 e 的 token 占比，p̄_e = 平均 router 概率
#   完全均衡时 aux = 1（最小值）；越偏越接近 K（top-2）——推着 router 分流
Ttr = 128
Xtr = torch.randn(Ttr, T, D)
Ytr = torch.randn(Ttr, T, D)
Wr_t = torch.randn(D, N) / D**0.5
W1_t = W1.clone().detach()
W2_t = W2.clone().detach()
alpha, lr = 0.05, 0.1

def aux_loss(x, Wr_):
    """负载均衡损失（标准 Switch-Transformer 式）：
       aux = N · Σ_e f_e · p̄_e，f_e = 该专家名下 token 计数占比【常数，不回传】，
       p̄_e = 平均 router 概率【可微】。aux = 1 为完美均衡（下界）。
       ★ 为什么 f 必须 stop-grad（本脚本调试时真踩过）：若把 f 做成"选中概率质量"
       的可微函数，df 与 dp̄ 两股梯度互相抵消，aux 卡在 0.254 不动、负载纹丝不动；
       f 作常数时只剩 dp̄ 一股力——"压低忙专家的平均分"，百步收敛到 aux=1.0 完美均衡。"""
    gate = torch.softmax(x @ Wr_, -1)
    p, idx = gate.topk(K, -1)
    f = torch.bincount(idx.reshape(-1), minlength=N).float() / idx.numel()
    return N * (f.detach() * gate.mean(0)).sum()

def load_table(x, Wr_):
    with torch.no_grad():
        gate = torch.softmax(x @ Wr_, -1)
        idx = gate.topk(K, -1).indices
        cnt = torch.bincount(idx.reshape(-1), minlength=N)
    return cnt

print("\n═══ aux loss 训练（任务损失 + 均衡损失，只训 router）═══")
c0 = load_table(Xtr.reshape(-1, D), Wr_t)
print(f"  训练前负载（{Ttr*T} 个 token）：{c0.tolist()}  "
      f"最忙 {int(c0.max())} / 最闲 {int(c0.min())}")
for step in range(301):
    i = step % Ttr
    x_b, y_b = Xtr[i], Ytr[i]
    Wr_g = Wr_t.clone().requires_grad_(True)              # 图内才有梯度（Wr_t 本身 detach）
    y = moe_forward(x_b, Wr_g, W1_t, W2_t)
    loss = ((y - y_b) ** 2).mean() + alpha * aux_loss(x_b, Wr_g)
    Wr_t = (Wr_t - lr * torch.autograd.grad(loss, Wr_g)[0]).detach()
    if step % 100 == 0:
        with torch.no_grad():
            a = aux_loss(Xtr.reshape(-1, D), Wr_t)
        print(f"  step {step:3d}：批 loss = {loss.item():.4f}；全集 aux = {a.item():.4f}"
              f"（1.0 = 完美均衡）")
c1 = load_table(Xtr.reshape(-1, D), Wr_t)
print(f"  训练后负载：{c1.tolist()}  最忙 {int(c1.max())} / 最闲 {int(c1.min())}"
      f"（理想均衡 = {Ttr*T*K//N} 每专家）")
print("[note] router 被推向均衡：aux loss 给'吃太多'的专家的分数负梯度——"
      "把 token 推向闲置专家。真实训练里 aux 权重很小（如 0.001），"
      "均衡是'不塌缩'的护栏而非目标本身")
