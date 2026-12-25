"""
第 1 天实验 3：GPT-2 参数量 & 训练总运算量估算
═══════════════════════════════════════════════════════════════════

一、文件定位与实验主题
─────────────────────
本章收尾实验。前两个实验测出了"本机每秒能算多少"（GFLOPS），
这个实验回答："训练一个 GPT-2 总共要算多少次？"——
两个数一除，就是训练需要的时间，再乘上机时单价就是钱。
核心问题：为什么训练一个 LLM 要几百万美元？

二、模型配置与逐层推导
─────────────────────
GPT-2 small 标准配置：V=50257, ctx=1024, L=12, d=768
    Token Embedding (共享给输出层)
    + Position Embedding
    + 12 × Transformer Block:
        LayerNorm → Multi-Head Self-Attention → 残差
        LayerNorm → FFN (expand 4× → project back) → 残差
    + Final LayerNorm
    → Output Linear (权重与 Token Embedding 共享)

逐层拆解：
    Token Embedding:  V × d   = 50257 × 768
    Position Embedding: ctx × d = 1024 × 768
    单层 Attention:   QKV 投影 (d,3d) + 输出投影 (d,d)
    单层 FFN:         升维 (d,4d) + 降维 (4d,d)
    单层 LayerNorm ×2: 每组 γ+β 各 d 维

三、运行结果解读（实测输出）
─────────────────────
词表表     38,597,376
位置表        786,432
每层        7,087,872   （注意力 2,362,368，前馈 4,722,432，归一化 3,072）
12 层      85,054,464
最后归一化      1,536
合计 N =  124,439,808

训练 token D = 20N = 2,488,796,160
总运算量 C = 6ND = 1.858e+18 次运算
- N = 124.4M：和 GPT-2 small 的公开参数（124M）对上
- FFN 单层参数（4.7M）是 Attention（2.4M）的 2 倍——Transformer 的大头在 FFN
- C = 1.86e18：用本机 430 GFLOPS 单线程算，要 1.86e18 / 4.3e11 ≈ 430 万秒
  ≈ 50 天不间断——这还只是一个小模型的一次训练

四、关键洞察
─────────────────────
- 训练成本的两个乘数：参数量 N 和 token 数 D，经验上 D ≈ 20N
- 总运算量 C ≈ 6ND：前向 2ND + 反向 4ND，系数 6 来自实验 2
- 一个 GPT-2 small 就要 1.86e18 次运算——GPT-3（175B）是它的上千倍
  这就是"训练 LLM 为什么贵"的完整算账

用法：
    .venv/bin/python day01/calc_gpt2_params.py
"""

# ── GPT-2 small 配置 ──────────────────────────────────────────────
# V    词表大小（GPT-2 BPE 分词器共 50257 个 token）
# ctx  最大上下文长度（一次最多处理 1024 个 token）
# L    Transformer 层数（12 层）
# d    每个 token 的隐藏维度（768 = 12 个头 × 64 维/头）
V, ctx, L, d = 50257, 1024, 12, 768

# ── 参数量拆解 ─────────────────────────────────────────────────────

# 1. Token Embedding 表：V 行 × d 列，每个 token 映射到 d 维向量
#    这张表同时还作为输出层的权重（Weight Tying）——GPT 系列的标准做法，省参数且效果更好
emb_tok = V * d

# 2. Position Embedding 表：ctx 行 × d 列，每个位置一个 d 维向量
#    注意：GPT-2 用的是可学习位置编码，不是 RoPE，也不是 sinusoidal
emb_pos = ctx * d

# 3. 单层 Attention 模块的参数
#    QKV 投影: (d, 3d) 权重 + (3d,) 偏置 → d*3d + 3d
#      把输入 x 从 d 维一次性投影成 Q、K、V 各 d 维，合起来 3d 维
#    输出投影: (d, d) 权重 + (d,) 偏置 → d*d + d
#      多头拼接后再过一个线性层回到 d 维
attn = (d * 3 * d + 3 * d) + (d * d + d)

# 4. 单层 FFN（前馈网络）模块的参数
#    第一层（升维）: (d, 4d) 权重 + (4d,) 偏置 → d*4d + 4d
#    第二层（降维）: (4d, d) 权重 + (d,) 偏置 → 4d*d + d
#    中间通常有 GELU 激活，但激活函数没有参数
#    FFN 扩展率 4× 是 Transformer 的标准配置（BERT、GPT 系列都是 4×）
mlp = (d * 4 * d + 4 * d) + (4 * d * d + d)

# 5. 单层 LayerNorm 的参数 × 2
#    每个 LayerNorm 有两组可学习参数：缩放 γ 和偏移 β，各 d 维 → 2d
#    每层 Transformer Block 有两个 LayerNorm（Pre-LN 架构：
#      一个在 Attention 前，一个在 FFN 前）
norm = 2 * (2 * d)

# 单层 Transformer Block 总参数 = Attention + FFN + 两个 LayerNorm
layer = attn + mlp + norm

# ── 全模型总参数 N ────────────────────────────────────────────────
# Token Embedding + Position Embedding + 12 层 Block + 最后一个 LayerNorm
# 注意：输出层没有单独算——它和 Token Embedding 共享权重（Weight Tying），
# 所以总参数量里已经包含了输出层，不需要再加
N = emb_tok + emb_pos + L * layer + 2 * d     # 2*d = 最后一个 LayerNorm 的参数

# ── 打印每层明细 ──────────────────────────────────────────────────
print(f"词表表   {emb_tok:>12,}")
print(f"位置表   {emb_pos:>12,}")
print(f"每层     {layer:>12,}   （注意力 {attn:,}，前馈 {mlp:,}，归一化 {norm:,}）")
print(f"{L} 层    {L * layer:>12,}")
print(f"最后归一化 {2 * d:>10,}")
print(f"合计 N = {N:>12,}")

# ── 训练数据量 & 总运算量估算 ─────────────────────────────────────
# 经验法则：每个参数配 ≈20 个训练 token（Chinchilla Scaling 的结论）
#   模型越大，需要的数据越多才能训好；反之数据多了模型太小也训不到最优
D = 20 * N

# 训练总运算量 C ≈ 6ND 次浮点运算
# 推导：
#   前向 ≈ 2ND（Attention + FFN 的矩阵乘法贡献）
#   反向 ≈ 4ND（反向传播的两次矩阵乘法 + 梯度计算，约前向的 2 倍）
#   合计 ≈ 6ND
#   （这是近似值，忽略了 LayerNorm、激活函数、残差连接等小头）
C = 6 * N * D

print(f"\n训练 token D = 20N = {D:,}")
print(f"总运算量 C = 6ND = {C:.3e} 次运算")
