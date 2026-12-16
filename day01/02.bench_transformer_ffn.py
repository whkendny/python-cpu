"""Transformer FFN（Feed-Forward Network）层前向 vs 反向矩阵乘法耗时对比。

模拟 Transformer 中一层 FFN 的核心矩阵运算：
    前向：    Y = X @ W        (T, d) @ (d, 4d) → (T, 4d)  —— 扩展 4 倍
    反向-1：  dX = dY @ W.T    (T, 4d) @ (4d, d) → (T, d)   —— 传回上一层的梯度
    反向-2：  dW = X.T @ dY    (d, T) @ (T, 4d) → (d, 4d)   —— 权重自身的梯度

测试配置模拟 BERT 类模型（d_model=768，FFN 扩展率 4×）：
    T = 2048 个 token（批大小 × 序列长度）
    d = 768   每个 token 的隐藏维度
    W: 768 × 3072（4 × 768）

预期观察：反向总耗时 ≈ 前向的 2 倍（2 个反向矩阵乘法 vs 1 个前向）。
这说明训练时反向传播是主要耗时来源——而且我们还没算激活函数、LayerNorm、
Attention 的那堆矩阵乘法呢。

用法：
    .venv/bin/python bench_transformer_ffn.py
"""

import os
# 限制 BLAS / OpenMP 单线程，避免机器上多线程数波动影响时间可比性
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import time
import numpy as np


def best_time(f, repeat=15):
    """跑函数 f 若干次，返回最快的一次耗时（秒）。

    取最快而非平均：后台进程干扰、CPU 动态降频（thermal throttling）都是随机的，
    最快那次最接近 CPU 不受干扰时的真实吞吐。repeat 默认 15 次，对大矩阵足够。
    """
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()   # 开始计时
        f()                        # 执行被测操作
        best = min(best, time.perf_counter() - t0)   # 保留最快耗时
    return best


# ── 随机数生成器 ───────────────────────────────────────────────────
rng = np.random.default_rng(0)                      # 固定种子，每次可复现
rand = lambda *s: rng.standard_normal(s, dtype=np.float32)  # 生成指定 shape 的 float32 矩阵

# ── 模拟 BERT-like FFN 层的张量形状 ───────────────────────────────
# T 个 token，每个 token d 维；FFN 中间层扩展到 4d（BERT 的标准配置）
T, d = 2048, 768                        # 一批 2048 个 token，每个 token 768 维
X = rand(T, d)                          # 输入张量：(T, d)
W = rand(d, 4 * d)                      # FFN 权重矩阵：(d, 4d) = (768, 3072)
dY = rand(T, 4 * d)                     # 反向梯度：(T, 4d)，从后一层传回

# ── 正式计时 ────────────────────────────────────────────────────────
# 前向：一次大乘法 (T,d) @ (d,4d) → (T,4d)
tf = best_time(lambda: X @ W)

# 反向-1：传回上一层的梯度 (T,4d) @ (4d,d) → (T,d)
tb1 = best_time(lambda: dY @ W.T)

# 反向-2：权重自身的梯度 (d,T) @ (T,4d) → (d,4d)
# 注意 X.T @ dY 的结果 shape 和 W 完全相同，这就是 dW——对权重做梯度下降要用它
tb2 = best_time(lambda: X.T @ dY)

# ── 打印结果 ───────────────────────────────────────────────────────
print(f"这一层有 {d * 4 * d:,} 个参数，一批 {T} 个 token")
print(f"前向        {tf * 1e3:6.1f} 毫秒")
print(f"反向 传回梯度 {tb1 * 1e3:6.1f} 毫秒")
print(f"反向 权重梯度 {tb2 * 1e3:6.1f} 毫秒")
# 关键结论：反向合计 ≈ 前向的 2 倍（因为两个反向乘法的 FLOPS 和前向相同）
print(f"反向合计    {(tb1 + tb2) * 1e3:6.1f} 毫秒   反向/前向 = {(tb1 + tb2) / tf:.2f}")
