"""矩阵乘法 FLOPS 预实验：用手算 + numpy 实测两种方式，验证 FLOPS 计算公式，
并测量不同规模方阵乘法在本机上的实际 GFLOPS。

核心公式：C = A @ B（A: m×k，B: k×n），每个 C[i][j] 需要 k 次乘法 + k 次加法，
         总运算量 = m × n × 2k = 2mnk 次浮点运算。
         方阵情形（m=k=n）简化为 2n³。
"""

import os
# 限制 BLAS / OpenMP 只用 1 个线程——否则 numpy 底层会偷偷开多线程，
# 导致不同机器 / 不同时刻测出来的时间不可比。
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import time
import numpy as np

# ── 第一部分：手算 FLOPS，验证公式 ──────────────────────────────
# 最小矩阵：2×3 乘 3×4，没有数据可以用公式算，只能手数
m, k, n = 2, 3, 4
ops = 0
for i in range(m):       # 遍历 C 的每一行
    for j in range(n):   # 遍历 C 的每一列
        for p in range(k):   # 点积：k 次乘 + k 次加
            ops += 2          # 1 次乘法 + 1 次加法
print(f"手数 {m}x{k} 乘 {k}x{n}：{ops} 次；公式 2mkn = {2 * m * k * n}")
# 预期两者相等，证明 2mnk 这个公式是对的

# ── 第二部分：性能测试工具函数 ────────────────────────────────────
def best_time(f, repeat=15):
    """运行函数 f 若干次，返回最快的一次耗时。

    为什么取最快而不是平均？因为后台进程干扰、CPU 降频等都是随机的，
    最快那次最接近 CPU 的真实峰值性能。
    """
    best = float("inf")           # 初始化为正无穷，保证第一次 min 会更新
    for _ in range(repeat):
        t0 = time.perf_counter()  # 高精度计时器（纳秒级）
        f()                       # 执行被测函数
        best = min(best, time.perf_counter() - t0)
    return best

# ── 第三部分：实测不同规模方阵乘法的 GFLOPS ───────────────────────
rng = np.random.default_rng(0)                         # 固定种子，每次可复现
rand = lambda *s: rng.standard_normal(s, dtype=np.float32)  # 生成指定 shape 的 float32 随机矩阵

print("\n  n        运算次数      毫秒   GFLOP/s")
for n in [128, 256, 512, 1024, 2048]:
    A, B = rand(n, n), rand(n, n)                       # 生成 n×n 随机矩阵
    t = best_time(lambda: A @ B)                        # 测一次矩阵乘法的最快耗时（秒）
    # GFLOP/s = 总运算量 / 耗时 / 1e9
    print(f"{n:>5}{2 * n**3:>16,}{t * 1e3:>10.2f}{2 * n**3 / t / 1e9:>10.1f}")
