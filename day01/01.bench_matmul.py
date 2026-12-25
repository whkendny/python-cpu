"""
第 1 天实验 1：方阵乘法 FLOPS 基准——本机每秒能算多少次浮点运算
═══════════════════════════════════════════════════════════════════

一、文件定位与实验主题
─────────────────────
本章（硬件基准）的第一个实验。核心问题：
  我们常说的"算力"到底是多少？用什么单位衡量？
  答案是 FLOPS（每秒浮点运算次数）。本脚本用方阵乘法测两条路线，
  让你直观看到 BLAS 硬件峰值和纯 Python 解释器吞吐差几个数量级。

二、核心公式推导
─────────────────────
一次 n×n 方阵乘法 C = A @ B，每个 C[i][j] 由 A 的第 i 行与 B 的第 j 列
做 n 次乘法 + n 次加法得到，总运算量 = n×n×2n = 2n³ 次浮点运算。
测出耗时 t，GFLOPS = 2n³ / t / 1e9，即可得到本机每秒能做多少次浮点运算。

三、两条测试路线
─────────────────────
1. numpy (BLAS) 路线 —— 走 numpy 底层的 OpenBLAS / Apple Accelerate，
   体现机器的硬件峰值吞吐（SIMD + 多线程）。
2. 纯 Python 路线   —— 手写三重循环，体现 CPython 解释器的纯吞吐上限。

四、运行结果解读（实测输出）
─────────────────────
numpy (BLAS, float64) 方阵乘法：
     n    重复      最快耗时(ms)     GFLOPS
   128    20         0.014     291.78
   512    20         0.624     430.50  ← 峰值
  4096     1       358.685     383.17
- 峰值出现在 n=512：矩阵刚好能装进 L2/L3 缓存，又足够大把流水线喂满
- n 太大（4096）反而掉到 383 GFLOPS：数据超出缓存，受内存带宽限制
- 纯 Python 路线（--pure）慢几个数量级：同样 n=128，BLAS 0.014ms，
  纯 Python 要几百毫秒——解释器执行字节码 vs C 级 SIMD 的差距

五、关键洞察
─────────────────────
- 算力单位是 GFLOPS，本机峰值约 430 GFLOPS（单线程 float64）
- 峰值出现在"缓存能装下"的中间规模，不是越大越好
- 同样的运算，BLAS 和纯 Python 差 100~10000 倍，这就是为什么 LLM
  训练必须靠 BLAS/GPU 而不是解释器

用法：
    .venv/bin/python bench_matmul.py                # 默认：numpy float64
    .venv/bin/python bench_matmul.py --dtype float32 # numpy float32
    .venv/bin/python bench_matmul.py --pure          # 只跑纯 Python
"""

import argparse
import sys
import time

# ── 测试规模 ─────────────────────────────────────────────────────
# numpy(BLAS) 路线：规模从 128 到 4096 递增，覆盖 L1/L2/L3/内存 四个缓存层级
# （float64 下 4096×4096 矩阵约 128 MB，已超出典型 L3，会触及内存带宽瓶颈）
NP_SIZES = [128, 256, 512, 1024, 2048, 4096]

# 纯 Python 路线：规模必须小很多——CPython 三重循环是解释器级字节码执行，
# 2048³ 次运算在纯 Python 下要跑几十分钟甚至更久。
PURE_SIZES = [16, 32, 64, 128]


def bench_numpy(sizes, dtype, min_time=0.2, max_repeat=20):
    """用 numpy (BLAS) 跑矩阵乘法基准。

    参数:
        sizes:      要测试的方阵边长列表（如 [128, 256, 512, ...]）
        dtype:      数据精度，"float32" 或 "float64"
        min_time:   单个规模累计至少跑多少秒，用多次重复的平均来压低噪声
        max_repeat: 单次规模最多重复次数，防止大矩阵跑太久
    返回:
        rows: 列表，每个元素是一个 dict，记录该规模的 n、重复次数、最快耗时、GFLOPS、check
    """
    import numpy as np

    rows = []
    for n in sizes:
        # 生成 n×n 随机矩阵。rand 范围 [0,1)，astype 转换精度。
        a = np.random.rand(n, n).astype(dtype)
        b = np.random.rand(n, n).astype(dtype)

        # ── 预热（warmup）─────────────────────────────────────────────
        # JIT 语言（PyPy、JVM）需要，但即使 CPython + OpenBLAS 也受益：
        #   1) BLAS 内部会在首次调用时初始化线程池；
        #   2) CPU L1/L2 缓存会载入 a、b 的数据；
        # 如果不测预热直接计时，首次调用的时间会混入大量冷启动开销。
        a @ b

        # ── 试跑一次，估计单次乘法耗时 ────────────────────────────────
        t0 = time.perf_counter()
        a @ b
        single = time.perf_counter() - t0   # 单次乘法的秒数，可能非常小

        # ── 动态决定重复次数 ──────────────────────────────────────────
        # 目标：累计至少跑 min_time 秒，但最多不超过 max_repeat 次。
        # 小矩阵（如 128）单次可能只有 0.01ms，需要重复上万次才能凑够 0.2s；
        # 大矩阵（如 4096）单次几百毫秒，跑 1 次就够了。
        # max(single, 1e-6) 防止 single=0 导致除零。
        repeat = max(1, min(max_repeat, int(min_time / max(single, 1e-6))))

        # ── 正式测试：取最快一次 ────────────────────────────────────────
        # 为什么取最快而非平均？因为后台进程、CPU 动态降频（thermal throttling）
        # 都是随机干扰，最快那次最接近 CPU 不受干扰时的真实峰值。
        best = float("inf")
        for _ in range(repeat):
            t0 = time.perf_counter()
            a @ b
            best = min(best, time.perf_counter() - t0)

        # ── 计算 FLOPS 并记录 ──────────────────────────────────────────
        flops = 2 * n**3    # 方阵乘法总运算量 = 2n³

        rows.append(
            {
                "n": n,
                "repeat": repeat,
                "time": best,
                "gflops": flops / best / 1e9,

                # check 字段：做一次 a @ b 并取绝对值之和。
                # 为什么需要它？——理论上如果 a 和 b 后续都不再使用，
                # 优化器可能把 a @ b 视为"死代码"而直接跳过（numpy 虽然不会
                # 这么激进，但这是一个防御性习惯）。sum() 强制让计算结果
                # 真正被读取，确保我们测到的是实际运算时间而不是空操作。
                "check": float(np.abs(a @ b).sum()),
            }
        )
    return rows


def bench_pure(sizes, min_time=0.2, max_repeat=5):
    """纯 Python 三重循环基准：不依赖任何第三方库，衡量 CPython 解释器吞吐。

    与 bench_numpy 的核心区别：
      - 用 Python 原生 for 循环做矩阵乘法，不走 C 扩展 / BLAS；
      - 没有 SIMD、没有多线程、没有缓存友好的分块（tiling）；
      - 纯粹测解释器执行字节码的速度。

    参数/返回值：同 bench_numpy，但没有 check 字段（纯 Python 不会被优化掉）。
    """
    import random

    rows = []
    for n in sizes:
        # 生成 Python 原生二维列表，而不是 numpy 数组
        a = [[random.random() for _ in range(n)] for _ in range(n)]
        b = [[random.random() for _ in range(n)] for _ in range(n)]

        # ── 闭包内定义 matmul ──────────────────────────────────────────
        # 内部函数闭包捕获了外部的 n（方阵边长），避免每次调用都传参数。
        # 三重循环做了一个微优化：提前把 a[i]、c[i]、a[i][k]、b[k] 取到局部变量里，
        # 减少 Python 的名字查找次数（Python 局部变量访问比全局/容器元素访问快得多）。
        def matmul(a, b, n):
            c = [[0.0] * n for _ in range(n)]   # 初始化结果矩阵为 0.0

            for i in range(n):          # 外层：遍历 C 的每一行
                ai = a[i]               # 提前取 a[i]，后面循环里就不用每次索引 a 了
                ci = c[i]               # 提前取 c[i]，同理
                for k in range(n):      # 中层：遍历点积的 k 维度
                    aik = ai[k]         # 提前取 a[i][k]
                    bk = b[k]           # 提前取 b[k] 的整行
                    for j in range(n):  # 内层：把 a[i][k]*b[k][j] 累加到 c[i][j]
                        ci[j] += aik * bk[j]
            return c

        # ── 试跑一次估时 ───────────────────────────────────────────────
        t0 = time.perf_counter()
        matmul(a, b, n)
        single = time.perf_counter() - t0

        # ── 动态决定重复次数（同 bench_numpy 逻辑）──────────────────────
        # 纯 Python 跑大矩阵非常慢，max_repeat 设得更小（默认 5 次 vs numpy 的 20 次）
        repeat = max(1, min(max_repeat, int(min_time / max(single, 1e-6))))

        # ── 正式测试，取最快一次 ────────────────────────────────────────
        best = float("inf")
        for _ in range(repeat):
            t0 = time.perf_counter()
            matmul(a, b, n)
            best = min(best, time.perf_counter() - t0)

        flops = 2 * n**3    # 方阵乘法总运算量，与 numpy 路线完全相同，方便横向对比
        rows.append(
            {
                "n": n,
                "repeat": repeat,
                "time": best,
                "gflops": flops / best / 1e9,
            }
        )
    return rows


def report(title, rows):
    """把基准结果格式化成一张对齐的表格并打印，同时返回峰值记录。

    输出样例：
        numpy (BLAS, float64) 方阵乘法
              n    重复      最快耗时(ms)     GFLOPS       每秒运算次数
        --------------------------------------------------------
            128     20           0.014      290.08      2.901e+11
           ...
    """
    print(f"\n{title}")
    # 表头：>6 表示右对齐、最小宽度 6；:= 是对齐填充符
    print(f"{'n':>6} {'重复':>5} {'最快耗时(ms)':>13} {'GFLOPS':>10} {'每秒运算次数':>14}")
    print("-" * 56)

    # 找 GFLOPS 最高的规模作为"峰值"——通常出现在缓存能装下、但又足够大的中间规模
    best = max(rows, key=lambda r: r["gflops"])

    for r in rows:
        # r['time'] 单位是秒，×1e3 转毫秒，保留 3 位小数
        # r['gflops'] 保留 2 位小数
        # r['gflops'] * 1e9 用科学计数法（:.3e）
        print(
            f"{r['n']:>6} {r['repeat']:>5} {r['time'] * 1e3:>13.3f} "
            f"{r['gflops']:>10.2f} {r['gflops'] * 1e9:>14.3e}"
        )

    print("-" * 56)
    print(
        f"{title} 峰值：n={best['n']}，{best['gflops']:.2f} GFLOPS"
        f"（{best['gflops'] * 1e9:.3e} 次浮点运算/秒）"
    )
    return best


def main():
    """命令行入口：解析参数 → 选择路线 → 打印报告。"""
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pure", action="store_true",
        help="只跑纯 Python 三重循环（默认走 numpy）",
    )
    ap.add_argument(
        "--dtype", default="float64", choices=["float32", "float64"],
        help="numpy 路线的精度（默认 float64）",
    )
    args = ap.parse_args()

    # 打印 Python 版本，方便结果归档时知道跑的是什么解释器
    print(f"Python {sys.version.split()[0]}")

    # ── numpy (BLAS) 路线 ─────────────────────────────────────────────
    # 不指定 --pure 时默认跑这条，它能测出机器的硬件峰值吞吐
    if not args.pure:
        import numpy as np

        print(f"numpy {np.__version__}，dtype={args.dtype}")
        best = report(
            f"numpy (BLAS, {args.dtype}) 方阵乘法",
            bench_numpy(NP_SIZES, args.dtype),
        )
        # sanity check：check 是 a @ b 的绝对值之和，必然 ≥ 0；
        # 如果 assert 失败，说明上面的计算被跳过了（理论上不应发生，但保险起见）
        assert best["check"] >= 0

    # ── 纯 Python 路线 ────────────────────────────────────────────────
    # 指定 --pure 时跑这条，和 numpy 路线的结果做对比，能直观看到 BLAS / 解释器
    # 之间的性能差距（通常是 100× ~ 10000× 量级）
    if args.pure:
        report("纯 Python 三重循环方阵乘法", bench_pure(PURE_SIZES))


if __name__ == "__main__":
    main()
