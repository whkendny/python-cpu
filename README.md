# python-cpu

用 Python + NumPy 做 CPU 级 FLOPS 测量、Transformer 参数量估算的学习项目。
所有脚本都不依赖 GPU，只在 CPU 上跑，方便在本地机器上直观看到"为什么训练一个 LLM 这么贵"。

## 环境

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy
```

- Python 3.12+
- numpy 2.x
- macOS / Linux / Windows 均可，只需系统有 NumPy 能用的 BLAS（OpenBLAS / Apple Accelerate / MKL）

## 项目结构

```
python-cpu/
├── .vscode/settings.json
├── README.md
└── day01/
    ├── 01.bench_matmul.py              # 方阵乘法 FLOPS 基准（numpy BLAS + 纯 Python 三重循环）
    ├── 01_1.bench_matmul_verify.py     # 手算验证 FLOPS 公式 + numpy 小规模扫描
    ├── 02.bench_transformer_ffn.py    # Transformer FFN 层：前向 vs 反向矩阵乘法耗时对比
    └── 03.calc_gpt2_params.py          # GPT-2 参数量 & 训练总运算量估算
```

## 运行

所有脚本都用 `.venv/bin/python` 执行（避免系统 Python 找不到 numpy）：

```bash
.venv/bin/python day01/01.bench_matmul.py
.venv/bin/python day01/01.bench_matmul.py --dtype float32
.venv/bin/python day01/01.bench_matmul.py --pure

.venv/bin/python day01/01_1.bench_matmul_verify.py
.venv/bin/python day01/02.bench_transformer_ffn.py
.venv/bin/python day01/03.calc_gpt2_params.py
```

## 脚本说明

### 01.bench_matmul.py —— 方阵乘法 FLOPS 基准

测量不同规模（128 → 4096）方阵乘法的 GFLOPS，两条路线：
- **numpy (BLAS)**：走 OpenBLAS / Apple Accelerate，体现硬件峰值吞吐
- **纯 Python**：手写三重循环，体现 CPython 解释器吞吐

核心公式：一次 n×n 方阵乘法 = 2n³ 次浮点运算（每个 C[i][j] 需要 n 次乘法 + n 次加法，共 n² × 2n）。

典型结果（M 系列 Mac，float64，单线程 BLAS）：

| n   | 耗时   | GFLOPS |
|-----|--------|--------|
| 128 | 0.01ms | ~290   |
| 512 | 0.53ms | ~500   ← 峰值 |
| 4096| 320ms  | ~430   |

### 01_1.bench_matmul_verify.py —— 手算验证

用 2×3 × 3×4 最小矩阵手动数 FLOPS，验证公式 2mnk 是否正确；再用 numpy 跑 [128, 256, 512, 1024, 2048] 五个规模做快速扫描。

### 02.bench_transformer_ffn.py —— 前向 vs 反向耗时

模拟 Transformer FFN 层的三个矩阵乘法（T=2048, d=768, 4× 扩展率）：

| 操作 | Shape 变化 | 耗时关系 |
|------|-----------|---------|
| 前向 `X @ W` | (T,d) @ (d,4d) → (T,4d) | 1× |
| 反向传回梯度 `dY @ W.T` | (T,4d) @ (4d,d) → (T,d) | ≈ 前向 |
| 反向权重梯度 `X.T @ dY` | (d,T) @ (T,4d) → (d,4d) | ≈ 前向 |

反向总耗时 ≈ 前向的 2~3 倍——训练比推理慢的主要原因。

### 03.calc_gpt2_params.py —— GPT-2 参数量拆解

逐层拆解 GPT-2 small（V=50257, ctx=1024, L=12, d=768）的参数量：

| 组件 | 参数量 |
|------|--------|
| Token Embedding | 38.6M |
| Position Embedding | 0.8M |
| 12 × Transformer Block | 85.1M |
| Final LayerNorm | 1.5K |
| **合计 N** | **124.4M** |

再用经验法则估算训练成本：
- 训练 token D ≈ 20N = 2.49B（Chinchilla Scaling）
- 总运算量 C ≈ 6ND = 1.86e18 FLOPs

## 通用测试约定

所有 bench 脚本共享两条约定，确保时间测量可比：

1. **BLAS / OpenMP 强制单线程**：`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`，避免不同机器 / 不同时刻线程数漂移。
2. **取最快而非平均**：后台进程干扰、CPU 动态降频（thermal throttling）都是随机的，最快那次最接近不受干扰的真实吞吐。
