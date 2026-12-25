# Day 01：硬件基准——为什么训练 LLM 这么贵

本章的核心问题——**为什么训练一个 LLM 要花几百万美元？** 答案从两个角度看：CPU 每秒能算多少次浮点运算（FLOPS），以及训练一个 GPT-2 要多少次运算。

---

## 四个脚本的分工

| 脚本 | 做什么 | 核心价值 |
|------|--------|---------|
| `01.bench_matmul.py` | 方阵乘法 FLOPS 基准（BLAS vs 纯 Python） | M 系列 Mac float64 单线程峰值 ≈ 500 GFLOPS |
| `01_1.bench_matmul_verify.py` | 手算验证 FLOPS 公式 + numpy 小规模扫描 | 验证 2n³ 公式正确 |
| `02.bench_transformer_ffn.py` | Transformer FFN 层：前向 vs 反向耗时 | 反向总耗时 ≈ 前向的 2~3 倍 |
| `03.calc_gpt2_params.py` | GPT-2 参数量 & 训练总运算量估算 | GPT-2 small 训练 ≈ 1.86e18 FLOPs |

---

## 对比结论

### FLOPS 基准（01 脚本）

| n   | 耗时   | GFLOPS |
|-----|--------|--------|
| 128 | 0.014ms | ~290   |
| 512 | 0.624ms | ~430   ← 峰值 |
| 4096| 338ms  | ~380   |

- **numpy (BLAS)**：走 OpenBLAS / Apple Accelerate，体现硬件峰值吞吐
- **纯 Python**：手写三重循环，体现 CPython 解释器吞吐（比 BLAS 慢几个数量级）

### 前向 vs 反向（02 脚本）

| 操作 | Shape 变化 | 耗时关系 |
|------|-----------|---------|
| 前向 `X @ W` | (T,d) @ (d,4d) → (T,4d) | 9.2 ms（1×） |
| 反向传回梯度 `dY @ W.T` | (T,4d) @ (4d,d) → (T,d) | 10.5 ms |
| 反向权重梯度 `X.T @ dY` | (d,T) @ (T,4d) → (d,4d) | 12.9 ms |

**反向合计 23.4 ms ≈ 前向的 2.54 倍**——训练比推理慢的主要原因。

### GPT-2 参数量拆解（03 脚本）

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

---

## 核心公式

### 矩阵乘法 FLOPS

一次 n×n 方阵乘法 = **2n³** 次浮点运算：
- 每个 C[i][j] 需要 n 次乘法 + n 次加法
- 共 n² 个元素 → n² × 2n = 2n³

### 训练总运算量

**C ≈ 6ND**：
- N = 参数量
- D = 训练 token 数
- 系数 6 = 前向 1× + 反向传回梯度 2× + 反向权重梯度 3×（近似）

### Chinchilla Scaling

D ≈ 20N：训练 token 数约为参数量的 20 倍时，模型训练效率最优。

---

## 通用测试约定

1. **BLAS / OpenMP 强制单线程**：`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`，避免不同机器 / 不同时刻线程数漂移。
2. **取最快而非平均**：后台进程干扰、CPU 动态降频（thermal throttling）都是随机的，最快那次最接近不受干扰的真实吞吐。

---

## 运行

```bash
cd day01
../.venv/bin/python 01.bench_matmul.py              # 方阵乘法 FLOPS 基准
../.venv/bin/python 01.bench_matmul.py --dtype float32
../.venv/bin/python 01.bench_matmul.py --pure
../.venv/bin/python 01_1.bench_matmul_verify.py      # 手算验证
../.venv/bin/python 02.bench_transformer_ffn.py    # 前向 vs 反向
../.venv/bin/python 03.calc_gpt2_params.py           # GPT-2 参数量估算
```
