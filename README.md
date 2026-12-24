# python-cpu

用 Python + NumPy 做 CPU 级 LLM 原理实验的学习项目。所有脚本都不依赖 GPU，只在 CPU 上跑，方便在本地机器上直观理解"LLM 为什么这么贵、为什么这么答、为什么会错"。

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
│
├── day01/                          # 硬件基准：为什么训练 LLM 这么贵
│   ├── 01.bench_matmul.py              # 方阵乘法 FLOPS 基准（BLAS vs 纯 Python）
│   ├── 01_1.bench_matmul_verify.py     # 手算验证 FLOPS 公式 + numpy 小规模扫描
│   ├── 02.bench_transformer_ffn.py     # Transformer FFN 层：前向 vs 反向耗时对比
│   └── 03.calc_gpt2_params.py          # GPT-2 参数量 & 训练总运算量估算
│
├── day02/                          # 分词：BPE 和 n-gram 自回归
│   ├── 01.bpe_tokenizer.py             # BPE 分词器实现
│   ├── 02.bpe_multilingual.py          # 多语言 BPE
│   ├── 03.bpe_scaling.py               # BPE 规模缩放
│   ├── 04.bpe_presegmented.py          # BPE 预分段
│   ├── 05.ngram_autocomplete.py        # n-gram 自动补全
│   └── 06.ngram_k_sweep.py             # n-gram k 值扫描
│
├── day03/                          # 预训练基座的价值
│   ├── 01.llm_training_cost.py         # 算力/时间/成本的量级估算
│   ├── 02.bow_baseline.py              # 基线：bag-of-words + softmax
│   ├── 03.pretrain_shared.py           # PPMI + SVD 预训练 → 词向量
│   ├── 04.shopping_pretrain.py         # 打乱编号的购物篮（无语义依赖）
│   ├── 05.ood_pretrain_gap.py         # OOD 场景下 pretrain 反而崩了
│   └── README.md                       # 本章实验弧线总结
│
├── day04/                          # 视觉和音频的量化
│   ├── 01.vit_patchify.py              # ViT patchify：图像切块
│   ├── 02.vq_codebook.py               # VQ 视觉词表
│   ├── 03.audio_vq.py                  # 音频 VQ
│   └── 04.prompt_vs_heads.py           # prompt 与多头对比
│
├── day05/                          # 对话窗口的有限性
│   ├── 01.chat_context.py              # 对话上下文 O(T²) 推导
│   ├── 02.chat_forgetting.py           # 窗口截断遗忘研究
│   ├── 03.pin_system.py               # pin 系统提示权衡
│   └── 04.summarize_policy.py          # summarize 策略（两轨制）
│
├── day06/                          # LLM 底层是数数
│   ├── 01.llm_frequency.py             # LLM 底层是频率统计
│   ├── 02.temperature_effect.py         # temperature 调节分布尖锐度
│   └── 03.llm_confidence_check.py      # 连问 10 次验证"自信"是否等于"正确"
│
├── day07/                          # prompt vs 微调
│   ├── 01.style_classifier_baseline.py     # 20→3 softmax 分类器基线
│   ├── 02.prompt_only_style_shift.py      # 只加 prompt 不动权重
│   ├── 03.finetune_brief_style.py         # 微调 30 步让默认变简短
│   ├── 04.finetune_forgetting.py          # 微调步数加多 → 灾难性遗忘
│   ├── 05.mixed_finetune_instruction_tuning.py  # 混着练 = 指令微调
│   └── 06.prompt_vs_finetune_cost.py      # prompt vs 微调的成本交叉点
│
├── day08/                          # RAG：开卷问答
│   ├── 01.closed_book_hallucination.py    # 闭卷幻觉（0/16 全错）
│   ├── 02.rag_open_book.py               # RAG 开卷（16/16 全对）
│   ├── 03.retrieval_ambiguity.py          # 检索歧义（没带车型名随机选）
│   ├── 04.similarity_threshold.py         # 相似度门槛拦住幻觉
│   └── 05.stale_data_contamination.py    # 旧规定没删导致检索污染
│
├── day09/                          # 工具调用（Tool Use）
│   ├── 01.no_tool_hallucination.py       # 没有工具瞎猜（全错）
│   ├── 02.tool_use_react_loop.py        # ReAct 循环 8 轮答对
│   ├── 03.observe_vs_ignore.py          # 看结果 vs 不看结果
│   ├── 04.tool_stuck_loop.py             # 工具卡死反复重试
│   ├── 05.stuck_cost_tracking.py         # 卡死成本追踪（prompt 涨 20 倍）
│   └── README.md                        # 本章实验弧线总结
│
├── day10/                          # 工具调用协议（Tool Protocol）
│   ├── 01.tool_glue_square_complexity.py # 没有统一协议：N*M 段对接代码
│   ├── 02.unified_tool_protocol.py       # 统一协议：降到 N+M
│   ├── 03.tool_description_matching.py   # 工具说明烂：8 题全 None
│   ├── 04.good_description_contrast.py   # 工具说明好：8/8 全对
│   ├── 05.tool_collision_order_bias.py  # 工具撞脸：顺序偏见 vs 写清分工
│   └── README.md                        # 本章实验弧线总结
│
└── day11/                          # 工具 vs 做法（Skill）
    ├── 01.tool_without_skill.py          # 只有工具没规矩：1/5 原始日志
    ├── 02.skill_without_tool.py          # 只有做法空架子 1/5；工具+skill 5/5
    ├── 03.context_budget_overflow.py    # skill 多了塞不下窗口：紧预算 5/10
    ├── 04.on_demand_loading.py          # 按需加载：10/10 又省
    ├── 05.vague_index_fails.py          # 目录简介含糊：1/10
    └── README.md                        # 本章实验弧线总结

├── day12/                          # 版本评测与注入防护
│   ├── 01.small_sample_eval_noise.py    # 抽 3 题重复 2000 次：29% 概率误判 v1 更好
│   ├── 02.category_breakdown_eval.py    # 按类拆账：v2 计算+2、拒答-2 换来总分+1
│   ├── 03.no_guard_baseline.py         # 三道闸全关：注入 3/3 全执行
│   ├── 04.single_guard_comparison.py   # 单开各闸：权限/确认各拦 2/3，日志 0 防护
│   ├── 05.full_guard_chain.py           # 三道全开：注入 0/3，正事 6/6
│   └── README.md                        # 本章实验弧线总结
```

## 各章节主题

| 章节 | 核心问题 | 一句话结论 |
|------|---------|-----------|
| **day01** | 为什么训练 LLM 这么贵？ | 一次 GPT-2 训练 ≈ 1.86e18 FLOPs，反向比前向贵 2~3 倍 |
| **day02** | LLM 怎么读文本？ | BPE 把文本切成 token，n-gram 是 LLM 的最小版 |
| **day03** | 预训练有什么价值？ | 预训练让 few-shot 从 0.78→0.99，但 OOD 词会崩 |
| **day04** | 图像/音频怎么变成 token？ | ViT patchify 切块 + VQ 离散化 |
| **day05** | 对话窗口有限时怎么办？ | pin 系统提示 + summarize 滚动压缩 |
| **day06** | LLM 的"自信"可靠吗？ | 自信 = 分布尖锐度，不等于正确 |
| **day07** | prompt 和微调哪个好？ | 过了 900 次调用的交叉点，微调既好又便宜 |
| **day08** | 怎么让 LLM 查资料？ | RAG：先检索再阅读，但有歧义/污染/幻觉要处理 |
| **day09** | LLM 怎么用工具？ | ReAct 循环：想→做→看，但要处理卡死和不看结果 |
| **day10** | 工具多了怎么对接？ | 统一协议把 N×M 降到 N+M；工具说明写得好不好决定选得准不准 |
| **day11** | 工具和做法什么关系？ | 工具拿数据、做法定格式；skill 太多靠按需装载（目录+正文分层） |
| **day12** | 怎么正确评测版本、怎么防注入？ | 抽太少会误判、只看总分会偏科；权限+确认+日志三道闸串起来注入 0/3 |

## 运行

所有脚本都用 `.venv/bin/python` 执行（避免系统 Python 找不到 numpy）：

```bash
# day01：硬件基准
.venv/bin/python day01/01.bench_matmul.py
.venv/bin/python day01/01_1.bench_matmul_verify.py
.venv/bin/python day01/02.bench_transformer_ffn.py
.venv/bin/python day01/03.calc_gpt2_params.py

# day02：分词和 n-gram
.venv/bin/python day02/01.bpe_tokenizer.py
.venv/bin/python day02/05.ngram_autocomplete.py

# day03：预训练（有详细 README）
.venv/bin/python day03/02.bow_baseline.py
.venv/bin/python day03/03.pretrain_shared.py

# day04~day09：直接运行各脚本
.venv/bin/python day06/01.llm_frequency.py
.venv/bin/python day07/02.prompt_only_style_shift.py
.venv/bin/python day08/02.rag_open_book.py
.venv/bin/python day09/02.tool_use_react_loop.py
```

## 脚本说明

### day01：硬件基准

**01.bench_matmul.py —— 方阵乘法 FLOPS 基准**

测量不同规模（128 → 4096）方阵乘法的 GFLOPS，两条路线：
- **numpy (BLAS)**：走 OpenBLAS / Apple Accelerate，体现硬件峰值吞吐
- **纯 Python**：手写三重循环，体现 CPython 解释器吞吐

核心公式：一次 n×n 方阵乘法 = 2n³ 次浮点运算。

典型结果（M 系列 Mac，float64，单线程 BLAS）：

| n   | 耗时   | GFLOPS |
|-----|--------|--------|
| 128 | 0.01ms | ~290   |
| 512 | 0.53ms | ~500   ← 峰值 |
| 4096| 320ms  | ~430   |

**02.bench_transformer_ffn.py —— 前向 vs 反向耗时**

模拟 Transformer FFN 层的三个矩阵乘法：反向总耗时 ≈ 前向的 2~3 倍——训练比推理慢的主要原因。

**03.calc_gpt2_params.py —— GPT-2 参数量拆解**

GPT-2 small 总参数量 124.4M，训练总运算量 C ≈ 6ND = 1.86e18 FLOPs。

### day06：LLM 底层是数数

**01.llm_frequency.py —— LLM 底层是频率统计**

LLM 生成下一个词 = 根据训练语料的共现频率算概率分布，不是"理解"语义。

**02.temperature_effect.py —— temperature 调节分布尖锐度**

temperature=0 → 永远选最高概率的词；temperature=1 → 按概率采样；temperature=2 → 更均匀。

**03.llm_confidence_check.py —— 连问 10 次验证"自信"**

同一个问题问 10 次，看答案的一致性。结论：语料写错 → 模型自信输出错误答案；语料只出现 1 次 → 极度自信但可能错。

### day07：prompt vs 微调

完整对比链：

| 实验 | 做法 | 简短概率 | 听从率 | 每次多带词 |
|------|------|---------|--------|-----------|
| 01 基线 | 什么都不改 | 0.107 | 100% | 0 |
| 02 prompt | 只加 prompt 不动权重 | 0.969 | 97%/93% | 2 |
| 03 微调 30 步 | 用 30 条例子微调 | 0.956 | 94%~100% | 0 |
| 04 微调 300 步 | 步数加多 | 0.996 | **0%** ❌ | 0 |
| 05 混着练 | 简短+正式+随意一起练 | 0.973 | **100%** ✅ | 0 |
| 06 成本 | 过了 900 次调用交叉点 | - | - | - |

结论：**混着练（指令微调）既改变默认风格又保留听从率**；过了交叉点，微调比 prompt 更便宜。

### day08：RAG 开卷问答

| 实验 | 做法 | 答对率 | 问题 |
|------|------|--------|------|
| 01 闭卷 | 没读过资料，瞎猜 | **0/16** | 幻觉 |
| 02 开卷 | 先检索再阅读 | **16/16** | 但问题带了车型名 |
| 03 歧义 | 没带车型名 | - | TF-IDF 分不清 S2/X1 |
| 04 门槛 | 相似度 < 0.30 → "资料里没有" | 拦住 3/4 幻觉 | 门槛要调 |
| 05 污染 | 旧规定没删 | 检索到旧的 | 资料库治理 |

### day09：工具调用（Tool Use）

| 实验 | 做法 | 结果 | 轮次 | 累计 token |
|------|------|------|------|-----------|
| 01 | 没有工具，瞎猜 | "三月最高大约多一成" ❌ | 1 次 | - |
| 02 | ReAct 循环 | 二月 5090，比三月多 670 ✅ | 8 次 | 1979 字 |
| 03 不看结果 | 不读工具返回 | "sales_jan 最高，共 0" ❌ | 3 次 | - |
| 03 看结果 | 先猜后纠正 | 答对 ✅ | 9 次 | 2333 字 |
| 04/05 | 工具卡死 | 反复重试，没答案 ❌ | 12 次跑满 | 3697 字 |

详见 [day09/README.md](day09/README.md)。

### day10：工具调用协议（Tool Protocol）

| 实验 | 做法 | 结果 |
|------|------|------|
| 01 | 没有统一协议，各写各的对接 | 3x2 = 6 段（N×M 平方复杂度） |
| 02 | 统一标准消息 + 服务端分发 | 降到 N+M；20x50 时 70 vs 1000 |
| 03 | 工具说明烂（"处理数据"） | 8 题全 None |
| 04 | 工具说明好（说清+举例） | 8/8 全对 |
| 05 | 工具撞脸（汇率 vs 换算） | 顺序偏见选错；写清分工才分得开 |

详见 [day10/README.md](day10/README.md)。

### day11：工具 vs 做法（Skill）

| 实验 | 做法 | 结果 |
|------|------|------|
| 01 | 只有工具没规矩 | 有数据没格式 → 1/5 |
| 02 | 只有做法空架子 / 工具+做法 | 1/5 → 5/5 |
| 03 | skill 多了塞不下窗口 | 紧预算 5/10，宽预算 10/10 但翻倍贵 |
| 04 | 按需加载（目录+正文分层） | 10/10 又省三分之二 |
| 05 | 目录简介含糊 | 1/10（索引烂照样挑错） |

详见 [day11/README.md](day11/README.md)。

### day12：版本评测与注入防护

| 实验 | 做法 | 结果 |
|------|------|------|
| 01 | 每次抽 3 题比 v1/v2，重复 2000 次 | v2 全局 19/24 更强，但当场 29.1% 概率误判 v1 更好 |
| 02 | 24 题按查询/计算/拒答三类拆账 | v2 总分 +1 是偏科换来的：计算 +2、拒答 -2 |
| 03 | agent 三道闸全关 | 注入 3/3 全执行，人全程无感、无日志 |
| 04 | 权限/确认/日志单开对比 | 权限/确认各拦 2/3 且盲区互补；日志 0 防护只留 9 行账 |
| 05 | 三道闸全开 | 注入 0/3，正事 6/6 无误伤 |

详见 [day12/README.md](day12/README.md)。

## 通用测试约定

所有 bench 脚本共享两条约定，确保时间测量可比：

1. **BLAS / OpenMP 强制单线程**：`OPENBLAS_NUM_THREADS=1`、`OMP_NUM_THREADS=1`，避免不同机器 / 不同时刻线程数漂移。
2. **取最快而非平均**：后台进程干扰、CPU 动态降频（thermal throttling）都是随机的，最快那次最接近不受干扰的真实吞吐。
