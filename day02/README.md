# Day 02：分词——BPE 和 n-gram 自回归

本章的核心问题——**LLM 怎么读文本？** 答案分两步：先用 BPE（Byte Pair Encoding）把文本切成 token，再用 n-gram 统计共现频率来预测下一个 token。这是 LLM 最小版的原理演示。

---

## 六个脚本的分工

| 脚本 | 做什么 | 核心价值 |
|------|--------|---------|
| `01.bpe_tokenizer.py` | BPE 分词器实现 | 从字符对合并到词表构建 |
| `02.bpe_multilingual.py` | 多语言 BPE | 同一套 BPE 处理中英文 |
| `03.bpe_scaling.py` | BPE 规模缩放 | 词表大小 vs 压缩率的权衡 |
| `04.bpe_presegmented.py` | BPE 预分段 | 空格/标点先分段再 BPE |
| `05.ngram_autocomplete.py` | n-gram 自动补全 | 根据上文预测下一个词 |
| `06.ngram_k_sweep.py` | n-gram k 值扫描 | k=1/2/3/4 的准确率对比 |

---

## 核心概念

### BPE（Byte Pair Encoding）

BPE 的核心思想：**反复合并最常见的相邻字符对**。

```
初始：a b c a b d a b c
合并最常见的 "ab" → ab c ab d ab c
再合并 "abc" → abc d abc
```

- 优点：词表可控（几千到几万），不需要穷举所有词
- 对应现代 LLM：GPT / Llama 都用 BPE 变体分词

### n-gram 自回归

n-gram 模型：根据上文 n-1 个 token 预测下一个 token 的概率。

```
P(w₃ | w₁, w₂) = count(w₁, w₂, w₃) / count(w₁, w₂)
```

- k=1（unigram）：只看词频分布
- k=2（bigram）：看相邻两个词的共现
- k=3（trigram）：看三个词的共现

k 越大，上下文越丰富，但数据稀疏问题越严重（很多组合没出现过）。

---

## 运行

```bash
cd day02
../.venv/bin/python 01.bpe_tokenizer.py        # BPE 分词器
../.venv/bin/python 02.bpe_multilingual.py      # 多语言 BPE
../.venv/bin/python 03.bpe_scaling.py          # BPE 规模缩放
../.venv/bin/python 04.bpe_presegmented.py     # BPE 预分段
../.venv/bin/python 05.ngram_autocomplete.py   # n-gram 自动补全
../.venv/bin/python 06.ngram_k_sweep.py         # n-gram k 值扫描
```
