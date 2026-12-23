# Day 04：视觉和音频的量化

本章的核心问题——**图像和音频怎么变成 LLM 能处理的 token？** 答案是：先切块（patchify），再离散化（VQ, Vector Quantization）。

---

## 四个脚本的分工

| 脚本 | 做什么 | 核心价值 |
|------|--------|---------|
| `01.vit_patchify.py` | ViT patchify：图像切块 | 把 2D 图像切成固定大小的 patch，展平成 1D 序列 |
| `02.vq_codebook.py` | VQ 视觉词表 | 学习一个离散码本，把连续向量映射到最近的码本条目 |
| `03.audio_vq.py` | 音频 VQ | 把音频频谱图用 VQ 离散化 |
| `04.prompt_vs_heads.py` | prompt 与多头对比 | 对比 prompt（in-context）vs 多头分类头的效果 |

---

## 核心概念

### ViT Patchify

```
图像 (H, W, C) → 切成 (H/p × W/p) 个 patch → 每个 patch 展平成 1D 向量
```

- p 是 patch 大小（通常 16×16）
- 展平后变成序列："图像 tokens"，类似文本 tokens
- 这就是 ViT（Vision Transformer）的输入预处理

### VQ（Vector Quantization）

```
连续向量 z → 找最近的码本条目 e_k → 输出 e_k
```

- 码本是一个可学习的离散字典：{e₁, e₂, ..., e_K}
- K 通常 512~1024
- 把连续的视觉/音频特征离散化，变成"视觉 tokens"
- 对应现代模型：VQ-VAE、SoundStream、EnCodec

---

## 运行

```bash
cd day04
../.venv/bin/python 01.vit_patchify.py       # ViT patchify
../.venv/bin/python 02.vq_codebook.py        # VQ 视觉词表
../.venv/bin/python 03.audio_vq.py          # 音频 VQ
../.venv/bin/python 04.prompt_vs_heads.py    # prompt vs 多头对比
```
