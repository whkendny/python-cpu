"""预训练一次，三个任务各接一个小分类头：PPMI + SVD 词向量的 few-shot 表现。

════════════════════════════════════════════════════════════════════════
本脚本是什么（对比 02.bow_baseline.py）
════════════════════════════════════════════════════════════════════════

02 脚本是"从零学"基线：每个任务各学各的 bag-of-words 特征 + softmax 头。
本脚本是"预训练 + 微调"范式的最小实现：

  阶段 ① 预训练（无标签，只做一次）：
    造 3000 条没有任何标签的合成句子 → PPMI + SVD → 给每个词压成 6 维稠密向量
    这 3000 条只是"看看词常跟谁一起出现"，不需要人给标签。

  阶段 ② 微调（带标签，三个任务各做各的）：
    把一条句子里的所有词向量取平均 → 得到这条句子的 6 维特征
    在这份特征上训练 softmax 分类头（只有这一层的参数从零学习）

关键：① 的词向量被三个任务**共享**。只有 ② 的分类头是每个任务单独训练的。
这就是 LLM "预训练基座 + 少量样本微调" 的核心思想——
通用知识（词向量）一次学到，任务特定知识（分类头）用少量数据适配。

════════════════════════════════════════════════════════════════════════
与 02.bow_baseline.py 的核心差异（这两行改变了一切）
════════════════════════════════════════════════════════════════════════

  E = pretrain(pre)                         ← 02 没有这行：02 根本不预训练
  table(lambda d: E[d].mean(1))             ← 特征不是 bag()，而是"词向量取平均"

  - E[d]：d 是一个 (句子数, length) 的词下标矩阵；E 是 (词表大小, dim) 的词向量矩阵
    用 numpy 花式索引把 d 里每个词下标查成对应的 6 维向量 → (句子数, length, dim)
  - .mean(1)：沿 length 轴对一条句子里所有词向量做平均 → (句子数, dim)
    这就是"词袋"的稠密版——抛弃词序，用平均聚合句内所有词的语义

════════════════════════════════════════════════════════════════════════
为什么预训练对 few-shot 有帮助（本脚本的实验结论）
════════════════════════════════════════════════════════════════════════

              每类 2条     每类 5条    每类 20条    每类100条
              ──────── 对比 ↓ ──────────────────────────────

  02 baseline:
  话题(4选1)   0.78        0.91        0.98        0.99
  室内/室外     0.74        0.86        0.97        0.99
  团队/个人     0.71        0.85        0.97        0.99

  本脚本（pretrained）:
  话题(4选1)   0.99        0.99        0.99        0.99    ← 从 0.78 → 0.99，巨大提升
  室内/室外     0.86        0.96        0.99        0.99    ← 从 0.74 → 0.86
  团队/个人     0.80        0.96        0.99        0.99    ← 从 0.71 → 0.80

  观察：
  1) 话题分类（4选1）提升最猛：2 条样本就 0.99
     因为 oven / guitar / passport 这些词的词向量"本来就各自成团"，
     分类头只需在 6 维空间里画一条边界线就能分对，几乎不需要样本学习。
  2) 抽象二分类（室内/室外、团队/个人）提升次之：预训练词向量给了
     softmax 一个更好的起点（厨房词向量聚在一起，足球词聚在一起），
     但"室内 vs 室外"这种抽象边界还是需要一些标签样本来画。
  3) 100 条样本时两者都到 0.99——数据充足时，预训练的边际收益消失。

════════════════════════════════════════════════════════════════════════
关于词向量"学到了什么"：近邻可视化
════════════════════════════════════════════════════════════════════════

脚本里会打印两个词的 Top-5 近邻：

  oven 的近邻：  ['grill', 'salt', 'broth', 'yeast', 'pepper']   ← 全是厨房词
  guitar 的近邻：['encore', 'chord', 'concert', 'chorus', 'studio'] ← 全是音乐词

这说明 PPMI + SVD 真的学到了话题聚类——同一话题的词在 6 维空间里距离近，
不同话题的词距离远。也解释了为什么话题分类在 2 条样本时就 0.99：
每个话题的词向量自然成团，分类头只需一个线性边界就能分开。

════════════════════════════════════════════════════════════════════════
与 02 共享的部分（make_docs / bag / pretrain / fit / trial / table）
════════════════════════════════════════════════════════════════════════

这些函数与 02.bow_baseline.py 几乎完全相同，只是把 pretrain() 的注释
简化了（02 里有完整的数学推导）。这里重复保留是为了让脚本独立可运行。
建议理解时对照 02 的详细注释看。
"""

import numpy as np

# ═════════════════════════════════════════════════════════════════════════
# 与 02.bow_baseline.py 完全相同的合成数据设计（4 话题 × 24 词）
# ═════════════════════════════════════════════════════════════════════════

TOPICS = {
 "kitchen": "oven flour butter sugar whisk simmer bake recipe spoon pan dough onion garlic sauce knife salt pepper stew roast grill yeast skillet broth zest".split(),
 "soccer": "goal striker referee penalty pitch midfield corner tackle dribble keeper league offside header cleats captain stadium season coach whistle assist defender kickoff trophy fans".split(),
 "music": "guitar drummer chorus melody rhythm concert lyrics album singer piano tempo band chord stage record violin bass playlist encore harmony studio solo track microphone festival".split(),
 "travel": "passport airport luggage hotel ticket flight hostel tourist beach museum train visa map backpack island cruise itinerary boarding customs suitcase souvenir taxi harbor guide".split(),
}

names = list(TOPICS)
vocab = [w for t in names for w in TOPICS[t]]   # 4 × 24 = 96 个词的总词表（TOPICS 值已是 list）
V = len(vocab)                                          # 词表大小 = 96


# ═════════════════════════════════════════════════════════════════════════
# 以下函数与 02 脚本完全相同，详细数学推导见 02.bow_baseline.py 的注释
# 这里只给简述，保持脚本独立可运行
# ═════════════════════════════════════════════════════════════════════════

def make_docs(n, length, rng, topics=(0, 1, 2, 3), vmax=V, noise=0.2):
    """造合成句子：每个词 80% 来自所属话题、20% 随机噪声。"""
    ts = rng.choice(topics, n)
    docs = np.zeros((n, length), int)
    for k, t in enumerate(ts):
        own = rng.random(length) > noise
        docs[k] = np.where(own, rng.integers(0, 24, length) + 24 * t, rng.integers(0, vmax, length))
    return docs, ts

def bag(docs):
    """最简单的词袋特征：每条句子 → V 维 0/1 向量。"""
    B = np.zeros((len(docs), V))
    for k, d in enumerate(docs): B[k, d] = 1
    return B

def pretrain(docs, dim=6):
    """PPMI + SVD 预训练：把每个词压成 dim 维稠密向量。

    完整数学推导见 02.bow_baseline.py 的 pretrain() 注释。
    核心五步：词袋 → 共现矩阵 → 去对角线 → PPMI → SVD 降维。
    返回 shape (V, dim) 的词向量矩阵 E，每行是 vocab[i] 的向量。
    """
    B = bag(docs); C = B.T @ B; np.fill_diagonal(C, 0)
    tot = C.sum(); r = C.sum(1, keepdims=True) + 1e-9
    ppmi = np.where(C > 0, np.maximum(np.log((C * tot + 1e-9) / (r * r.T)), 0), 0)
    U, S, _ = np.linalg.svd(ppmi)
    E = U[:, :dim] * np.sqrt(S[:dim])
    return 3 * E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

def fit(X, y, k, steps=300, lr=0.5, l2=1e-3):
    """softmax 回归分类头，从零梯度下降训练。返回 lambda clf。"""
    W = np.zeros((X.shape[1], k)); Y = np.eye(k)[y]
    for _ in range(steps):
        P = np.exp(X @ W); P /= P.sum(1, keepdims=True)
        W -= lr * (X.T @ (P - Y) / len(X) + l2 * W)
    return lambda Xn: (Xn @ W).argmax(1)


# ═════════════════════════════════════════════════════════════════════════
# 三个下游任务定义 + 四种 few-shot 设置
# 与 02 脚本完全相同（上帝标签从话题推导）
# ═════════════════════════════════════════════════════════════════════════

# 每个任务是 [topic_id → label] 的映射
TASKS = {"话题(4选1)": [0, 1, 2, 3], "室内/室外": [0, 1, 0, 1], "团队/个人": [0, 1, 1, 0]}
SHOTS = (2, 5, 20, 100)   # 四种 few-shot 设置


def trial(seed, m, k, n, feat):
    """一次试验：造测试集 + 造训练集 + 用 feat 提特征 + fit 训练 + 返回准确率。

    feat 参数是关键：02 传 bag（96 维稀疏词袋），本脚本传
    lambda d: E[d].mean(1)（6 维稠密词向量平均）。
    trial() 本身不关心 feat 是什么，只负责"给我特征，我跑分类头"。
    这就实现了"预训练一次，三个任务共用"——E 在外面算好，
    三个任务各用各的 feat 闭包，共享同一份 E。
    """
    r = np.random.default_rng(100 + seed)
    test_d, test_t = make_docs(300, 6, r)
    tr, ys = [], []
    for lab in range(k):
        while ys.count(lab) < n:
            d, t = make_docs(1, 6, r)
            if m[t[0]] == lab: tr.append(d[0]); ys.append(lab)
    clf = fit(feat(np.array(tr)), np.array(ys), k)
    return (clf(feat(test_d)) == np.array(m)[test_t]).mean()


def table(feat, trials=20):
    """跑完整对比表：每个任务 × 每种 shots × 20 次重复，打印均值和范围。"""
    print("任务        " + "".join(f"每类{n:>3}条        " for n in SHOTS))
    out = {}
    for task, m in TASKS.items():
        k = len(set(m)); row = []
        for n in SHOTS:
            a = [trial(s, m, k, n, feat) for s in range(trials)]
            row.append(f"{np.mean(a):.2f} ({min(a):.2f}-{max(a):.2f})")
            out[(task, n)] = np.mean(a)
        print(f"{task:<10}" + "  ".join(row))
    return out


# ═════════════════════════════════════════════════════════════════════════
# 核心部分：预训练一次，三个任务共用
# ═════════════════════════════════════════════════════════════════════════

# ── 阶段 ①：无标签预训练 ──────────────────────────────────────────
# 造 3000 条合成句子（没给任何话题标签），让 pretrain() 纯靠词共现统计
# 给每个词压成 6 维向量。这是"通用知识"的来源。
rng = np.random.default_rng(0)
pre, _ = make_docs(3000, 8, rng)           # 3000 句话 × 8 词，没有标签，只有句子本身
E = pretrain(pre)                          # pretrain() 只读 pre，不读任何标签
# E 的 shape = (V, dim) = (96, 6)，每一行是 vocab[i] 的词向量
# E 在三个任务之间完全共享——预训练只做这一次

# ── 验证预训练效果：看"近邻"是不是语义相关 ─────────────────────────
# E @ E[vocab.index(w)]：词向量和"w 的词向量"做点积，得到每个词和 w 的余弦相似度
# （因为 E 已做行归一化，L2 范数=1，点积=余弦相似度）
# np.argsort(-sim) 把相似度从大到小排，取 [1:6] 跳过 w 自己（相似度必然最大）
for w in ("oven", "guitar"):
    sim = E @ E[vocab.index(w)]            # (96,)：每个词和 w 的相似度
    top5 = np.argsort(-sim)[1:6]           # 跳过第 0 名（自己），取接下来 5 个的下标
    print(w, "的近邻：", [vocab[i] for i in top5])
# 典型输出：
#   oven   的近邻：['grill', 'salt', 'broth', 'yeast', 'pepper']   ← 全是厨房词
#   guitar 的近邻：['encore', 'chord', 'concert', 'chorus', 'studio'] ← 全是音乐词
# 这证明 PPMI + SVD 真的学到了话题聚类结构

print("预训练：3000 句话读一次；之后三个任务共用这份词向量，各自只学一个小头\n")

# ── 阶段 ②：三个任务各自训练分类头 ────────────────────────────────
# 这里只传一个 lambda 当特征函数，它做两件事：
#   E[d]        → 花式索引：d 是 (batch_size, length) 的词下标矩阵
#                 查成 (batch_size, length, dim) 的词向量张量
#   .mean(1)    → 沿 length 轴平均 → (batch_size, dim) 的句子表示
#
# 与 02 脚本的 bag() 对比：
#   02:  bag()  → (batch_size, 96)    稀疏、无语义、每个词一个独立维度
#   03:  E[d].mean(1) → (batch_size, 6)   稠密、有语义、所有词共享 6 维空间
table(lambda d: E[d].mean(1))

# ── 关键对比 ──────────────────────────────────────────────────────
#
#              每类 2条     每类 5条    每类 20条    每类100条
#   02 baseline bag-of-words:
#     话题(4选1)   0.78        0.91        0.98        0.99
#     室内/室外     0.74        0.86        0.97        0.99
#     团队/个人     0.71        0.85        0.97        0.99
#
#   本脚本 pretrained word vectors:
#     话题(4选1)   0.99        0.99        0.99        0.99    ← 2条就拉满！
#     室内/室外     0.86        0.96        0.99        0.99
#     团队/个人     0.80        0.96        0.99        0.99
#
# 预训练带来的提升主要体现在 few-shot（特别是 2 条）场景，数据充足时两者持平。
# 这就是 LLM "预训练基座 + 微调"范式的动机：预训练贵但只做一次，
# 之后每个新任务只需极少量标注就能适配。
