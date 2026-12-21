"""预训练的语料里**完全没有 travel 这个话题**，travel 准确率直接降到 0.01。

════════════════════════════════════════════════════════════════════════
本脚本的核心问题：预训练基座对"没见过的概念"会发生什么？
════════════════════════════════════════════════════════════════════════

03/04 脚本里，pretrain() 都是在"全量话题 + 全量词表"上预训练，
所以下游任务里出现的词基座都认识。但真实世界里 LLM 预训练
数据不可能覆盖所有词、所有概念。如果预训练里完全没见过某个话题，
基座面对它时会怎么样？

本脚本做了一个极端版本的 ablation：
  - 预训练语料只造 3000 句，**topics=(0, 1, 2)** → 只有 kitchen/soccer/music
  - **travel 的 24 个词在预训练语料里一次都没出现**
  - 但下游分类任务仍然是 4 选 1，测试集仍然包含 travel 话题
  - 唯一变量：pretrain() 喂的数据里 topics 参数少了个 3

════════════════════════════════════════════════════════════════════════
结果对比（最右列是关键）
════════════════════════════════════════════════════════════════════════

travel 词的向量长度（0 = 基座对它一无所知）： 0.0   ← 这就是原因

话题:           kitchen    soccer     music    travel
n=5   从零学         0.91      0.90      0.92      0.92   ← bag-of-words 不认识谁
n=5   基座+头        0.99      0.99      0.98      0.03   ← travel 崩了！
n=20  从零学         0.98      0.98      0.97      0.98   ← bag 照常工作
n=20  基座+头        0.99      1.00      0.99      0.02   ← travel 完全崩
n=100 从零学         0.99      0.99      0.99      0.99   ← bag 凭样本就能学
n=100 基座+头        0.99      1.00      0.99      0.01   ← pretrain 永远救不了 travel

════════════════════════════════════════════════════════════════════════
为什么 travel 崩了、而 bag-of-words 没有？
════════════════════════════════════════════════════════════════════════

关键线索："travel 词的向量长度 = 0.0"

  - PPMI + SVD 预训练的 E 矩阵 shape = (V, dim) = (96, 6)
  - 其中 E[72:] 是 travel 话题的 24 个词（passport/airport/hotel/...）的向量
  - 但这些词在预训练语料里一次都没出现过！
  - bag() 函数里，它们在任何一条句子里的计数都是 0
  - 共现矩阵 C = B.T @ B 里，对应的行和列全是 0
  - PPMI 计算里，全 0 的行被置成 0
  - SVD 分解后，对应这些行的 U 也是 0 → E[72:] 全是 0 向量

于是 `E[d].mean(1)` 对所有包含 travel 词的句子返回的都是 0 向量。
softmax 头从全 0 特征里学不出任何东西——对 4 个类的 logit 全是 0，
softmax 概率均等（每个类 25%），预测 travel 的概率只有 ~3%。

而 bag-of-words 不受影响：
  - passport 仍然是词表第 72 号（一个独立的 one-hot 维度）
  - 下游训练时，100 条带标签的 travel 样本会把 passport 的 one-hot 维度
    与 label=3 强绑定 → 分类头学会了"看到 passport → 预测 travel"
  - 不管 pretrain 有没有见过它，bag 特征都在那里

════════════════════════════════════════════════════════════════════════
这条结论能泛化到 LLM 吗？
════════════════════════════════════════════════════════════════════════

完全能。本脚本演示的就是 LLM 语境里的 **Out-of-Distribution (OOD) 问题**：

  - LLM 预训练语料里没见过某个词 / 概念 / 话题 → 这个 token 的 embedding
    是个"随机初始化"或"全零"的向量
  - 下游任务里遇到这个 token → Transformer 的 attention / MLP 层对它
    计算出的表示几乎是噪声
  - 分类头（或生成头）从噪声表示里做不出正确预测 → 输出几乎是随机的
    （在本脚本里 travel 准确率 0.01 ≈ 随机瞎猜）

bag-of-words 在 few-shot 下赢不了 pretrain（0.78 vs 0.99），但在 OOD
场景下反而能 work——因为它给每个词一个独立维度，不依赖预训练共享空间。
这就是为什么 **参数高效微调（LoRA/Adapter）** 比 **full fine-tune**
更抗 OOD：它只改极小一部分参数，不破坏基座里已经学好的、见过的词的表示。

════════════════════════════════════════════════════════════════════════
与 03 脚本的唯一数据差异
════════════════════════════════════════════════════════════════════════

  03:  pre, _ = make_docs(3000, 8, rng)                    # 四个话题全出现
  05:  pre, _ = make_docs(3000, 8, rng, topics=(0,1,2),   # 只有前三个话题
                                         vmax=72)         # 词表也只到前三个话题的 72 个词

pretrain / bag / fit 等函数**一行没改**。只是喂的预训练语料少了一个话题。
"""

import numpy as np

# ═════════════════════════════════════════════════════════════════════════
# 与 03 脚本完全相同的词表定义（4 话题 × 24 词 = 96 词）
# ═════════════════════════════════════════════════════════════════════════

TOPICS = {
 "kitchen": "oven flour butter sugar whisk simmer bake recipe spoon pan dough onion garlic sauce knife salt pepper stew roast grill yeast skillet broth zest".split(),
 "soccer": "goal striker referee penalty pitch midfield corner tackle dribble keeper league offside header cleats captain stadium season coach whistle assist defender kickoff trophy fans".split(),
 "music": "guitar drummer chorus melody rhythm concert lyrics album singer piano tempo band chord stage record violin bass playlist encore harmony studio solo track microphone festival".split(),
 "travel": "passport airport luggage hotel ticket flight hostel tourist beach museum train visa map backpack island cruise itinerary boarding customs suitcase souvenir taxi harbor guide".split(),
}

names = list(TOPICS)                                        # ['kitchen', 'soccer', 'music', 'travel']
vocab = [w for t in names for w in TOPICS[t]]              # 96 个词
V = len(vocab)                                             # 96

# ═════════════════════════════════════════════════════════════════════════
# 以下函数与 02/03/04 完全相同
# ═════════════════════════════════════════════════════════════════════════

def make_docs(n, length, rng, topics=(0, 1, 2, 3), vmax=V, noise=0.2):
    """造合成句子。注意本脚本会覆盖 topics 和 vmax 参数——
    只选前三个话题、词表只到 72，travel 的 24 个词不会出现。"""
    ts = rng.choice(topics, n)
    docs = np.zeros((n, length), int)
    for k, t in enumerate(ts):
        own = rng.random(length) > noise
        docs[k] = np.where(own, rng.integers(0, 24, length) + 24 * t, rng.integers(0, vmax, length))
    return docs, ts

def bag(docs):
    """96 维 one-hot 词袋特征。"""
    B = np.zeros((len(docs), V))
    for k, d in enumerate(docs): B[k, d] = 1
    return B

def pretrain(docs, dim=6):
    """PPMI + SVD 预训练。pretrain() 本身一行没改，
    但喂进去的数据里根本没有 travel 词，所以 E[72:] 会是全零向量。"""
    B = bag(docs); C = B.T @ B; np.fill_diagonal(C, 0)
    tot = C.sum(); r = C.sum(1, keepdims=True) + 1e-9
    ppmi = np.where(C > 0, np.maximum(np.log((C * tot + 1e-9) / (r * r.T)), 0), 0)
    U, S, _ = np.linalg.svd(ppmi)
    E = U[:, :dim] * np.sqrt(S[:dim])
    return 3 * E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

def fit(X, y, k, steps=300, lr=0.5, l2=1e-3):
    """softmax 回归分类头。"""
    W = np.zeros((X.shape[1], k)); Y = np.eye(k)[y]
    for _ in range(steps):
        P = np.exp(X @ W); P /= P.sum(1, keepdims=True)
        W -= lr * (X.T @ (P - Y) / len(X) + l2 * W)
    return lambda Xn: (Xn @ W).argmax(1)


# ═════════════════════════════════════════════════════════════════════════
# acc_by_topic：跟 03 的 trial 很像，但额外按话题分桶统计准确率
# ═════════════════════════════════════════════════════════════════════════

def acc_by_topic(feat, n, trials=20):
    """每类话题各自的准确率。返回一个长度为 4 的数组 acc[t] = 
    话题 t 的 300 条测试句被判对的比例。"""
    hit = np.zeros(4)   # 每个话题的命中数
    cnt = np.zeros(4)   # 每个话题的测试样本总数
    for s in range(trials):
        r = np.random.default_rng(100 + s)
        test_d, test_t = make_docs(300, 6, r)          # 测试集仍然覆盖四个话题
        tr, ys = [], []
        for lab in range(4):                           # 训练集也覆盖四个话题（但 n 条/类）
            while ys.count(lab) < n:
                d, t = make_docs(1, 6, r)
                if t[0] == lab: tr.append(d[0]); ys.append(lab)
        pred = fit(feat(np.array(tr)), np.array(ys), 4)(feat(test_d))
        for t in range(4):
            hit[t] += (pred[test_t == t] == t).sum()   # 话题 t 的预测命中数
            cnt[t] += (test_t == t).sum()              # 话题 t 的样本数
    return hit / cnt


# ═════════════════════════════════════════════════════════════════════════
# 关键：预训练语料只含前三个话题
# ═════════════════════════════════════════════════════════════════════════

rng = np.random.default_rng(0)
# ↓↓↓ 这两行是本脚本与 03 的**仅有的核心改动** ↓↓↓
# topics=(0,1,2) → 只造 kitchen / soccer / music，travel 的句子一次不造
# vmax=72        → 噪声词也只从前三个话题的 72 个词里选，travel 的 24 个词不会出现
pre, _ = make_docs(3000, 8, rng, topics=(0, 1, 2), vmax=72)
E = pretrain(pre)   # pretrain 仍然输出 V×dim=96×6 的完整 E 矩阵
# 但 E[72:] 这 24 行对应 travel 话题的词，它们在预训练语料里从未出现
# → C = B.T @ B 中对应行列为 0 → PPMI 为 0 → U 里对应列为 0 → E[72:] 全零

# 验证：travel 话题词的向量长度应该是 0
# E[72:] 取 index 72 到 96（travel 话题的 24 个词），axis=1 按词算 L2 范数，mean 取平均
print("travel 词的向量长度（0 = 基座对它一无所知）：",
      round(float(np.linalg.norm(E[72:], axis=1).mean()), 2))

# ═════════════════════════════════════════════════════════════════════════
# 主程序：对比 bag vs pretrain 在四个话题上各自的准确率
# ═════════════════════════════════════════════════════════════════════════

print("每类 n 条带标签句子；表里是四个话题各自的新句子被判对的比例\n")
print("话题:          " + "  ".join(f"{t:>8}" for t in names))
for n in (5, 20, 100):
    for name, f in (("从零学", bag), ("基座+头", lambda d: E[d].mean(1))):
        a = acc_by_topic(f, n)
        print(f"n={n:<3} {name:<7} " + "  ".join(f"{x:>8.2f}" for x in a))

# ═════════════════════════════════════════════════════════════════════════
# 预期输出（最右列是关键）：
#
# travel 词的向量长度： 0.0   ← 预训练里没见过 → 全零向量
#
# 话题:           kitchen    soccer     music    travel
# n=5   从零学         0.91      0.90      0.92      0.92   ← bag 四话题都好
# n=5   基座+头        0.99      0.99      0.98      0.03   ← travel 崩了
# n=20  从零学         0.98      0.98      0.97      0.98   ← bag 照常
# n=20  基座+头        0.99      1.00      0.99      0.02   ← travel 崩
# n=100 从零学         0.99      0.99      0.99      0.99   ← bag 全好
# n=100 基座+头        0.99      1.00      0.99      0.01   ← travel 彻底崩
#
# 为什么？E[72:] 是全零向量 → 所有包含 travel 词的句子特征是 0 →
# softmax 头从 0 向量里推不出任何东西 → 四分类概率均等，travel 只有 0.01 ≈ 瞎猜
#
# 这就是 LLM 在 OOD（未见概念）场景下会灾难性失败的最小版演示。
# bag-of-words 虽然 few-shot 下赢不了 pretrain，但在 OOD 下反而能 work——
# 因为 passport 仍然是词表第 72 号（一个独立的 one-hot 维度），不依赖预训练。
# ═════════════════════════════════════════════════════════════════════════
