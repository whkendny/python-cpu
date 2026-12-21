"""不用基座，从零学：用最简单的 bag-of-words 特征 + softmax 分类头，
在 4 个话题的合成语料上测试 few-shot 分类准确率。

════════════════════════════════════════════════════════════════════════
一、这个脚本在做什么
════════════════════════════════════════════════════════════════════════

这是"预训练 vs 不用预训练"对比实验的 **基线（baseline）** 部分。
所谓"从零学"，就是：
  - 特征 = 句子里出现了哪些词（96 维 bag-of-words），每个词对应一个 0/1 位
  - 模型 = 一层 softmax 分类头（本质是逻辑回归），用梯度下降从零训练
  - 每个任务各学各的：没有共享参数、没有预训练基座、没有任何"通用知识"

后面（同一章的其它脚本）会拿它和"预训练好的词向量 / Transformer 表示"
做对比，看同样的 few-shot 标注预算下，预训练能带来多大提升。

════════════════════════════════════════════════════════════════════════
二、三个下游任务（都是"上帝标签"）
════════════════════════════════════════════════════════════════════════

三个任务都由话题标签推导出来，因为我们造的是合成数据，知道每条句子
"真实"属于哪个话题，就能给每个任务贴绝对正确的标签：

  1) 话题分类（4 选 1）：标签 = 话题 id 本身
     kitchen=0, soccer=1, music=2, travel=3
  2) 室内/室外（二分类）：室内活动 vs 室外活动
     kitchen=室内(0), music=室内(0), soccer=室外(1), travel=室外(1)
  3) 团队/个人（二分类）：团队运动 vs 个人活动
     soccer=团队(1), travel=团队(1), kitchen=个人(0), music=个人(0)

════════════════════════════════════════════════════════════════════════
三、核心观察（这是本章要传达的结论）
════════════════════════════════════════════════════════════════════════

  - 每类 2 条样本（极端 few-shot）：话题识别 78%，二分类任务 ~70%
  - 每类 100 条样本：全部接近 99% —— 数据量够了就不需要预训练

结论：**预训练基座的价值主要体现在 few-shot 场景**。真实世界里带标签
样本往往很少（人工标注昂贵），这时用预训练好的特征（词向量 / 语义表示）
能比纯 bag-of-words 大幅提升；而当数据充足时，简单模型也能 work。

════════════════════════════════════════════════════════════════════════
四、附带的 pretrain() 函数
════════════════════════════════════════════════════════════════════════

脚本里还实现了一个 PPMI + SVD 的"传统词向量预训练"方法（pretrain()），
属于 2013 年 word2vec 出现前的经典做法。本脚本主实验只调用 bag()，
pretrain() 留作"传统预训练 vs 无预训练"的过渡对比，也顺带展示
"词共现 → 稠密向量"这条路是怎么走通的。
"""

import numpy as np

# ═════════════════════════════════════════════════════════════════════════
# 合成数据的设计：4 个话题 × 24 个语义关联词
# ═════════════════════════════════════════════════════════════════════════
# 每个话题挑了 24 个强相关的词（kitchen 里都是厨房/烘焙词，soccer 里都是
# 足球词……）。这些词是"词表种子"，也是合成句子的素材来源。
#
# 为什么要这么设计？
#   - 每个话题的词高度内聚 → "来自同一话题的词"之间有强共现信号，
#     这使得 bag-of-words 也能学到一定区分度（话题词本身就能标记话题）
#   - 不同话题的词几乎不重叠 → 话题边界清晰，便于贴上帝标签
#   - 4 × 24 = 96 个词 → 词表大小可控，特征维度固定为 96

TOPICS = {
 "kitchen": "oven flour butter sugar whisk simmer bake recipe spoon pan dough onion garlic sauce knife salt pepper stew roast grill yeast skillet broth zest".split(),
 "soccer": "goal striker referee penalty pitch midfield corner tackle dribble keeper league offside header cleats captain stadium season coach whistle assist defender kickoff trophy fans".split(),
 "music": "guitar drummer chorus melody rhythm concert lyrics album singer piano tempo band chord stage record violin bass playlist encore harmony studio solo track microphone festival".split(),
 "travel": "passport airport luggage hotel ticket flight hostel tourist beach museum train visa map backpack island cruise itinerary boarding customs suitcase souvenir taxi harbor guide".split(),
}

names = list(TOPICS)                                  # ["kitchen", "soccer", "music", "travel"]
# 把 4 个话题的词展平成一个大词表：先按话题顺序遍历，再按词遍历
vocab = [w for t in names for w in TOPICS[t]]         # 4 × 24 = 96 个词的总词表
V = len(vocab)                                        # 词表大小 = 96（也就是特征维度）


def make_docs(n, length, rng, topics=(0, 1, 2, 3), vmax=V, noise=0.2):
    """造合成句子：先定话题，每个词 80% 来自该话题、20% 是随机噪声词。

    为什么用合成数据而不是真实文本？
      因为要精确控制"句子来自哪个话题"，才能给每个任务贴绝对正确的
      上帝标签。真实文本里"这段话是什么话题"没有标准答案，无法做
      严格的监督学习评估。

    ── 参数 ──
      n:       造多少条句子
      length:  每条句子由几个词组成（本脚本固定 6）
      rng:     numpy 随机数生成器（传进来是为了让整个实验可复现）
      topics:  可选的话题 id 列表（默认 0~3，对应四个话题）
      vmax:    噪声词的最大下标（默认 V=96，即噪声词从全词表里抽）
      noise:   噪声比例（默认 0.2 → 80% 是话题词、20% 是噪声词）

    ── 返回 ──
      docs: shape (n, length) 的 int 矩阵，每个元素是词在 vocab 里的下标
            （取值 0..95，含义见 vocab 列表）
      ts:   shape (n,) 的 int 数组，每条句子被分配到的话题 id（0..3）

    ── 造一条句子的逻辑 ──
      1. 先随机抽一个话题 id t（rng.choice(topics)）
      2. 对这条句子的 length 个位置，逐个独立决定：
         - 80% 概率：从"话题 t 的 24 个词"里随机挑一个
           → 下标 = rng.integers(0, 24) + 24 * t
             因为话题 t 的词在 vocab 里占据 [24*t, 24*(t+1)) 这个区间
         - 20% 概率：从"全部 96 个词"里随机挑一个（引入噪声）
           → 下标 = rng.integers(0, vmax)
      3. 噪声让句子不完全纯净，避免分类任务 trivial（如果 100% 纯话题词，
         一个简单的"看哪个话题词出现最多"就 100% 分对了）

    ── 关键 numpy 技巧：np.where 做向量化分支 ──
      own = rng.random(length) > noise
        → 生成 length 个 [0,1) 随机数，> 0.2 的变成 True，否则 False
        → own 是一个 bool 数组，每个位置表示"这个词是不是走话题词"

      np.where(own, A, B)
        → 在 own 为 True 的位置取 A 的对应元素，False 的位置取 B 的对应元素
        → A 和 B 都是 shape (length,) 的数组，逐元素二选一
        → 这比 Python 里的 for + if 快得多（numpy 向量化）
    """
    ts = rng.choice(topics, n)       # 每条句子随机分配一个话题 id，shape (n,)
    docs = np.zeros((n, length), int)  # 预分配 (n, length) 的 int 矩阵

    for k, t in enumerate(ts):       # 逐条句子处理（n 通常不大，循环可接受）
        own = rng.random(length) > noise          # 每个词独立决定是否走噪声
        docs[k] = np.where(
            own,                                    # bool 掩码
            rng.integers(0, 24, length) + 24 * t,   # True → 从该话题 24 词里抽
            rng.integers(0, vmax, length),          # False → 从全词表抽（噪声）
        )
    return docs, ts


def bag(docs):
    """最简单的文本特征：bag-of-words（词袋模型，binary 版）。

    把每条句子变成一个 V 维的 0/1 向量：
      第 j 维 = 1  ⟺  词表里的第 j 个词在这条句子里出现过（至少一次）
      第 j 维 = 0  ⟺  没出现过

    ── 为什么叫"词袋"（bag-of-words）──
    因为它完全抛弃了词序。"Sam fixes the bike" 和 "the bike fixes Sam"
    会得到一模一样的向量（都是同样的词集合）。模型只看到"出现了哪些词"，
    看不到"词和词之间是什么顺序/关系"。这是它最大的局限。

    ── binary vs count 两种 bag-of-words ──
    这里是 binary（0/1）版本：同一个词出现多次也只记 1，不记次数。
    因为本脚本的句子很短（6 个词），且可能重复出现同一个话题词，
    用 0/1 能避免"同一个话题词出现两次"被误当成更强的信号。
    （如果要记次数，把 B[k, d] = 1 改成 B[k, d] += 1 即可）

    ── 实现：numpy 花式索引（fancy indexing）──
      B 是 (句子数, V) 的全零矩阵
      对第 k 条句子：docs[k] 是一个 length 维的词下标数组
      B[k, d] = 1  里的 d 是数组，numpy 会把 B 的第 k 行的这些列全部置 1
      因为置 1 是幂等操作（重复置 1 还是 1），天然得到 binary 版本
    """
    B = np.zeros((len(docs), V))         # 全零矩阵：shape (句子数, 96)
    for k, d in enumerate(docs):         # d 是第 k 条句子的词下标数组 (length,)
        B[k, d] = 1                       # 把第 k 行里"出现过的词"对应的列置 1
    return B


def pretrain(docs, dim=6):
    """经典"词向量"预训练：PPMI + SVD，给每个词压成 dim 维稠密向量。

    这是 word2vec / GloVe 出现之前（~2013 年）最主流的词表示方法，
    也是 NLP 从"稀疏 one-hot"走向"稠密语义向量"的关键一步。

    ── 核心思想 ──
    两个词如果经常出现在同一个句子里（共现），它们在语义上就相关。
    把这个"共现强度"量化成一个矩阵，再降维，就能得到有语义的稠密向量。

    ── 与 bag-of-words 的对比 ──
      bag-of-words: 每个词 = 1 个独立维度（稀疏、96 维、无语义）
      pretrain:     每个词 = dim 维稠密向量（本脚本 6 维）
                    语义相近的词向量更接近（'oven' 和 'kitchen' 距离近）

    ── 五步流程详解 ──
      ① B = bag(docs)          → 词袋矩阵，shape (句子数, V)
      ② C = B.T @ B            → 词-词共现矩阵，shape (V, V)
          C[i, j] = 词 i 和词 j 在同一句子里出现的次数
          （B 的每列代表一个词，B.T @ B 的第 (i,j) 元 = 词 i 列与词 j 列的内积
            = 同时含两个词的句子数）
      ③ 去掉对角线              → C[i, i]（词和自己的共现）没有信息量
      ④ 算 PPMI                → 把"共现次数"转成"互信息"，过滤掉随机共现
      ⑤ SVD 降维               → 从 (V, V) 矩阵里提取前 dim 个主方向当词向量

    ── PPMI（正点互信息）的数学推导 ──
      记 tot = Σ C（所有共现次数之和）
          r[i] = Σ_j C[i,j]（词 i 出现的总次数）

      两个词独立出现时的期望共现概率 = P(i)·P(j) = (r[i]/tot)·(r[j]/tot)
      实际观察到的共现概率          = P(i,j) = C[i,j] / tot

      PMI(i,j) = log( P(i,j) / (P(i)·P(j)) )
               = log( (C[i,j]/tot) / ((r[i]/tot)·(r[j]/tot)) )
               = log( C[i,j] · tot / (r[i] · r[j]) )

      代码里的 `(C * tot) / (r * r.T)` 正是 C[i,j]·tot / (r[i]·r[j])：
        - C * tot          → 逐元素乘标量
        - r * r.T          → r 是 (V,1)，r.T 是 (1,V)，外积得到 (V,V)，第(i,j)元 = r[i]·r[j]
      PMI > 0 表示"一起出现的概率 > 随机巧合"，< 0 表示"反而不如随机"。
      PPMI 取 max(PMI, 0)，把负值截断为 0（负互信息不可靠，通常丢弃）。

    ── SVD 降维的几何意义 ──
      ppmi 是一个 (V, V) 的对称半正定矩阵，SVD 分解：
        ppmi = U · S · Vᵀ
      U 的每一列是"词的语义主方向"，S 是每个方向的重要程度。
      取前 dim 列：E = U[:, :dim] · sqrt(S[:dim])
      相当于把每个词从 V 维投影到最重要的 dim 维子空间，保留主要语义信息。
      sqrt(S) 而不是 S，是一种"对称缩放"（把奇异值平均分给左右两边）。

    注意：本脚本主实验只调用 bag()，pretrain() 留作对比组，
    运行主程序时不会走到这里。
    """
    B = bag(docs)                                # ① 词袋矩阵 (n, V)
    C = B.T @ B                                  # ② 词-词共现矩阵 (V, V)
    np.fill_diagonal(C, 0)                       # ③ 对角线置 0（去掉自共现）

    tot = C.sum()                                # 所有共现次数之和（标量）
    r = C.sum(1, keepdims=True) + 1e-9           # 每行求和 → 每个词出现总次数
                                                 # keepdims=True 保持 (V,1) 形状，便于广播
                                                 # +1e-9 防止全 0 词导致除零

    # ④ PPMI = max( log(C·tot / (r·rᵀ)), 0 )，只在 C>0 处计算
    ppmi = np.where(
        C > 0,                                        # 只在共现过的地方算
        np.maximum(np.log((C * tot + 1e-9) / (r * r.T)), 0),  # max(PMI, 0)
        0,                                            # 没共现过 → 0
    )

    # ⑤ SVD 降维
    U, S, _ = np.linalg.svd(ppmi)              # 奇异值分解，U shape (V, V)
    E = U[:, :dim] * np.sqrt(S[:dim])          # 取前 dim 个主方向，缩放 → (V, dim)

    # 行归一化：把每个词向量除以其 L2 范数，得到单位长度向量
    # 归一化后，两个词向量的点积 = 余弦相似度，方便比较
    # 前面的 3 倍是经验缩放系数（让向量长度在一个合适的量级，不影响方向）
    return 3 * E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


def fit(X, y, k, steps=300, lr=0.5, l2=1e-3):
    """一个极小的 softmax 分类头（多类逻辑回归），从零开始梯度下降训练。

    ── 参数 ──
      X:     shape (n, d) 特征矩阵，n=样本数，d=特征维度（本脚本 d=96）
      y:     shape (n,) 标签数组，取值 0..k-1
      k:     类别数
      steps: 梯度下降迭代次数（默认 300，对这个小数据集足够收敛）
      lr:    学习率（默认 0.5，合成数据 + 小规模，这个值收敛快且稳）
      l2:    L2 正则系数（惩罚大的权重，防止在小样本上 overfit）

    ── 返回 ──
      一个 lambda 函数（sklearn Pipeline 风格）：
      输入特征矩阵 Xn → 输出预测标签（每行取概率最大的类别）

    ── softmax 回归的数学 ──
      模型：对第 i 个样本，logits 向量 s_i = Wᵀ x_i（即 X @ W 的第 i 行）
            概率    P_i[c] = exp(s_i[c]) / Σ_j exp(s_i[j])
      损失：交叉熵（对 one-hot 标签 Y）
            L = -(1/n) Σ_i Σ_c Y[i,c]·log P_i[c]

      梯度推导（关键，代码里的更新公式来源）：
            已知 dL/ds_i = P_i - Y_i（交叉熵对 logits 的经典梯度）
            再由链式法则 dL/dW = Xᵀ · (P - Y) / n
      加上 L2 正则项 λ·‖W‖²/2 的梯度 λ·W，最终：
            W ← W - lr · ( Xᵀ(P - Y)/n + λ·W )

      （这就是 softmax + 交叉熵的"漂亮性质"：梯度 = 预测概率 − 真实标签，
        和线性回归的"预测 − 真值"形式上完全一致，实现极其简洁。）

    ── one-hot 编码 ──
      Y = np.eye(k)[y]
        np.eye(k) 是 k×k 单位阵，[y] 用标签数组 y 做花式索引，
        取出每行 → 得到 (n, k) 的 one-hot 矩阵：Y[i, y[i]] = 1
    """
    W = np.zeros((X.shape[1], k))                 # 权重矩阵，shape (d, k)，全零初始化
    Y = np.eye(k)[y]                              # one-hot 编码真实标签，shape (n, k)

    for _ in range(steps):
        # 前向：算 logits → softmax 概率
        P = np.exp(X @ W)                         # X@W → (n,k) logits，exp 后是未归一化概率
        P /= P.sum(1, keepdims=True)              # 每行除以行和 → 得到 (n,k) 的 softmax 概率

        # 反向：梯度下降更新一步
        # X.T @ (P - Y) / n 是交叉熵对 W 的梯度，+ l2 * W 是 L2 正则项
        W -= lr * (X.T @ (P - Y) / len(X) + l2 * W)

    # 返回预测函数：Xn @ W 得 logits，argmax 取每行最大概率的下标当预测标签
    return lambda Xn: (Xn @ W).argmax(1)


# ═════════════════════════════════════════════════════════════════════════
# 三个下游任务 + 四种 few-shot 设置
# ═════════════════════════════════════════════════════════════════════════

# 每个任务是一张映射表 m，下标是话题 id（0=kitchen,1=soccer,2=music,3=travel），
# 值是该话题在这个任务里的标签。二分类任务通过"合并话题"来定义：
TASKS = {
    "话题(4选1)": [0, 1, 2, 3],   # 直接用话题 id 当标签 → 4 分类（每个话题一类）
    "室内/室外":   [0, 1, 0, 1],   # kitchen=0,music=0 → 室内；soccer=1,travel=1 → 室外
    "团队/个人":   [0, 1, 1, 0],   # soccer=1,travel=1 → 团队；kitchen=0,music=0 → 个人
}

# 四种 few-shot 设置：每个类别给多少条带标签的训练样本
SHOTS = (2, 5, 20, 100)   # 2 条=极端 few-shot；5/20 条=少量；100 条=数据较充足


def trial(seed, m, k, n, feat):
    """一次完整试验：造数据 → 训练 → 测试 → 返回准确率。

    ── 参数 ──
      seed: 随机种子（外面传 0..19，保证 20 次重复试验各自独立又可复现）
      m:    任务的话题→标签映射（如 [0,1,0,1]）
      k:    类别数（由 len(set(m)) 得到）
      n:    每类带标签样本数（few-shot 设置，如 2/5/20/100）
      feat: 特征提取函数（本脚本传 bag；也可传 pretrain 做对比）

    ── 流程 ──
      1) 造 300 条测试句子（带话题标签，用于评估）
      2) 造训练句子：循环随机造，直到每个类别都凑够 n 条（保证类平衡）
      3) 用 feat() 提取特征 → fit() 训练 softmax 分类头
      4) 在 300 条测试句上预测并计算准确率

    ── 为什么测试集固定 300 条？ ──
      合成数据想造多少都能造。300 条足够稳定地估计准确率：
      对 ~70%~99% 的准确率，300 个样本的 95% 置信区间大约是 ±5% 以内，
      再多吃不掉多少方差，但会拖慢跑速（后面要对 4×3×4×20 个组合各跑一次）。
    """
    r = np.random.default_rng(100 + seed)        # 固定种子，每次 trial 可复现
    test_d, test_t = make_docs(300, 6, r)        # 测试集：300 条句子 + 话题标签

    # ── 造训练集：每类凑够 n 条（类平衡）──
    tr, ys = [], []                              # tr 存句子，ys 存标签
    for lab in range(k):                         # 对每个类别
        while ys.count(lab) < n:                 # 该类别还没凑够 n 条就继续造
            d, t = make_docs(1, 6, r)            # 造 1 条句子（make_docs 返回 (1,6)）
            if m[t[0]] == lab:                   # 这条句子的话题映射后正好是 lab 才收下
                tr.append(d[0]); ys.append(lab)  # 去掉多余的批维 (d[0] 从 (1,6) 变 (6,))

    # ── 训练 + 测试 ──
    clf = fit(feat(np.array(tr)), np.array(ys), k)   # feat 提特征 → fit 训练
    # 计算准确率：
    #   clf(feat(test_d))            → 模型对 300 条测试句的预测标签 (300,)
    #   np.array(m)[test_t]          → 用话题 id 查映射表得真实标签 (300,)
    #   两者逐元素比较 → bool 数组 → .mean() 得正确率
    return (clf(feat(test_d)) == np.array(m)[test_t]).mean()


def table(feat, trials=20):
    """跑完整对比表：每个任务 × 每种 shots，各做 trials 次重复试验，打印均值+范围。

    ── 为什么重复 20 次？ ──
      few-shot 场景下训练集极小（每类只有 2 条），单次试验的随机波动非常大
      （同一份数据重跑，因为随机种子不同，结果可能差十几个百分点）。
      多次重复取均值，才能看到稳定、可比的趋势，同时打印 min~max
      展示波动范围，避免被单次好运/坏运误导。

    ── 返回 ──
      out: 字典 {(任务名, shots数): 平均准确率}，方便后续脚本引用对比
    """
    # 打印表头：对齐 "每类  2条 / 每类  5条 / 每类 20条 / 每类100条"
    print("任务        " + "".join(f"每类{n:>3}条        " for n in SHOTS))

    out = {}
    for task, m in TASKS.items():
        k = len(set(m))                          # 该任务的类别数（4 或 2）
        row = []                                 # 这一行要打印的四个格子
        for n in SHOTS:
            # 对同一种 (task, shots) 组合，用 20 个不同种子各跑一次 trial
            a = [trial(s, m, k, n, feat) for s in range(trials)]
            row.append(f"{np.mean(a):.2f} ({min(a):.2f}-{max(a):.2f})")  # 均值(min~max)
            out[(task, n)] = np.mean(a)          # 记录平均准确率备用
        print(f"{task:<10}" + "  ".join(row))    # 打印这一任务的一整行
    return out


# ═════════════════════════════════════════════════════════════════════════
# 主程序：只跑 bag-of-words 这条基线
# ═════════════════════════════════════════════════════════════════════════
print("从零学：特征 = 句子里出现了哪些词（96 维），每个任务各学各的")
table(bag)

# ── 输出解读（典型值）──
#
#              每类 2条    每类 5条    每类 20条    每类100条
# 话题(4选1)   0.78        0.91        0.98        0.99
# 室内/室外     0.74        0.86        0.97        0.99
# 团队/个人     0.71        0.85        0.97        0.99
#
# 逐列看（few-shot 预算增加）：
#   - 2 条：话题 4 分类还能到 78%（因为话题词本身区分度就很强，
#     "oven/flour/butter" 一出现几乎必然是 kitchen）；二分类任务反而只有
#     ~70%（室内室外、团队个人这种抽象标签和具体话题词是"间接"关系，
#     需要更多样本才能学出来）
#   - 100 条：全部逼近 99% —— 数据充足时，连 bag-of-words 这种最朴素的特征
#     也能把任务做好，预训练不再是必需品
#
# 核心结论：
#   预训练基座的价值集中在 **few-shot**（每类只有几条标注）场景。
#   真实世界里，高质量标注样本往往很贵、很少，这时候用预训练学到的
#   通用语义表示（词向量 / Transformer embedding）能大幅超越 bag-of-words；
#   但当标注数据足够多时，简单模型 + 简单特征也足够好。
