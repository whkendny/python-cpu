"""迷你 n-gram 自动补全器：用 K 阶马尔可夫链生成"像原文"的续文。

这就是 GPT 背后核心原理的最简版——统计前文 → 预测下一个 token。
没有神经网络，只有一张巨大的条件频数表。

核心流程：
  1) 把文本按词切成 token 序列（这里简单按空格分词，句号也算一个 token）
  2) 扫描每个长度为 K 的"前文窗口"，记下它后面接过什么 token、各几次
     得到一张表：前文中 K 个 token → Counter(后继 token → 出现次数)
  3) 从 prompt 开始：取末尾 K 个 token 当 key，查表拿最可能的后继，
     追加到输出里，再取新末尾 K 个 token 查表……循环下去

两个旋钮：
  K（阶数）: 看前几个 token 来猜下一个。
    K=1 看上文 1 个词 → 记忆极短，容易"绕圈"
    K 越大，前文越长，生成越像原文，但前文没出现过时会卡住
  MODE（解码方式）: greedy 取最大频次，sample 按概率抽
    greedy 容易绕圈（高频序列不断重复）
    sample 有随机性，但低频 token 也有机会被选中

观察点：
  - K=1 + greedy：很容易绕圈（本例 'the shop .' 三词不断重复）
  - K 提高到 2 或 3：能生成通顺句子，但前文没见过时会卡住
  - 生成的东西很多是"原文片段原样抄过来"——这就是 n-gram 的本质：
    它不会"理解"，只是在重放统计上最常见的续写
"""

import random
from collections import Counter, defaultdict

# ── 两个核心旋钮 ────────────────────────────────────────────────────
# K: 马尔可夫链阶数，决定"看前几个 token 来猜下一个"
# MODE: greedy（取最大频）或 sample（按概率抽）
K, MODE = 1, "sample"

# ── 训练语料 ──────────────────────────────────────────────────────
# 一个非常简单的"Sam 的自行车店"小故事，刻意重复句式：
#   On <Day> <Person> brings his/her bike to the shop .
#   The bike has a <adjective> <part> .
#   Sam fixes the <part> and the bike is ready by <time> .
#   <Person> pays for the <part> and thanks Sam .
# 重复句式使得 n-gram 统计更有规律，生成效果更可预期
TEXT = ("Sam opens the shop at nine . The shop sells bikes and the shop fixes bikes . "
 "On Monday Priya brings her bike to the shop . The bike has a flat tire . "
 "Sam fixes the tire and the bike is ready by noon . Priya pays for the tire and thanks Sam . "
 "On Tuesday Kenji brings his bike to the shop . The bike has a loose chain . "
 "Sam fixes the chain and the bike is ready by noon . Kenji pays for the chain and thanks Sam . "
 "On Wednesday Lucia brings her bike to the shop . The bike has a broken light . "
 "Sam fixes the light and the bike is ready by evening . Lucia pays for the light and thanks Sam . "
 "At night Sam closes the shop and rides home on his own bike .")

toks = TEXT.lower().split()      # 最简单的 tokenizer：按空格切，统一小写
# 注意：句号 ". " 被切成单独的 "." token，这样标点也参与 n-gram 统计

PROMPT = "the shop . the bike has"   # 给定的前缀，模型要接着往下写


def table(k):
    """扫描整个 token 序列，构建 K 阶马尔可夫链的条件频数表。

    返回的结构：defaultdict(Counter)
      key: 长度为 k 的 tuple，即前文窗口，如 ("the", "bike", "has")
      value: Counter，key 是后继 token，value 是出现次数

    算法：
      for i in range(len(toks) - k):     # 从每个位置取长度 k 的窗口
          prefix = tuple(toks[i : i+k])   # 前文（tuple 才能当 dict key）
          next_tok = toks[i + k]          # 紧随其后的那个 token
          t[prefix][next_tok] += 1        # 记录：这个前文后面接过这个 token +1

    例：如果 toks 里出现 "... the shop . the shop ..." 两次，
    那么 t[("the",)]["shop"] == 2（"the" 后面接过 "shop" 2 次）。
    """
    t = defaultdict(Counter)
    for i in range(len(toks) - k):
        t[tuple(toks[i:i + k])][toks[i + k]] += 1
    return t


def write(prompt, k, n, mode, seed=0):
    """从前缀出发，生成 n 个 token 的续文。

    参数：
      prompt: 起始前缀字符串，如 "the shop . the bike has"
      k: 马尔可夫链阶数（看前 k 个 token）
      n: 要生成多少个 token
      mode: "greedy" 或 "sample"
      seed: sample 模式下的随机种子（保证可复现）

    返回：
      (output_list, stuck_bool)
      stuck_bool=True 表示走到某一步时前文从未在训练中出现过，
      查表得到 None，提前停止。

    核心循环：
      1) 取输出末尾 k 个 token 当 key
      2) 查表拿 Counter（后继 token → 频次）
      3) 没见过这个前文 → 卡住返回
      4) 按 greedy 或 sample 选下一个 token
      5) 追加到输出，重复

    为什么 greedy 容易绕圈？
      因为某个前缀的最高频后继可能只有一个选项 → 每次都选同一个 token →
      新前缀又指向另一个固定后继 → 形成一个确定性的循环。
      比如本例 K=1 时 ("the",) 的高频后继是 "shop"，("shop",) 高频后继是 "."，
      (".",) 高频后继是 "the" → "the shop . the shop . the shop ." 不断重复。
    """
    t, rng, out = table(k), random.Random(seed), prompt.split()
    for _ in range(n):
        c = t.get(tuple(out[-k:]))     # 取输出末尾 k 个 token，查表
        if not c:
            return out, True           # None → 这个前文从未出现过，卡住
        if mode == "greedy":
            out.append(c.most_common(1)[0][0])       # 取频次最高的后继
        else:
            # 按频次加权随机抽一次：频次越高，被选中概率越大
            # random.choices(population, weights) 接受两个等长列表
            out.append(rng.choices(list(c), list(c.values()))[0])
    return out, False


def cycle(seq):
    """检测生成序列是否进入了周期循环。

    原理：如果 seq 的末尾出现某个长度为 p 的子串连续重复 3 次，
    那它大概率就是一个循环（因为 n-gram 查表是确定性的或概率收敛到循环）。

    算法：
      尝试所有可能的循环长度 p（从 1 到 len(seq)/3）
      看末尾 3*p 个 token 是否能分成 3 段完全相同的长度 p 的子序列
      如果能 → 找到一个周期 p
      然后向前回溯看循环是从哪里开始的（s）

    返回 (start_index, period_length)，或 None（没检测到循环）。

    本例中 K=1 + greedy 的典型输出：
    "... the shop . the shop . the shop ."
    p=3 时末尾 9 个 token 正好是 "the shop ." 重复 3 次 → 返回 (11, 3)
    意思是"从第 11 个 token 起，每 3 个循环一次"。
    """
    n = len(seq)
    for p in range(1, n // 3 + 1):          # 枚举可能的循环长度 p
        w = seq[n - 3 * p:]                 # 取末尾 3p 个 token
        if all(w[i] == w[i + p] for i in range(2 * p)):   # 三段两两相等
            # 循环位置：从末尾向前回溯，找循环开始的位置
            s = n - 3 * p
            while s > 0 and seq[s - 1] == seq[s - 1 + p]:
                s -= 1
            return s + 1, p                 # 返回 (起始位置+1, 周期长度)
    return None


# 全局：用空格包围原文，方便做"最长原样抄自原文"检测时的精确匹配
# 加空格边界是为了避免 "shop" 匹配到 "shop" 作为另一个词的子串
joined = " " + " ".join(toks) + " "

def longest_copy(seq):
    """检测生成序列里最长有多少个连续 token 是"原样出现在原文里"的。

    这是评估 n-gram 模型"原创性"的一个粗指标：
      值越大 → 模型越像是在抄原文片段而不是生成新东西
      对于 n-gram 来说这几乎必然很大——它不会"创造"，只会重放统计

    算法：滑动窗口，从每个起点 i 开始逐步扩大 j，
    只要 seq[i:j] 拼成的字符串（前后加空格边界）能在 joined 里找到，
    就继续扩大 j；记录最大的 (j - i)。
    """
    best = 0
    for i in range(len(seq)):
        j = i + best + 1
        while j <= len(seq) and " " + " ".join(seq[i:j]) + " " in joined:
            best, j = j - i, j + 1
    return best


# ── 语义一致性检测 ─────────────────────────────────────────────────
# 原文里三种"自行车问题 - 修理"对：
#   flat  → tire（爆胎 → 修轮胎）
#   loose → chain（松动 → 修链条）
#   broken → light（坏了 → 修车灯）
FIX = {"flat": "tire", "loose": "chain", "broken": "light"}

def repairs(out):
    """检查生成的序列里 "Sam fixes the X" 是否和前面说的 "the bike has a Y problem" 一致。

    逻辑：顺序扫描 out，遇到 "the bike has" 后记住那个形容词（flat/loose/broken），
    后面遇到 "sam fixes the" 时检查修的零件是不是对应那个问题。
    返回 (ok_count, bad_count)：对得上的句子数 + 对不上的句子数。

    用途：衡量生成的"语义连贯性"。
    n-gram 只看局部统计，不理解"爆胎→修轮胎"这种因果关系，
    所以经常出现 "the bike has a flat ... Sam fixes the chain" 这种不通顺的组合。
    """
    ok = bad = 0
    broken = None
    for i in range(len(out) - 3):
        # 检测句式 1："the bike has a <形容词> <零件>"
        if out[i:i + 3] == ["the", "bike", "has"] and i + 4 < len(out) and out[i + 4] in FIX:
            broken = FIX[out[i + 4]]       # 记住应该修的零件
        # 检测句式 2："sam fixes the <零件>"
        if out[i:i + 3] == ["sam", "fixes", "the"] and broken:
            # 修的零件是不是前面说的那个问题对应的？
            ok, bad = ok + (out[i + 3] == broken), bad + (out[i + 3] != broken)
    return ok, bad


# ═════════════════════════════════════════════════════════════════════════
# 主程序
# ═════════════════════════════════════════════════════════════════════════

t = table(K)

# ── 先手动看两个常见前缀后面接过什么（理解 n-gram 的工作方式）──
for w in ("sam", "the"):
    c = table(1)[(w,)]
    print(f"{w!r} 后面接过：{dict(c)}，共 {sum(c.values())} 次")

# ── 语料统计 + 马尔可夫链结构统计 ─────────────────────────────────
print(f"文字共 {len(toks)} 块，{len(set(toks))} 种；K={K} 时有 {len(t)} 种前文，"
      f"平均每种接过 {sum(map(len, t.values())) / len(t):.2f} 种块，"
      f"只有一种接法的占 {sum(len(c) == 1 for c in t.values()) / len(t):.0%}")
# 解读：
#   "只有一种接法的占 55%" → 超过一半的前文只对应一个后继 token，
#   greedy 模式下这些位置是完全确定的（永远只选那一个），
#   只有剩下 45% 的前文有多个候选（需要"选"的空间）。

# ── 生成续文 ───────────────────────────────────────────────────────
out, stuck = write(PROMPT, K, 60, MODE)

# ── 输出评估指标 ───────────────────────────────────────────────────
print("写出的前 30 块：", " ".join(out[:30]))
ok, bad = repairs(out)
print("绕圈（从第几块起，每圈几块）：", cycle(out),
      "｜最长原样抄自原文：", longest_copy(out), "块｜用到", len(set(out)), "种块")
print(f"Sam 修东西的句子 {ok + bad} 句，对得上刚说的坏处 {ok} 句")
# 评估指标解读：
#   绕圈 (11, 3)    → 从第 11 块起每 3 块一循环，典型的 greedy 模式表现
#   最长原样 9 块   → 生成里最多有 9 个连续 token 直接抄自原文
#   ok 句数        → 如果 0，说明 n-gram 的统计和语义一致性根本对不上
