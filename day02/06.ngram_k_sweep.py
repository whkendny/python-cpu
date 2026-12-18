"""n-gram 的 K 值对比实验：K 取多大才够用？

05.ngram_autocomplete.py 固定了 K=1，本脚本系统地扫过 K=1,2,3,5，
回答两个问题：
  1) 语义一致性随 K 怎么变？
     （"Sam fixes the X" 对得上前文 "has a <坏> <零件>" 的比例）
  2) 前文没在训练里出现过时，会不会卡住？

结论（见运行输出）：
  - K 越大 → 语义一致性越好（K=1 仅 9%，K≥3 跳到 ~30%，K=5 到 100%）
    这是因为"the bike has a flat tire"是 5-gram，K≥5 时整个短语被记住了，
    后面 "Sam fixes the tire" 直接能从 5 词前文查表拿到正确的修理对象。
    K<5 时，前文只覆盖了短语的一部分（如 K=2 只看 "a flat"），
    查表得到的后继是 "tire" 没错，但生成"has a flat tire"这整个短语的概率
    受链式影响（每个词都独立查表），很容易跑偏。
  - K 越大 → 卡住次数越多（K=1 永不卡，K=5 卡 76/200 次）
    因为训练语料总共才 145 块 token，K=5 时前文组合数急剧膨胀到 121 种，
    比 K=1 时的 44 种多了近 3 倍——很多 5-gram 前文从没出现过。
  - 对训练里没见过的开头（"on thursday amara brings her"）：
    K=1 还能猜（"her" 后面接过 "bike"）；K=2 还能猜两步；
    K≥3 直接卡住——训练里从来没出现过 "amara brings her" 这 3 个词的组合。
    这就是 n-gram 的根本缺陷：前文没见过就完全没辙。

这种 K-vs-效果-vs-覆盖范围的 trade-off，就是 GPT 用 Transformer（
能"泛化"到未见过的序列组合）取代朴素 n-gram 的核心动机。
"""

import random
from collections import Counter, defaultdict

# ── 训练语料（和 05 脚本完全相同） ──────────────────────────────
TEXT = ("Sam opens the shop at nine . The shop sells bikes and the shop fixes bikes . "
 "On Monday Priya brings her bike to the shop . The bike has a flat tire . "
 "Sam fixes the tire and the bike is ready by noon . Priya pays for the tire and thanks Sam . "
 "On Tuesday Kenji brings his bike to the shop . The bike has a loose chain . "
 "Sam fixes the chain and the bike is ready by noon . Kenji pays for the chain and thanks Sam . "
 "On Wednesday Lucia brings her bike to the shop . The bike has a broken light . "
 "Sam fixes the light and the bike is ready by evening . Lucia pays for the light and thanks Sam . "
 "At night Sam closes the shop and rides home on his own bike .")
toks = TEXT.lower().split()
PROMPT = "the shop . the bike has"

# ── 以下函数与 05 脚本完全相同，省略重复注释 ──────────────────────
def table(k):
    t = defaultdict(Counter)
    for i in range(len(toks) - k):
        t[tuple(toks[i:i + k])][toks[i + k]] += 1
    return t

def write(prompt, k, n, mode, seed=0):
    t, rng, out = table(k), random.Random(seed), prompt.split()
    for _ in range(n):
        c = t.get(tuple(out[-k:]))
        if not c:
            return out, True
        if mode == "greedy":
            out.append(c.most_common(1)[0][0])
        else:
            out.append(rng.choices(list(c), list(c.values()))[0])
    return out, False

FIX = {"flat": "tire", "loose": "chain", "broken": "light"}
def repairs(out):
    ok = bad = 0
    broken = None
    for i in range(len(out) - 3):
        if out[i:i + 3] == ["the", "bike", "has"] and i + 4 < len(out) and out[i + 4] in FIX:
            broken = FIX[out[i + 4]]
        if out[i:i + 3] == ["sam", "fixes", "the"] and broken:
            ok, bad = ok + (out[i + 3] == broken), bad + (out[i + 3] != broken)
    return ok, bad


# ═════════════════════════════════════════════════════════════════════════
# 实验 1：K 值 × 语义一致性 × 卡住次数
# ═════════════════════════════════════════════════════════════════════════
# 对每个 K，用 "sample" 模式（有随机性）跑 200 次，每次生成 60 个 token，
# 然后用 repairs() 统计 "Sam fixes the X" 对得上坏处的比例。
# 用 sample 而不是 greedy，是因为 greedy 每次生成一模一样的结果，
# 单次就有代表性；sample 有随机性，需要多次取稳定平均。

print("看前几块写，修理句子能对上坏处吗？每个 K 按概率抽 200 次，每次写 60 块：")
print(" K   前文种类   修理句数   对得上   中途卡住的次数")
for k in (1, 2, 3, 5):
    ok = bad = stuck = 0
    for seed in range(200):
        out, st = write(PROMPT, k, 60, "sample", seed)
        a, b = repairs(out)
        ok, bad, stuck = ok + a, bad + b, stuck + st
    print(f"{k:>2}{len(table(k)):>10}{ok + bad:>11}{ok / (ok + bad):>9.0%}{stuck:>12}")
# 典型输出解读（见本脚本 docstring）：
#   K=1  只有 9% 对得上  → 前文太短，生成链条上每一步都可能跑偏
#   K=2  跳到 32%      → 稍微好一点，但还是不够
#   K=5  到 100% 对得上  → 5-gram 里 "the bike has a flat" 正好覆盖完整问题描述，
#                        查表直接拿到 "tire"，因果关系被"记住"了
#
# 同时 K=5 卡住 76 次 → 前文没见过的概率太高（稀疏问题）


# ═════════════════════════════════════════════════════════════════════════
# 实验 2：对训练语料里完全没出现过的开头，K 会怎么表现
# ═════════════════════════════════════════════════════════════════════════
# "on thursday amara brings her"：训练里有 "On Monday/Tuesday/Wednesday"
# 但没有 Thursday；有 Priya/Kenji/Lucia 但没有 Amara；
# 所以 "amara brings her" 这个 3-gram 前文 0 次出现。

print("\n一个原文里没出现过的开头：on thursday amara brings her，取最大")
for k in (1, 2, 3, 5):
    out, st = write("on thursday amara brings her", k, 10, "greedy")
    print(f"K={k}：", " ".join(out), "｜卡住了" if st else "")
# 典型输出：
#   K=1 还能继续 → 只看 "her"，训练里 "her" 后面接过 "bike" → 能走
#   K=2 还能走两步 → 看 "brings her"，训练里有 → 能接
#   K≥3 直接卡 → "amara brings" / "amara brings her" 在训练里从没出现过
# 这就是 n-gram 的根本缺陷：见过就是没见过，没见过就彻底没辙
