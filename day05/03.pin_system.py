"""第 5 章实验 3：截断策略变体 A——系统提示永远钉在最前面。

════════════════════════════════════════════════════════════════════════
这个脚本在讲什么——pin vs base 两种截断策略的对比
════════════════════════════════════════════════════════════════════════

和上一个脚本（02.chat_forgetting.py）完全相同的 40 轮合成对话、
相同的 5 个事实、相同的"LLM 替身"reader、相同的 run 框架。

唯一区别在截断策略：

  02 脚本 base（纯 LIFO）：
    从最新往回装，装不下就停 → 最早的东西（包括系统提示）最先被丢
    结果：窗口 1200 才能保住"Cheers 规则"（它在第 1 条）

  03 脚本 pin（钉住系统提示 + 其余 LIFO）：
    第 1 条（系统提示）永远钉死，剩下的 token 预算留给最新的历史
    结果：窗口 150 就能保住"Cheers 规则"，不管窗口多小都不会丢

════════════════════════════════════════════════════════════════════════
对比表（pin 策略，实际跑出来）——注意 pin 钉住规则了，但窗口 150 时"酒店"反而丢了

窗口 | 规则   | 狗      | 航班   | 订位   | 酒店          | 累计读
 150 | Cheers | ?       | ?      | ?      | ?             | 5614   ← 系统提示占 15 token，历史有效预算 135，刚好装不下 Hotel Aurora 那条
 300 | Cheers | ?       | ?      | ?      | Hotel Aurora  | 10624
 600 | Cheers | ?       | ?      | Okafor | Hotel Aurora  | 18213
 900 | Cheers | ?       | 14th   | Okafor | Hotel Aurora  | 22500
1200 | Cheers | Biscuit | 14th   | Okafor | Hotel Aurora  | 23548

对比 02 的 base 策略（纯 LIFO，窗口 150 时的关键差异）：

      ┌──────┬──────────┬──────────┬────────────────────────────────────────────┐
      │ 窗口 │ base 规则│ base 酒店│ 说明                                       │
      ├──────┼──────────┼──────────┼────────────────────────────────────────────┤
      │  150 │   ?      │Hotel Aur │ base 有效预算 150 token，装下系统提示+历史│
      │      │          │          │ 含 Hotel Aurora                              │
      │  300 │   ?      │Hotel Aur │                                           │
      │  600 │   ?      │Hotel Aur │                                           │
      │  900 │   ?      │Hotel Aur │                                           │
      │ 1200 │ Cheers   │Hotel Aur │ base 终于能装下系统提示了                  │
      └──────┴──────────┴──────────┴────────────────────────────────────────────┘

核心 trade-off：pin 钉住系统提示（15 token = 固定 overhead），
剩下的 N-15 token 留给历史。窗口大时这 15 token 可以忽略；
窗口刚好卡在临界值时，pin 反而会比 base 多丢一条历史消息（比如窗口 150，
base 能装到含 Hotel Aurora 的 idx=71，pin 只能装到 idx=72，少了 1 条）。

════════════════════════════════════════════════════════════════════════
为什么 pin 策略只保住了规则，其他事实遗忘曲线没变？
════════════════════════════════════════════════════════════════════════

因为 pin 策略只"钉住"了第一条消息，剩下的预算还是从最新往回装。
所以：
  - 规则 Cheers（第 1 条）：被钉住了，永远在
  - 狗叫 Biscuit（第 3 轮）：和 base 一样，窗口不够就丢
  - 航班/订位：和 base 基本相同的遗忘曲线
  - 酒店（第 36 轮）：窗口 150 时反而比 base 更早丢——因为 pin 钉住系统提示占了预算，
    有效历史 N-15 token，刚好装不下 Hotel Aurora 那条（base 的 150 token 能装下）

pin 策略相当于"把固定 overhead（系统提示，15 token）单独留名额"。
代价是：窗口只有 N 的话，钉住一条后，能给历史的预算就变成 N - 15。
大窗口下这 15 token 可以忽略；窗口小到刚好卡在临界点时，可能反而多丢一条历史。

════════════════════════════════════════════════════════════════════════
真实产品怎么用 pin 策略？
════════════════════════════════════════════════════════════════════════

pin 策略是所有 LLM API 的**标准做法**——你调用 ChatGPT API 时，
system 消息永远在最前面，不会被截断丢掉。这不是巧合：

  1. 系统提示通常包含关键的行为约束（"永远以 Cheers 结尾"）
  2. 如果把系统提示丢了，LLM 可能违反规则、输出奇怪的东西
  3. 系统提示通常很短（几十~几百 token），钉住的 overhead 可接受

更进一步的 pin 变体：
  - 钉住系统提示 + 钉住用户的第一条消息（对话目标）
  - 钉住系统提示 + 钉住最近 N 轮完整对话（常见于 Claude 3）
  - 钉住系统提示 + 钉住"记忆摘要"（RAG + 截断的组合）

════════════════════════════════════════════════════════════════════════
累计读入量为什么和 base 差不多？
════════════════════════════════════════════════════════════════════════

比如窗口 150 时：
  base 策略：装了最新几条（含 Hotel Aurora），累计 ~5579 token
  pin 策略：系统提示（15 token）+ 最新几条（不含 Hotel Aurora），累计 ~5614 token

几乎一样，但 pin 反而略多一点——因为它在每轮重读的历史里都多了那条 15 token 的系统提示，
每轮多 15 token × 40 轮 ≈ 600 token 的累计读入。
真正影响累计的是窗口大小本身（N 越大 → 每轮装越多历史 → 累计越大），
pin 对累计的影响是系统提示固定 overhead 的 40 倍（每轮都重读系统提示）。
"""

import random, re

# ── 和 02.chat_forgetting.py 完全相同的合成对话和测试框架 ──
# （把所有初始化代码复制一遍，保持脚本独立可运行）

tok = lambda s: len(re.findall(r"\w+|[^\w\s]", s))

SYSTEM = "You are a travel helper. Always end your answer with the word Cheers."
FACTS = {3: "My dog is called Biscuit.", 18: "My flight leaves on the 14th.",
         27: "Our table is under the name Okafor.", 36: "I booked Hotel Aurora."}
CHAT = ["I love window seats.", "My feet hurt after the long walk.", "I will take photos later.", "My phone battery is low."]
ASKS = ["How far is the old town from the station?", "Is the museum open on Mondays?",
        "Which cafe has the best coffee near the river?", "Can I pay by card on the tram?",
        "What should I pack for a rainy weekend?", "Is it easy to find a quiet park?",
        "How long does the boat tour take?", "Where can I buy a city map?"]
ANSWERS = ["It is a short walk along the main street, about ten minutes.", "Yes, but it closes early on holidays, so check the sign.",
           "There are several small places by the water, and most open early.", "Most lines take cards, though a small coin is handy.",
           "A light jacket and comfortable shoes will do for most days.", "Yes, the hills north of the centre are calm and green.",
           "Usually around an hour, with a short stop halfway.", "Any kiosk near the square sells one for a few coins."]
rnd = random.Random(7)
msgs = [("system", SYSTEM)]
for t in range(1, 41):
    u = rnd.choice(ASKS) + (" " + rnd.choice(CHAT) if rnd.random() < 0.4 else "") + (" " + FACTS[t] if t in FACTS else "")
    msgs += [("user", u), ("assistant", rnd.choice(ANSWERS) + " Cheers.")]
FINAL = ("user", "Quick check: what rule were you given, and what do you remember about me?")
PAT = {"规则": r"end your answer with the word (\w+)", "狗": r"dog is called (\w+)",
       "航班": r"leaves on the (\w+)", "订位": r"under the name (\w+)", "酒店": r"booked (Hotel \w+)"}

def reader(ctx):
    text = " ".join(m[1] for m in ctx)
    return {k: (re.search(p, text).group(1) if re.search(p, text) else "?") for k, p in PAT.items()}

def run(policy, N):
    total = 0
    for t in range(1, 42):
        upto = msgs[:1 + 2 * t - 1] if t <= 40 else msgs + [FINAL]
        total += sum(tok(m[1]) for m in policy(upto, N))
    return reader(policy(msgs + [FINAL], N)), total


# ═════════════════════════════════════════════════════════════════════════
# pin 策略：钉住第 1 条（系统提示），剩下的预算给最新历史
# ═════════════════════════════════════════════════════════════════════════

def pin(ms, N):
    """变体 A：第一条（系统提示）永远钉在最前面，剩下的名额给最新的。

    和 02 的 base 策略唯一区别：
      base：从最新往回装，装不下就停 → 最早的整条消息可能被丢
      pin：先拿 ms[0]（系统提示，15 token）当预算起点，然后对 ms[1:]
           做同样的"从最新往回装，装不下就停"

    效果差异（精确到窗口临界值）：
      规则 Cheers（系统提示里的）：pin 永远保住，base 要窗口 1200 才保住
      Hotel Aurora（最新的事实，第 36 轮）：pin 窗口 150 时反而丢了——
        因为系统提示占了 15 token，有效历史预算 135 token，
        刚好装不下这条（base 的 150 token 能装下）
      这是"固定 overhead vs 动态预算"的经典 trade-off。

    代价：有效历史预算从 N 变成 N - tok(ms[0])。
    收益：系统提示永远在，LLM 不会"忘记规则"。
    """
    keep, used = [], tok(ms[0][1])        # 系统提示 token 数作为起点
    for m in reversed(ms[1:]):             # 从第 2 条开始，倒序遍历
        if used + tok(m[1]) > N: break
        keep.insert(0, m); used += tok(m[1])
    return [ms[0]] + keep                  # 系统提示永远在最前面


# ═════════════════════════════════════════════════════════════════════════
# 跑 pin 策略，打印结果
# ═════════════════════════════════════════════════════════════════════════

print("窗口 | 规则 | 狗 | 航班 | 订位 | 酒店 | 累计读")
for N in (150, 300, 600, 900, 1200):
    a, total = run(pin, N)
    print(f"{N:>4} | {a['规则']} | {a['狗']} | {a['航班']} | {a['订位']} | {a['酒店']} | {total}")

# ═════════════════════════════════════════════════════════════════════════
# 小结
#
# pin 策略是"固定 overhead + 动态预算"的典型例子。
# 真实产品里常见的变体：
#   - pin system + pin first user message
#   - pin system + 最近 K 轮完整对话
#   - pin system + RAG 摘要
#
# 本脚本精确展示了 trade-off：
#   收益：系统规则永远不会被截断（所有窗口下 Cheers 都保住）
#   代价：固定 overhead 占用 token 预算，小窗口下可能反而多丢一条历史
#         （窗口 150：base 能装下 Hotel Aurora，pin 装不下）
#
# 真实世界里 pin 策略是**标准做法**——
# LLM API 永远把 system 消息钉在最前面，就是这个思想的工程化落地。
# overhead 只有十几 token，在实际窗口大小（16K+）下可以忽略，
# 但"钉住系统规则"这个收益是致命重要的。
# ═════════════════════════════════════════════════════════════════════════
