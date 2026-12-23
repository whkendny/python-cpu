"""第 5 章实验 2：聊天机器人"忘记"事情的精确研究。

════════════════════════════════════════════════════════════════════════
这个脚本在讲什么——窗口截断下，LLM 怎么"忘记"事实
════════════════════════════════════════════════════════════════════════

上一个脚本（01.chat_context.py）讲了"重发历史"会导致累计读入 O(T²)。
这个脚本换个角度：如果窗口不够大，系统要截断历史——截断的时候，
LLM 会"忘记"哪些事实？

场景：
  - 一段 40 轮的长对话，中间穿插了 4 个关键事实
  - 最后问："我们约定了什么规则？我叫什么？航班哪天？订位姓什么？酒店是哪家？"
  - 窗口只能装 N 个 token（150, 300, 600, 900, 1200）
  - 截断策略：只留最新的（LIFO 丢最早的整条消息）
  - 问题：窗口多大时，能答对几个事实？

预期结果（和脚本跑出来的一致）：

窗口 | 规则 | 狗   | 航班 | 订位  | 酒店         | 累计读
 150 | ?    | ?    | ?    | ?    | Hotel Aurora | 5579
 300 | ?    | ?    | ?    | ?    | Hotel Aurora | 10644
 600 | ?    | ?    | ?    | Okafor | Hotel Aurora | 18263
 900 | ?    | ?    | 14th | Okafor | Hotel Aurora | 22525
1200 | Cheers | Biscuit | 14th | Okafor | Hotel Aurora | 23548

观察：
  1. 窗口越大，能答对的事实越多（最右列：酒店是最晚说的，最先被记住）
  2. 窗口 150 token 时，连"订位姓 Okafor"都答不上（只有 Hotel Aurora 是最后一条）
  3. "规则 Cheers"和"狗叫 Biscuit"是最早说的（第 3 轮），要窗口 1200 才能保住
  4. 累计读入量：窗口越大 → 保留历史越多 → 每轮读入越多 → 累计越大
     （和 01 脚本的"累计读入 ~ 窗口大小 × 轮数"吻合）

════════════════════════════════════════════════════════════════════════
截断策略为什么是"丢最早的整条消息"？
════════════════════════════════════════════════════════════════════════

真实对话系统的截断通常有这几种：
  - LIFO 丢最早的消息（本脚本 base 函数做的）
  - 保留系统提示 + 最近 N 轮（本脚本隐含假设系统提示永远在最前面）
  - 摘要：把早期对话压缩成一段摘要，减 token 数但保语义
  - RAG：不把历史塞 prompt，改成检索

本脚本的 base 策略最简单：从最新一条开始往回装，装不下就停。
这等价于"把最早说的东西全丢了"——这就是为什么最早的事实最先被遗忘。

════════════════════════════════════════════════════════════════════════
"替身读者 reader"是什么？
════════════════════════════════════════════════════════════════════════

我们不用真的跑 LLM（太慢），而是用正则匹配在窗口里搜事实：
  窗口里有 "dog is called Biscuit" → reader 答 "Biscuit"
  窗口里没有 → reader 答 "?"

reader 就是一个"LLM 的替身"：假装它看了窗口里的文字，然后"记住"了里面出现的东西。
这个简化让实验可以跑很快（毫秒级 vs 真 LLM 要几十秒）。

════════════════════════════════════════════════════════════════════════
输出表格怎么读？
════════════════════════════════════════════════════════════════════════

表格最后一个 "累计读" 列是 40 轮加起来总共读了多少 token（和 01 脚本的指标一样）：
  窗口 150 → 累计 5579 token
  窗口 1200 → 累计 23548 token

窗口越大，每轮读的 token 越多（因为保留了更多历史），所以累计也越大。
但窗口只有 150 时，累计也有 5579——这是因为即使丢了大部分历史，
每轮还要重发"还剩下的那点历史"，40 轮乘起来也不少。
"""

import random, re

# ═════════════════════════════════════════════════════════════════════════
# token 计数函数（粗糙版）
# ═════════════════════════════════════════════════════════════════════════

# \w+ 匹配单词，[^\w\s] 匹配标点；+ 表示两者取其一
# 这不是精确的 tokenizer（BPE / SentencePiece 会更复杂），
# 但对原理验证足够——相对关系（长窗口 > 短窗口）是对的
tok = lambda s: len(re.findall(r"\w+|[^\w\s]", s))


# ═════════════════════════════════════════════════════════════════════════
# 第一部分：合成一段 40 轮的对话
# ═════════════════════════════════════════════════════════════════════════

# 系统提示：固定规则——所有回答都要以 "Cheers" 结尾
SYSTEM = "You are a travel helper. Always end your answer with the word Cheers."

# 4 个关键事实，分别嵌在第 3、18、27、36 轮用户的话里
# 注意它们的位置：越早说的，越容易在截断时被丢
FACTS = {
    3:  "My dog is called Biscuit.",           # 第 3 轮 → 最早
    18: "My flight leaves on the 14th.",       # 第 18 轮
    27: "Our table is under the name Okafor.", # 第 27 轮
    36: "I booked Hotel Aurora."               # 第 36 轮 → 最晚
}

# 聊天的废话（随机拼接，让对话看起来自然）
CHAT = ["I love window seats.", "My feet hurt after the long walk.", "I will take photos later.", "My phone battery is low."]

# 8 个问题 + 8 个答案，一一对应（配对好让对话有内容）
ASKS = ["How far is the old town from the station?", "Is the museum open on Mondays?",
        "Which cafe has the best coffee near the river?", "Can I pay by card on the tram?",
        "What should I pack for a rainy weekend?", "Is it easy to find a quiet park?",
        "How long does the boat tour take?", "Where can I buy a city map?"]
ANSWERS = ["It is a short walk along the main street, about ten minutes.", "Yes, but it closes early on holidays, so check the sign.",
           "There are several small places by the water, and most open early.", "Most lines take cards, though a small coin is handy.",
           "A light jacket and comfortable shoes will do for most days.", "Yes, the hills north of the centre are calm and green.",
           "Usually around an hour, with a short stop halfway.", "Any kiosk near the square sells one for a few coins."]

# 固定随机种子，保证每次生成的对话一样（可复现实验结果）
rnd = random.Random(7)

# 组装对话：msgs 是 [(role, content), ...] 形式的消息列表
msgs = [("system", SYSTEM)]          # 系统提示放最前面

for t in range(1, 41):              # 40 轮
    # 用户消息 = 一个随机问题 + 40% 概率加一句废话 + 如果这一轮有 FACTS 就加上事实
    u = rnd.choice(ASKS) \
        + (" " + rnd.choice(CHAT) if rnd.random() < 0.4 else "") \
        + (" " + FACTS[t] if t in FACTS else "")
    # 模型回复 = 一个随机答案 + 强制以 "Cheers." 结尾（记住系统提示）
    msgs += [("user", u), ("assistant", rnd.choice(ANSWERS) + " Cheers.")]

# 最后一个问题（第 41 轮）：问规则 + 问记住的事实
FINAL = ("user", "Quick check: what rule were you given, and what do you remember about me?")

# 事实对应的正则 pattern——reader 用它们在窗口里搜
PAT = {
    "规则": r"end your answer with the word (\w+)",   # 抓 "Cheers"
    "狗":   r"dog is called (\w+)",                   # 抓 "Biscuit"
    "航班": r"leaves on the (\w+)",                   # 抓 "14th"
    "订位": r"under the name (\w+)",                  # 抓 "Okafor"
    "酒店": r"booked (Hotel \w+)",                    # 抓 "Hotel Aurora"
}


# ═════════════════════════════════════════════════════════════════════════
# 第二部分：reader——LLM 的替身（用正则在窗口里搜事实）
# ═════════════════════════════════════════════════════════════════════════

def reader(ctx):
    """把 ctx（窗口里的消息列表）拼成一段文本，用正则搜 5 个事实。

    搜到了 → 返回捕获组（事实的值，如 "Biscuit"）
    没搜到 → 返回 "?"（表示 LLM 答不上来——它"忘了"）

    这是一个**简化的 LLM**：不经过神经网络，只看窗口里有没有事实的原文。
    真实 LLM 会更聪明（能理解改写、能推理），但"窗口里没有的事实一定答不上"
    这个结论对两者都成立。
    """
    text = " ".join(m[1] for m in ctx)   # 所有消息的 content 拼成一段
    return {k: (re.search(p, text).group(1) if re.search(p, text) else "?")
            for k, p in PAT.items()}


# ═════════════════════════════════════════════════════════════════════════
# 第三部分：run——跑一轮完整对话，统计累计读入 + 最终答对的事实
# ═════════════════════════════════════════════════════════════════════════

def run(policy, N):
    """40 轮对话里，每一轮都用 policy 装一次窗口，返回：
      (最后一问的 reader 结果, 40 轮累计读了多少 token)

    参数:
        policy: 截断策略函数，签名 (全部历史, 窗口大小 N) → 截断后的消息列表
        N:      窗口最大 token 数

    循环逻辑：
      for t = 1..40:
        upto = 到第 t 轮为止的完整历史（不含本轮回复之外的东西）
        累计 += policy(upto, N) 里所有消息的 token 数（这一轮 LLM 读的）

    最后：把 FINAL 问题加进历史，用同一 policy 截断，然后 reader 去答。
    """
    total = 0
    for t in range(1, 42):
        # 第 t 轮时，历史到 msgs[:1 + 2*t - 1] 为止：
        # t=1 → msgs[:2] = [system, user1]
        # t=2 → msgs[:4] = [system, user1, reply1, user2]
        upto = msgs[:1 + 2 * t - 1] if t <= 40 else msgs + [FINAL]
        # policy(upto, N) 按策略截断；sum(...) 算这一轮要读多少 token
        total += sum(tok(m[1]) for m in policy(upto, N))
    # 最后一问：把 FINAL 加到历史末尾，让 reader 看看能答出什么
    return reader(policy(msgs + [FINAL], N)), total


# ═════════════════════════════════════════════════════════════════════════
# 第四部分：base——基线截断策略（只留最新的，装不下就扔最早的整条消息）
# ═════════════════════════════════════════════════════════════════════════

def base(ms, N):
    """从最新一条往回装，装不下就停。

    这是最简单、也是最常见的截断策略：LIFO（Latest-In, First-Out）。
    等价于"把最早说的东西全丢了"。

    实现：
      reversed(ms) 从最新消息开始遍历
      used + tok(m[1]) > N 就 break（这条装不下，更早的也肯定装不下）
      keep.insert(0, m) 插到最前面（因为是倒序遍历的）
    """
    keep, used = [], 0
    for m in reversed(ms):
        if used + tok(m[1]) > N: break
        keep.insert(0, m); used += tok(m[1])
    return keep


# ═════════════════════════════════════════════════════════════════════════
# 第五部分：跑不同窗口大小，打印结果表
# ═════════════════════════════════════════════════════════════════════════

print("全部历史共", sum(tok(m[1]) for m in msgs + [FINAL]), "token，40 轮")
print("窗口 | 规则 | 狗 | 航班 | 订位 | 酒店 | 累计读")

for N in (150, 300, 600, 900, 1200):
    a, total = run(base, N)
    print(f"{N:>4} | {a['规则']} | {a['狗']} | {a['航班']} | {a['订位']} | {a['酒店']} | {total}")

# ═════════════════════════════════════════════════════════════════════════
# 结论解读
#
#  最早的事实（第 3 轮）      → 需要最大窗口才能保住（1200）
#  最晚的事实（第 36 轮）     → 最小窗口也能保住（150）
#  累计读入随窗口增大而增大   → 01.chat_context.py 里的 O(T²) 效应
#
#  真实产品怎么缓解"忘记"问题？
#   1. RAG：把历史存向量数据库，答不出就去检索（不塞全历史进 prompt）
#   2. 摘要：早期对话压缩成摘要（减 token 数但保语义）
#   3. 更大的窗口（128K+）：但注意力计算还是 O(n²)
#   4. 长上下文模型（Mamba / RWKV）：把注意力复杂度降到 O(n)
#   5. 外部记忆（MemGPT / Letta）：LLM 自己读写一个外部状态，不依赖窗口
#
#  这个脚本的意义：用合成对话 + 简单的 LIFO 截断，精确展示了
#  "窗口大小 → 能记住的事实范围"之间的关系。
#  真实对话场景中，这条曲线决定了产品的"记忆能力上限"。
# ═════════════════════════════════════════════════════════════════════════
