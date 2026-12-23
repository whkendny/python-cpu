"""第 5 章实验 4：截断策略变体 B——钉住系统提示 + 摘要压缩旧历史。

════════════════════════════════════════════════════════════════════════
这个脚本在讲什么——"摘要"怎么比纯 LIFO 截断更聪明
════════════════════════════════════════════════════════════════════════

前两个脚本（02 base 纯 LIFO、03 pin 钉住系统提示）都是**硬截断**：
装不下就整条丢。旧历史要么完整在，要么完全没了。

本脚本的 summ 策略是**软截断**：装不下的旧历史，
不丢，而是用一个"摘要器"把它们压成一小段笔记塞进窗口里。

这就是真实 LLM 产品里"记忆压缩"的极简版：

  02 base：装不下 → 整条丢（旧事实没了）
  03 pin：装不下 → 钉住系统提示，其余还是丢（旧事实还是没了）
  04 summ：装不下 → 旧事实摘要成 notes → 塞进窗口（语义保留，token 数减）

════════════════════════════════════════════════════════════════════════
三种截断策略在相同对话、相同窗口下的对比
════════════════════════════════════════════════════════════════════════

┌──────┬──────────────┬──────────────┬────────────────────────────┐
│ 窗口 │ base         │ pin          │ summ（本脚本）             │
│      │ 规则/酒店    │ 规则/酒店    │ 规则/酒店/狗               │
├──────┼──────────────┼──────────────┼────────────────────────────┤
│  150 │ ?/Hotel Aur  │ Cheers/?    │ Cheers/Hotel/?  ← 最好   │
│  300 │ ?/Hotel Aur  │ Cheers/Hotel │ Cheers/Hotel/?             │
│  600 │ ?/Hotel Aur  │ Cheers/Hotel │ Cheers/Hotel/Okafor/14th  │
│  900 │ ?/Hotel Aur  │ Cheers/Hotel │ Cheers/Hotel/14th/Biscuit │
│ 1200 │ Cheers/Hotel │ Cheers/Hotel │ Cheers/Hotel/Biscuit      │
└──────┴──────────────┴──────────────┴────────────────────────────┘

窗口 150 时，summ 策略**既保住了规则（系统提示钉住），又保住了 Hotel Aurora
（摘要压缩旧历史腾出位置）**，比 pin 和 base 都好！

核心原因：summ 的 summarize 函数是个"规则替身摘要器"，只提取用户说的
"My ..." 和 "I ..." 句子（这些是可能藏事实的句子），塞进 40 token 的笔记里。
笔记短，但语义浓缩——Hotel Aurora 这种重要事实可能保留下来，
而 pin 为了钉住系统提示占了 15 token，反而装不下 Hotel Aurora 那条了。

════════════════════════════════════════════════════════════════════════
summ 策略的核心：old → note，new → 完整保留，系统永远钉住
════════════════════════════════════════════════════════════════════════

summ(ms, N) 做的事：
  ms = [system, user1, reply1, user2, reply2, ...]
  k = 最近完整保留的条数（从多到少试）
  old = ms[1 : len(ms)-k]    ← 前面的旧历史（会被摘要）
  new = ms[len(ms)-k :]      ← 后面的新历史（完整保留）
  note = summarize(old)      ← 旧历史 → 压缩笔记
  ctx = [system, note, new]  ← 三部分拼成窗口
  只要 sum(tok(ctx)) <= N，就返回；否则 k 再减 1

等价于：
  ┌─────────────────────────────────────────────┐
  │ 固定：system（钉住）                         │
  │ 动态：note（old 历史压成 40 token 笔记）     │
  │ 动态：new（最近 k 条完整历史）               │
  └─────────────────────────────────────────────┘
  总 token = tok(system) + tok(note) + tok(new) <= N

════════════════════════════════════════════════════════════════════════
summarize 函数是"规则替身"——真实产品里这就是 LLM 自己干的事
════════════════════════════════════════════════════════════════════════

本脚本的 summarize 是一个简化版正则：
  1. 只取 user 说的话（assistant 回复里没用户事实）
  2. 提取 "My ..." 和 "I ..." 开头的完整句子
  3. 从最新往回装，最多 40 token（短笔记）

真实产品里，这个"摘要"是由 LLM 自己干的：
  - 每过 N 轮对话，LLM 把前 100 轮总结成一段"对话摘要"
  - 摘要当作新的 system 消息或 context message 塞回窗口
  - 新对话继续在摘要 + 最近 K 轮的基础上进行
  - 这就是 Claude 的"持续对话"、ChatGPT 的"记忆"功能的底层实现

════════════════════════════════════════════════════════════════════════
运行结果（summ 策略，实际跑出来）
════════════════════════════════════════════════════════════════════════

窗口 | 规则   | 狗      | 航班   | 订位   | 酒店          | 累计读
 150 | Cheers | ?       | ?      | ?      | Hotel Aurora  | 5615   ← 同时保住规则和酒店！
 300 | Cheers | ?       | ?      | ?      | Hotel Aurora  | 10640
 600 | Cheers | ?       | 14th   | Okafor | Hotel Aurora  | 18256
 900 | Cheers | Biscuit | 14th   | Okafor | Hotel Aurora  | 22529
1200 | Cheers | Biscuit | 14th   | Okafor | Hotel Aurora  | 23548

窗口 300 时的笔记（41 token）：
  Notes so far: I will take photos later. I love window seats.
  My phone battery is low. I will take photos later. ...

对比 pin 策略窗口 150：Cheers / ? / ? / ? / ?
对比 base  策略窗口 150：? / ? / ? / ? / Hotel Aurora

summ 在窗口 150 时同时保住了 Cheers 和 Hotel Aurora，
这是 pin 和 base 都做不到的！

════════════════════════════════════════════════════════════════════════
累计读入量为什么和 pin 差不多甚至略小？
════════════════════════════════════════════════════════════════════════

summ 的"摘要 + 完整"双轨制：
  - 摘要 note 只有 ~40 token（固定开销）
  - new 历史部分比 pin 策略的历史部分略长（因为 note 腾出了更多空间）
  - 系统提示同样钉住
  - 总 token 数在 5615~23548 之间，和 pin 的 5614~23548 几乎一致

这说明"软压缩"在 token 预算差不多的前提下，
比"硬截断"能保住更多事实。
"""

import random, re

# ── 和 02 / 03 完全相同的合成对话和测试框架 ──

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
# summarize：简化版"规则替身摘要器"
# ═════════════════════════════════════════════════════════════════════════

def summarize(old):
    """把一段旧历史压缩成 ~40 token 的笔记。

    这是一个**极简版摘要器**（真实产品里由 LLM 自己干）：
      1. 只取 user 说的话（assistant 回复里没用户事实）
      2. 用正则切句子：任何句子边界都算一个句子
      3. 只保留 "My ..." 和 "I ..." 开头的句子（可能藏事实）
      4. 从最新往回装，最多 40 token（短笔记）

    参数:
        old: 旧历史消息列表（不包含系统提示）

    返回:
        如果有可摘要的内容 → ("system", "Notes so far: ...")
        如果没有可摘要的 → None（summ 策略里会跳过 note 部分）
    """
    # 只取 user 消息；用正则切出完整句子（以 .?! 结尾）
    # re.findall(r"[^.?!]+[.?!]", m[1]) 在字符串里找所有句子
    keep = [s for m in old if m[0] == "user"
            for s in re.findall(r"[^.?!]+[.?!]", m[1]) if s.strip().startswith(("My ", "I "))]

    note, used = [], 0
    # 从最新的句子往回装，最多 40 token
    for s in reversed(keep):
        if used + tok(s) > 40: break
        note.insert(0, s.strip()); used += tok(s)

    # 如果有可保留的内容，返回一条特殊的 system 消息（笔记）
    return ("system", "Notes so far: " + " ".join(note)) if note else None


# ═════════════════════════════════════════════════════════════════════════
# summ：钉住系统提示 + 摘要压缩旧历史 + 完整保留新历史
# ═════════════════════════════════════════════════════════════════════════

def summ(ms, N):
    """变体 B：系统提示钉住；装不下的旧话压成一小段笔记，剩下的名额给最新的。

    和 base / pin 的根本区别：
      base：从最新往回装 → 装不下就丢整条（硬截断，语义丢失）
      pin：钉住系统提示 + 从最新往回装 → 装不下也丢整条（还是硬截断）
      summ：钉住系统提示 + 旧历史→摘要（软压缩，语义保留）+ 新历史完整保留

    实现逻辑（两轨制）：
      k = 最近完整保留的条数，从 len(ms)-1 开始往下试
      old = ms[1 : len(ms)-k]     ← 前面的旧历史（会被摘要）
      new = ms[len(ms)-k :]       ← 后面的新历史（完整保留）
      note = summarize(old)       ← 旧历史 → ~40 token 的笔记
      ctx = [system] + [note] + new   ← 三部分拼成窗口
      只要 sum(tok(ctx)) <= N，就返回

      试 k 时从"保留所有新历史"开始，每次 k 减 1 让更多历史进 old（摘要池）
      直到 ctx 能装进窗口 N。

    效果（对比 pin，窗口 150）：
      pin：规则 Cheers 保住了，但 Hotel Aurora 丢了（因为系统提示占了 15 token）
      summ：规则 Cheers 保住了，Hotel Aurora 也保住了（旧历史被摘要腾出空间）
      summ 比 pin 好的原因：summarize 把所有能塞进 40 token 笔记的事实都保留了，
      而 pin 是硬截断——酒店那条要么在要么不在。
    """
    for k in range(len(ms) - 1, -1, -1):          # k 从多到少试
        old, new = ms[1:len(ms) - k], ms[len(ms) - k:]   # old=要摘要的, new=完整保留的
        note = summarize(old) if old else None
        ctx = [ms[0]] + ([note] if note else []) + new
        if sum(tok(m[1]) for m in ctx) <= N: return ctx   # 能装进窗口就返回
    return [ms[0]]   # 兜底：窗口太小装不下任何东西，只返回系统提示


# ═════════════════════════════════════════════════════════════════════════
# 跑 summ 策略，打印结果
# ═════════════════════════════════════════════════════════════════════════

print("窗口 | 规则 | 狗 | 航班 | 订位 | 酒店 | 累计读")
for N in (150, 300, 600, 900, 1200):
    a, total = run(summ, N)
    print(f"{N:>4} | {a['规则']} | {a['狗']} | {a['航班']} | {a['订位']} | {a['酒店']} | {total}")

# 额外打印：不同窗口下生成的笔记内容长什么样
for N in (300, 600, 900):
    note = [m for m in summ(msgs + [FINAL], N) if m[1].startswith("Notes")]
    print(f"窗口 {N} 时的笔记（{tok(note[0][1]) if note else 0} token）：",
          note[0][1] if note else "无")

# ═════════════════════════════════════════════════════════════════════════
# 小结
#
# day05 实验弧线（三种策略渐进）：
#
#  02 base（纯 LIFO 硬截断）：
#     窗口 150 → 丢系统提示 → LLM"忘记规则"
#     只靠增大窗口才能保住系统提示（窗口 1200）
#
#  03 pin（钉住系统提示 + 其余 LIFO）：
#     窗口 150 → 保住系统提示 ✅，但丢了 Hotel Aurora ❌
#     固定 overhead 反而让最新的历史多丢一条
#
#  04 summ（钉住系统提示 + 摘要压缩旧历史）：
#     窗口 150 → 保住系统提示 ✅，也保住 Hotel Aurora ✅
#     软压缩比硬截断在 token 预算相近时能保住更多事实
#
# 真实 LLM 产品的"记忆能力"就是这三种思想的组合：
#   - 钉住系统提示（pin）
#   - 旧历史做摘要（summ）
#   - 最近若干轮完整保留（new）
#   - 加 RAG 检索外部知识（本脚本没覆盖，但也是常见手段）
#
# 摘要器本身就是 LLM 的一个"内化技能"——
# Claude 的持续对话、ChatGPT 的记忆都是 LLM 在做 summarize。
# 本脚本用简化正则替代 LLM，是原理演示。
# ═════════════════════════════════════════════════════════════════════════
