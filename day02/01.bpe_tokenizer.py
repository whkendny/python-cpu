"""用 60 行代码亲手实现一个 BPE（Byte Pair Encoding）Tokenizer。

BPE 是 GPT / CLIP / RoBERTa 等几乎所有现代 LLM 默认使用的分词算法。
核心思想极其简单：

1. 把语料切成 UTF-8 字节序列（初始词表 256 个 token，每个代表一个字节）
2. 找出现频率最高的相邻字节对，合并成新 token（词表 +1）
3. 重复步骤 2，直到词表大小达到目标

本脚本从零实现了 merge / train / encode / table 四个核心函数，
用一段英文介绍文字当语料，演示 200 次合并的全过程。

观察要点：
  - 前几次合并省 token 非常快（高频字母组合）；后期越来越慢
  - 合并 k 次后词表大小 = 256 + k
  - encode + table 可以无损还原原文（BPE 是可逆的）

────────────────────────────────────────────────────────────────────────
补充：BPE 最多能合并多少次？

  理论上限（每次合并只消掉 1 个 pair）= 初始序列长度 − 1。
    本脚本的 EN 语料初始 893 字节，上限就是 892 次。

  但实际上通常远达不到这个上限——因为一次合并可能同时消掉
  多处相同的高频 pair。比如序列里有 3 处 'he' 挨在一起，
  merge(ids, ('h','e'), new) 一轮就干掉全部 3 处，
  序列长度一次性 −3，不是 −1。

  所以前 10 次平均每次省 ~17 个 token（高频组合多），
  后期每个 pair 只出现 1~2 次，每次才省 1 个。

  什么时候会停？
    a) len(ids) == 1：合到底了，只剩一个 token
    b) Counter(zip(ids, ids[1:])) 为空或 max count == 1：
       没有任何 pair 重复出现，再合也省不了

  真实 BPE 训练不会合到底——设一个目标词表大小就停了
  （GPT-2 用 50257），后期边际收益为 0 且词表膨胀。
────────────────────────────────────────────────────────────────────────
"""

# 一段英文介绍文本，作为 BPE 训练的语料
# 内容讲的就是 tokenizer 本身——元叙事，方便对照学习
EN = ("A language model never sees letters. Before any training starts, a tokenizer cuts the text into small pieces "
   "called tokens, and every token is replaced by a number. The model reads those numbers, one after another, and "
   "tries to guess the next one. A good tokenizer keeps common words whole, such as the, and, and token, and "
   "breaks rare words into familiar pieces, so tokenization becomes token and ization. This matters for cost: the "
   "longer the token sequence, the more work the model does for the same sentence. So when we train a tokenizer, "
   "we are looking for a short sequence that still loses nothing. The recipe is simple. Start from single bytes, "
   "count which two neighbors appear together most often, merge them into one new token, and repeat. After a few "
   "hundred merges, frequent endings like ing, ion and ed become single tokens, and a whole word like training is "
   "often just one or two.")

from collections import Counter


def merge(ids, pair, new):
    """在 id 序列中把所有相邻的 pair 替换成 new。

    参数:
        ids:  当前 token id 列表，如 [97, 32, 116, 104, 101]
        pair: 要合并的相邻 pair，如 (104, 101) 即 'h'+'e'
        new:  合并后的新 id，如 256

    返回替换后的新列表（不会原地修改 ids）。

    逻辑：遍历 ids，每遇到 ids[i]==pair[0] 且 ids[i+1]==pair[1]，
    就把这一对换成 new，跳两格继续；否则原样保留。
    """
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new); i += 2       # 匹配 → 合并，前进 2 格
        else:
            out.append(ids[i]); i += 1    # 不匹配 → 原样保留，前进 1 格
    return out


def train(text, k):
    """对 text 执行 k 次 BPE 合并，返回：

        merges:  每次合并的 (pair, new_id) 列表 —— 这就是 tokenizer 的"规则表"
        lens:    每次合并后序列的长度（可用来观察压缩速度）
        cnts:    每次合并时被合并 pair 出现的次数

    流程：
        1. 把 text 编码成 UTF-8 字节 → token id（每个字节 0~255）
        2. 循环 k 次：
           a. 统计当前所有相邻 pair 的出现次数
           b. 取出现最多的 pair
           c. 用 merge() 合并之，新 token id 从 256 开始递增
        3. 返回全部合并记录
    """
    ids = list(text.encode())           # UTF-8 编码 → 字节序列（int 列表）
    merges, lens, cnts = [], [len(ids)], []
    for i in range(k):
        # 提前退出条件 1：合到底了（只剩 1 个 token，没有相邻 pair）
        if len(ids) < 2:
            break

        # 统计相邻 pair 频次：zip(ids, ids[1:]) 生成所有 (ids[i], ids[i+1])
        cnt = Counter(zip(ids, ids[1:]))

        # 提前退出条件 2：没有任何 pair 重复出现（max count == 1），
        # 再合一次最多也只省 1 个 token，边际收益为 0
        if not cnt or max(cnt.values()) < 2:
            break

        pair = max(cnt, key=cnt.get)    # 取出现最多的 pair
        cnts.append(cnt[pair])          # 记录这个 pair 出现了多少次
        merges.append((pair, 256 + i))  # 新 token id 从 256 开始（0~255 留给原始字节）
        ids = merge(ids, pair, 256 + i)  # 执行合并
        lens.append(len(ids))           # 记录合并后序列长度
    return merges, lens, cnts


def encode(text, merges):
    """用训练好的 merges 规则把 text 编码成 token id 序列。

    注意：必须按 merges 的顺序依次应用（先合并的 pair 优先级更高），
    这与训练时的顺序一致。
    """
    ids = list(text.encode())
    for pair, new in merges:
        ids = merge(ids, pair, new)
    return ids


def table(merges):
    """从 merges 规则反推出每个 token id 对应的原始字节串。

    初始：0~255 各自对应单个字节 bytes([i])
    之后：每个新 token id = 它两个子 token 的字节串拼接（v[a] + v[b]）

    返回的字典 v 可以用来做 decode：v[id] → bytes，再 .decode() 成 str。
    """
    v = {i: bytes([i]) for i in range(256)}       # 初始词表：256 个单字节 token
    for (a, b), n in merges:
        v[n] = v[a] + v[b]                         # 新 token 的字节串 = 两个子 token 拼接
    return v


# ── 训练：200 次合并 ───────────────────────────────────────────────
merges, lens, cnts = train(EN, 200)
vocab = table(merges)
nb = len(EN.encode())    # 原始语料的 UTF-8 字节数（训练前的序列长度）

# ── 打印原始语料信息 ───────────────────────────────────────────────
print("语料:", len(EN), "个字符, ", nb, "个字节")
print("汉字「我」的 UTF-8 字节:", list("我".encode()), "  字母 e:", list("e".encode()))
# 说明：UTF-8 下 ASCII 字符都是 1 字节（0~127），汉字是 3 字节
# 所以 BPE 初始词表 256 个 token 对 ASCII 语料已够用，对中文/日文则需要更多合并

# ── 打印前 50 次合并详情，可以改变合并的次数观察一下 ───────────────────────────────────────────
print("前 50 次合并 \n (新 token | 这一对出现次数 | 合并后序列长度)")
for i in range(50):
    print(f"{i+1:>3}      | {vocab[256+i]!r:<10} | {cnts[i]:>2} | {lens[i+1]}")

# ── 合并过程中序列长度的变化 ───────────────────────────────────────
print("合并次数 k | 词表大小 | 序列长度 | 字节/token")
for k in (0, 10, 20, 50, 100, 150, 200):
    if k < len(lens):
        print(f"{k:>10} | {256 + k:>8} | {lens[k]:>8} | {nb / lens[k]:.2f}")
    else:
        print(f"{k:>10} | -  (只合到 {len(lens)-1} 次就无高频 pair 了)")
# 观察：k 越大，序列越短，平均每个 token 包含的字节数越多

# ── 合并后期效率骤降 ───────────────────────────────────────────────
print("第 1~10 次平均每次省", round((lens[0] - lens[10]) / 10, 1), "个 token;",
      "第 151~200 次平均每次省",
      round((lens[min(150, len(lens)-1)] - lens[-1]) / max(1, len(lens) - 1 - 150), 1), "个")
# 典型现象：前 10 次每次省好几个 token；后期合并一次可能只省 1 个甚至 0 个
# 所以 BPE 词表不是越大越好——边际收益递减

# ── 验证 encode 的正确性（与训练时的序列一致 + 可无损还原）──────────
ids = encode(EN, merges)
print("重放规则得到同样的序列:", len(ids) == lens[min(len(lens) - 1, 200)],
      " 还原成原文:", b"".join(vocab[i] for i in ids).decode() == EN)
# 这两行都应打印 True —— BPE 是确定性的、可逆的

# ═════════════════════════════════════════════════════════════════════════
# 附：直接跑到底，看看本语料实际能合多少次（演示"高频 pair 一轮消多处"现象）
# ═════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("跑到底测试：让 train() 一直合到不能再合为止")
print("=" * 60)

# 给 train 一个超大 k，让它在安全退出条件触发时自己停
merges2, lens2, cnts2 = train(EN, k=10000)
actual_max_k = len(merges2)         # 实际执行的合并次数（train 内部提前 break 了）
initial_len = lens2[0]              # 初始序列长度
theory_max_k = initial_len - 1      # 理论上限（每次只消 1 个 pair）
final_len = lens2[-1]               # 最终序列长度

print(f"初始序列长度         = {initial_len}")
print(f"理论最大合并次数       = {theory_max_k}  （每次只消 1 个 pair）")
print(f"实际执行的合并次数     = {actual_max_k}")
print(f"最终序列长度           = {final_len}  （{'合到底了' if final_len == 1 else '提前停在无高频 pair'}）")

# 算一下前几次和后几次平均每次省多少 token
if len(lens2) > 11:
    early = (lens2[0] - lens2[10]) / 10
    late_start = max(100, len(lens2) - 50)
    late = (lens2[late_start] - lens2[-1]) / max(1, len(lens2) - 1 - late_start)
    print(f"前 10 次 平均每次省   {early:.1f} 个 token   ← 高频组合多，一轮消好多")
    print(f"后 {len(lens2) - 1 - late_start} 次 平均每次省   {late:.1f} 个 token   ← 边际收益递减")

print(f"\n结论：理论上限 {theory_max_k} 次 vs 实际 {actual_max_k} 次，差了"
      f" {theory_max_k - actual_max_k} 次，原因是一次合并能同时消掉多处相同的高频 pair。")
