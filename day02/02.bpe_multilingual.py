"""BPE 多语言对比：纯英文训练 vs 中英混合训练的效果差异。

脚本用相同的 200 次合并预算，分别在两种语料上训练 BPE：
  模型 A：只用英文训练
  模型 B：英文 + 中文一起训练

然后在 4 段文本上各自编码，对比 token 数量，观察：
  1) 模型 B 因为从中文里学得了新的合并规则（中文字节对），
     所以中文文本的 token 数大幅下降（A: 309 vs B: 138）。
  2) 但代价是英文训练文本身的 token 数上升了
     （A: 271 vs B: 328）——因为 200 次预算是固定的，
     B 模型花了一部分合并次数在中文上，英文高频组合的合并就被挤掉了。
  3) 英文新句（H1, H2）上两者几乎相同——英文高频组合合并规则
     两者都学到了，新句里不会出现 A 漏掉的情况。

此外脚本还展示了一个有趣现象：BPE 可能把一个汉字（UTF-8 3 字节）
拆成"半个汉字"的 token——比如 b'\\xe4\\xb8' 是"我" (E6 88 91) 的前 2 字节，
被合并成新 token 了，剩下的第 3 字节单独出现。这是 BPE 的"字节级"本质决定的：
它只看相邻字节频度，不关心 Unicode 字符边界。
"""

# ── 四段语料 ──────────────────────────────────────────────────────
# EN：英文介绍 BPE 的段落（01 脚本里用过的同一段）
EN = ("A language model never sees letters. Before any training starts, a tokenizer cuts the text into small pieces "
   "called tokens, and every token is replaced by a number. The model reads those numbers, one after another, and "
   "tries to guess the next one. A good tokenizer keeps common words whole, such as the, and, and token, and "
   "breaks rare words into familiar pieces, so tokenization becomes token and ization. This matters for cost: the "
   "longer the token sequence, the more work the model does for the same sentence. So when we train a tokenizer, "
   "we are looking for a short sequence that still loses nothing. The recipe is simple. Start from single bytes, "
   "count which two neighbors appear together most often, merge them into one new token, and repeat. After a few "
   "hundred merges, frequent endings like ing, ion and ed become single tokens, and a whole word like training is "
   "often just one or two.")

# ZH：中文介绍 BPE 的段落（约 309 字节的 UTF-8）
# UTF-8 编码：每个汉字 3 字节，所以中文初始序列长度 = 字节数
ZH = ("语言模型读到的不是文字，而是一串编号。分词器先把文本切成小块，再把每一小块换成一个编号。常见的词会被合并成一个整体，少见的词会被拆成几个熟悉的部分。词表越大，同一句话的编号越少，但是模型要记住的东西也越多。")

# H1, H2：两个英文 Holdout 句（不在训练语料里），用来测泛化
H1 = ("The tokenizer turns every sentence into numbers. Common words stay whole, and rare words are broken into "
   "smaller pieces. A bigger vocabulary gives shorter sequences, but the model has more to remember.")
H2 = ("We landed in Lisbon on a rainy Friday and walked up the hill to a tiny cafe. The coffee was strong, the tram "
   "was late, and the view over the river made everyone forget the weather.")

from collections import Counter


# ── 以下四个函数和 01.bpe_tokenizer.py 完全相同，不再重复注释 ──────
def merge(ids, pair, new):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new); i += 2
        else:
            out.append(ids[i]); i += 1
    return out

def train(text, k):
    ids = list(text.encode())
    merges, lens, cnts = [], [len(ids)], []
    for i in range(k):
        cnt = Counter(zip(ids, ids[1:]))
        pair = max(cnt, key=cnt.get)
        cnts.append(cnt[pair])
        merges.append((pair, 256 + i))
        ids = merge(ids, pair, 256 + i)
        lens.append(len(ids))
    return merges, lens, cnts

def encode(text, merges):
    ids = list(text.encode())
    for pair, new in merges:
        ids = merge(ids, pair, new)
    return ids

def table(merges):
    v = {i: bytes([i]) for i in range(256)}
    for (a, b), n in merges:
        v[n] = v[a] + v[b]
    return v

# ── 训练两个模型（同样预算 200 次合并） ─────────────────────────────
K = 200
mA, _, _ = train(EN, K)                   # 模型 A：只用英文训练
mB, _, _ = train(EN + "\n" + ZH, K)       # 模型 B：英文 + 中文混合训练

vB = table(mB)  # B 的词表（token id → 原始字节串的反查）

# ── 在 4 段文本上分别编码，对比 token 数量 ──────────────────────────
print("文本      | 字节 | A 的 token 数 | B 的 token 数")
for name, t in (("英文训练文", EN), ("中文训练文", ZH), ("英文新句 H1", H1), ("英文新句 H2", H2)):
    print(f"{name} | {len(t.encode()):>4} | {len(encode(t, mA)):>4} | {len(encode(t, mB)):>4}")
# 解读：
#   英文训练文：A < B —— A 的 200 次全花在英文上，B 分了一部分给中文
#   中文训练文：A > B —— A 根本没见过中文，字节对没合并；B 合并了中文字节对，token 数大幅下降
#   英文新句：两者差不多 —— 高频英文 pair 两者都学到了

# ── 统计 B 模型中有多少次合并涉及中文字节 ──────────────────────────
# UTF-8 下 ASCII 字节 < 128，中文字节全部 >= 128（多字节序列的高字节标记）
# 所以"包含中文字节"= bytes 里有任何 byte >= 128
nz = sum(1 for _, n in mB if any(c >= 128 for c in vB[n]))
print("B 的", K, "次合并里, 含中文字节的有", nz, "次")

# ── 看 B 的前 24 个新 token（字节串形式） ────────────────────────────
print("B 的前 24 个新 token:", [vB[256 + i] for i in range(24)])
# 观察：前 12 个都是 ASCII 高频组合（' t', 'e ', 'en', ' a', ...）
# 到第 13 个开始出现含 >=128 的字节（比如 b'\xe4\xb8'）——这是中文 pair 被合并了

# ── "半个汉字"的例子 ──────────────────────────────────────────────────
# UTF-8 下每个汉字 = 3 字节（且能被 3 整除的不一定是完整汉字，但"不能被 3 整除"肯定不是）
# 这里找几个"含中文字节 + 字节数不是 3 的倍数"的 token，就是"半个汉字"
half = [n for _, n in mB
        if any(c >= 128 for c in vB[n]) and len(vB[n]) % 3 != 0][:3]
print("不是整个汉字的 token 例子:", [vB[n] for n in half])
# 典型例子：b'\xe4\xb8', b'\xe8\xaf', b'\xe7\x9a'
# 都是 2 字节，属于某个汉字的前 2/3（UTF-8 中文字符是 3 字节）
# 这就是 BPE 的"字节级本质"：它只看字节频度，不管字符边界
# 在大规模真实 tokenizer 里，会通过 Unicode normalization 等手段缓解这个问题
