"""BPE 合并次数 k 对压缩率和泛化的影响。

BPE 训练有一个核心超参数：要合并多少次（k）。k 越大，词表越大，
每 token 承载的字节数越多（压缩率越高），但词表膨胀。

本脚本做四组观察：
  1) 第几次开始出现"合并的 pair 只出现 1 次"——边际收益拐点
  2) 不同 k 下，训练文 vs 新句的压缩率 (bytes/token) 变化曲线
     观察：训练文一路涨；新句涨得慢且很快饱和（泛化有限）
  3) k=100 时，'tokenization' 和 'unbelievably' 被切成什么
  4) k=100 时中文长句的 token 数（英文训练的 BPE 对中文效果差）
  5) 往返还原：encode → decode 是否无损（BPE 是可逆的）
"""

# ── 四段语料 ──────────────────────────────────────────────────────
EN = ("A language model never sees letters. Before any training starts, a tokenizer cuts the text into small pieces "
   "called tokens, and every token is replaced by a number. The model reads those numbers, one after another, and "
   "tries to guess the next one. A good tokenizer keeps common words whole, such as the, and, and token, and "
   "breaks rare words into familiar pieces, so tokenization becomes token and ization. This matters for cost: the "
   "longer the token sequence, the more work the model does for the same sentence. So when we train a tokenizer, "
   "we are looking for a short sequence that still loses nothing. The recipe is simple. Start from single bytes, "
   "count which two neighbors appear together most often, merge them into one new token, and repeat. After a few "
   "hundred merges, frequent endings like ing, ion and ed become single tokens, and a whole word like training is "
   "often just one or two.")
H1 = ("The tokenizer turns every sentence into numbers. Common words stay whole, and rare words are broken into "
   "smaller pieces. A bigger vocabulary gives shorter sequences, but the model has more to remember.")
H2 = ("We landed in Lisbon on a rainy Friday and walked up the hill to a tiny cafe. The coffee was strong, the tram "
   "was late, and the view over the river made everyone forget the weather.")
ZH = ("语言模型读到的不是文字，而是一串编号。分词器先把文本切成小块，再把每一小块换成一个编号。常见的词会被合并成一个整体，少见的词会被拆成几个熟悉的部分。词表越大，同一句话的编号越少，但是模型要记住的东西也越多。")

from collections import Counter


# ── BPE 核心四函数（同 01/02 脚本，省略重复注释）──────────────────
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
        cnts.append(cnt[pair])          # 记录这次被合并 pair 的出现次数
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

# ── 训练：用较大的 k=400（比之前的 200 翻倍，能看到更长的边际收益曲线）──
merges, lens, cnts = train(EN, 400)
vocab = table(merges)

# ── 观察 1：边际收益拐点 ────────────────────────────────────────────
# cnts[i] 是第 i 次合并时被选中 pair 的出现次数
# 当 cnts[i] == 1 时，说明那一对只出现 1 次——合一次最多消掉 1 个 token，
# 边际收益为 0，词表却多了 1。这是 BPE 训练的自然"饱和点"。
first1 = cnts.index(1) + 1    # Python 从 0 计数，+1 转成人类可读的"第 N 次"
print("合并到第", first1, "次时, 被合并的那一对只出现 1 次")
# 典型值在 100 多——200 次时已经接近饱和

# ── 观察 2：不同 k 下训练文 vs 新句的压缩率 ───────────────────────────
print("k | 词表 | 训练文 | 新句 H1 | 新句 H2   (字节/token)")
for k in (0, 50, 100, 200, 300, 400):
    # 对每段文本算 bytes/token：越大说明每 token 承载的字节越多（压缩率越高）
    r = [len(t.encode()) / len(encode(t, merges[:k])) for t in (EN, H1, H2)]
    print(f"{k:>3} | {256 + k:>4} | {r[0]:>6.2f} | {r[1]:>7.2f} | {r[2]:>7.2f}")
# 观察：
#   训练文：一路涨（从 1.00 到 ~3.30），因为每次合并都针对训练文优化
#   新句 H1/H2：涨得慢且很快饱和——没见过的 pair 不会被合并，泛化有上限

# ── 观察 3：k=100 时具体的分词切分 ───────────────────────────────────
m = merges[:100]       # 取前 100 条合并规则
v = table(m)

print("k=100 切 tokenization:", [v[i] for i in encode("tokenization", m)])
# 预期类似 [b' token', b' iz', b' ation'] 或类似组合——高频组合被合并，罕见组合切得碎
print("k=100 切 unbelievably:", [v[i] for i in encode("unbelievably", m)])
# 预期类似 [b'un', b'bel', b'iev', b'ably'] —— 没见过的长词会被拆成高频子串

# ── 观察 4：英文训练的 BPE 对中文的效果 ──────────────────────────────
print("中文 103 字, k=100 之后 token 数:", len(encode(ZH, m)), " 字节数:", len(ZH.encode()))
# 中文初始：103 字 × 3 字节 = 309 token（如果没合并任何 pair）
# 用英文训练的 BPE：几乎没见过中文字节 pair → token 数 ≈ 字节数
# 这就是为什么真实 tokenizer 必须在多语言混合语料上训练

# ── 观察 5：往返无损还原（BPE 可逆性验证）──────────────────────────────
s = H2
print("新句往返还原:", b"".join(v[i] for i in encode(s, m)).decode() == s)
# 必须为 True——BPE 是纯字节替换，encode 把 pair 合并，table 把 token 还原成字节，
# 拼回去一定和原文的 UTF-8 一致。这也是 GPT-2 能用 BPE 的前提。
