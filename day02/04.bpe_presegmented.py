"""BPE 进阶版：预切分 + 词频加权的合并训练。

与 01.bpe_tokenizer.py 的核心区别：
  1) 预切分（pre-segmentation）：先用正则把文本切成一个个"词块"（空格+单词、
     标点、空白），BPE 合并只在每个词块内部发生，不会跨空格合并。
     这也是 WordPiece / SentencePiece 等工业级 tokenizer 的做法——
     避免出现把 "the a" 里的 " a" 合成一个 token 这种怪现象。
  2) 词频加权：统计 pair 频度时，高频词贡献的 pair 出现次数按词频倍增。
     比如 "Paris" 在训练里出现 2 次，它内部的 pair 各算 2 次。
     这比"把整个文本拼起来逐 pair 数"更高效（避免重复遍历相同词），
     结果也等价。

观察点：
  - 英文句 token 数随着合并下降，中文几乎不降（中文 pair 被词频稀释）
  - 中文片段被合并时，可能合并的是"半个汉字"的字节 → 解码变 □
  - strawberry 这种训练里只出现 1 次的词，pair 频度天然低，很难被合并
  - MORE_ZH 开关：把中文补成全段后，中文 pair 被合并的数量会大幅上升
"""

import re
from collections import Counter

# ── 中文占比开关 ────────────────────────────────────────────────────
# False（基线）：中文只有开头 2 句，只占训练文本的 21%
# True（变体）：中文补成整段译文，占比翻倍 → 中文 pair 合并数量大幅上升
MORE_ZH = False

# ── 训练语料 ──────────────────────────────────────────────────────
# EN：英文段落（约 961 字节），讲玛雅的旅行应用项目
# ZH_HEAD：前两句中文
# ZH_REST：后半段中文
EN = ("Every morning Maya checks the weather on her phone, then walks to the train. "
      "On the train she reads the news and answers messages from her team. "
      "The team builds a travel app that helps people plan trips, book trains and find hotels. "
      "This week they are adding a new feature: the app will read a photo of a menu and translate it. "
      "Maya writes the code, tests the code and ships it in small steps. "
      "Her friend Lucas works on the search page. When people type a city, the app shows "
      "trains, flights and the weather for the next days. Most people search for Paris, Tokyo, "
      "Rome and New York. The capital of France is Paris. The capital of Japan is Tokyo. "
      "The capital of Italy is Rome. In the evening Maya plays music, cooks pasta with her "
      "friends and makes a strawberry cake. They talk about the places they want to visit "
      "next year and the songs they want to learn. On the weekend Maya runs in the park, "
      "reads a book about space and watches a football match with Lucas. ")
ZH_HEAD = ("玛雅每天早上先在手机上看天气，再走路去坐火车。她在火车上看新闻，回复团队的消息。"
           "团队在做一个旅行应用，帮人安排行程、买火车票、找酒店。法国的首都是巴黎，日本的首都是东京。")
ZH_REST = ("这周他们要加一个新功能：应用能读一张菜单的照片，再把它翻译出来。玛雅写代码、测代码，一小步一小步地上线。"
           "她的朋友卢卡斯负责搜索页。有人输入一个城市，应用就显示火车、航班和接下来几天的天气。"
           "大多数人搜的是巴黎、东京、罗马和纽约。意大利的首都是罗马。晚上玛雅放音乐，和朋友们一起做意大利面，"
           "再烤一个草莓蛋糕。他们聊明年想去的地方，聊想学的歌。周末玛雅在公园跑步，读一本讲太空的书，和卢卡斯一起看一场足球赛。")
ZH = ZH_HEAD + ZH_REST if MORE_ZH else ZH_HEAD

TEXT, BUDGET = EN + ZH, 150   # 合并预算固定 150 次


def pieces(s):
    """把文本切成若干个词块，合并只在块内发生，不会跨块。

    正则拆解：
      r" ?\\w+"       → 可选的一个空格 + 若干字母数字下划线（英文单词）
      r" ?[^\\w\\s]+" → 可选的一个空格 + 连续的非单词非空白字符（标点、中文）
      r"\\s+"         → 纯空白（空格、换行）单独成块

    例如 "The capital of France is Paris." 会切成：
    [' The', ' capital', ' of', ' France', ' is', ' Paris', '.']

    注意：每个"单词块"前面带一个空格（除了第一个单词），
    所以 ' t' 和 'he' 是独立的，' the' 作为整体也能被一次合并出来——
    这和 GPT-2 tokenizer 把空格当作 token 前缀的做法一致。
    """
    return re.findall(r" ?\w+| ?[^\w\s]+|\s+", s)


def merge(w, a, b, new):
    """在一个词块（tuple of int）里把相邻的 (a, b) 全部替换成 new。

    与 01 脚本里的 merge 几乎相同，唯一区别是输入 w 是 tuple 而非 list
    （因为用 Counter 做 key 时 tuple 可哈希、list 不行）。
    """
    out, i = [], 0
    while i < len(w):
        if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
            out.append(new); i += 2
        else:
            out.append(w[i]); i += 1
    return tuple(out)


def train(text, n):
    """训练：每轮合并出现最多的 pair，按先后顺序记下规则。

    与 01 脚本的 train 有两处关键差异：
      1) 词频加权：Counter 存的是 (词的字节tuple → 词频)，
         统计 pair 时每个 pair 的出现次数 = 所在词的词频。
         比如 "the" 出现 10 次，它内部的 pair 各算 10 次。
         这样避免了把整个文本逐字节遍历，对长语料高效得多。
      2) 合并后整表更新：words = Counter({merge(w, a, b, new): f for ...})
         每轮把所有词里的 (a,b) 替换成 new，重新建 Counter。

    退出条件：预算用完，或 pairs.most_common(1)[0][1] < 2（边际收益为 0）。
    """
    # 初始：每个词块的 UTF-8 字节 tuple 作为 key，出现次数作为 value
    words = Counter(tuple(p.encode()) for p in pieces(text))

    rules = []
    for i in range(n):
        # 统计所有 pair 的加权出现次数
        pairs = Counter()
        for w, f in words.items():       # w=字节tuple, f=词频
            for a, b in zip(w, w[1:]):   # 词内所有相邻 pair
                pairs[a, b] += f         # pair 频度 += 词频（加权）

        (a, b), c = pairs.most_common(1)[0]   # 拿最频繁的一对
        if c < 2:                              # 提前停：这一对只出现 1 次，合并无收益
            break

        rules.append((a, b, 256 + i))          # 记录规则：(左字节, 右字节, 新 id)
        # 把所有词里的 (a,b) 替换成新 token id，重建 Counter
        words = Counter({merge(w, a, b, 256 + i): f for w, f in words.items()})
    return rules


def encode(s, rules):
    """用学到的规则把新文本编码成 token id 列表。

    流程：先 pieces 预切分 → 每个词块依次应用全部合并规则 → 拼起来。
    和 train 里保持同样的 pieces 逻辑，保证编码一致。
    """
    ids = []
    for p in pieces(s):
        w = tuple(p.encode())              # 词块 → 字节 tuple
        for a, b, new in rules:             # 按训练顺序应用每一条合并规则
            w = merge(w, a, b, new)
        ids += w                            # 把这个词块的 token id 加进结果
    return ids


# ── 训练 ────────────────────────────────────────────────────────────
rules = train(TEXT, BUDGET)

# 词表反查：token id → 原始 bytes（递归拼接，同 01/02/03 脚本）
vocab = {i: bytes([i]) for i in range(256)}
for a, b, new in rules:
    vocab[new] = vocab[a] + vocab[b]

# ── 两个辅助 lambda ────────────────────────────────────────────────
# txt: 把 token id 解成可读字符串；UTF-8 解码失败的字节碎片显示为 □
#      （中文被拆成半个汉字时就会出现 □）
txt = lambda t: vocab[t].decode("utf-8", "replace").replace("\ufffd", "□")
# show: 把一段文本按规则切成 "token1|token2|token3|..." 形式
show = lambda s: "|".join(txt(t) for t in encode(s, rules))


# ── 打印统计 ────────────────────────────────────────────────────────
tests = ["The capital of France is Paris.", "法国的首都是巴黎。", "strawberry"]
eb, zb = len(EN.encode()), len(ZH.encode())

# zr: 150 条规则里，有多少条合并出来的 token 含中文字节 (>=128)
# 中文字节在 UTF-8 里全部 >= 128；ASCII 全部 < 128
zr = sum(any(x > 127 for x in vocab[c]) for _, _, c in rules)

print(f"训练文本：英文 {eb} 字节，中文 {len(ZH)} 个字 = {zb} 字节，中文占 {zb / (eb + zb):.0%}")
print(f"学了 {len(rules)} 条合并规则，其中 {zr} 条是中文片段\n")

# 不同合并次数下，各测试句的 token 数变化
print("合并次数   英文句   中文句   strawberry   ← 各要几个 token")
for n in [0, 20, 100, len(rules)]:
    print(f"{n:>5}" + "".join(f"{len(encode(s, rules[:n])):>9}" for s in tests))

# 最早学到的 6 个 token（高频 pair 的合并结果）
print(f"\n最早学到的 6 块：{[txt(c) for _, _, c in rules[:6]]}")

# 把测试句切成 token 展示：
for s in tests:
    print(f"{s} → {show(s)}")

# 打印训练文本里几个关键词的出现次数——理解为什么某些词被合并、某些没被合并
# 高频词（capital 3 次、Paris 2 次、首都 2 次）的 pair 被加权放大，更容易被合并
# 只出现 1 次的（France、strawberry、巴黎）pair 频度天然低，很难被合并
print("训练文本里出现几次：" + "，".join(f"{w} {TEXT.count(w)}"
                                       for w in ["capital", "Paris", "France", "strawberry", "首都", "巴黎"]))
