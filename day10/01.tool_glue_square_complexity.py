"""第 10 章实验 1：工具调用的"平方复杂度"——N 个应用 x M 个工具，要手写 N*M 段对接代码

════════════════════════════════════════════════════════════════════════
这个脚本在讲什么——为什么需要"统一的工具调用协议"
════════════════════════════════════════════════════════════════════════

背景：假设有 3 个 AI 应用（alpha / beta / gamma），每个都想调用 2 个工具：
  - get_temperature(city)：查城市气温
  - convert_length(value, unit)：长度换算成公里

问题：3 个应用写工具请求的格式各不相同。
  alpha 的请求：  CALL get_temperature(Oslo)        ← 伪代码风格
  beta 的请求：   {"name": "...", "arguments": {...}} ← JSON 风格
  gamma 的请求：  <call tool="..."><city>Oslo</city></call> ← XML 风格

后果：为了让每个工具能读懂每个应用的请求，
  每一对（应用, 工具）都要手写一段"解析请求 → 调用工具"的对接函数。
  → 3 个应用 x 2 个工具 = 6 个对接函数（a1, a2, b1, b2, g1, g2）。

这就是经典的"N x M 平方问题"：
  应用越多、工具越多，对接代码呈平方增长，每加一个工具要改所有应用，每加一个应用要改所有工具。
  → 业界的解法就是"统一工具调用协议"：所有应用都按同一套格式发请求，
    所有工具都按同一套格式收请求，对接代码从 N*M 段降到 N+M 段。
  → OpenAI 的 function calling / JSON Schema 就是这个思路（后续实验会展开）。

════════════════════════════════════════════════════════════════════════
数据构造
════════════════════════════════════════════════════════════════════════

两个工具（都是普通函数，本身很简单）：
  get_temperature(city)：查表返回气温，{"Oslo": -3, "Tokyo": 11, "Lima": 24}
  convert_length(value, unit)：按单位倍率换算成公里，mile=1.609，kilometre=1.0

三个应用发出的请求（注意 key：t = temperature 请求，l = length 请求）：
  ALPHA：CALL get_temperature(Oslo) / CALL convert_length(5, mile)
  BETA： JSON 字符串，{"name": ..., "arguments": {...}}
  GAMMA：XML 字符串，<call tool="..."><city>Oslo</city></call>

════════════════════════════════════════════════════════════════════════
核心结构：glue 字典 + pair 装饰器
════════════════════════════════════════════════════════════════════════

glue = {}  键是 (应用名, 工具名) 元组，值是负责解析该应用请求的对接函数。

pair(app, tool) 是个装饰器工厂：
  返回一个装饰器，把被装饰的函数登记到 glue[(app, tool)] 里。
  → 每写一对（应用, 工具），就用 @pair("alpha", "get_temperature") 标一个函数，
    这个函数负责把该应用发来的那串请求文本解析成参数，再调对应工具。

6 个对接函数各自解析自己应用的格式：
  a1 / a2（alpha）：用正则提取括号里的参数
  b1 / b2（beta）：用 json.loads 解析 JSON 取 arguments
  g1 / g2（gamma）：用正则提取 XML 标签里的内容

════════════════════════════════════════════════════════════════════════
运行结果（实际跑出来）
════════════════════════════════════════════════════════════════════════

  alpha -> Oslo: -3 C | 5.0 mile = 8.04 km
  beta  -> Oslo: -3 C | 5.0 mile = 8.04 km
  gamma -> Oslo: -3 C | 5.0 mile = 8.04 km
  对接函数一共 6 个 = 3 个应用 x 2 个工具

逐条解读：

  【三个应用输出完全相同】
    alpha / beta / gamma 虽然请求格式天差地别，
    但经过各自的对接函数解析后，都正确调用了同一个工具，得到同一结果。
    → 功能上没问题，问题在"维护成本"。

  【6 个对接函数 = 3 x 2】
    这就是平方复杂度的直接体现：现在只有 3 应用 2 工具，就要写 6 段解析代码。
    要是 10 个应用 x 10 个工具，就是 100 段，且每段格式都不一样，全靠人维护。
    → 统一协议（标准化请求格式）是这个问题唯一的工程解。

════════════════════════════════════════════════════════════════════════
关键洞察
════════════════════════════════════════════════════════════════════════

1. 工具本身很简单，难的是"读懂请求"：
   get_temperature / convert_length 都是几行的小函数。
   真正繁琐的是把每种应用自定义的请求格式解析成函数参数。

2. 平方复杂度（N x M）：
   N 个应用、M 个工具，对接代码 = N x M 段。
   → 每新增一个工具，要给 N 个应用各写一段对接；每新增一个应用，要给 M 个工具各写一段。

3. 统一协议的价值：
   如果所有应用都用同一套格式发请求（比如 beta 的 JSON 风格），
   那么只需要"M 段工具解析代码"或"1 个统一分发器"，N x M 就降到 N + M。
   → 这就是现代 LLM function calling / tool schema 要解决的问题。

4. day10 实验弧线：
   01 本脚本：没有统一协议，手写 6 段对接代码，平方复杂度。
   后续脚本：引入统一协议（如 JSON Schema + 名称分发），把对接代码压到最少。
"""

import json, re

# ═════════════════════════════════════════════════════════════════════════
# 两个工具（普通函数，本身逻辑很简单）
# ═════════════════════════════════════════════════════════════════════════

def get_temperature(city):
    # 参数 city: str，城市名；返回 str，"城市: 气温 C"
    data = {"Oslo": -3, "Tokyo": 11, "Lima": 24}
    return f"{city}: {data[city]} C"

def convert_length(value, unit):
    # 参数 value: 数值（传入时是 str，需自行 float()）；unit: str，"mile" 或 "kilometre"
    # 返回 str，换算成公里的结果
    factor = {"mile": 1.609, "kilometre": 1.0}
    return f"{float(value)} {unit} = {round(value * factor[unit], 2)} km"

# ═════════════════════════════════════════════════════════════════════════
# 三个应用写出来的请求（各有各的格式）
#   key 约定：t = temperature 请求，l = length 请求
# ═════════════════════════════════════════════════════════════════════════

ALPHA = {"t": "CALL get_temperature(Oslo)", "l": "CALL convert_length(5, mile)"}
BETA = {"t": '{"name": "get_temperature", "arguments": {"city": "Oslo"}}',
        "l": '{"name": "convert_length", "arguments": {"value": 5, "unit": "mile"}}'}
GAMMA = {"t": '<call tool="get_temperature"><city>Oslo</city></call>',
         "l": '<call tool="convert_length"><value>5</value><unit>mile</unit></call>'}

# ═════════════════════════════════════════════════════════════════════════
# 对接层：每一对（应用, 工具）都要手写一段对接代码
# ═════════════════════════════════════════════════════════════════════════

glue = {}   # dict：键是 (app, tool) 元组，值是负责解析请求的对接函数
def pair(app, tool):
    # 装饰器工厂：把被装饰函数登记到 glue[(app, tool)]
    def deco(fn):
        glue[(app, tool)] = fn
        return fn
    return deco

# —— alpha 的两段对接：伪代码风格请求，用正则提取括号内参数 ——
@pair("alpha", "get_temperature")
def a1(req): return get_temperature(re.search(r"\((.*)\)", req).group(1))
@pair("alpha", "convert_length")
def a2(req):
    v, u = re.search(r"\((.*), (.*)\)", req).groups()
    return convert_length(float(v), u)

# —— beta 的两段对接：JSON 风格请求，json.loads 后取 arguments ——
@pair("beta", "get_temperature")
def b1(req): return get_temperature(json.loads(req)["arguments"]["city"])
@pair("beta", "convert_length")
def b2(req):
    a = json.loads(req)["arguments"]
    return convert_length(float(a["value"]), a["unit"])

# —— gamma 的两段对接：XML 风格请求，用正则提取标签内容 ——
@pair("gamma", "get_temperature")
def g1(req): return get_temperature(re.search(r"<city>(.*)</city>", req).group(1))
@pair("gamma", "convert_length")
def g2(req):
    v = re.search(r"<value>(.*)</value>", req).group(1)
    u = re.search(r"<unit>(.*)</unit>", req).group(1)
    return convert_length(float(v), u)

# ═════════════════════════════════════════════════════════════════════════
# 输出：三个应用各发两个请求，走各自的对接函数调用工具
# ═════════════════════════════════════════════════════════════════════════

for app, reqs in [("alpha", ALPHA), ("beta", BETA), ("gamma", GAMMA)]:
    print(app, "->", glue[(app, "get_temperature")](reqs["t"]), "|", glue[(app, "convert_length")](reqs["l"]))
print("对接函数一共", len(glue), "个 = 3 个应用 x 2 个工具")

# ═════════════════════════════════════════════════════════════════════════
# 总结：这个实验告诉我们什么
#
#  1. 工具本身很简单，难的是"读懂请求"：
#     get_temperature / convert_length 都是几行的小函数。
#     真正繁琐的是把每种应用自定义的请求格式解析成函数参数。
#
#  2. 平方复杂度（N x M）：
#     N 个应用、M 个工具，对接代码 = N x M 段。
#     → 每新增一个工具，要给 N 个应用各写一段对接；每新增一个应用，要给 M 个工具各写一段。
#
#  3. 统一协议的价值：
#     如果所有应用都用同一套格式发请求（比如 beta 的 JSON 风格），
#     那么只需要"M 段工具解析代码"或"1 个统一分发器"，N x M 就降到 N + M。
#     → 这就是现代 LLM function calling / tool schema 要解决的问题。
#
#  4. day10 实验弧线：
#     01 本脚本：没有统一协议，手写 6 段对接代码，平方复杂度。
#     后续脚本：引入统一协议（如 JSON Schema + 名称分发），把对接代码压到最少。
# ═════════════════════════════════════════════════════════════════════════
