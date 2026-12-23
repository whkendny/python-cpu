"""第 10 章实验 2：统一工具调用协议——同样的两个工具，对接代码从 N*M 降到 N+M

════════════════════════════════════════════════════════════════════════
这个脚本在讲什么——接上一个实验的"平方复杂度"问题
════════════════════════════════════════════════════════════════════════

上一个实验（01）的痛点：
  3 个应用 x 2 个工具 = 6 段手写对接代码（每个应用每种格式都要单独解析）。
  → 应用越多、工具越多，对接代码呈平方增长。

本脚本的解法（也是业界真实做法）：
  把两个工具包成一个「服务端」，它只认一种标准消息格式（JSON-RPC 风格）。
  每个应用只写一个「客户端翻译器」，负责把自己的私有格式翻译成标准消息。
  → 服务端只需要认识工具（M 段登记），客户端只需要翻译自己的格式（N 段翻译器）。
  → 对接代码总量从 N*M 变成 N+M。

这就是现代 LLM「function calling / MCP 协议」的核心思路：
  服务端公布工具清单（tools/list），客户端按统一格式发调用（tools/call），
  任何新应用只要写一个翻译器就能用所有工具；任何新工具只要登记一次就能被所有应用调用。

════════════════════════════════════════════════════════════════════════
数据构造
════════════════════════════════════════════════════════════════════════

两个工具（和上一个实验一模一样，只是函数体压成了一行）：
  get_temperature(city)：查表返回气温，{"Oslo": -3, "Tokyo": 11, "Lima": 24}
  convert_length(value, unit)：按单位倍率换算成公里，mile=1.609，kilometre=1.0

工具登记表 TOOLS：dict，键是工具名，值是 (函数对象, 说明文字, 参数格式)
  "get_temperature": (fn, "Look up ...", {"city": "string"})
  "convert_length":  (fn, "Convert ...", {"value": "number", "unit": "string"})
  → 说明文字和参数格式是给应用"看"的：应用先调 tools/list 知道有哪些工具、参数长什么样。

════════════════════════════════════════════════════════════════════════
核心结构：标准消息 + 服务端分发
════════════════════════════════════════════════════════════════════════

标准消息（JSON-RPC 风格，所有客户端都要翻译成这个格式）：
  {"method": "tools/list",  "params": {...}}        → 查工具清单
  {"method": "tools/call",  "params": {"name": 工具名, "arguments": {...}}}  → 调工具

server(msg)：标准消息进，标准消息出。
  - method == "tools/list"：遍历 TOOLS，返回每个工具的 name / description / inputSchema。
  - method == "tools/call"：按 msg["params"]["name"] 从 TOOLS 取出函数，
    用 fn(**arguments) 解包调用（arguments 的 key 直接对应函数参数名）。
  → 服务端完全不关心请求原本是 alpha 的伪代码、beta 的 JSON 还是 gamma 的 XML。

三个客户端翻译器（每个应用只写这一个）：
  alpha(req)：正则拆 "CALL 名字(参数1, 参数2)"，按 TOOLS 登记的参数名顺序 zip 成字典。
  beta(req)：本来就是 JSON，直接 json.loads 取用。
  gamma(req)：正则提取 tool="名字" 和 <参数名>值</参数名>。
  → 注意 value 参数要转 float，其余保持字符串——翻译器负责"类型转换"，服务端负责"调用"。

════════════════════════════════════════════════════════════════════════
运行结果（实际跑出来）
════════════════════════════════════════════════════════════════════════

  alpha -> Oslo: -3 C | 5.0 mile = 8.04 km
  beta  -> Oslo: -3 C | 5.0 mile = 8.04 km
  gamma -> Oslo: -3 C | 5.0 mile = 8.04 km
  清单里第一项: {"name": "get_temperature", "description": "Look up the current temperature of a city.", "inputSchema": {"city": "string"}}
  对接代码一共 3 个翻译器 + 2 个工具登记 = 5
  3 个应用 2 个工具：各写各的 6，共用插座 5
  5 个应用 10 个工具：各写各的 50，共用插座 15
  10 个应用 20 个工具：各写各的 200，共用插座 30
  20 个应用 50 个工具：各写各的 1000，共用插座 70

逐条解读：

  【三个应用输出仍然完全相同】
    功能上和上一个实验一致——三种格式都正确调到了工具。
    但这次靠的是"统一消息格式"，而不是 6 段手写解析。

  【清单里第一项】
    tools/list 返回的每个工具都带 name + description + inputSchema。
    → 这就是给 LLM 看的"工具说明书"：模型靠这份清单决定调哪个工具、参数填什么。

  【3 个翻译器 + 2 个工具登记 = 5】
    对比上一个实验的 6 段对接代码：现在只要 5 段（3 个应用翻译器 + 2 个工具登记）。
    → 应用越少、工具越少，N+M 和 N*M 差距不明显；规模一大，差距就是数量级的。

  【规模对比表（最关键的几行）】
    20 个应用 x 50 个工具：
      各写各的（N*M）= 1000 段对接代码
      共用插座（N+M）= 70 段
    → 1000 段手写解析 vs 70 段翻译器/登记，这就是统一协议的工程价值。

════════════════════════════════════════════════════════════════════════
关键洞察
════════════════════════════════════════════════════════════════════════

1. 把"解析"和"调用"拆开：
   客户端翻译器只负责把私有格式翻译成标准消息（含类型转换）。
   服务端只按统一格式分发，用 fn(**arguments) 直接调用，完全不关心原始格式。
   → 职责一分离，N*M 的平方问题就消失了。

2. 工具清单（tools/list）是协议的一部分：
   工具名、说明、参数 schema 都登记在 TOOLS 表里，由服务端对外公布。
   → 应用/LLM 先"读清单"再"发调用"，这正是 function calling 的交互流程。

3. N+M vs N*M 的本质：
   没有协议时，每个（应用, 工具）配对都要单独写对接 → 平方增长。
   有协议后，每个应用写一个翻译器（N 段），每个工具登记一次（M 段）→ 线性增长。

4. day10 实验弧线：
   01 没有统一协议：3x2 = 6 段对接，平方复杂度。
   02 统一协议：N+M = 5 段，且规模越大优势越明显（20x50 时 70 vs 1000）。
   → 这就是 MCP / function calling 这类"工具调用标准协议"要解决的问题。
"""

import json, re

# ═════════════════════════════════════════════════════════════════════════
# 两个工具（和实验 01 相同，函数体压成一行）
# ═════════════════════════════════════════════════════════════════════════

def get_temperature(city):
    # 参数 city: str；返回 str，"城市: 气温 C"
    return f"{city}: {({'Oslo': -3, 'Tokyo': 11, 'Lima': 24})[city]} C"

def convert_length(value, unit):
    # 参数 value: 数值（翻译器负责转成 float）；unit: str
    # 返回 str，换算成公里的结果
    return f"{float(value)} {unit} = {round(value * {'mile': 1.609, 'kilometre': 1.0}[unit], 2)} km"

# ═════════════════════════════════════════════════════════════════════════
# 服务端：工具登记表 TOOLS
#   dict，键 = 工具名，值 = (函数对象, 说明文字, 参数格式 schema)
#   说明和 schema 是对外公布的"工具说明书"，应用/LLM 靠它决定怎么调用
# ═════════════════════════════════════════════════════════════════════════

TOOLS = {  # 服务端：每个工具只登记一次，带名字、说明、参数格式
    "get_temperature": (get_temperature, "Look up the current temperature of a city.",
                        {"city": "string"}),
    "convert_length": (convert_length, "Convert a length in miles to kilometres.",
                       {"value": "number", "unit": "string"}),
}
def server(msg):   # 标准消息进，标准消息出
    # msg: dict，JSON-RPC 风格标准消息 {"method": ..., "params": ...}
    # method == "tools/list"：返回全部工具的 name/description/inputSchema
    if msg["method"] == "tools/list":
        return {"tools": [{"name": n, "description": d, "inputSchema": s} for n, (_, d, s) in TOOLS.items()]}
    # method == "tools/call"：按名字取函数，用 **arguments 解包调用
    fn = TOOLS[msg["params"]["name"]][0]
    return {"content": fn(**msg["params"]["arguments"])}

# ═════════════════════════════════════════════════════════════════════════
# 三个应用各写一个翻译器：自己的格式 -> 标准消息
#   职责：解析私有请求 + 必要的类型转换（value 转 float）
# ═════════════════════════════════════════════════════════════════════════

def alpha(req):
    # 伪代码风格："CALL 名字(参数1, 参数2)"
    # 按 TOOLS 登记的参数名顺序，把逗号分隔的值 zip 成字典
    name, args = re.fullmatch(r"CALL (\w+)\((.*)\)", req).groups()
    keys = list(TOOLS[name][2])          # 该工具的参数名顺序，如 ["city"] 或 ["value", "unit"]
    vals = [a.strip() for a in args.split(",")]
    return {"method": "tools/call", "params": {"name": name, "arguments": dict(zip(keys, [float(v) if k == "value" else v for k, v in zip(keys, vals)]))}}
def beta(req):
    # JSON 风格：本来就接近标准消息，直接取用
    d = json.loads(req)
    return {"method": "tools/call", "params": {"name": d["name"], "arguments": d["arguments"]}}
def gamma(req):
    # XML 风格：正则提取 tool="名字" 和 <参数名>值</参数名>
    name = re.search(r'tool="(\w+)"', req).group(1)
    args = {k: (float(v) if k == "value" else v) for k, v in re.findall(r"<(\w+)>(.*?)</", req)}
    return {"method": "tools/call", "params": {"name": name, "arguments": args}}

# ═════════════════════════════════════════════════════════════════════════
# 请求样本：每个应用两个请求（temperature + length）
#   key 是翻译器函数本身（不是字符串），方便后面直接 app(req) 调用
# ═════════════════════════════════════════════════════════════════════════

REQS = {
    alpha: ["CALL get_temperature(Oslo)", "CALL convert_length(5, mile)"],
    beta: ['{"name": "get_temperature", "arguments": {"city": "Oslo"}}',
           '{"name": "convert_length", "arguments": {"value": 5, "unit": "mile"}}'],
    gamma: ['<call tool="get_temperature"><city>Oslo</city></call>',
            '<call tool="convert_length"><value>5</value><unit>mile</unit></call>'],
}
# 每个应用：翻译器把私有请求转成标准消息 -> server 分发 -> 取 content 输出
for app, reqs in REQS.items():
    print(app.__name__, "->", " | ".join(server(app(r))["content"] for r in reqs))
# 演示 tools/list：服务端对外公布的工具清单（给应用/LLM 看的说明书）
print("清单里第一项:", json.dumps(server({"method": "tools/list"})["tools"][0]))
# 对接代码总量 = 翻译器数(N) + 工具登记数(M) = N+M，对比上一个实验的 N*M
print("对接代码一共", len(REQS), "个翻译器 +", len(TOOLS), "个工具登记 =", len(REQS) + len(TOOLS))
# 规模对比：不同 N、M 下，各写各的(N*M) vs 共用插座(N+M) 的差距
for n, m in [(3, 2), (5, 10), (10, 20), (20, 50)]:
    print(f"{n} 个应用 {m} 个工具：各写各的 {n * m}，共用插座 {n + m}")

# ═════════════════════════════════════════════════════════════════════════
# 总结：这个实验告诉我们什么
#
#  1. 把"解析"和"调用"拆开：
#     客户端翻译器只负责把私有格式翻译成标准消息（含类型转换）。
#     服务端只按统一格式分发，用 fn(**arguments) 直接调用，完全不关心原始格式。
#     → 职责一分离，N*M 的平方问题就消失了。
#
#  2. 工具清单（tools/list）是协议的一部分：
#     工具名、说明、参数 schema 都登记在 TOOLS 表里，由服务端对外公布。
#     → 应用/LLM 先"读清单"再"发调用"，这正是 function calling 的交互流程。
#
#  3. N+M vs N*M 的本质：
#     没有协议时，每个（应用, 工具）配对都要单独写对接 → 平方增长。
#     有协议后，每个应用写一个翻译器（N 段），每个工具登记一次（M 段）→ 线性增长。
#
#  4. day10 实验弧线：
#     01 没有统一协议：3x2 = 6 段对接，平方复杂度。
#     02 统一协议：N+M = 5 段，且规模越大优势越明显（20x50 时 70 vs 1000）。
#     → 这就是 MCP / function calling 这类"工具调用标准协议"要解决的问题。
# ═════════════════════════════════════════════════════════════════════════
