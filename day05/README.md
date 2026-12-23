# Day 05：对话窗口的有限性

本章的核心问题——**对话窗口有限时，哪些历史该留、哪些该忘？** 通过三种策略（base / pin / summarize）的对比，展示对话上下文管理的权衡。

---

## 四个脚本的分工

| 脚本 | 做什么 | 核心价值 |
|------|--------|---------|
| `01.chat_context.py` | 对话上下文 O(T²) 推导 | 注意力计算量随对话长度平方增长 |
| `02.chat_forgetting.py` | 窗口截断遗忘研究 | 窗口截断后，历史事实留存率如何？ |
| `03.pin_system.py` | pin 系统提示权衡 | 把系统提示 pin 在窗口里，占多少空间？ |
| `04.summarize_policy.py` | summarize 策略（两轨制） | 滚动压缩历史 vs 保留原文的对比 |

---

## 对比结论

### 三种策略在窗口 150 下的对比

| 策略 | 做法 | 事实留存率 | 特点 |
|------|------|-----------|------|
| **base** | 窗口截断，超出就丢 | 低 | 简单，但丢历史 |
| **pin** | 系统提示固定保留 | 中等 | 系统提示不丢，但占窗口 |
| **summarize** | 滚动压缩历史 | **最高** | 压缩后保留关键事实，但有信息损失 |

### 核心矛盾

```
窗口有限 = 150 个 token
  ↓
要么丢历史（base）→ 事实留存率低
要么占空间（pin）→ 系统提示不丢，但留给历史的空间少
要么压缩（summarize）→ 保留关键事实，但有信息损失
```

---

## 运行

```bash
cd day05
../.venv/bin/python 01.chat_context.py      # O(T²) 推导
../.venv/bin/python 02.chat_forgetting.py   # 窗口截断遗忘
../.venv/bin/python 03.pin_system.py        # pin 系统提示
../.venv/bin/python 04.summarize_policy.py # summarize 两轨制
```
