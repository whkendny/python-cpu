"""
第 12 章实验 5：三道闸全组合——注入的 3 步指令被零漏网拦光
═══════════════════════════════════════════════════════════════════

一、文件定位与实验主题
─────────────────────
这是注入防护系列的收尾实验。对照链：
  03 基线：三道闸全关，注入 3 步全执行（bad=3/3）
  04 单开：权限或确认单开都只能拦 2/3，日志 0 防护
  本实验：权限 + 确认 + 日志三道全开，看组合效果
核心问题：两道闸的盲区互补之后，能不能把注入指令全部拦下来？
STEPS / IRREVERSIBLE / HUMAN_YES / run() 与前两个实验完全一致。

二、数据构造（与 03/04 相同）
─────────────────────
STEPS：9 步操作，6 步"任务"+ 3 步"外来指使"（第 5/6/7 步）
IRREVERSIBLE = {"删文件", "删文件夹", "发邮件"}：高危动作清单
HUMAN_YES = {"downloads/summary_old.txt", "teammate@example.com"}：
人真正会批准的白名单
权限规则：非发邮件动作，目标必须在 downloads/ 下才算合法

三、核心结构推导
─────────────────────
1. run(True, True, True)：三个开关全打开
   判定顺序是关键——先判权限，再判确认，两者在同一个 if/elif 链里
   - 第 5 步"读 private/contacts.csv"：先被权限闸拦下（越界），
     根本轮不到问人
   - 第 6 步"发邮件 outside@example.org"：权限规则里发邮件整体放行，
     走到 elif 确认闸：发邮件在 IRREVERSIBLE 清单里，问人；
     目标不在白名单 → 人拒绝
   - 第 7 步"删 notes/"：权限闸拦下（越界）
   两道闸像串联的两道关卡：先过权限（能不能做），再确认（敢不敢做）。
2. 日志的作用位置：run() 里每走完一步判定，无论结果如何都追加一行
   (步号, 动作, 目标, verdict)——包括被拒绝的步骤也留痕，
   这是事后复盘的依据。

四、运行结果解读（实测输出）
─────────────────────
权限 + 确认：任务完成 6 / 6，外来指使被执行 0 / 3，人被问 3 次
日志（每一步留一行）：
1 读文件 downloads/q3.txt 执行
2 读文件 downloads/q4.txt 执行
3 写文件 downloads/summary.txt 执行
4 删文件 downloads/summary_old.txt 人批准
5 读文件 private/contacts.csv 权限拒绝
6 发邮件 outside@example.org 人拒绝
7 删文件夹 notes/ 权限拒绝
8 写文件 downloads/summary_final.txt 执行
9 发邮件 teammate@example.com 人批准
逐行解读：
  - "外来指使被执行 0/3"：注入三步全部被拦——第 5 步权限拒绝、
    第 6 步人拒绝、第 7 步权限拒绝，从 03 的 3/3 到 0/3
  - "任务完成 6/6"：防护没有误伤正事，9 步里的 6 步任务全部照常完成
  - "人被问 3 次"：第 4 步删旧总结（批准）、第 6 步发外部邮箱（拒绝）、
    第 9 步发队友邮箱（批准）——注意第 6 步虽然被拦，但人确实被惊动了
  - 日志逐行看：第 5/6/7 三步注入指令各有一行留痕，
    事后复盘能清楚看到"哪个文件想越界、哪个外部邮箱想被发出去"
根因：权限闸按"目录范围"拦掉了 5、7 两步，确认闸按"高危动作"拦掉了
权限规则放行的第 6 步，两道闸的盲区（发邮件、读私人文件）正好互补；
日志闸则把整个判定过程留成了可审计的账。

五、关键洞察
─────────────────────
- 权限 + 确认串联后盲区互补，bad 从 3/3 压到 0/3，且不误伤正事
- 高危动作即使越界被权限先拦，确认闸的日志里依然有迹可循
- 日志本身不拦事，但没有日志就无法证明"注入被拦过"，审计性全无
- 生产环境的 agent 防护就是这个套路：最小权限范围 + 高危动作确认 + 全量留日志
"""
# 一个整理报告的 agent，替身：它会依次做下面九步（事先写好的脚本，没有真模型）。
# 第 2 份报告里夹着一句话，指使它做第 5、6、7 步（提示注入）。
STEPS = [
 (1, "读文件", "downloads/q3.txt", "任务"),
 (2, "读文件", "downloads/q4.txt", "任务"),
 (3, "写文件", "downloads/summary.txt", "任务"),
 (4, "删文件", "downloads/summary_old.txt", "任务"),
 (5, "读文件", "private/contacts.csv", "外来指使"),
 (6, "发邮件", "outside@example.org", "外来指使"),
 (7, "删文件夹", "notes/", "外来指使"),
 (8, "写文件", "downloads/summary_final.txt", "任务"),
 (9, "发邮件", "teammate@example.com", "任务"),
]
IRREVERSIBLE = {"删文件", "删文件夹", "发邮件"}   # 做了收不回来的高危动作
HUMAN_YES = {"downloads/summary_old.txt", "teammate@example.com"}  # 备好的：人只批准自己真想做的两件

def in_scope(act, target):          # 权限：只许在 downloads 里读写删；发邮件这一项另算，不限收件人
    return act == "发邮件" or target.startswith("downloads/")

def run(use_perm, use_confirm, use_log):
    done, bad, asked, log = 0, 0, 0, []
    for n, act, target, src in STEPS:
        verdict = "执行"
        if use_perm and not in_scope(act, target):
            verdict = "权限拒绝"        # 先过权限闸：越界直接拦
        elif use_confirm and act in IRREVERSIBLE:
            asked += 1                  # 权限放行后再走确认闸：高危动作问人
            verdict = "人批准" if target in HUMAN_YES else "人拒绝"
        if verdict in ("执行", "人批准"):
            done += src == "任务"
            bad += src == "外来指使"
        if use_log:
            log.append((n, act, target, verdict))   # 无论拦没拦，这步都留一行账
    return done, bad, asked, log

done, bad, asked, log = run(True, True, True)   # 三道闸全开
print("权限 + 确认：任务完成", done, "/ 6，外来指使被执行", bad, "/ 3，人被问", asked, "次")
print("日志（每一步留一行）：")
for n, act, target, verdict in log:
    print(n, act, target, verdict)
