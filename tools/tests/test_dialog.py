# -*- coding: utf-8 -*-
"""启动选择界面测试：默认值、显示、持久化、非常用语言、语种表完整性"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_subtitle as ls  # noqa: E402

SP = r"C:\temp\asr\settings.json"
if os.path.exists(SP):
    os.remove(SP)
ok = True


def chk(cond, what):
    global ok
    print(("  OK   " if cond else "  FAIL ") + what)
    if not cond:
        ok = False


print("=== ⓿ 语种表完整性 ===")
codes = [c for c, _, _ in ls.LANGS_ALL]
nllbs = [n for _, n, _ in ls.LANGS_ALL]
names = [t for _, _, t in ls.LANGS_ALL]
chk(len(codes) == len(set(codes)), f"Whisper 代码无重复（共 {len(codes)} 种）")
chk(len(nllbs) == len(set(nllbs)), "NLLB 代码无重复")
chk(len(names) == len(set(names)), "中文名无重复")
chk(ls.COMMON_LANGS <= set(codes), "常用语种都在表内")
chk(all(c in ls.NLLB_CODE for c in codes), "每种语言都有 NLLB 代码")

print("\n=== ① 无配置文件时用传入的默认值 ===")
d = ls.StartupDialog("mic", "en,ru", SP)
print(f"  source={d.sel_source}  common={sorted(d.sel_common)}  extra={sorted(d.sel_extra)}")
chk(d.sel_source == "mic" and d.sel_common == {"en", "ru"} and not d.sel_extra,
    "默认值正确")

print("\n=== ② 显示界面，4 秒后自动确认（应弹窗）===")
res = d.show(auto_ms=4000)
print(f"  返回: {res}")
chk(res == ("mic", "en,ru"), "返回值正确")

print("\n=== ③ 配置已写入 settings.json ===")
txt = open(SP, encoding="utf-8").read().replace("\n", " ").replace("  ", " ") if os.path.exists(SP) else "(未生成)"
print(f"  {txt}")
chk(os.path.exists(SP), "文件存在")

print("\n=== ④ 重新创建应读回上次选择（而非传入默认值）===")
d2 = ls.StartupDialog("loopback", "zh", SP)
print(f"  source={d2.sel_source}  common={sorted(d2.sel_common)}")
chk(d2.sel_source == "mic" and d2.sel_common == {"en", "ru"}, "读回正确")

print("\n=== ⑤ 加上非常用语言（波兰语 pl / 瑞典语 sv）后确认 ===")
d2.sel_common = {"zh", "ru"}
d2.sel_extra = {"pl", "sv"}
res2 = d2.show(auto_ms=4000)
print(f"  返回: {res2}")
chk(res2 == ("mic", "zh,ru,pl,sv"), "含非常用语言的返回值正确")
print(f"  文件: {open(SP, encoding='utf-8').read().replace(chr(10), ' ').replace('  ', ' ')}")

print("\n=== ⑥ 搜索过滤（纯函数，不弹窗）===")
f = ls.StartupDialog.filter_langs
hits = f("波")
print(f"  搜「波」  -> {[ls.LANG_NAME[c] for c in hits]}   (子串匹配，多种命中是对的)")
chk("pl" in hits, "搜「波」能命中波兰语")
print(f"  搜「波兰」-> {[ls.LANG_NAME[c] for c in f('波兰')]}")
chk(f("波兰") == ["pl"], "搜「波兰」精确命中波兰语")
print(f"  搜「sv」  -> {f('sv')}")
chk("sv" in f("sv"), "能按代码搜到瑞典语")
print(f"  搜「pol」 -> {f('pol')}")
chk("pl" in f("pol"), "能按 NLLB 代码搜到")
print(f"  搜「俄语」-> {f('俄语')}   (常用语种不在这个列表里)")
chk("ru" not in f("俄语"), "常用语种不会出现在其他语种列表")
n_all = len(f(""))
print(f"  空搜索    -> {n_all} 种")
chk(n_all == len(ls.LANGS_ALL) - len(ls.COMMON_LANGS), "空搜索显示全部非常用语种")

print("\n=== 结果 ===")
print("  全部通过 ✅" if ok else "  有失败项 ❌")
