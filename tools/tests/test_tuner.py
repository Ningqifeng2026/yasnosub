# -*- coding: utf-8 -*-
"""外观设置面板测试：面板显示 6 秒后自动保存，然后校验写入结果。"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_subtitle as ls  # noqa: E402

HERE = r"C:\temp\asr"
APP = os.path.join(HERE, "appearance.json")
BAK = APP + ".testbak"

if os.path.exists(APP):
    shutil.copy2(APP, BAK)

print("=== 打开外观设置面板（6 秒后自动保存）===")
app = ls.load_appearance(APP)
tuner = ls.AppearanceTuner(app, APP)
res = tuner.show(auto_ms=6000)

if res is None:
    print("  FAIL 没有返回结果")
else:
    o = res.get("overlay", {})
    print(f"  保存成功: 译文={o.get('font_zh')} 原文={o.get('font_src')} "
          f"行数={o.get('lines')} 历史={o.get('history_lines')} "
          f"背景={o.get('colors', {}).get('bg')}")
    print(f"  文件存在: {os.path.exists(APP)}")
    if os.path.exists(APP):
        d = json.load(open(APP, encoding="utf-8"))
        ok = ("overlay" in d and "colors" in d.get("overlay", {})
              and "engines" not in d)
        print(f"  结构正确: {ok}")
        print(f"  保留的其它键: {[k for k in d if k != 'overlay'][:6]}")

if os.path.exists(BAK):
    shutil.move(BAK, APP)
    print("  已还原测试前的 appearance.json")
print("=== 完成 ===")
