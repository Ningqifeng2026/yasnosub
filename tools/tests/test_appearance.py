# -*- coding: utf-8 -*-
"""外观预设可视测试：依次显示 默认 / cinema / light / compact / large，各 6 秒。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import live_subtitle as ls  # noqa: E402

HERE = r"C:\temp\asr"
APP = os.path.join(HERE, "appearance.json")
DEMO = [
    ("Да-да, это слово «друг».", "是的，这是「朋友」这个词。", "ru 0.91 · 识别 379ms · 翻译 238ms · 端到端 620ms"),
    ("У нас будет слово «друзья».", "我们将有「朋友」这个词。", "ru 0.68 · 识别 335ms · 翻译 195ms · 端到端 599ms"),
    ("Брат! Брат! Братья.", "兄弟，弟兄们！", "ru 0.96 · 识别 361ms · 翻译 238ms · 端到端 599ms"),
]
PRESETS = [None, "cinema", "light", "compact", "large"]


def show_one(preset, then_next):
    app = ls.load_appearance(APP, preset)
    ov = ls.SubtitleOverlay(appearance=app, pos_file=os.path.join(HERE, "overlay_pos.txt"))
    for s, z, t in DEMO:
        ov.push(s, z, t)
    ov.push_interim("Совершенно варварские атаки, да", "完全野蛮的攻击，是的")   # 演示临时行
    print(f"  {str(preset or '默认'):10s} 字体={ov.FAM:20s} 译文={ov._fsize['zh']}pt "
          f"原文={ov._fsize['src']}pt 行数={ov.n} 历史={len(ov.hist_labels)} "
          f"背景={ov.C['bg']}", flush=True)

    def done():
        ov.close()
        then_next()

    ov.root.after(6000, done)
    ov.root.mainloop()


def run(idx=0):
    if idx >= len(PRESETS):
        print("全部演示结束")
        return
    show_one(PRESETS[idx], lambda: run(idx + 1))


print("=== 外观预设演示 ===")
run()
