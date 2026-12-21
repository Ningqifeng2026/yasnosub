# -*- coding: utf-8 -*-
"""悬浮字幕窗测试（最终版）：14 秒，可拖动。

本轮变更：
  · 进度条回到最下面（整宽）
  · 字号再降：译文 11 / 原文 7 / 历史 8
  · 行数再减：左 2 条 / 右 5 条；去掉了行内边距
  · 中文强制简体（在流水线里做，见 zhconv）

观察：整体高度是否够矮、底部进度条是否清楚。
"""
import itertools

import live_subtitle as ls

ov = ls.SubtitleOverlay(
    n_lines=2,
    alpha=0.85,
    width_ratio=0.56,
    font_zh=11,
    font_src=7,
    history_lines=5,
    font_hist=8,
    pos_file=r"C:\temp\asr\overlay_pos.txt",
)

items = [
    ("Да-да, это слово «друг».", "是的，这是「朋友」这个词。", "ru 0.91 · 识别 379ms · 翻译 238ms · 端到端 620ms"),
    ("У нас будет слово «друзья».", "我们将有「朋友」这个词。", "ru 0.68 · 识别 335ms · 翻译 195ms · 端到端 599ms"),
    ("Люди, дети.", "人们，孩子们。", "ru 0.68 · 识别 313ms · 翻译 210ms · 端到端 601ms"),
    ("Брат! Брат! Братья.", "兄弟，弟兄们！", "ru 0.96 · 识别 361ms · 翻译 238ms · 端到端 599ms"),
    ("Ага, друзья, это понятно, да?", "朋友们，这是可以理解的吗？", "ru 0.93 · 识别 309ms · 翻译 278ms · 端到端 587ms"),
    ("Today we will cover three topics.", "今天我们将讨论三个议题。", "en 0.93 · 识别 2346ms · 翻译 219ms · 端到端 2594ms"),
]

state = {"i": 0}


def feed():
    if state["i"] < len(items):
        s, z, t = items[state["i"]]
        ov.push(s, z, t)
        state["i"] += 1
        ov.root.after(1700, feed)


feed()

seq = itertools.cycle([0.0, 0.12, 0.25, 0.38, 0.5, 0.62, 0.75, 0.88, 1.0, 0.7, 0.4])
levels = itertools.cycle([0.02, 0.2, 0.45, 0.8, 0.35, 0.05])


def tick():
    ov.set_progress(next(levels), next(seq))
    ov.root.after(280, tick)


tick()
ov.root.after(14000, ov.close)
ov.root.mainloop()
print("测试结束 —— 位置已保存")
