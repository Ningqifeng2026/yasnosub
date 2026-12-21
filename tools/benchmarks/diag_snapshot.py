# -*- coding: utf-8 -*-
"""隔离测试 VadSegmenter.snapshot() 为什么返回 None"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

import live_subtitle as ls  # noqa: E402

seg = ls.VadSegmenter(ls.VAD_MODEL_DEFAULT, max_speech=2.2, min_silence=0.20, threshold=0.25)
print(f"  seg.frame = {seg.frame}   max_speech={seg.max_speech}")
print(f"  有 in_speech 属性吗: {hasattr(seg, 'in_speech')}")
print(f"  有 speech_run 属性吗: {hasattr(seg, 'speech_run')}")

d, sr = sf.read(r"C:\temp\asr\testaudio\mixed.wav", dtype="float32", always_2d=False)
if d.ndim > 1:
    d = d.mean(axis=1)
F = seg.frame
print(f"  音频 {len(d)/sr:.1f}s，按 {F} 样本一块喂")

none_cnt = 0
ok_cnt = 0
for i in range(len(d) // F):
    seg.feed(d[i * F:(i + 1) * F], i * F / sr)
    if i % 20 == 0:                     # 每 0.64s 试一次快照
        snap = seg.snapshot(0.7)
        if snap is None:
            none_cnt += 1
        else:
            ok_cnt += 1
            if ok_cnt <= 6:
                print(f"  OK  t={i*F/sr:6.2f}s 快照={snap[0].size/sr:.2f}s "
                      f"seq={snap[1]} speech_run={seg.speech_run:.2f} pending={seg.pending_len}")
print(f"\n  快照成功 {ok_cnt} 次 / 返回 None {none_cnt} 次")
print(f"  最终: speech_run={seg.speech_run:.2f}  pending_len={seg.pending_len}  "
      f"max_speech={seg.max_speech}  需要 pending >= {int(0.7*sr)}")
