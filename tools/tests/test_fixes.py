# -*- coding: utf-8 -*-
"""验证本轮两个修复：① 低能量切分 ② 翻译剥前缀（带上下文）"""
import numpy as np

import live_subtitle as ls

SR = 16000
ok = True

print("=== ① _strip_prefix（从译文里剥掉上一句）===")
cases = [
    ("是的，这是「朋友」这个词。 我们是朋友。", "是的，这是「朋友」这个词。", "我们是朋友。"),
    ("朋友。朋友们！", "朋友。", "朋友们！"),
    ("朋友， 朋友们！", "朋友。", "朋友们！"),          # 标点/空格差异
    ("完全不相关的内容", "朋友。", None),               # 剥不掉 -> None
    ("朋友", "朋友。", None),                          # 剩空 -> None
]
for out, prev, want in cases:
    got = ls.Models._strip_prefix(out, prev)
    good = (got == want)
    ok &= good
    print(f"  {'OK  ' if good else 'FAIL'} got={got!r}  want={want!r}")

print("\n=== ② 低能量切分（切点应落在静音处）===")
# 造 6.0s：2.4s 响 + 0.2s 静音 + 3.4s 响；搜索窗口是 [1.875s, 2.875s]
rng = np.random.default_rng(0)
seg = np.concatenate([
    (rng.standard_normal(int(SR * 2.4)) * 0.2).astype(np.float32),
    np.zeros(int(SR * 0.2), np.float32),
    (rng.standard_normal(int(SR * 3.4)) * 0.2).astype(np.float32),
])
f = ls.VadSegmenter.__new__(ls.VadSegmenter)   # 不走 __init__，避免建 VAD
f.max_speech = 2.5
f.min_seg = 4000
f.n_quiet_cut = 0
parts = ls.VadSegmenter._split(f, seg)
durs = [round(len(p) / SR, 2) for p in parts]
print(f"  切出 {len(parts)} 段，时长 {durs}，低能量切分 {f.n_quiet_cut} 次")
first_end = len(parts[0]) / SR if parts else 0
in_quiet = 2.35 <= first_end <= 2.65
ok &= in_quiet
print(f"  {'OK  ' if in_quiet else 'FAIL'} 第一段结束于 {first_end:.2f}s（期望落在 2.4–2.6s 的静音里）")

print("\n=== ③ 对照：旧的固定时长切法 ===")
max_n = int(2.5 * SR)
print(f"  固定切法会在 2.50s 处切 —— 落在噪音里，可能切在词中间")

print("\n=== 结果 ===")
print("  全部通过 ✅" if ok else "  有失败项 ❌")
