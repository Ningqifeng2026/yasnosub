# -*- coding: utf-8 -*-
"""SenseVoice vs faster-whisper-small：中文/英文的速度与准确率对比"""
import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import sherpa_onnx  # noqa: E402
import soundfile as sf  # noqa: E402

SR = 16000
HERE = r"C:\temp\asr"
SV = os.path.join(HERE, "models", "sensevoice")

GT_ZH = "我们今天的会议主要讨论三个问题。第一是项目进度，第二是预算调整，第三是人员安排。请各位先看一下材料，稍后我们逐项讨论。"
GT_EN = "Today we will cover three topics. First, project progress. Second, budget adjustments. Third, staffing arrangements. Please review the material first, and we will go through each item shortly."

print("=== 加载 SenseVoice (int8) ===")
t0 = time.perf_counter()
sv = sherpa_onnx.OfflineRecognizer.from_sense_voice(
    model=os.path.join(SV, "model.int8.onnx"),
    tokens=os.path.join(SV, "tokens.txt"),
    num_threads=4, use_itn=True, language="auto", debug=False,
)
print(f"  加载 {time.perf_counter()-t0:.2f}s")

print("\n=== 加载 faster-whisper-small 对照 ===")
from faster_whisper import WhisperModel  # noqa: E402

t0 = time.perf_counter()
fw = WhisperModel("Systran/faster-whisper-small", device="cpu", compute_type="int8", cpu_threads=4)
print(f"  加载 {time.perf_counter()-t0:.2f}s")


def run_sv(a):
    t0 = time.perf_counter()
    s = sv.create_stream()
    s.accept_waveform(SR, a)
    sv.decode_stream(s)
    return s.result.text.strip(), time.perf_counter() - t0


def run_fw(a, lang="zh"):
    t0 = time.perf_counter()
    segs, _ = fw.transcribe(a, beam_size=1, language=lang, condition_on_previous_text=False,
                            no_speech_threshold=0.6, log_prob_threshold=-1.0, temperature=0.0,
                            initial_prompt="以下是普通话的句子。" if lang == "zh" else None)
    t = "".join(x.text for x in segs).strip()
    return t, time.perf_counter() - t0


for name, gt, lang in (("中文", GT_ZH, "zh"), ("英文", GT_EN, "en")):
    p = os.path.join(HERE, "testaudio", f"{lang}.wav")
    if not os.path.exists(p):
        continue
    d, sr = sf.read(p, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    print("\n" + "=" * 96)
    print(f"【{name}】原始 {len(d)/SR:.2f}s")
    print("=" * 96)
    print(f"参考: {gt}")
    for label, a in (("整段", d), ("3.5s 切片", d[: int(3.5 * SR)]), ("1.7s 切片", d[: int(1.7 * SR)])):
        dur = len(a) / SR
        t_sv, dt_sv = run_sv(a)
        t_fw, dt_fw = run_fw(a, lang)
        print(f"\n  ── {label}（{dur:.2f}s）")
        print(f"    SenseVoice     {dt_sv*1000:6.0f}ms  RTF={dt_sv/dur:5.2f}")
        print(f"      {t_sv}")
        print(f"    whisper-small  {dt_fw*1000:6.0f}ms  RTF={dt_fw/dur:5.2f}")
        print(f"      {t_fw}")

print("\n" + "=" * 96)
print("结论要点")
print("=" * 96)
print("  · SenseVoice 是非自回归 CTC，**没有 Whisper 的 30 秒固定编码器开销**")
print("  · 短分段的差距会非常明显（Whisper 处理 1.7s 和 30s 成本几乎一样）")
