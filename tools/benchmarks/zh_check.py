"""Verify Chinese transcription quality with correct UTF-8 handling."""
import os
import time

import numpy as np
import sherpa_onnx
import soundfile as sf

HERE = r"C:\temp\asr"
SR = 16000
GT = "我们今天的会议主要讨论三个问题。第一是项目进度，第二是预算调整，第三是人员安排。请各位先看一下材料，稍后我们逐项讨论。"


def load(path):
    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        n = int(round(len(d) * SR / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)
    return d


out = []


def L(s=""):
    print(s, flush=True)
    out.append(s)


L("### 中文测试句（TTS 合成，作为参照）")
L(GT)
L()

for tag, short in (("whisper-tiny", "tiny"), ("whisper-small", "small"), ("whisper-medium", "medium")):
    d = os.path.join(HERE, "models", tag)
    enc = os.path.join(d, f"{short}-encoder.int8.onnx")
    if not os.path.exists(enc):
        L(f"########## {tag}: 未下载，跳过 ##########")
        continue

    rec = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=enc,
        decoder=os.path.join(d, f"{short}-decoder.int8.onnx"),
        tokens=os.path.join(d, f"{short}-tokens.txt"),
        num_threads=4,
        language="zh",
        task="transcribe",
    )
    L("=" * 74)
    L(f"{tag}   language=zh  task=transcribe  threads=4")
    L("=" * 74)
    for clip in ("zh.wav", "en.wav"):
        p = os.path.join(HERE, "testaudio", clip)
        if not os.path.exists(p):
            continue
        a = load(p)
        st = rec.create_stream()
        st.accept_waveform(SR, a)
        t0 = time.perf_counter()
        rec.decode_stream(st)
        dt = time.perf_counter() - t0
        L(f"[{clip}] {dt*1000:.0f} ms  RTF={dt/(len(a)/SR):.3f}")
        L(f"    {st.result.text.strip()}")
        L()
    del rec

# compare with the translation behaviour for reference
L("=" * 74)
L("附：同一句中文，用 Whisper 的 translate 任务（输出英文）")
L("=" * 74)
d = os.path.join(HERE, "models", "whisper-small")
try:
    rec = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=os.path.join(d, "small-encoder.int8.onnx"),
        decoder=os.path.join(d, "small-decoder.int8.onnx"),
        tokens=os.path.join(d, "small-tokens.txt"),
        num_threads=4,
        language="zh",
        task="translate",
    )
    a = load(os.path.join(HERE, "testaudio", "zh.wav"))
    st = rec.create_stream()
    st.accept_waveform(SR, a)
    t0 = time.perf_counter()
    rec.decode_stream(st)
    dt = time.perf_counter() - t0
    L(f"[small | translate] {dt*1000:.0f} ms")
    L(f"    {st.result.text.strip()}")
except Exception as exc:  # noqa: BLE001
    L(f"translate 任务不可用: {exc}")

with open(os.path.join(HERE, "zh_check_out.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(out))
L()
L("(已写入 zh_check_out.txt)")
