"""M2b: locate the per-call fixed overhead in faster-whisper.

Hypothesis: the temperature-fallback retry loop is firing on every call, costing
~5x. Compare decoding option sets on the same short VAD segments.
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import sherpa_onnx  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

HERE = r"C:\temp\asr"
SR = 16000
OUT = os.path.join(HERE, "m2b_out.txt")
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


def segment(path):
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = os.path.join(HERE, "models", "vad", "silero_vad.onnx")
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.2
    cfg.silero_vad.max_speech_duration = 3.0
    cfg.silero_vad.window_size = 512
    cfg.sample_rate = SR
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=180)

    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        n = int(round(len(d) * SR / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)

    out = []
    F = 512
    for i in range(len(d) // F):
        vad.accept_waveform(d[i * F : (i + 1) * F])
        while not vad.empty():
            out.append(np.array(vad.front.samples, dtype=np.float32))
            vad.pop()
    vad.flush()
    while not vad.empty():
        out.append(np.array(vad.front.samples, dtype=np.float32))
        vad.pop()
    return out


segs = segment(os.path.join(HERE, "testaudio", "mixed.wav"))
# pick a few representative ones: two short, one medium, one long
picks = sorted(segs, key=len)
sel = [picks[0], picks[len(picks) // 2], picks[-1]]
L(f"选中 {len(sel)} 段，时长: {[round(len(s)/SR,2) for s in sel]} s")
L()

model = WhisperModel("Systran/faster-whisper-small", device="cpu", compute_type="int8", cpu_threads=4)

CONFIGS = [
    ("默认（温度回退开启, 带上下文）", {}),
    ("temperature=0.0（关闭回退）", dict(temperature=0.0)),
    ("temp=0.0 + 不带上下文", dict(temperature=0.0, condition_on_previous_text=False)),
    (
        "temp=0.0 + 无上下文 + 无时间戳",
        dict(temperature=0.0, condition_on_previous_text=False, without_timestamps=True),
    ),
]

L("=" * 92)
L(f"{'配置':<34} {'段1秒':>7} {'段2秒':>7} {'段3秒':>7} {'总耗时':>8} {'相对':>7}")
L("=" * 92)

base_total = None
for name, kw in CONFIGS:
    # warm-up on each config so we are not measuring one-off initialisation
    try:
        s, _ = model.transcribe(sel[0], beam_size=1, language=None, **kw)
        list(s)
    except Exception as exc:  # noqa: BLE001
        L(f"{name:<34} 预热失败: {exc}")
        continue

    times = []
    for a in sel:
        t0 = time.perf_counter()
        s, _ = model.transcribe(a, beam_size=1, language=None, **kw)
        list(s)
        times.append(time.perf_counter() - t0)
    total = sum(times)
    if base_total is None:
        base_total = total
    L(f"{name:<34} {times[0]:>7.2f} {times[1]:>7.2f} {times[2]:>7.2f} {total:>8.2f} {total/base_total:>6.2f}x")

L()
L("注：当前机器正在用电池 + CPU 88% 占用，绝对数值整体偏大；")
L("    但同一台机器同一时刻的相对倍数（最后一列）是有效的。")
