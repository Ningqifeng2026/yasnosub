"""M3: replace Whisper's expensive built-in LID with a cheap dedicated pass.

Idea: run language detection with a *tiny* model (9x smaller encoder) and then
transcribe with the small model using the detected language forced.

Measures the real end-to-end latency per VAD segment against the 5s budget.
No audio is played -- file processing only.
"""
import inspect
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
SILENCE_WAIT = 0.25
MAX_SPEECH = 2.5
OUT = os.path.join(HERE, "m3_out.txt")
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
    cfg.silero_vad.min_silence_duration = SILENCE_WAIT
    cfg.silero_vad.min_speech_duration = 0.2
    cfg.silero_vad.max_speech_duration = MAX_SPEECH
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


L("=== M3: 廉价 LID 方案验证 ===")
segs = segment(os.path.join(HERE, "testaudio", "mixed.wav"))
L(f"VAD 切出 {len(segs)} 段，时长分布: {[round(len(s)/SR,2) for s in segs]}")
L()

L("--- faster-whisper detect_language API ---")
L(f"  签名: {inspect.signature(WhisperModel.detect_language)}")
try:
    L(f"  detect_language_multi_segment 存在: {hasattr(WhisperModel, 'detect_language_multi_segment')}")
except Exception:  # noqa: BLE001
    pass
L()

t0 = time.perf_counter()
lid_model = WhisperModel("Systran/faster-whisper-tiny", device="cpu", compute_type="int8", cpu_threads=4)
L(f"tiny 加载 {time.perf_counter()-t0:.1f}s")
t0 = time.perf_counter()
asr_model = WhisperModel("Systran/faster-whisper-small", device="cpu", compute_type="int8", cpu_threads=4)
L(f"small 加载 {time.perf_counter()-t0:.1f}s")
L()


def cheap_lid(audio):
    t = time.perf_counter()
    res = lid_model.detect_language(audio)
    dt = time.perf_counter() - t
    if isinstance(res, tuple):
        lang, prob = res[0], res[1]
    else:  # generator form
        lang, prob, _ = res
    return lang, prob, dt


# warm-up
cheap_lid(segs[0])
segs2, _ = asr_model.transcribe(segs[0], beam_size=1, language="en")
list(segs2)

L("=" * 108)
L(f"{'#':>2} {'时长':>6} {'廉价LID':>9} {'判定':>4} {'ASR':>8} {'总延迟':>8} {'原方案(自带LID)':>16}  文本")
L("=" * 108)

rows = []
for i, seg in enumerate(segs, 1):
    dur = len(seg) / SR
    lang, prob, t_lid = cheap_lid(seg)

    t = time.perf_counter()
    s, _info = asr_model.transcribe(seg, beam_size=1, language=lang)
    text = "".join(x.text for x in s).strip()
    t_asr = time.perf_counter() - t

    t = time.perf_counter()
    s2, info2 = asr_model.transcribe(seg, beam_size=1, language=None)
    text2 = "".join(x.text for x in s2).strip()
    t_base = time.perf_counter() - t

    new_lat = SILENCE_WAIT + t_lid + t_asr
    old_lat = SILENCE_WAIT + t_base
    rows.append((dur, t_lid, lang, t_asr, new_lat, old_lat, text))

    L(f"{i:>2} {dur:>6.2f} {t_lid*1000:>8.0f}m {lang:>4} {t_asr:>7.2f}s {new_lat:>7.2f}s {old_lat:>15.2f}s  {text}")

L()
new = [r[4] for r in rows]
old = [r[5] for r in rows]
L("=" * 108)
L("汇总（延迟 = 静音等待0.25s + ASR；不含翻译）")
L("=" * 108)
L(f"  廉价LID 耗时        : avg={sum(r[1] for r in rows)/len(rows)*1000:.0f}ms  max={max(r[1] for r in rows)*1000:.0f}ms")
L(f"  新方案延迟          : avg={sum(new)/len(new):.2f}s  **MAX={max(new):.2f}s**")
L(f"  原方案延迟（自带LID）: avg={sum(old)/len(old):.2f}s  MAX={max(old):.2f}s")
L(f"  改善                : {sum(old)/sum(new):.2f}x")
L(f"  5s 预算余量         : {5.0 - max(new):.2f}s （还需留给翻译）")
L()
L(f"  对比：LID 判定一致性 —— 旧方案 {[r[2] for r in rows]}")
