"""M2: streaming VAD segmentation + per-segment ASR, measured against the 5s budget.

Feeds the audio in 32 ms frames (simulating a live stream), segments it with
silero-vad, then transcribes each segment with faster-whisper.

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
VAD_MODEL = os.path.join(HERE, "models", "vad", "silero_vad.onnx")
OUT = os.path.join(HERE, "m2_out.txt")
lines = []

MIN_SILENCE = 0.25        # how long a pause must last to close a segment -> adds latency
MIN_SPEECH = 0.20
MAX_SPEECH = 3.0          # force-cut long speech to protect the latency budget
THRESHOLD = 0.5
FRAME = 512               # 32 ms
WHISPER_MODEL = "Systran/faster-whisper-small"

PUNCT = set("。，、；：？！.,;:?!")


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


def load(path):
    d, sr = sf.read(path, dtype="float32")
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        n = int(round(len(d) * SR / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)
    return d.astype(np.float32)


L("=== M2: VAD segmentation + per-segment ASR ===")
L(f"vad model : {VAD_MODEL} (exists={os.path.exists(VAD_MODEL)})")
L(f"min_silence={MIN_SILENCE}s  min_speech={MIN_SPEECH}s  max_speech={MAX_SPEECH}s  threshold={THRESHOLD}")
L(f"frame={FRAME} samples ({FRAME/SR*1000:.0f} ms)   whisper={WHISPER_MODEL}")
L()

# ---- inspect the VAD API so this works across sherpa-onnx versions ----
L("--- VAD API 探测 ---")
try:
    cfg = sherpa_onnx.VadModelConfig()
    L(f"VadModelConfig attrs : {[a for a in dir(cfg) if not a.startswith('_')]}")
    sv = cfg.silero_vad
    L(f"  silero_vad attrs   : {[a for a in dir(sv) if not a.startswith('_')]}")
    L(f"VoiceActivityDetector: {hasattr(sherpa_onnx, 'VoiceActivityDetector')}")
    try:
        L(f"  ctor signature     : {inspect.signature(sherpa_onnx.VoiceActivityDetector.__init__)}")
    except Exception:  # noqa: BLE001
        pass
except Exception as exc:  # noqa: BLE001
    L(f"VAD 探测失败: {exc}")
L()

cfg = sherpa_onnx.VadModelConfig()
cfg.silero_vad.model = VAD_MODEL
cfg.silero_vad.threshold = THRESHOLD
cfg.silero_vad.min_silence_duration = MIN_SILENCE
cfg.silero_vad.min_speech_duration = MIN_SPEECH
cfg.silero_vad.max_speech_duration = MAX_SPEECH
cfg.silero_vad.window_size = FRAME
cfg.sample_rate = SR

vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)

# ---- load whisper ----
t0 = time.perf_counter()
model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8", cpu_threads=4)
L(f"whisper 加载 {time.perf_counter()-t0:.1f} s")
L()

audio = load(os.path.join(HERE, "testaudio", "mixed.wav"))
L(f"输入音频: mixed.wav  {len(audio)/SR:.2f} s")
L()

# ---- stream through the VAD ----
segments = []
n_frames = len(audio) // FRAME
for i in range(n_frames):
    chunk = audio[i * FRAME : (i + 1) * FRAME]
    vad.accept_waveform(chunk)
    while not vad.empty():
        seg = vad.front
        seg_audio = np.array(seg.samples, dtype=np.float32)
        start = getattr(seg, "start", -1)
        segments.append((start, seg_audio))
        vad.pop()

# flush the tail
vad.flush()
while not vad.empty():
    seg = vad.front
    segments.append((getattr(seg, "start", -1), np.array(seg.samples, dtype=np.float32)))
    vad.pop()

L(f"VAD 切出 {len(segments)} 段")
L()

# ---- transcribe each segment ----
rows = []
for idx, (start, seg_audio) in enumerate(segments, 1):
    dur = len(seg_audio) / SR
    t0 = time.perf_counter()
    segs, info = model.transcribe(seg_audio, beam_size=1, language=None)
    text = "".join(s.text for s in segs).strip()
    asr = time.perf_counter() - t0
    forced = dur >= MAX_SPEECH - 0.05
    latency = asr + (0.0 if forced else MIN_SILENCE)
    has_punct = any(c in PUNCT for c in text)
    rows.append(dict(idx=idx, start=start, dur=dur, asr=asr, latency=latency,
                     lid=info.language, p=info.language_probability, text=text,
                     punct=has_punct, forced=forced))

L("=" * 96)
L(f"{'#':>2} {'起点':>7} {'时长':>6} {'ASR':>7} {'延迟':>7} {'LID':>4} {'标点':>4}  文本")
L("=" * 96)
for r in rows:
    L(f"{r['idx']:>2} {r['start']:>7.2f} {r['dur']:>6.2f} {r['asr']*1000:>6.0f}m {r['latency']*1000:>6.0f}m "
      f"{r['lid']:>4} {'Y' if r['punct'] else 'N':>4}  {r['text']}")
L()

lat = [r["latency"] for r in rows]
durs = [r["dur"] for r in rows]
L("=" * 96)
L("延迟统计（音频结束 -> 文本可用，不含翻译）")
L("=" * 96)
L(f"  段数            : {len(rows)}")
L(f"  段时长          : min={min(durs):.2f}s  avg={sum(durs)/len(durs):.2f}s  max={max(durs):.2f}s")
L(f"  单段 ASR 耗时   : min={min(r['asr'] for r in rows)*1000:.0f}ms  avg={sum(r['asr'] for r in rows)/len(rows)*1000:.0f}ms  max={max(r['asr'] for r in rows)*1000:.0f}ms")
L(f"  含等待的延迟    : min={min(lat)*1000:.0f}ms  avg={sum(lat)/len(lat)*1000:.0f}ms  MAX={max(lat)*1000:.0f}ms")
L(f"  标点覆盖率      : {sum(1 for r in rows if r['punct'])}/{len(rows)}")
L(f"  LID 判定分布    : {sorted(set(r['lid'] for r in rows))}")
L(f"  强制切断段数    : {sum(1 for r in rows if r['forced'])}")
L()
budget = 5.0
L(f"  5s 预算余量（不含翻译）: {budget - max(lat):.2f}s")
L()
L("=== M2 done ===")
