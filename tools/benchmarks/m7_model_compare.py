"""M7: quantify the accuracy/latency tradeoff across Whisper model sizes on REAL audio.

Language is forced to the native language so we measure pure ASR quality (LID is
scored separately in M6).
No audio is played.
"""
import io
import os
import re
import time
import unicodedata

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import soundfile as sf  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402

HERE = r"C:\temp\asr"
SR = 16000
N = 10
OUT = os.path.join(HERE, "m7_out.txt")
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


DATASETS = [
    ("golos_farfield 远场", os.path.join(HERE, "data", "golos_farfield", "test.parquet"), "ru"),
    ("golos_crowd 群众", os.path.join(HERE, "data", "golos_crowd", "validation.parquet"), "ru"),
    ("minds14 电话-ru", os.path.join(HERE, "data", "minds14", "ru-RU.parquet"), "ru"),
    ("minds14 电话-zh", os.path.join(HERE, "data", "minds14", "zh-CN.parquet"), "zh"),
]

MODELS = [
    ("small", "Systran/faster-whisper-small"),
    ("medium", "Systran/faster-whisper-medium"),
    ("large-v3-turbo", "deepdml/faster-whisper-large-v3-turbo-ct2"),
]


def decode_bytes(b):
    try:
        d, sr = sf.read(io.BytesIO(b), dtype="float32", always_2d=False)
        if d.ndim > 1:
            d = d.mean(axis=1)
        return d.astype(np.float32), sr
    except Exception:  # noqa: BLE001
        import av

        with av.open(io.BytesIO(b)) as c:
            st = c.streams.audio[0]
            sr = st.rate
            ch = []
            for fr in c.decode(st):
                a = fr.to_ndarray()
                if a.dtype == np.int16:
                    a = a.astype(np.float32) / 32768.0
                elif a.dtype == np.int32:
                    a = a.astype(np.float32) / 2147483648.0
                else:
                    a = a.astype(np.float32)
                if a.ndim > 1:
                    a = a.mean(axis=0)
                ch.append(a)
            return np.concatenate(ch), sr


def to16k(d, sr):
    if sr == SR:
        return d
    n = int(round(len(d) * SR / sr))
    return np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)


def read_samples(path, n):
    f = pq.ParquetFile(path)
    names = f.schema_arrow.names
    tcol = next((c for c in ("transcription", "transcript", "text") if c in names), None)
    out = []
    for batch in f.iter_batches(batch_size=64, columns=["audio", tcol]):
        d = batch.to_pydict()
        for i in range(len(d["audio"])):
            a = d["audio"][i]
            b = a.get("bytes") if isinstance(a, dict) else a
            if b and d[tcol][i]:
                out.append((b, d[tcol][i]))
            if len(out) >= n:
                return out
    return out


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    return re.sub(r"\s+", " ", s).strip()


def toks(s, lang):
    s = norm(s)
    return [c for c in s if not c.isspace()] if lang == "zh" else s.split()


def ed(a, b):
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


L("=== M7: Whisper 模型尺寸对比（真实音频，强制原生语言）===")

# prepare clips once
CLIPS = []
for name, path, native in DATASETS:
    if not os.path.exists(path):
        continue
    s = read_samples(path, N)
    conv = []
    for b, ref in s:
        try:
            d, sr = decode_bytes(b)
            a = to16k(d, sr)
            if len(a) >= SR * 0.3:
                conv.append((a, ref))
        except Exception:  # noqa: BLE001
            pass
    CLIPS.append((name, native, conv))
    L(f"  {name}: {len(conv)} 条，时长 avg={sum(len(a)/SR for a,_ in conv)/max(len(conv),1):.1f}s")
L()

results = {}
for tag, repo in MODELS:
    L("=" * 92)
    L(f"模型 {tag}   ({repo})")
    L("=" * 92)
    try:
        t0 = time.perf_counter()
        m = WhisperModel(repo, device="cpu", compute_type="int8", cpu_threads=4)
        L(f"  加载 {time.perf_counter()-t0:.1f}s")
    except Exception as exc:  # noqa: BLE001
        L(f"  加载失败: {type(exc).__name__}: {str(exc)[:160]}")
        L()
        continue

    for name, native, conv in CLIPS:
        wers, cers, times = [], [], []
        for a, ref in conv:
            t0 = time.perf_counter()
            segs, _ = m.transcribe(a, beam_size=1, language=native)
            hyp = "".join(s.text for s in segs).strip()
            times.append(time.perf_counter() - t0)
            r, h = toks(ref, native), toks(hyp, native)
            wers.append(ed(r, h) / max(len(r), 1))
            rc = [c for c in norm(ref) if not c.isspace()]
            hc = [c for c in norm(hyp) if not c.isspace()]
            cers.append(ed(rc, hc) / max(len(rc), 1))
        if wers:
            key = (tag, name)
            results[key] = (sum(wers)/len(wers)*100, sum(cers)/len(cers)*100, sum(times)/len(times))
            L(f"  {name:<22} WER={sum(wers)/len(wers)*100:6.1f}%  CER={sum(cers)/len(cers)*100:6.1f}%  ASR={sum(times)/len(times):.2f}s")
    L()
    del m

L("=" * 92)
L("汇总：WER / CER 对比")
L("=" * 92)
header = f"{'数据集':<24}" + "".join(f"{t:>20}" for t, _ in MODELS)
L(header)
for name, native, conv in CLIPS:
    row = f"{name:<24}"
    for tag, _ in MODELS:
        v = results.get((tag, name))
        row += f"{v[0]:>10.1f}%/{v[1]:>7.1f}%" if v else f"{'n/a':>20}"
    L(row)
L()
L("汇总：单条 ASR 耗时")
header = f"{'数据集':<24}" + "".join(f"{t:>20}" for t, _ in MODELS)
L(header)
for name, native, conv in CLIPS:
    row = f"{name:<24}"
    for tag, _ in MODELS:
        v = results.get((tag, name))
        row += f"{v[2]:>19.2f}s" if v else f"{'n/a':>20}"
    L(row)
L()
L("=== M7 done ===")
