"""M6: measure real ASR quality (WER/CER) on real-world datasets.

Datasets were picked to cover the conditions that matter for a live Zoom meeting:
  golos_crowd      real crowd-sourced speech (home recording conditions)
  golos_noised     same speech at 2 dB SNR (very noisy)
  golos_farfield   far-field / meeting-room acoustics
  minds14_ru/zh/en real telephone audio, same domain across the three target languages

Pipeline mirrored here: tiny LID -> small ASR with the detected language forced.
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
N_PER_DATASET = 20
OUT = os.path.join(HERE, "m6_out.txt")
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
    ("golos_crowd 真实群众", os.path.join(HERE, "data", "golos_crowd", "validation.parquet"), "ru"),
    ("golos_noised 2dB强噪", os.path.join(HERE, "data", "golos_noised", "validation.parquet"), "ru"),
    ("golos_farfield 远场", os.path.join(HERE, "data", "golos_farfield", "test.parquet"), "ru"),
    ("minds14 电话-ru", os.path.join(HERE, "data", "minds14", "ru-RU.parquet"), "ru"),
    ("minds14 电话-zh", os.path.join(HERE, "data", "minds14", "zh-CN.parquet"), "zh"),
    ("minds14 电话-en", os.path.join(HERE, "data", "minds14", "en-US.parquet"), "en"),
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
    tcol = next((c for c in ("transcription", "transcript", "text", "sentence") if c in names), None)
    out = []
    for batch in f.iter_batches(batch_size=64, columns=["audio", tcol]):
        d = batch.to_pydict()
        for i in range(len(d["audio"])):
            a = d["audio"][i]
            b = a.get("bytes") if isinstance(a, dict) else a
            t = d[tcol][i]
            if b and t:
                out.append((b, t))
            if len(out) >= n:
                return out
    return out


def norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))
    return re.sub(r"\s+", " ", s).strip()


def toks(s, lang):
    s = norm(s)
    if lang == "zh":
        return [c for c in s if not c.isspace()]
    return s.split()


def edit_distance(a, b):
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


L("=== M6: 真实数据集 ASR 质量评测 ===")
t0 = time.perf_counter()
lid_model = WhisperModel("Systran/faster-whisper-tiny", device="cpu", compute_type="int8", cpu_threads=4)
asr_model = WhisperModel("Systran/faster-whisper-small", device="cpu", compute_type="int8", cpu_threads=4)
L(f"模型加载 {time.perf_counter()-t0:.1f}s   （LID=tiny, ASR=small, 4线程）")
L()

summary = []
for name, path, native in DATASETS:
    if not os.path.exists(path):
        L(f"--- {name}: 文件缺失，跳过 ---")
        continue
    samples = read_samples(path, N_PER_DATASET)
    L("=" * 100)
    L(f"{name}   (n={len(samples)}, 原生语言={native})")
    L("=" * 100)

    lid_ok = 0
    wers, cers, asr_times = [], [], []
    for b, ref in samples:
        try:
            d, sr = decode_bytes(b)
            a = to16k(d, sr)
        except Exception as exc:  # noqa: BLE001
            L(f"  解码失败: {str(exc)[:80]}")
            continue
        if len(a) < SR * 0.3:
            continue

        res = lid_model.detect_language(a)
        lid_lang, lid_p = res[0], res[1]
        if lid_lang == native:
            lid_ok += 1

        t0 = time.perf_counter()
        segs, _ = asr_model.transcribe(a, beam_size=1, language=lid_lang)
        hyp = "".join(s.text for s in segs).strip()
        asr_times.append(time.perf_counter() - t0)

        r, h = toks(ref, native), toks(hyp, native)
        ed = edit_distance(r, h)
        wers.append(ed / max(len(r), 1))
        rc = [c for c in norm(ref) if not c.isspace()]
        hc = [c for c in norm(hyp) if not c.isspace()]
        cers.append(edit_distance(rc, hc) / max(len(rc), 1))

    if wers:
        L(f"  LID 正确率 : {lid_ok}/{len(wers)} = {lid_ok/len(wers)*100:.0f}%")
        L(f"  词错误率 WER: avg={sum(wers)/len(wers)*100:.1f}%  中位={sorted(wers)[len(wers)//2]*100:.1f}%")
        L(f"  字错误率 CER: avg={sum(cers)/len(cers)*100:.1f}%")
        L(f"  ASR 单条耗时: avg={sum(asr_times)/len(asr_times):.2f}s")
        L(f"  样例3条:")
        for b, ref in samples[:3]:
            try:
                d, sr = decode_bytes(b)
                a = to16k(d, sr)
                segs, _ = asr_model.transcribe(a, beam_size=1, language=native)
                hyp = "".join(s.text for s in segs).strip()
                L(f"    参考: {ref[:90]}")
                L(f"    识别: {hyp[:90]}")
            except Exception:  # noqa: BLE001
                pass
        summary.append((name, lid_ok / len(wers) * 100, sum(wers) / len(wers) * 100, sum(cers) / len(cers) * 100))
    L()

L("=" * 100)
L("汇总")
L("=" * 100)
L(f"{'数据集':<26} {'LID正确率':>10} {'WER':>8} {'CER':>8}")
L("-" * 56)
for n, l, w, c in summary:
    L(f"{n:<26} {l:>9.0f}% {w:>7.1f}% {c:>7.1f}%")
L()
L("注：Golos 的参考转写为规范化文本（无标点、常为大写），因此 WER 只反映内容差异。")
L("=== M6 done ===")
