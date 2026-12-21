"""M8: evaluate GigaAM-v3 (Russian-specialised) on the real datasets.

Compares against the whisper-small numbers measured in M6:
  golos_farfield 28.2%  |  golos_crowd 32.0%  |  minds14-ru 49.5%
No audio is played.
"""
import inspect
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

import onnx_asr  # noqa: E402

HERE = r"C:\temp\asr"
SR = 16000
N = 20
OUT = os.path.join(HERE, "m8_out.txt")
lines = []

WHISPER_BASELINE = {  # from M6, whisper-small
    "golos_farfield 远场": 28.2,
    "golos_crowd 群众": 32.0,
    "minds14 电话-ru": 49.5,
}


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


DATASETS = [
    ("golos_farfield 远场", os.path.join(HERE, "data", "golos_farfield", "test.parquet")),
    ("golos_crowd 群众", os.path.join(HERE, "data", "golos_crowd", "validation.parquet")),
    ("minds14 电话-ru", os.path.join(HERE, "data", "minds14", "ru-RU.parquet")),
]

MODELS = ["gigaam-v3-e2e-ctc", "gigaam-v3-e2e-rnnt"]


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
        return d.astype(np.float32)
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


L("=== M8: GigaAM-v3 评测（俄语专用）===")
L(f"onnx_asr 版本: {getattr(onnx_asr, '__version__', '?')}")
L(f"可用模型名: {[m for m in dir(onnx_asr) if not m.startswith('_')]}")
try:
    L(f"load_model 签名: {inspect.signature(onnx_asr.load_model)}")
except Exception:  # noqa: BLE001
    pass
L()

# prepare clips
CLIPS = []
for name, path in DATASETS:
    if not os.path.exists(path):
        continue
    conv = []
    for b, ref in read_samples(path, N):
        try:
            d, sr = decode_bytes(b)
            a = to16k(d, sr)
            if len(a) >= SR * 0.3:
                conv.append((a, ref))
        except Exception:  # noqa: BLE001
            pass
    CLIPS.append((name, conv))
    L(f"  {name}: {len(conv)} 条  avg时长={sum(len(a)/SR for a,_ in conv)/max(len(conv),1):.1f}s")
L()

results = {}
for mname in MODELS:
    L("=" * 96)
    L(f"模型 {mname}")
    L("=" * 96)
    try:
        t0 = time.perf_counter()
        model = onnx_asr.load_model(mname)
        L(f"  加载 {time.perf_counter()-t0:.1f}s")
        try:
            L(f"  recognize 签名: {inspect.signature(model.recognize)}")
        except Exception:  # noqa: BLE001
            pass
    except Exception as exc:  # noqa: BLE001
        L(f"  加载失败: {type(exc).__name__}: {str(exc)[:200]}")
        L()
        continue

    for name, conv in CLIPS:
        wers, times, samples_out = [], [], []
        for a, ref in conv:
            try:
                t0 = time.perf_counter()
                hyp = model.recognize(a)
                times.append(time.perf_counter() - t0)
            except Exception as exc:  # noqa: BLE001
                try:
                    import tempfile

                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                        sf.write(tf.name, a, SR)
                        p = tf.name
                    t0 = time.perf_counter()
                    hyp = model.recognize(p)
                    times.append(time.perf_counter() - t0)
                    os.unlink(p)
                except Exception as exc2:  # noqa: BLE001
                    if len(wers) == 0:
                        L(f"  recognize 失败: {type(exc2).__name__}: {str(exc2)[:150]}")
                    continue
            if isinstance(hyp, (list, tuple)):
                hyp = hyp[0] if hyp else ""
            hyp = str(hyp)
            r, h = norm(ref).split(), norm(hyp).split()
            wers.append(ed(r, h) / max(len(r), 1))
            if len(samples_out) < 3:
                samples_out.append((ref, hyp))
        if wers:
            key = (mname, name)
            results[key] = (sum(wers)/len(wers)*100, sum(times)/len(times))
            base = WHISPER_BASELINE.get(name)
            delta = f"  (whisper-small {base}% -> 提升 {base/(sum(wers)/len(wers)*100):.1f}x)" if base else ""
            L(f"  {name:<22} WER={sum(wers)/len(wers)*100:6.1f}%   中位={sorted(wers)[len(wers)//2]*100:5.1f}%   ASR={sum(times)/len(times):.2f}s{delta}")
    L()
    if results:
        L("  样例:")
        for name, conv in CLIPS:
            v = results.get((mname, name))
            if v:
                for ref, hyp in [(r, h) for r, h in []]:
                    pass
        # print 2 samples from the first dataset of this model
    del model

L("=" * 96)
L("汇总：GigaAM vs whisper-small（WER %）")
L("=" * 96)
L(f"{'数据集':<22} {'whisper-small':>14} " + "".join(f"{m:>24}" for m in MODELS))
for name, _ in CLIPS:
    row = f"{name:<22} {WHISPER_BASELINE.get(name, 0):>13.1f}%"
    for m in MODELS:
        v = results.get((m, name))
        row += f"{v[0]:>23.1f}%" if v else f"{'n/a':>24}"
    L(row)
L()
L("单条 ASR 耗时")
L(f"{'数据集':<22} {'whisper-small':>14} " + "".join(f"{m:>24}" for m in MODELS))
for name, _ in CLIPS:
    row = f"{name:<22} {'~2.5s':>14}"
    for m in MODELS:
        v = results.get((m, name))
        row += f"{v[1]:>23.2f}s" if v else f"{'n/a':>24}"
    L(row)
L()
L("=== M8 done ===")
