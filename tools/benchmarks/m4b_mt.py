"""M4b: local MT with Opus-MT (Helsinki-NLP) via transformers, CPU only.

en->zh direct; ru->zh via a ru->en -> en->zh pivot (no direct ru->zh Opus model
exists). Measures latency and shows output next to a reference translation.
No audio is played.
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

OUT = r"C:\temp\asr\m4b_out.txt"
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


torch.set_num_threads(4)

MODELS = {
    "en->zh": "Helsinki-NLP/opus-mt-en-zh",
    "ru->en": "Helsinki-NLP/opus-mt-ru-en",
}

L("=== M4b: Opus-MT 本地翻译 ===")
L(f"torch {torch.__version__}  threads={torch.get_num_threads()}")
L()

loaded = {}
for name, repo in MODELS.items():
    t0 = time.perf_counter()
    try:
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSeq2SeqLM.from_pretrained(repo)
        model.eval()
        loaded[name] = (tok, model)
        n = sum(p.numel() for p in model.parameters())
        L(f"  {name:8s} {repo:34s} 参数量={n/1e6:.1f}M  加载={time.perf_counter()-t0:.1f}s")
    except Exception as exc:  # noqa: BLE001
        L(f"  {name:8s} 加载失败: {type(exc).__name__}: {str(exc)[:160]}")
L()


def mt(name, text):
    if name not in loaded:
        return None, 0.0
    tok, model = loaded[name]
    batch = tok([text], return_tensors="pt", padding=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        gen = model.generate(**batch, max_new_tokens=160, num_beams=1, do_sample=False)
    dt = time.perf_counter() - t0
    return tok.batch_decode(gen, skip_special_tokens=True)[0], dt


# warm up
for k in loaded:
    mt(k, "hello")

L("=" * 100)
L("en -> zh 直译")
L("=" * 100)
EN = [
    ("Today we will cover three topics.", "今天我们将讨论三个议题。"),
    ("Second, budget adjustments.", "第二，预算调整。"),
    ("Staffing arrangements", "人员安排"),
    ("Please review the material first.", "请先看一下材料。"),
    ("and we will go through each item shortly.", "我们会很快逐项讨论。"),
]
en_times = []
for text, ref in EN:
    out, dt = mt("en->zh", text)
    en_times.append(dt)
    L(f"  {dt*1000:>6.0f}ms  {text}")
    L(f"          -> {out}")
    L(f"          参考: {ref}")
    L()

L("=" * 100)
L("ru -> zh （经 en 中转：ru->en 再 en->zh）")
L("=" * 100)
RU = [
    ("Это набор голосовых аудиоданных, который можно использовать для обучения систем искусственного интеллекта.",
     "这是一套语音音频数据集，可用于训练人工智能系统。"),
    ("Каждая запись была тщательно подготовлена.", "每段录音都经过精心准备。"),
    ("чтобы обеспечить четкое произношение, естественный ритм", "以确保清晰的发音、自然的节奏"),
]
ru_times = []
for text, ref in RU:
    mid, dt1 = mt("ru->en", text)
    out, dt2 = mt("en->zh", mid)
    ru_times.append(dt1 + dt2)
    L(f"  {dt1*1000:>6.0f}ms 原文: {text}")
    L(f"  {dt2*1000:>6.0f}ms 中转: {mid}")
    L(f"          -> {out}")
    L(f"          参考: {ref}")
    L()

L("=" * 100)
allt = en_times + ru_times
L(f"翻译耗时: en->zh avg={sum(en_times)/len(en_times)*1000:.0f}ms max={max(en_times)*1000:.0f}ms")
L(f"          ru->zh avg={sum(ru_times)/len(ru_times)*1000:.0f}ms max={max(ru_times)*1000:.0f}ms")
L()
L("=" * 100)
L("5s 预算总核算（最坏情况：俄语段）")
L("=" * 100)
L("  静音等待      0.25s")
L("  廉价 LID      0.41s  (max)")
L("  ASR (small)   3.19s  (max)")
L(f"  翻译 ru->zh   {max(ru_times):.2f}s  (max)")
L(f"  ------------------------------------")
L(f"  合计          {0.25 + 0.41 + 3.19 + max(ru_times):.2f}s   / 预算 5.00s")
L(f"  余量          {5.0 - (0.25 + 0.41 + 3.19 + max(ru_times)):.2f}s")
