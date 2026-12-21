# -*- coding: utf-8 -*-
"""启动耗时分解：到底是哪一步慢"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

TOTAL0 = time.perf_counter()
rows = []


def t(label, fn):
    t0 = time.perf_counter()
    r = fn()
    dt = time.perf_counter() - t0
    rows.append((label, dt))
    print(f"  {label:36s} {dt:7.2f}s", flush=True)
    return r


print("=== 启动耗时分解 ===")
t("import numpy", lambda: __import__("numpy"))
t("import torch", lambda: __import__("torch"))
t("import faster_whisper", lambda: __import__("faster_whisper"))
t("import transformers", lambda: __import__("transformers"))
t("import onnx_asr", lambda: __import__("onnx_asr"))
t("import sherpa_onnx", lambda: __import__("sherpa_onnx"))

from faster_whisper import WhisperModel  # noqa: E402

t("加载 whisper-tiny  (LID)", lambda: WhisperModel(
    "Systran/faster-whisper-tiny", device="cpu", compute_type="int8", cpu_threads=4))
t("加载 whisper-small (中/英 ASR)", lambda: WhisperModel(
    "Systran/faster-whisper-small", device="cpu", compute_type="int8", cpu_threads=4))

import onnx_asr  # noqa: E402

t("加载 GigaAM-v3    (俄语 ASR)", lambda: onnx_asr.load_model("gigaam-v3-e2e-rnnt"))

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

_tok = t("加载 T5 tokenizer", lambda: AutoTokenizer.from_pretrained(
    "utrobinmv/t5_translate_en_ru_zh_small_1024"))
t("加载 T5 model    (翻译)", lambda: AutoModelForSeq2SeqLM.from_pretrained(
    "utrobinmv/t5_translate_en_ru_zh_small_1024"))

import sherpa_onnx  # noqa: E402

t("加载 silero VAD", lambda: sherpa_onnx.VoiceActivityDetector(
    sherpa_onnx.VadModelConfig(), buffer_size_in_seconds=10))

total = time.perf_counter() - TOTAL0
print()
print("=== 汇总（按耗时排序）===")
for lab, dt in sorted(rows, key=lambda x: -x[1]):
    print(f"  {lab:36s} {dt:7.2f}s   {dt/total*100:5.1f}%")
print(f"  {'合计':36s} {total:7.2f}s")
