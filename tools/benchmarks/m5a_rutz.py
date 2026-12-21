"""M5a: pick the best ru->zh translator.

Compares three options on the same Russian/English sentences:
  A. Opus-MT pivot      ru->en -> en->zh        (current)
  B. utrobinmv T5       en/ru->zh dedicated
  C. NLLB-200-distilled-600M  direct rus_Cyrl -> zho_Hans
No audio is played.
"""
import inspect
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

torch.set_num_threads(4)
OUT = r"C:\temp\asr\m5a_out.txt"
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


RU = [
    ("Это набор голосовых аудиоданных, который можно использовать для обучения систем искусственного интеллекта.",
     "这是一套语音音频数据集，可用于训练人工智能系统。"),
    ("Каждая запись была тщательно подготовлена, чтобы обеспечить четкое произношение.",
     "每段录音都经过精心准备，以确保清晰的发音。"),
    ("Давайте обсудим три вопроса: сроки проекта, корректировку бюджета и распределение сотрудников.",
     "让我们讨论三个问题：项目进度、预算调整和人员分配。"),
    ("Я не совсем понимаю, что вы имеете в виду, не могли бы вы объяснить подробнее?",
     "我不太明白您的意思，能否再详细解释一下？"),
    ("Совещание начнётся в десять часов утра в переговорной комнате на третьем этаже.",
     "会议将于上午十点在三楼会议室开始。"),
]
EN = [
    ("Today we will cover three topics.", "今天我们将讨论三个议题。"),
    ("Please review the material first.", "请先看一下材料。"),
]


def load(repo, **kw):
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(repo, **kw)
    model = AutoModelForSeq2SeqLM.from_pretrained(repo)
    model.eval()
    n = sum(p.numel() for p in model.parameters())
    L(f"  加载 {repo}  参数量={n/1e6:.1f}M  耗时={time.perf_counter()-t0:.1f}s")
    return tok, model


def run(tok, model, text, bos=None, maxnew=160):
    batch = tok([text], return_tensors="pt", truncation=True, max_length=512)
    kw = dict(max_new_tokens=maxnew, num_beams=1, do_sample=False)
    if bos is not None:
        kw["forced_bos_token_id"] = bos
    t0 = time.perf_counter()
    with torch.inference_mode():
        gen = model.generate(**batch, **kw)
    dt = time.perf_counter() - t0
    return tok.batch_decode(gen, skip_special_tokens=True)[0], dt


L("=== M5a: ru->zh 翻译方案对比 ===")
L()

# ---------- A. Opus pivot ----------
L("--- A. Opus-MT 中转 (ru->en -> en->zh) ---")
A_ok = True
try:
    t_ru_en, m_ru_en = load("Helsinki-NLP/opus-mt-ru-en")
    t_en_zh, m_en_zh = load("Helsinki-NLP/opus-mt-en-zh")
except Exception as exc:  # noqa: BLE001
    L(f"  加载失败: {exc}")
    A_ok = False

# ---------- B. utrobinmv T5 ----------
L("--- B. utrobinmv T5 (en/ru -> zh 专用) ---")
B_ok = True
try:
    t_t5, m_t5 = load("utrobinmv/t5_translate_en_ru_zh_small_1024")
    L(f"  tokenizer 类型: {type(t_t5).__name__}")
    specials = [s for s in (getattr(t_t5, "additional_special_tokens", None) or []) if s]
    L(f"  额外特殊 token(前12): {specials[:12]}")
    try:
        L(f"  'translate to zh:' 前缀可被编码: {len(t_t5('translate to zh: hi')['input_ids'])} tokens")
    except Exception as exc:  # noqa: BLE001
        L(f"  前缀编码测试失败: {exc}")
except Exception as exc:  # noqa: BLE001
    L(f"  加载失败: {type(exc).__name__}: {str(exc)[:180]}")
    B_ok = False

# ---------- C. NLLB ----------
L("--- C. NLLB-200-distilled-600M (ru->zh 直连) ---")
C_ok = True
try:
    t_nllb = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="rus_Cyrl")
    m_nllb = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")
    m_nllb.eval()
    n = sum(p.numel() for p in m_nllb.parameters())
    L(f"  加载 NLLB  参数量={n/1e6:.1f}M")
    zh_id = None
    for cand in ("zho_Hans", "zho_Hant", "cmn_Hans"):
        try:
            i = t_nllb.convert_tokens_to_ids(cand)
            if i is not None and i != t_nllb.unk_token_id:
                zh_id = i
                L(f"  目标语言 token {cand} -> id={i}")
                break
        except Exception:  # noqa: BLE001
            pass
    if zh_id is None:
        C_ok = False
except Exception as exc:  # noqa: BLE001
    L(f"  加载失败: {type(exc).__name__}: {str(exc)[:180]}")
    C_ok = False

L()

# ---------- warm-up ----------
if A_ok:
    run(t_ru_en, m_ru_en, "привет")
    run(t_en_zh, m_en_zh, "hello")
if B_ok:
    run(t_t5, m_t5, "translate to zh: привет")
if C_ok:
    run(t_nllb, m_nllb, "привет", bos=zh_id)

L("=" * 104)
L("俄语 -> 中文")
L("=" * 104)
res = {"A": [], "B": [], "C": []}
for text, ref in RU:
    L(f"原文: {text}")
    L(f"参考: {ref}")
    if A_ok:
        mid, d1 = run(t_ru_en, m_ru_en, text)
        out, d2 = run(t_en_zh, m_en_zh, mid)
        res["A"].append(d1 + d2)
        L(f"  A 中转 ({d1*1000:.0f}+{d2*1000:.0f}={1000*(d1+d2):.0f}ms): {out}")
    if B_ok:
        try:
            out, d = run(t_t5, m_t5, f"translate to zh: {text}")
            res["B"].append(d)
            L(f"  B T5   ({d*1000:.0f}ms): {out}")
        except Exception as exc:  # noqa: BLE001
            L(f"  B 失败: {str(exc)[:120]}")
    if C_ok:
        try:
            out, d = run(t_nllb, m_nllb, text, bos=zh_id)
            res["C"].append(d)
            L(f"  C NLLB ({d*1000:.0f}ms): {out}")
        except Exception as exc:  # noqa: BLE001
            L(f"  C 失败: {str(exc)[:120]}")
    L()

L("=" * 104)
L("汇总（俄语段，占你的主要场景）")
L("=" * 104)
for k, name in (("A", "Opus 中转"), ("B", "T5 专用"), ("C", "NLLB 直连")):
    if res[k]:
        L(f"  {name:10s} avg={sum(res[k])/len(res[k])*1000:6.0f}ms  max={max(res[k])*1000:6.0f}ms")
    else:
        L(f"  {name:10s} 不可用")
L()
L("5s 预算（俄语，强制切断后 ASR≈2.0s）：")
L("  0.25(静音) + 0.41(LID) + 2.00(ASR) + MT = 合计")
for k, name in (("A", "Opus 中转"), ("B", "T5 专用"), ("C", "NLLB 直连")):
    if res[k]:
        mt = max(res[k])
        L(f"    {name:10s} -> {0.25+0.41+2.00+mt:.2f}s  (余量 {5-0.25-0.41-2.00-mt:.2f}s)")
