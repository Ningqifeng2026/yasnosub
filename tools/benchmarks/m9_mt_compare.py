# -*- coding: utf-8 -*-
"""M9: 翻译模型对比 —— T5-small(现用) vs NLLB-200-distilled-600M

素材：用户实际播放的俄语新闻（选举报道）。分两类：
  · 完整句：考察术语与句法能力
  · 分段碎片：就是我们流水线真实要翻译的东西，考察鲁棒性
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

torch.set_num_threads(4)
OUT = r"C:\temp\asr\m9_out.txt"
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


# 完整句（参考译文是我自己写的，供你判断）
FULL = [
    ("Итак, выбор сделан, практически все бюллетени подсчитаны.",
     "那么，选择已经做出，几乎所有选票都已统计完毕。"),
    ("К этой минуте обработано более 90% протоколов на выборах.",
     "截至此刻，选举中超过90%的计票单已处理完毕。"),
    ("Владимир Путин набирает более 87% голосов.",
     "弗拉基米尔·普京获得超过87%的选票。"),
    ("На втором месте — кандидат от КПРФ Николай Харитонов.",
     "第二位是俄共候选人尼古拉·哈里托诺夫。"),
    ("На третьем месте Владислав Даванков, «Новые люди».",
     "第三位是新人党的弗拉季斯拉夫·达万科夫。"),
    ("У Леонида Слуцкого от ЛДПР чуть более трёх процентов.",
     "自民党的列昂尼德·斯卢茨基略高于百分之三。"),
    ("Выборы президента нашей страны впервые в истории проходили в течение трёх дней.",
     "我国总统选举历史上首次持续三天。"),
    ("И явка рекордная с девяносто первого года.",
     "投票率是1991年以来最高的。"),
    ("Она уже оказалась выше даже прогнозируемой.",
     "它甚至已经超出了预测值。"),
]

# 真实分段碎片（含被切断的情况）
FRAG = [
    ("Наверное, первый", "可能是第一个"),
    ("практически все бюллетени.", "几乎所有选票。"),
    ("9,5% протоколов на выборах.", "选举中9.5%的计票单。"),
    ("президента России. И Владимир Путин набирает более", "俄罗斯总统。弗拉基米尔·普京获得超过"),
    ("87% голосов. На втором месте", "87%的选票。第二位是"),
    ("результатом 4 с лишним%", "结果4%以上"),
    ("На третьем месте Владислав Даванков, новые люди.", "第三位是新人党的弗拉季斯拉夫·达万科夫。"),
    ("трёх процентов. Выборы президента нашей страны", "百分之三。我国总统选举"),
    ("Впервые в истории проходили в течение трёх дней.", "历史上首次持续三天。"),
    ("И явка рекордная с девяносто первого года.", "投票率是1991年以来最高的。"),
    ("Она уже оказалась выше даже прогнозируемой.", "它甚至已经超出了预测值。"),
]

L("=== M9: 翻译模型对比（俄语 -> 中文）===")

# ---------------- T5 ----------------
t0 = time.perf_counter()
try:
    t5_tok = AutoTokenizer.from_pretrained("utrobinmv/t5_translate_en_ru_zh_small_1024")
    t5 = AutoModelForSeq2SeqLM.from_pretrained("utrobinmv/t5_translate_en_ru_zh_small_1024")
    t5.eval()
    L(f"T5-small 加载 OK  ({sum(p.numel() for p in t5.parameters())/1e6:.1f}M 参数, {time.perf_counter()-t0:.1f}s)")
except Exception as exc:  # noqa: BLE001
    L(f"T5 加载失败: {exc}")
    t5 = None

# ---------------- NLLB ----------------
t0 = time.perf_counter()
try:
    nb_tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", src_lang="rus_Cyrl")
    nllb = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M")
    nllb.eval()
    zh_id = nb_tok.convert_tokens_to_ids("zho_Hans")
    L(f"NLLB-600M 加载 OK  ({sum(p.numel() for p in nllb.parameters())/1e6:.1f}M 参数, {time.perf_counter()-t0:.1f}s, zho_Hans id={zh_id})")
except Exception as exc:  # noqa: BLE001
    L(f"NLLB 加载失败: {type(exc).__name__}: {str(exc)[:200]}")
    nllb = None
L()


def run_t5(text: str):
    cap = min(200, max(24, len(text) * 3))
    b = t5_tok(["translate to zh: " + text], return_tensors="pt", truncation=True, max_length=512)
    t0 = time.perf_counter()
    with torch.inference_mode():
        g = t5.generate(**b, max_new_tokens=cap, num_beams=1, do_sample=False)
    dt = time.perf_counter() - t0
    return t5_tok.batch_decode(g, skip_special_tokens=True)[0].strip(), dt


def run_nllb(text: str, beams: int = 1):
    cap = min(200, max(24, len(text) * 3))
    b = nb_tok([text], return_tensors="pt", truncation=True, max_length=512)
    t0 = time.perf_counter()
    with torch.inference_mode():
        g = nllb.generate(**b, forced_bos_token_id=zh_id, max_new_tokens=cap,
                          num_beams=beams, do_sample=False)
    dt = time.perf_counter() - t0
    return nb_tok.batch_decode(g, skip_special_tokens=True)[0].strip(), dt


# warm-up
if t5 is not None:
    run_t5("привет")
if nllb is not None:
    run_nllb("привет")

stats = {"t5": [], "nb1": [], "nb2": []}


def show(title, items):
    L("=" * 100)
    L(title)
    L("=" * 100)
    for src, ref in items:
        L(f"原文: {src}")
        L(f"参考: {ref}")
        if t5 is not None:
            out, dt = run_t5(src)
            stats["t5"].append(dt)
            L(f"  T5-small  ({dt*1000:4.0f}ms): {out}")
        if nllb is not None:
            out1, dt1 = run_nllb(src, 1)
            stats["nb1"].append(dt1)
            L(f"  NLLB beam1({dt1*1000:4.0f}ms): {out1}")
            out2, dt2 = run_nllb(src, 2)
            stats["nb2"].append(dt2)
            L(f"  NLLB beam2({dt2*1000:4.0f}ms): {out2}")
        L()


show("【一】完整句（考察术语能力）", FULL)
show("【二】真实分段碎片（我们实际要翻的东西）", FRAG)

L("=" * 100)
L("耗时汇总（俄语段，单位 ms）")
L("=" * 100)
for k, name in (("t5", "T5-small"), ("nb1", "NLLB beam1"), ("nb2", "NLLB beam2")):
    v = stats[k]
    if v:
        L(f"  {name:12s} avg={sum(v)/len(v)*1000:5.0f}  中位={sorted(v)[len(v)//2]*1000:5.0f}  max={max(v)*1000:5.0f}")
L()
L("5s 预算核算（俄语路径：静音0.25 + LID0.41 + GigaAM约0.6 + 翻译）")
for k, name in (("t5", "T5-small"), ("nb1", "NLLB beam1"), ("nb2", "NLLB beam2")):
    v = stats[k]
    if v:
        tot = 0.25 + 0.41 + 0.60 + max(v)
        L(f"  {name:12s} -> 合计 {tot:.2f}s  (余量 {5.0-tot:.2f}s)  {'✅' if tot < 5 else '❌ 超预算'}")
