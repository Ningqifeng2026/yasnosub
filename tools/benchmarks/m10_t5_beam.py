# -*- coding: utf-8 -*-
"""M10: T5-small 在不同 beam_size 下的译文质量与耗时（俄语->中文）

目的：找出最优 beam，把富余的延迟预算花在质量上。
"""
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

torch.set_num_threads(4)
OUT = r"C:\temp\asr\m10_out.txt"
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


SENTS = [
    ("Итак, выбор сделан, практически все бюллетени подсчитаны.",
     "那么，选择已经做出，几乎所有选票都已统计完毕。"),
    ("К этой минуте обработано более 90% протоколов на выборах.",
     "截至此刻，选举中超过90%的计票单已处理完毕。"),
    ("Владимир Путин набирает более 87% голосов.",
     "弗拉基米尔·普京获得超过87%的选票。"),
    ("На втором месте — кандидат от КПРФ Николай Харитонов.",
     "第二位是俄共候选人尼古拉·哈里托诺夫。"),
    ("У Леонида Слуцкого от ЛДПР чуть более трёх процентов.",
     "自民党的列昂尼德·斯卢茨基略高于百分之三。"),
    ("И явка рекордная с девяносто первого года.",
     "投票率是1991年以来最高的。"),
    ("практически все бюллетени.", "几乎所有选票。"),
    ("президента России. И Владимир Путин набирает более", "俄罗斯总统。弗拉基米尔·普京获得超过"),
    ("трёх процентов. Выборы президента нашей страны", "百分之三。我国总统选举"),
    ("Она уже оказалась выше даже прогнозируемой.", "它甚至已经超出了预测值。"),
]

t0 = time.perf_counter()
tok = AutoTokenizer.from_pretrained("utrobinmv/t5_translate_en_ru_zh_small_1024")
model = AutoModelForSeq2SeqLM.from_pretrained("utrobinmv/t5_translate_en_ru_zh_small_1024")
model.eval()
L(f"T5-small 加载 OK ({time.perf_counter()-t0:.1f}s)")
L()


def run(text, beams):
    cap = min(200, max(24, len(text) * 3))
    b = tok(["translate to zh: " + text], return_tensors="pt", truncation=True, max_length=512)
    t0 = time.perf_counter()
    with torch.inference_mode():
        g = model.generate(**b, max_new_tokens=cap, num_beams=beams,
                           do_sample=False, no_repeat_ngram_size=0)
    dt = time.perf_counter() - t0
    return tok.batch_decode(g, skip_special_tokens=True)[0].strip(), dt


BEAMS = [1, 2, 3, 4]
for be in BEAMS:            # warm-up 每个配置
    run("привет", be)

stats = {b: [] for b in BEAMS}
for src, ref in SENTS:
    L("=" * 100)
    L(f"原文: {src}")
    L(f"参考: {ref}")
    for be in BEAMS:
        out, dt = run(src, be)
        stats[be].append(dt)
        L(f"  beam={be}  ({dt*1000:5.0f}ms): {out}")
    L()

L("=" * 100)
L("耗时汇总")
L("=" * 100)
for be in BEAMS:
    v = stats[be]
    tot = 0.25 + 0.41 + 0.60 + max(v)      # 静音 + LID + GigaAM + 翻译
    L(f"  beam={be}  avg={sum(v)/len(v)*1000:5.0f}ms  中位={sorted(v)[len(v)//2]*1000:5.0f}ms  "
      f"max={max(v)*1000:5.0f}ms   -> 全链路合计 {tot:.2f}s  (余量 {5.0-tot:.2f}s)  "
      f"{'✅' if tot < 5 else '❌'}")
