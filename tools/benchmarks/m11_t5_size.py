# -*- coding: utf-8 -*-
"""M11: T5 翻译模型「升一档」对比 —— small vs base vs large

同一模型家族、同一接口、同一分词器，只是规模不同。
逐个体加载（避免内存叠加），在同一批俄语句子上比较译文与耗时。
"""
import gc
import os
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

torch.set_num_threads(4)
OUT = r"C:\temp\asr\m11_out.txt"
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
    ("практически все бюллетени подсчитаны.", "几乎所有的选票都已统计完毕。"),
    ("Владимир Путин набирает более 87% голосов.", "弗拉基米尔·普京获得超过87%的选票。"),
    ("К этой минуте обработано более 90% протоколов на выборах.", "截至此刻，选举中超过90%的计票单已处理完毕。"),
    ("И явка рекордная с девяносто первого года.", "投票率是1991年以来最高的。"),
    ("На втором месте — кандидат от КПРФ Николай Харитонов.", "第二位是俄共候选人尼古拉·哈里托诺夫。"),
    ("У Леонида Слуцкого от ЛДПР чуть более трёх процентов.", "自民党的列昂尼德·斯卢茨基略高于百分之三。"),
    ("Мы будем проходить по каждому пункту в ближайшее время.", "我们会很快逐项讨论。"),
    ("Ну, каждый день. Самое важное сегодня — защитить людей, живущих в приграничных городах.",
     "嗯，每一天。今天最重要的是保护生活在边境城市的民众。"),
    ("Совершенно варварские атаки украинского режима, и многие погибли.",
     "乌克兰政权完全野蛮的攻击，许多人丧生。"),
    ("Это набор голосовых аудиоданных, который можно использовать для обучения систем искусственного интеллекта.",
     "这是一套语音音频数据集，可用于训练人工智能系统。"),
]

MODELS = [
    ("small_1024", "utrobinmv/t5_translate_en_ru_zh_small_1024"),
    ("base_200", "utrobinmv/t5_translate_en_ru_zh_base_200"),
    ("large_1024_v2", "utrobinmv/t5_translate_en_ru_zh_large_1024_v2"),
]

results = {}
for tag, repo in MODELS:
    L("=" * 100)
    L(f"模型 {tag}   ({repo})")
    L("=" * 100)
    try:
        t0 = time.perf_counter()
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSeq2SeqLM.from_pretrained(repo)
        model.eval()
        n = sum(p.numel() for p in model.parameters()) / 1e6
        L(f"  加载 OK  {n:.1f}M 参数  {time.perf_counter()-t0:.1f}s")
    except Exception as exc:  # noqa: BLE001
        L(f"  不可用: {type(exc).__name__}: {str(exc)[:130]}")
        L()
        continue

    def run(text, beams=2):
        cap = min(200, max(24, len(text) * 3))
        b = tok(["translate to zh: " + text], return_tensors="pt", truncation=True, max_length=512)
        t0 = time.perf_counter()
        with torch.inference_mode():
            g = model.generate(**b, max_new_tokens=cap, num_beams=beams, do_sample=False)
        return tok.batch_decode(g, skip_special_tokens=True)[0].strip(), time.perf_counter() - t0

    run("привет")           # warm-up
    outs, times = [], []
    for src, ref in SENTS:
        out, dt = run(src)
        outs.append(out)
        times.append(dt)
    results[tag] = (outs, times)
    L(f"  耗时: avg={sum(times)/len(times)*1000:.0f}ms  max={max(times)*1000:.0f}ms")
    del model, tok
    gc.collect()

# 汇总：逐句并排
if results:
    L()
    L("=" * 100)
    L("逐句译文对比（beam=2）")
    L("=" * 100)
    tags = list(results.keys())
    for i, (src, ref) in enumerate(SENTS):
        L(f"\n原文: {src}")
        L(f"参考: {ref}")
        for t in tags:
            L(f"  {t:14s}: {results[t][0][i]}")
    L()
    L("=" * 100)
    L("耗时与预算")
    L("=" * 100)
    for t in tags:
        v = results[t][1]
        tot = 0.25 + 0.41 + 0.60 + max(v)
        L(f"  {t:14s} avg={sum(v)/len(v)*1000:5.0f}ms  max={max(v)*1000:5.0f}ms  "
          f"-> 全链路 {tot:.2f}s  (余量 {5.0-tot:.2f}s)  {'✅' if tot < 5 else '❌'}")
