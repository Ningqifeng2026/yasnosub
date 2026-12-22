# -*- coding: utf-8 -*-
"""俄汉翻译评测：字符级 BLEU + chrF（对中文无需分词）。

为什么用字符级：
    * 中文没有空格，词级 BLEU 必须先分词，评测结果会被分词器绑架；
    * chrF 基于字符 n-gram 的 F 值，和语种、分词都无关，是 WMT 的标配指标。

用法::

    # hyp.txt：一行一条译文，顺序与评测集一致
    python -m corpus.evaluate --ref data/eval_benchmark_v1.tsv --hyp hyp.txt

    # hyp.jsonl：{"id": "ev-0001", "text": "..."}（推荐，能对齐 id）
    python -m corpus.evaluate --ref data/eval_benchmark_v1.tsv --hyp hyp.jsonl --out report.json

    # 只看子集
    python -m corpus.evaluate --ref data/eval_benchmark_v1.tsv --hyp hyp.jsonl --tag-name place
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import unicodedata
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from . import schema
from .loaders import DATA_DIR, read_tsv


# ---------------------------------------------------------------- 归一化

def normalize(text: str) -> str:
    """评测前的文本归一化：NFKC、小写、去掉标点与空白。"""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    out = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat[0] in ("P", "Z", "C") or ch.isspace():
            continue
        out.append(ch)
    return "".join(out)


def ngrams(seq: Sequence[str], n: int) -> Counter:
    if n <= 0 or len(seq) < n:
        return Counter()
    return Counter(tuple(seq[i:i + n]) for i in range(len(seq) - n + 1))


# ---------------------------------------------------------------- BLEU

def corpus_bleu(hyps: Sequence[str], refs: Sequence[str], max_n: int = 4) -> float:
    """字符级语料 BLEU（0~100），无平滑，标准 brevity penalty。"""
    hyps = [normalize(h) for h in hyps]
    refs = [normalize(r) for r in refs]
    if not hyps or len(hyps) != len(refs):
        raise ValueError("hyps 与 refs 数量不一致")
    hyp_len = sum(len(h) for h in hyps)
    ref_len = sum(len(r) for r in refs)
    if hyp_len == 0:
        return 0.0
    # 截断到实际可统计的最高阶数，避免短句把高阶精度打成 0
    max_len = max(min(len(h) for h in hyps), 1)
    order = max(1, min(max_n, max_len))
    matches = [0] * order
    totals = [0] * order
    for h, r in zip(hyps, refs):
        for n in range(1, order + 1):
            hn = ngrams(h, n)
            rn = ngrams(r, n)
            total = sum(hn.values())
            matches[n - 1] += sum(min(c, rn[g]) for g, c in hn.items())
            totals[n - 1] += total
    if any(t == 0 for t in totals):
        return 0.0
    precisions = [m / t for m, t in zip(matches, totals)]
    if min(precisions) <= 0:
        return 0.0
    score = math.exp(sum(math.log(p) for p in precisions) / order)
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / hyp_len)
    return round(100.0 * bp * score, 2)


# ---------------------------------------------------------------- chrF

def sentence_chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    """单句 chrF（0~100）；对字符 n-gram（1..max_n）的精确率/召回率求 F。"""
    h, r = normalize(hyp), normalize(ref)
    if not h and not r:
        return 100.0
    if not h or not r:
        return 0.0
    total_tp = 0.0
    total_h = 0.0
    total_r = 0.0
    for n in range(1, max_n + 1):
        hn = ngrams(h, n)
        rn = ngrams(r, n)
        h_total = sum(hn.values())
        r_total = sum(rn.values())
        if h_total == 0 or r_total == 0:
            continue
        tp = sum(min(c, rn[g]) for g, c in hn.items())
        total_tp += tp
        total_h += h_total
        total_r += r_total
    if total_h == 0 or total_r == 0 or total_tp == 0:
        return 0.0
    precision = total_tp / total_h
    recall = total_tp / total_r
    b2 = beta * beta
    f = (1 + b2) * precision * recall / (b2 * precision + recall)
    return round(100.0 * f, 2)


def corpus_chrf(hyps: Sequence[str], refs: Sequence[str], max_n: int = 6, beta: float = 2.0) -> float:
    """语料级 chrF：把所有句子的 tp / 总数累加后再算 P、R、F（对短句更公平）。"""
    hyps_n = [normalize(h) for h in hyps]
    refs_n = [normalize(r) for r in refs]
    total_tp = 0.0
    total_h = 0.0
    total_r = 0.0
    for n in range(1, max_n + 1):
        for h, r in zip(hyps_n, refs_n):
            hn, rn = ngrams(h, n), ngrams(r, n)
            h_total, r_total = sum(hn.values()), sum(rn.values())
            if h_total == 0 or r_total == 0:
                continue
            total_tp += sum(min(c, rn[g]) for g, c in hn.items())
            total_h += h_total
            total_r += r_total
    if total_h == 0 or total_r == 0 or total_tp == 0:
        return 0.0
    precision = total_tp / total_h
    recall = total_tp / total_r
    b2 = beta * beta
    f = (1 + b2) * precision * recall / (b2 * precision + recall)
    return round(100.0 * f, 2)


# ---------------------------------------------------------------- 评测入口

def evaluate(
    hyps: Dict[str, str],
    refs: Sequence[Dict[str, str]],
    max_n: int = 4,
    chrf_max_n: int = 6,
) -> Dict[str, object]:
    """对一组参考句和译文算指标。

    hyps: {id: 译文}；refs: 评测集行（需含 id / zh / ru / tags）。
    缺失的 id 记为 0 分并在 missing 里列出，保证总分不被意外拉高。
    """
    rows = list(refs)
    hyp_list: List[str] = []
    ref_list: List[str] = []
    missing: List[str] = []
    per_sentence: List[Dict[str, object]] = []
    for row in rows:
        rid = row["id"]
        hyp = hyps.get(rid)
        if hyp is None:
            missing.append(rid)
            hyp = ""
        hyp_list.append(hyp)
        ref_list.append(row["zh"])
        exact = normalize(hyp) == normalize(row["zh"]) and bool(normalize(hyp))
        per_sentence.append(
            {
                "id": rid,
                "tags": [t for t in row.get("tags", "").split("|") if t],
                "chrf": sentence_chrf(hyp, row["zh"], max_n=chrf_max_n),
                "exact": exact,
            }
        )
    n = len(rows)
    exact_n = sum(1 for s in per_sentence if s["exact"])
    report: Dict[str, object] = {
        "corpus": schema.CORPUS_NAME,
        "version": schema.VERSION,
        "n": n,
        "missing": missing,
        "bleu_char": corpus_bleu(hyp_list, ref_list, max_n=max_n),
        "chrf_char": corpus_chrf(hyp_list, ref_list, max_n=chrf_max_n),
        "avg_sentence_chrf": round(
            sum(float(s["chrf"]) for s in per_sentence) / n, 2
        ) if n else 0.0,
        "exact_match": exact_n,
        "exact_match_pct": round(100.0 * exact_n / n, 2) if n else 0.0,
        "per_sentence": per_sentence,
    }
    # 按标签统计（同一句可以有多个标签）
    by_tag: Dict[str, Dict[str, object]] = {}
    for s in per_sentence:
        for tag in s["tags"]:
            item = by_tag.setdefault(tag, {"n": 0, "chrf_sum": 0.0, "exact": 0})
            item["n"] += 1
            item["chrf_sum"] += float(s["chrf"])
            item["exact"] += 1 if s["exact"] else 0
    report["by_tag"] = {
        tag: {
            "n": v["n"],
            "avg_chrf": round(v["chrf_sum"] / v["n"], 2),
            "exact_pct": round(100.0 * v["exact"] / v["n"], 2),
        }
        for tag, v in sorted(by_tag.items())
    }
    return report


# ---------------------------------------------------------------- 读输入

def load_refs(path: Optional[str] = None, tag: Optional[str] = None) -> List[Dict[str, str]]:
    path = path or f"{DATA_DIR}/eval_benchmark_v1.tsv"
    rows = read_tsv(path, schema.EVAL_COLUMNS)
    if tag:
        rows = [r for r in rows if tag in r["tags"].split("|")]
    return rows


def load_hyps(path: str, refs: Sequence[Dict[str, str]]) -> Dict[str, str]:
    """支持 .jsonl（带 id）和 .txt（按行对齐）。"""
    with open(path, "r", encoding="utf-8-sig") as fh:
        content = fh.read()
    stripped = content.lstrip()
    if stripped.startswith("{"):
        out: Dict[str, str] = {}
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rid = obj.get("id") or obj.get("ID")
            text = obj.get("text")
            if text is None:
                text = obj.get("hyp") if obj.get("hyp") is not None else obj.get("zh", "")
            if not rid:
                raise ValueError("jsonl 每行都需要 id 字段")
            out[str(rid)] = str(text)
        return out
    lines = [l.rstrip("\r\n") for l in content.split("\n")]
    while lines and lines[-1] == "":
        lines.pop()
    if len(lines) > len(refs):
        raise ValueError("译文行数(%d)多于参考句数(%d)" % (len(lines), len(refs)))
    return {row["id"]: (lines[i] if i < len(lines) else "") for i, row in enumerate(refs)}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="俄汉翻译评测（字符级 BLEU + chrF）")
    ap.add_argument("--ref", default=None, help="评测集 TSV，默认 data/eval_benchmark_v1.tsv")
    ap.add_argument("--hyp", required=True, help="译文 .jsonl 或 .txt")
    ap.add_argument("--tag", default=None, help="只评测带某个标签的句子")
    ap.add_argument("--max-n", type=int, default=4, help="BLEU 最高阶数（字符级）")
    ap.add_argument("--chrf-max-n", type=int, default=6)
    ap.add_argument("--out", default=None, help="把完整报告写到 JSON 文件")
    args = ap.parse_args(argv)
    refs = load_refs(args.ref, args.tag)
    if not refs:
        print("没有可评测的句子（检查 --tag / --ref）", file=sys.stderr)
        return 2
    hyps = load_hyps(args.hyp, refs)
    report = evaluate(hyps, refs, max_n=args.max_n, chrf_max_n=args.chrf_max_n)
    if report["missing"]:
        print("缺少译文的 id:", ", ".join(report["missing"]), file=sys.stderr)
    summary = {k: v for k, v in report.items() if k != "per_sentence"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2)
        print("报告已写入", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
