# -*- coding: utf-8 -*-
"""内置俄中核心词典 + TSV 读取工具。

数据文件（yasno_reader/data/）：
    dict_core.tsv      lemma / accented / pos / zh / example_ru / example_zh
    stress_forms.tsv   word / accented  （重音不规则的常用词形）

词典很小（~500 条高频词），定位是「离线兜底 + 精读常见词」。
没有收录的词，释义留空，界面会提示「未收录」，不编造。
"""

from __future__ import annotations

import importlib
import os
import sys
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

DICT_FILE = "dict_core.tsv"
DICT_COLUMNS = ("lemma", "accented", "pos", "zh", "example_ru", "example_zh")
FORMS_FILE = "stress_forms.tsv"
FORM_COLUMNS = ("word", "accented")
LEMMAS_FILE = "stress_lemmas.tsv"
LEMMA_COLUMNS = ("lemma", "accented")

#: 词典里 pos 列的取值
DICT_POS = {
    "noun", "verb", "adj", "adv", "pron", "num", "prep", "conj",
    "part", "interj", "pred", "phrase",
}
DICT_POS_ZH = {
    "noun": "名词", "verb": "动词", "adj": "形容词", "adv": "副词",
    "pron": "代词", "num": "数词", "prep": "前置词", "conj": "连词",
    "part": "语气词", "interj": "感叹词", "pred": "述谓词", "phrase": "短语",
}


def fold(text: str) -> str:
    """查词归一化：小写 + ё→е。"""
    return (text or "").strip().casefold().replace("ё", "е")


def read_tsv(path: str, columns: Tuple[str, ...]) -> List[Dict[str, str]]:
    """读一个带表头的 TSV（UTF-8，LF；不做引号转义）。"""
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        lines = fh.read().splitlines()
    if not lines:
        return []
    header = tuple(lines[0].split("\t"))
    if header != tuple(columns):
        raise ValueError(
            "%s: 表头应为 %r，实际是 %r" % (os.path.basename(path), list(columns), list(header))
        )
    rows: List[Dict[str, str]] = []
    for lineno, line in enumerate(lines[1:], start=2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != len(columns):
            raise ValueError(
                "%s:%d: 应为 %d 列，实际 %d 列" % (os.path.basename(path), lineno, len(columns), len(parts))
            )
        rows.append({col: val.strip() for col, val in zip(columns, parts)})
    return rows


class Dictionary:
    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or DATA_DIR
        self._entries: Optional[List[Dict[str, str]]] = None
        self._index: Dict[str, Dict[str, str]] = {}

    def _load(self) -> List[Dict[str, str]]:
        if self._entries is None:
            rows = read_tsv(os.path.join(self.data_dir, DICT_FILE), DICT_COLUMNS)
            self._entries = rows
            for row in rows:
                self._index.setdefault(fold(row["lemma"]), row)
        return self._entries

    def entries(self) -> List[Dict[str, str]]:
        return list(self._load())

    def lookup(self, lemma: str) -> Optional[Dict[str, str]]:
        """按词典原形（lemma，不区分大小写和 ё/е）查词条。"""
        self._load()
        row = self._index.get(fold(lemma))
        return dict(row) if row else None

    def lookup_surface(self, word: str) -> Optional[Dict[str, str]]:
        """直接按词条原形精确查（适用于词典里的 adv/prep/part 等不变词）。"""
        return self.lookup(word)

    def search(self, query: str, limit: int = 12) -> List[Dict[str, str]]:
        """在原形 / 中文释义 / 例句里做子串搜索。"""
        q = fold(query)
        if not q:
            return []
        out: List[Dict[str, str]] = []
        for row in self._load():
            hay = " ".join((row["lemma"], row["zh"]))
            if q in fold(hay) or (query.strip() and query.strip() in row["zh"]):
                item = dict(row)
                item["pos_zh"] = DICT_POS_ZH.get(row["pos"], row["pos"])
                out.append(item)
                if len(out) >= limit:
                    break
        return out

    def __len__(self) -> int:
        return len(self._load())

    def stats(self) -> Dict[str, int]:
        st: Dict[str, int] = {}
        for row in self._load():
            st[row["pos"]] = st.get(row["pos"], 0) + 1
        return st


@lru_cache(maxsize=1)
def get_dictionary() -> Dictionary:
    return Dictionary()


@lru_cache(maxsize=1)
def _corpus_module():
    """尝试加载俄汉语料库（独立项目 yasno-corpus，包名 yasno_corpus）；不可用返回 None。

    查找顺序：已安装的 yasno_corpus → 旧包名 corpus → 同级目录 ..\\yasno-corpus
    → 旧位置 <仓库根>\\corpus。找不到时阅读器照常工作，只是没有专名规范译名。
    """
    for name in ("yasno_corpus", "corpus"):
        try:
            return importlib.import_module(name)
        except Exception:
            pass
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.dirname(here)
    for path in (
        os.path.join(os.path.dirname(repo_root), "yasno-corpus"),
        repo_root,
    ):
        if not os.path.isdir(path):
            continue
        if path not in sys.path:
            sys.path.append(path)
        for name in ("yasno_corpus", "corpus"):
            try:
                return importlib.import_module(name)
            except Exception:
                pass
    return None


def corpus_name_lookup(lemma: str) -> Optional[Dict[str, str]]:
    """用 corpus 的 names.tsv 查专名（Пушкин -> 普希金）。查不到或没装返回 None。"""
    mod = _corpus_module()
    if mod is None:
        return None
    try:
        row = mod.get_corpus().lookup_name(lemma)
    except Exception:
        return None
    return dict(row) if row else None
