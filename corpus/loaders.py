# -*- coding: utf-8 -*-
"""读取 TSV 表，并提供查词 API。

TSV 约定：
    * UTF-8（允许 BOM），换行 LF
    * 第一行是表头，列顺序与 schema.py 一致
    * 字段里不允许出现制表符和换行
    * 空行和以 # 开头的行会被跳过
    * 不做 CSV 引号转义（引号就是普通字符）
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, Iterator, List, Optional, Tuple

from . import schema

#: corpus/data 目录
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def fold(text: str) -> str:
    """查词用的归一化：去首尾空白 + 小写 + ё -> е。

    俄语里 ё 经常被写成 е（«ещё» / «еще»），查词时两者应当等价。
    """
    return (text or "").strip().casefold().replace("ё", "е")


def read_tsv(path: str, columns: Tuple[str, ...]) -> List[Dict[str, str]]:
    """按 schema 读取一张 TSV，返回 list[dict]。列数不对直接报错。"""
    rows: List[Dict[str, str]] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        lines = fh.read().splitlines()
    if not lines:
        return rows
    header = lines[0].split("\t")
    if tuple(header) != tuple(columns):
        raise ValueError(
            "%s: 表头应为 %r，实际是 %r" % (os.path.basename(path), list(columns), header)
        )
    for lineno, line in enumerate(lines[1:], start=2):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != len(columns):
            raise ValueError(
                "%s:%d: 应为 %d 列，实际 %d 列: %r"
                % (os.path.basename(path), lineno, len(columns), len(parts), line[:80])
            )
        rows.append({col: part.strip() for col, part in zip(columns, parts)})
    return rows


class Corpus:
    """一组只读的语料表 + 查词索引。

    >>> c = Corpus()
    >>> c.lookup_name("пушкин")["zh"]
    '普希金'
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir or DATA_DIR
        self._tables: Dict[str, List[Dict[str, str]]] = {}
        self._index: Dict[str, Dict[str, Dict[str, str]]] = {}

    # ------------------------------------------------------------ 表
    def table(self, kind: str) -> List[Dict[str, str]]:
        if kind not in self._tables:
            spec = schema.TABLES[kind]
            self._tables[kind] = read_tsv(
                os.path.join(self.data_dir, spec["file"]), spec["columns"]
            )
        return self._tables[kind]

    def names(self) -> List[Dict[str, str]]:
        return self.table("names")

    def terms(self) -> List[Dict[str, str]]:
        return self.table("terms")

    def loanwords(self) -> List[Dict[str, str]]:
        return self.table("loanwords")

    def sentences(self) -> List[Dict[str, str]]:
        return self.table("sentences")

    def eval_set(self) -> List[Dict[str, str]]:
        return self.table("eval")

    def stats(self) -> Dict[str, int]:
        return {kind: len(self.table(kind)) for kind in schema.TABLES}

    # ------------------------------------------------------------ 查词
    def _by_ru(self, kind: str) -> Dict[str, Dict[str, str]]:
        if kind not in self._index:
            idx: Dict[str, Dict[str, str]] = {}
            for row in self.table(kind):
                idx.setdefault(fold(row["ru"]), row)
            self._index[kind] = idx
        return self._index[kind]

    def lookup_name(self, ru: str) -> Optional[Dict[str, str]]:
        """按俄语原名查人名/地名/机构名。大小写、ё/е 不敏感。"""
        return self._by_ru("names").get(fold(ru))

    def lookup_term(self, ru: str) -> Optional[Dict[str, str]]:
        return self._by_ru("terms").get(fold(ru))

    def lookup_loanword(self, ru: str) -> Optional[Dict[str, str]]:
        return self._by_ru("loanwords").get(fold(ru))

    def lookup(self, ru: str) -> Tuple[Optional[str], Optional[Dict[str, str]]]:
        """依次在 专名 -> 术语 -> 外来词 里查，返回 (kind, row)。"""
        for kind, fn in (
            ("name", self.lookup_name),
            ("term", self.lookup_term),
            ("loanword", self.lookup_loanword),
        ):
            row = fn(ru)
            if row is not None:
                return kind, row
        return None, None

    def search(self, query: str, limit: int = 20) -> List[Tuple[str, Dict[str, str]]]:
        """在 ru / zh / alt 里做子串搜索，返回 [(kind, row), ...]。"""
        q = fold(query)
        if not q:
            return []
        out: List[Tuple[str, Dict[str, str]]] = []
        for kind, fn in (
            ("name", self.names),
            ("term", self.terms),
            ("loanword", self.loanwords),
        ):
            for row in fn():
                hay = " | ".join((row["ru"], row.get("zh", ""), row.get("alt", "")))
                if q in fold(hay):
                    out.append((kind, row))
                    if len(out) >= limit:
                        return out
        return out

    def lookup_zh(self, zh: str) -> List[Tuple[str, Dict[str, str]]]:
        """按中文名反查（等价于 search，但要求 zh 字段精确匹配）。"""
        target = (zh or "").strip()
        if not target:
            return []
        out: List[Tuple[str, Dict[str, str]]] = []
        for kind, fn in (
            ("name", self.names),
            ("term", self.terms),
            ("loanword", self.loanwords),
        ):
            for row in fn():
                if row.get("zh", "") == target:
                    out.append((kind, row))
        return out


@lru_cache(maxsize=1)
def get_corpus() -> Corpus:
    """进程级单例（数据是只读的）。"""
    return Corpus()


def iter_pairs(corpus: Optional[Corpus] = None) -> Iterator[Dict[str, str]]:
    """遍历所有俄汉句子对（种子句 + 评测集）。"""
    c = corpus or get_corpus()
    for row in c.sentences():
        yield {"id": row["id"], "ru": row["ru"], "zh": row["zh"], "split": "seed"}
    for row in c.eval_set():
        yield {"id": row["id"], "ru": row["ru"], "zh": row["zh"], "split": "eval"}
