# -*- coding: utf-8 -*-
"""语料库校验。

用法::

    python -m corpus.validate            # 校验 corpus/data 下的全部表
    python -m corpus.validate --strict   # 把 warning 也当作失败

校验内容：
    * 表头 / 列数 / 必填列
    * 主键唯一、ru 不重复
    * ru 含西里尔字母、zh 含汉字
    * 枚举值合法（type / gender / status / license / level / domain）
    * 字段里没有制表符、首尾空白、超长文本
    * 评测集 tags 都在词表内
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import schema
from .loaders import DATA_DIR, read_tsv

Cyrillic_RE = re.compile(r"[\u0400-\u04FF]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ID_RE = re.compile(r"^[a-z]{2,5}-\d{4}$")
WHITESPACE_RE = re.compile(r"\s{2,}")

MAX_LEN = {"ru": 400, "zh": 400, "example": 400, "note": 200}


@dataclass
class Report:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "errors": self.errors,
            "warnings": self.warnings,
            "stats": self.stats,
        }


def _check_enums(kind: str, row: Dict[str, str], where: str, rep: Report) -> None:
    if kind == "names":
        if row["type"] not in schema.NAME_TYPES:
            rep.errors.append("%s: type=%r 不在词表内" % (where, row["type"]))
        if row["gender"] not in schema.GENDERS:
            rep.errors.append("%s: gender=%r 不在词表内" % (where, row["gender"]))
    if kind in ("names", "terms"):
        if row["status"] not in schema.STATUSES:
            rep.errors.append("%s: status=%r 应为 verified / review" % (where, row["status"]))
    if kind == "loanwords":
        if row["gender"] not in schema.LOAN_GENDERS:
            rep.errors.append("%s: gender=%r 不在词表内" % (where, row["gender"]))
        if row["declension"] not in schema.LOAN_DECLENSIONS:
            rep.errors.append(
                "%s: declension=%r 应为 indecl / decl" % (where, row["declension"])
            )
    if kind in ("sentences", "eval"):
        if row["license"] not in schema.LICENSES:
            rep.errors.append("%s: license=%r 不在允许列表内" % (where, row["license"]))
    if kind == "sentences":
        if row["level"] not in schema.LEVELS:
            rep.errors.append("%s: level=%r 不在 A1..C2 内" % (where, row["level"]))
        if row["domain"] not in schema.DOMAINS:
            rep.errors.append("%s: domain=%r 不在词表内" % (where, row["domain"]))
    if kind == "eval":
        for tag in filter(None, row["tags"].split("|")):
            if tag not in schema.EVAL_TAGS:
                rep.errors.append("%s: tag=%r 不在词表内" % (where, tag))


def _check_row(kind: str, row: Dict[str, str], lineno: int, rep: Report) -> None:
    spec = schema.TABLES[kind]
    where = "%s:%d(%s)" % (spec["file"], lineno, row.get(spec["key"], "?"))
    for col, val in row.items():
        if "\t" in val or "\n" in val or "\r" in val:
            rep.errors.append("%s: 字段 %s 含制表符/换行" % (where, col))
        if val != val.strip():
            rep.errors.append("%s: 字段 %s 有首尾空白" % (where, col))
        if col in MAX_LEN and len(val) > MAX_LEN[col]:
            rep.errors.append("%s: 字段 %s 过长(%d)" % (where, col, len(val)))
    for col in spec["required"]:
        if not row.get(col, "").strip():
            rep.errors.append("%s: 必填列 %s 为空" % (where, col))
    if not Cyrillic_RE.search(row.get("ru", "")):
        rep.errors.append("%s: ru 里没有西里尔字母: %r" % (where, row.get("ru", "")))
    if not CJK_RE.search(row.get("zh", "")):
        rep.errors.append("%s: zh 里没有汉字: %r" % (where, row.get("zh", "")))
    # 俄语里连续两个空格、zh 里出现半角标点都算可疑（warning）
    if WHITESPACE_RE.search(row.get("ru", "")):
        rep.warnings.append("%s: ru 有连续空白" % where)
    if kind in ("sentences", "eval") and row.get("ru", "").strip() == row.get("zh", "").strip():
        rep.errors.append("%s: ru 与 zh 完全相同" % where)
    _check_enums(kind, row, where, rep)


def validate(data_dir: Optional[str] = None, strict: bool = False) -> Report:
    data_dir = data_dir or DATA_DIR
    rep = Report()
    for kind, spec in schema.TABLES.items():
        path = os.path.join(data_dir, spec["file"])
        if not os.path.exists(path):
            rep.errors.append("缺少数据文件: %s" % spec["file"])
            continue
        try:
            rows = read_tsv(path, spec["columns"])
        except ValueError as exc:
            rep.errors.append(str(exc))
            continue
        rep.stats[kind] = len(rows)
        if not rows:
            rep.warnings.append("%s: 表是空的" % spec["file"])
            continue
        seen_keys: Dict[str, int] = {}
        seen_ru: Dict[str, int] = {}
        for i, row in enumerate(rows):
            lineno = i + 2
            _check_row(kind, row, lineno, rep)
            key = row.get(spec["key"], "")
            if key in seen_keys:
                rep.errors.append(
                    "%s:%d: 主键 %s=%r 与第 %d 行重复"
                    % (spec["file"], lineno, spec["key"], key, seen_keys[key])
                )
            else:
                seen_keys[key] = lineno
            if spec["key"] == "id" and key and not ID_RE.match(key):
                rep.errors.append("%s:%d: id=%r 不符合 xx-0000 格式" % (spec["file"], lineno, key))
            ru_key = row.get("ru", "").strip().casefold().replace("ё", "е")
            if spec["key"] != "ru" and ru_key:
                if ru_key in seen_ru:
                    rep.warnings.append(
                        "%s:%d: ru=%r 与第 %d 行重复"
                        % (spec["file"], lineno, row["ru"], seen_ru[ru_key])
                    )
                else:
                    seen_ru[ru_key] = lineno
    # 评测集与种子句不应重复
    if "sentences" in rep.stats and "eval" in rep.stats:
        try:
            seed = {
                r["ru"].strip().casefold()
                for r in read_tsv(
                    os.path.join(data_dir, "sentences.tsv"), schema.SENTENCE_COLUMNS
                )
            }
            ev = read_tsv(os.path.join(data_dir, "eval_benchmark_v1.tsv"), schema.EVAL_COLUMNS)
            for r in ev:
                if r["ru"].strip().casefold() in seed:
                    rep.warnings.append("评测句与种子句重复: %s" % r["id"])
        except ValueError:
            pass
    if strict and rep.warnings:
        rep.errors.extend("strict: " + w for w in rep.warnings)
    return rep


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="校验 ru-zh 语料库")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args(argv)
    rep = validate(args.data_dir, args.strict)
    if args.json:
        import json

        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    else:
        for w in rep.warnings:
            print("WARN ", w)
        for e in rep.errors:
            print("ERROR", e)
        print("统计:", ", ".join("%s=%d" % kv for kv in rep.stats.items()))
        print("结果:", "OK" if rep.ok else "失败 (%d 个错误)" % len(rep.errors))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
