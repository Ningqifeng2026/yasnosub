# -*- coding: utf-8 -*-
"""语料库表结构与枚举值。

每张表的列顺序就是 TSV 文件的表头顺序，validate.py 会严格校验。
新增列时请同步改这里和 README 里的字段说明。
"""

from __future__ import annotations

VERSION = "1.0.0"
CORPUS_NAME = "Yasno ru-zh corpus"
CORPUS_URL = "https://github.com/Ningqifeng2026/yasnosub/tree/main/corpus"
DATA_LICENSE = "CC-BY-4.0"
DATA_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"

# ---------------------------------------------------------------- 表结构

NAME_COLUMNS = ("ru", "zh", "alt", "type", "gender", "note", "source", "status")
TERM_COLUMNS = ("ru", "zh", "alt", "domain", "note", "source", "status")
LOAN_COLUMNS = ("ru", "gender", "declension", "zh", "example", "note", "source")
SENTENCE_COLUMNS = ("id", "ru", "zh", "domain", "level", "license", "source")
EVAL_COLUMNS = ("id", "ru", "zh", "tags", "license", "source")

#: 文件名 -> (列, 主键, 是否是「必需非空」的列)
TABLES = {
    "names": {
        "file": "names.tsv",
        "columns": NAME_COLUMNS,
        "key": "ru",
        "required": ("ru", "zh", "type", "source", "status"),
    },
    "terms": {
        "file": "terms.tsv",
        "columns": TERM_COLUMNS,
        "key": "ru",
        "required": ("ru", "zh", "domain", "source", "status"),
    },
    "loanwords": {
        "file": "loanwords.tsv",
        "columns": LOAN_COLUMNS,
        "key": "ru",
        "required": ("ru", "gender", "declension", "zh", "source"),
    },
    "sentences": {
        "file": "sentences.tsv",
        "columns": SENTENCE_COLUMNS,
        "key": "id",
        "required": ("id", "ru", "zh", "domain", "level", "license", "source"),
    },
    "eval": {
        "file": "eval_benchmark_v1.tsv",
        "columns": EVAL_COLUMNS,
        "key": "id",
        "required": ("id", "ru", "zh", "tags", "license", "source"),
    },
}

# ---------------------------------------------------------------- 枚举

NAME_TYPES = {
    "person": "人名（姓氏）",
    "given_m": "男性名字",
    "given_f": "女性名字",
    "place": "地名",
    "org": "机构 / 组织",
    "other": "其他专名",
}
GENDERS = {"m", "f", "mf", ""}
#: 外来词表允许的性别：另有 n（中性）和 pl（只有复数）
LOAN_GENDERS = {"m", "f", "mf", "n", "pl", ""}
STATUSES = {"verified", "review"}
LICENSES = {"CC-BY-4.0", "CC-BY-SA-4.0", "CC-BY-2.0-FR", "CC0-1.0"}
LEVELS = {"A1", "A2", "B1", "B2", "C1", "C2"}
LOAN_DECLENSIONS = {"indecl", "decl"}
DOMAINS = {
    "daily", "tech", "travel", "business", "news", "literature",
    "education", "health", "science", "language", "general",
}

#: 评测集标签（tags 列用 | 分隔）
EVAL_TAGS = {
    "name", "place", "term", "numeral", "negation", "case", "aspect",
    "word_order", "idiom", "colloquial", "long", "short", "punct",
    "polysemy", "preposition", "particle",
}
