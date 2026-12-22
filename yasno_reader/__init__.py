# -*- coding: utf-8 -*-
"""Yasno Reader —— 俄语精读阅读器：变格还原 + 重音 + 中文释义 + Anki 导出。

模块：
    morph.py       词形分析（pymorphy3 封装，语法标签中文映射）
    stress.py      重音（ruaccent 可选；离线词典 + 词干迁移兜底）
    dictionary.py  内置俄中核心词典（~500 词条）
    analyzer.py    把上面三者拼成一个「点词出释义卡」的分析器
    reader.py      TXT / Markdown / HTML / EPUB / PDF 读取与分句
    anki.py        生词导出为 Anki 可直接导入的 TSV
    translate.py   可选：调用本地 transformers T5 做整句翻译
    server.py      FastAPI：静态阅读页 + /api/* 接口
    __main__.py    命令行入口（python -m yasno_reader ...）
"""

from .analyzer import Analyzer, analyze_text
from .dictionary import Dictionary, get_dictionary
from .morph import Morph
from .reader import Document, load_document, load_document_bytes, split_sentences
from .stress import StressEngine

__version__ = "0.1.0"
__all__ = [
    "Analyzer",
    "Dictionary",
    "Document",
    "Morph",
    "StressEngine",
    "analyze_text",
    "get_dictionary",
    "load_document",
    "load_document_bytes",
    "split_sentences",
]
