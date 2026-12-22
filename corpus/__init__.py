# -*- coding: utf-8 -*-
"""俄汉开放语料库（Yasno ru-zh corpus）。

数据本身以 CC-BY-4.0 发布，代码部分沿用仓库的 GPL-3.0。
所有数据都是纯文本 TSV，一个文件一张表：

    corpus/data/names.tsv        俄中规范人名 / 地名 / 机构名对照
    corpus/data/terms.tsv        俄中术语对照（IT / 商务 / 法律 / 语言学习）
    corpus/data/loanwords.tsv    变格外来词与不变格名词表
    corpus/data/sentences.tsv    俄汉平行句子（种子集）
    corpus/data/eval_benchmark_v1.tsv  翻译评测集 v1

用法::

    from corpus import get_corpus
    c = get_corpus()
    c.lookup_name("Пушкин")      # -> {"ru": "Пушкин", "zh": "普希金", ...}
    c.lookup_term("сервер")      # -> {"ru": "сервер", "zh": "服务器", ...}
    c.lookup("Москва")           # -> ("name", {...})
"""

from . import schema
from .loaders import DATA_DIR, Corpus, get_corpus, read_tsv

__all__ = ["Corpus", "DATA_DIR", "get_corpus", "read_tsv", "schema"]
__version__ = schema.VERSION
