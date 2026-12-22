# -*- coding: utf-8 -*-
"""corpus 包测试：数据校验、查词、构建、评测指标、Tatoeba 解析。

在仓库根目录运行::

    python -m pytest corpus/tests -q
"""

from __future__ import annotations

import json
import os
import sys

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from corpus import Corpus, schema  # noqa: E402
from corpus import build as build_mod  # noqa: E402
from corpus import evaluate as eval_mod  # noqa: E402
from corpus import validate as validate_mod  # noqa: E402


@pytest.fixture(scope="module")
def corpus():
    return Corpus()


# ---------------------------------------------------------------- 数据校验

def test_validate_data_ok():
    rep = validate_mod.validate()
    assert rep.ok, "\n".join(rep.errors[:20])
    assert not rep.warnings, "\n".join(rep.warnings[:20])


def test_tables_non_trivial(corpus):
    stats = corpus.stats()
    assert stats["names"] >= 300
    assert stats["terms"] >= 150
    assert stats["loanwords"] >= 60
    assert stats["sentences"] >= 60
    assert stats["eval"] >= 30


def test_sentences_have_license_and_source(corpus):
    for row in corpus.sentences() + corpus.eval_set():
        assert row["license"] in schema.LICENSES
        assert row["source"], row
        assert row["license"] == "CC-BY-4.0"


def test_validate_catches_broken_row(tmp_path):
    """往临时数据目录塞一行坏数据，validate 必须报错。"""
    for name in os.listdir(validate_mod.DATA_DIR):
        if name.endswith(".tsv"):
            src = os.path.join(validate_mod.DATA_DIR, name)
            with open(src, "r", encoding="utf-8") as fh:
                data = fh.read()
            with open(tmp_path / name, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(data)
    with open(tmp_path / "terms.tsv", "a", encoding="utf-8", newline="\n") as fh:
        fh.write("banana\t香蕉\t\ttech\t\tmanual\tverified\n")
        fh.write("сервер\t服务器\t\ttech\t\tmanual\twrong-status\n")
    rep = validate_mod.validate(str(tmp_path))
    assert not rep.ok
    joined = "\n".join(rep.errors)
    assert "banana" in joined
    assert "wrong-status" in joined


# ---------------------------------------------------------------- 查词

def test_lookup_name_case_and_yo(corpus):
    assert corpus.lookup_name("пушкин")["zh"] == "普希金"
    assert corpus.lookup_name("ПУШКИН")["zh"] == "普希金"
    assert corpus.lookup_name("Петр I")["zh"] == "彼得一世"  # ё/е 等价
    assert corpus.lookup_name("Санкт-Петербург")["zh"] == "圣彼得堡"
    assert corpus.lookup_name("нет-такого") is None


def test_lookup_term_and_loanword(corpus):
    assert corpus.lookup_term("сервер")["zh"] == "服务器"
    loan = corpus.lookup_loanword("Метро")
    assert loan["zh"] == "地铁" and loan["declension"] == "indecl"


def test_lookup_any_order(corpus):
    kind, row = corpus.lookup("Москва")
    assert kind == "name" and row["zh"] == "莫斯科"
    kind, row = corpus.lookup("перевод")
    assert kind == "term" and row["zh"] == "翻译"
    assert corpus.lookup("абракадабра") == (None, None)


def test_alt_and_reverse_lookup(corpus):
    hits = corpus.search("海参崴")
    assert any(r["ru"] == "Владивосток" for _, r in hits)
    rev = corpus.lookup_zh("莫斯科")
    assert any(k == "name" and r["ru"] == "Москва" for k, r in rev)


def test_loanword_gender_values(corpus):
    by_ru = {r["ru"]: r for r in corpus.loanwords()}
    assert by_ru["кофе"]["gender"] == "m"
    assert by_ru["метро"]["gender"] == "n"
    assert by_ru["ООН"]["gender"] == "f"
    assert by_ru["джинсы"]["gender"] == "pl"
    assert all(r["gender"] in schema.LOAN_GENDERS for r in corpus.loanwords())


# ---------------------------------------------------------------- 构建

def test_build_manifest(tmp_path):
    manifest = build_mod.build(str(tmp_path))
    assert manifest["license"] == "CC-BY-4.0"
    counts = manifest["counts"]
    for name in ("ru-zh-corpus-v1.jsonl", "benchmark-v1.jsonl", "ru-zh-corpus-v1.sqlite"):
        assert name in manifest["files"]
        assert os.path.getsize(tmp_path / name) > 0
    # 主语料 JSONL 的行数 = 四张表之和
    with open(tmp_path / "ru-zh-corpus-v1.jsonl", encoding="utf-8") as fh:
        lines = [json.loads(l) for l in fh if l.strip()]
    assert len(lines) == counts["names"] + counts["terms"] + counts["loanwords"] + counts["sentences"]
    assert {r["kind"] for r in lines} == {"names", "terms", "loanwords", "sentences"}
    # 清单里的 sha256 与文件一致
    import hashlib
    for name, meta in manifest["files"].items():
        if "sha256" in meta:
            h = hashlib.sha256(open(tmp_path / name, "rb").read()).hexdigest()
            assert h == meta["sha256"]


def test_build_sqlite_roundtrip(tmp_path):
    import sqlite3

    build_mod.build(str(tmp_path))
    conn = sqlite3.connect(str(tmp_path / "ru-zh-corpus-v1.sqlite"))
    try:
        n = conn.execute("SELECT COUNT(*) FROM names").fetchone()[0]
        assert n >= 300
        row = conn.execute("SELECT zh FROM terms WHERE ru = ?", ("сервер",)).fetchone()
        assert row and row[0] == "服务器"
    finally:
        conn.close()


# ---------------------------------------------------------------- 评测指标

def test_normalize():
    assert eval_mod.normalize("Привет, мир! 你好，世界！ ") == "приветмир你好世界"


def test_chrf_identity_is_100():
    assert eval_mod.sentence_chrf("今天天气很好。", "今天天气很好。") == 100.0
    assert eval_mod.corpus_chrf(["今天天气很好"] * 3, ["今天天气很好"] * 3) == 100.0


def test_chrf_zero_for_unrelated():
    assert eval_mod.sentence_chrf("абвгд", "天地玄黄") == 0.0
    assert eval_mod.sentence_chrf("", "你好") == 0.0


def test_chrf_partial_between():
    score = eval_mod.sentence_chrf("今天天气不错", "今天天气很好")
    assert 0 < score < 100


def test_bleu_identity_is_100():
    refs = ["今天天气很好", "昨天我们去公园了", "这本书很有意思"]
    assert eval_mod.corpus_bleu(refs, refs) == 100.0


def test_bleu_lower_for_worse():
    refs = ["今天天气很好", "昨天我们去公园了", "这本书很有意思"]
    good = eval_mod.corpus_bleu(refs, refs)
    bad = eval_mod.corpus_bleu(["今天天气不错", "昨天我们去公园了", "这本书很无聊"], refs)
    assert bad < good


def test_evaluate_identity_and_missing(corpus):
    refs = corpus.eval_set()
    hyps = {r["id"]: r["zh"] for r in refs}
    report = eval_mod.evaluate(hyps, refs)
    assert report["n"] == len(refs)
    assert report["missing"] == []
    assert report["bleu_char"] == 100.0
    assert report["chrf_char"] == 100.0
    assert report["exact_match"] == len(refs)
    assert report["exact_match_pct"] == 100.0
    assert "by_tag" in report and report["by_tag"]

    # 去掉一条并打乱一条
    incomplete = dict(hyps)
    del incomplete[refs[0]["id"]]
    first_id = refs[1]["id"]
    incomplete[first_id] = "完全不相干的译文"
    report2 = eval_mod.evaluate(incomplete, refs)
    assert report2["missing"] == [refs[0]["id"]]
    assert report2["exact_match"] == len(refs) - 2
    assert report2["chrf_char"] < 100.0


def test_evaluate_by_tag(corpus):
    refs = eval_mod.load_refs(tag="name")
    assert refs and all("name" in r["tags"].split("|") for r in refs)


def test_load_hyps_jsonl_and_txt(tmp_path):
    refs = [{"id": "ev-0001"}, {"id": "ev-0002"}]
    p_jsonl = tmp_path / "h.jsonl"
    p_jsonl.write_text(
        '{"id": "ev-0001", "text": "甲"}\n{"id": "ev-0002", "text": "乙"}\n', encoding="utf-8"
    )
    assert eval_mod.load_hyps(str(p_jsonl), refs) == {"ev-0001": "甲", "ev-0002": "乙"}
    p_txt = tmp_path / "h.txt"
    p_txt.write_text("甲\n\n", encoding="utf-8")  # 第二行空 -> 缺失
    assert eval_mod.load_hyps(str(p_txt), refs) == {"ev-0001": "甲", "ev-0002": ""}
    p_bad = tmp_path / "bad.txt"
    p_bad.write_text("a\nb\nc\n", encoding="utf-8")
    with pytest.raises(ValueError):
        eval_mod.load_hyps(str(p_bad), refs)


# ---------------------------------------------------------------- Tatoeba 解析

def _load_fetch_module():
    import importlib.util

    path = os.path.join(REPO_ROOT, "corpus", "tools", "fetch_tatoeba.py")
    spec = importlib.util.spec_from_file_location("fetch_tatoeba", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


SAMPLE_PAYLOAD = {
    "paging": {"Sentences": {"pageCount": 1}},
    "results": [
        {
            "id": 1,
            "text": "Привет,  мир!",
            "lang": "rus",
            "user": {"username": "alice"},
            "translations": [
                [],
                [
                    {"text": "你好，世界！", "lang": "cmn", "user": {"username": "bob"}},
                    {"text": "Hello, world!", "lang": "eng", "user": None},
                ],
            ],
        },
        {
            "id": 2,
            "text": "без перевода",
            "lang": "rus",
            "translations": [[{"text": "no translation", "lang": "eng"}]],
        },
    ],
}


def test_extract_pairs():
    mod = _load_fetch_module()
    pairs = mod.extract_pairs(SAMPLE_PAYLOAD)
    assert len(pairs) == 1
    ru, zh, attr = pairs[0]
    assert ru == "Привет, мир!"  # 多余空格被压掉
    assert zh == "你好，世界！"
    assert "ru:alice" in attr and "zh:bob" in attr


def test_filter_pairs():
    mod = _load_fetch_module()
    raw = [
        ("Привет мир", "你好世界", "tatoeba.org"),
        ("Привет мир", "你好世界", "tatoeba.org"),  # 重复
        ("Hello", "你好", "tatoeba.org"),           # 无西里尔字母
        ("Привет", "Hello", "tatoeba.org"),         # 无汉字
        ("Да", "是", "tatoeba.org"),                # 太短
    ]
    out = mod.filter_pairs(raw, limit=10)
    assert out == [("Привет мир", "你好世界", "tatoeba.org")]


def test_write_and_read_source_tsv(tmp_path):
    mod = _load_fetch_module()
    path = tmp_path / "tatoeba.tsv"
    n = mod.write_tsv(str(path), [("Привет мир", "你好世界", "tatoeba.org")])
    assert n == 1
    from corpus.loaders import read_tsv

    rows = read_tsv(str(path), ("id", "ru", "zh", "license", "source"))
    assert rows[0]["id"] == "tat-00001"
    assert rows[0]["license"] == "CC-BY-2.0-FR"


def test_build_includes_sources_when_asked(tmp_path, monkeypatch):
    """--with-sources：把 sources/*.tsv 作为 external 记录并入主语料。"""
    src_dir = tmp_path / "sources"
    src_dir.mkdir()
    with open(src_dir / "tatoeba_ru_zh.tsv", "w", encoding="utf-8", newline="\n") as fh:
        fh.write("id\tru\tzh\tlicense\tsource\n")
        fh.write("tat-00001\tПривет мир\t你好世界\tCC-BY-2.0-FR\ttatoeba.org\n")
    monkeypatch.setattr(build_mod, "SOURCES_DIR", str(src_dir))
    monkeypatch.setattr(build_mod, "CORPUS_DIR", str(tmp_path))
    out_dir = tmp_path / "dist"
    manifest = build_mod.build(str(out_dir), with_sources=True)
    with open(out_dir / "ru-zh-corpus-v1.jsonl", encoding="utf-8") as fh:
        kinds = [json.loads(l)["kind"] for l in fh if l.strip()]
    assert kinds.count("external") == 1
    assert manifest["files"]["ru-zh-corpus-v1.jsonl"]["records"] == len(kinds)
