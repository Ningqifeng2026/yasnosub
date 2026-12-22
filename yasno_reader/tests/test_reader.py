# -*- coding: utf-8 -*-
"""yasno_reader 测试：形态、重音、词典、解析、EPUB、Anki、Web API、CLI。

运行：python -m pytest yasno_reader/tests -q
    （全部用 backend="lexicon"，不加载 ruaccent 模型，几秒内跑完）
"""
import io
import zipfile

import pytest

from yasno_reader import Analyzer, get_dictionary, load_document_bytes, split_sentences
from yasno_reader.__main__ import main as cli_main
from yasno_reader.analyzer import analyze_text as analyze_text_fn
from yasno_reader.anki import (
    DECK_NAME,
    HEADER_LINES,
    card_fields,
    to_anki_tsv,
    write_anki_tsv,
)
from yasno_reader.dictionary import Dictionary
from yasno_reader.morph import Morph, is_russian_token, tokenize
from yasno_reader.reader import (
    DocumentError,
    extract_html_blocks,
    load_document,
    parse_epub,
    parse_text,
)
from yasno_reader.server import create_app
from yasno_reader.stress import ACUTE, accent_from_plus, accent_index, strip_accents


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def analyzer():
    return Analyzer(backend="lexicon")


@pytest.fixture(scope="module")
def morph():
    return Morph()


@pytest.fixture(scope="module")
def dictionary():
    return get_dictionary()


def _epub_bytes() -> bytes:
    """内存里拼一本最小 EPUB：两章，第二章标题自动编号。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?><container version="1.0" '
            'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" '
            'media-type="application/oebps-package+xml"/></rootfiles></container>',
        )
        z.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?><package '
            'xmlns="http://www.idpf.org/2007/opf" version="3.0"><metadata '
            'xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>Тестовая книга'
            "</dc:title></metadata><manifest>"
            '<item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/>'
            '<item id="c2" href="text/ch2.xhtml" media-type="application/xhtml+xml"/>'
            '</manifest><spine><itemref idref="c1"/><itemref idref="c2"/></spine>'
            "</package>",
        )
        z.writestr(
            "OEBPS/ch1.xhtml",
            '<?xml version="1.0" encoding="utf-8"?><html '
            'xmlns="http://www.w3.org/1999/xhtml"><head><title>x</title></head>'
            "<body><h1>Глава 1</h1><p>Привет, мир! Как дела?</p></body></html>",
        )
        z.writestr(
            "OEBPS/text/ch2.xhtml",
            '<?xml version="1.0" encoding="utf-8"?><html '
            'xmlns="http://www.w3.org/1999/xhtml"><body>'
            "<p>Второй раздел без заголовка.</p></body></html>",
        )
    return buf.getvalue()


# ---------------------------------------------------------------- stress
def test_accent_from_plus_places_mark_after_stressed_vowel():
    # ruaccent 把 '+' 放在重读元音**前面**
    assert accent_from_plus("библиот+еке") == "библиоте" + ACUTE + "ке"
    assert accent_from_plus("П+ушкина") == "Пу" + ACUTE + "шкина"
    # ё 自带重音，不再加符号
    assert accent_from_plus("Вс+ё") == "Всё"
    # 一段文字里多个 '+' 都正确
    out = accent_from_plus("Вчер+а я б+ыл у П+ушкина.")
    assert out == "Вчера" .replace("а", "а" + ACUTE) + " я бы" + ACUTE + "л у Пу" + ACUTE + "шкина."


def test_strip_and_index():
    acc = "библиоте" + ACUTE + "ке"
    assert strip_accents(acc) == "библиотеке"
    assert accent_index(acc) == 7  # 重读元音 е 的索引
    assert accent_index("дом") == -1


def test_stress_sources_lexicon_backend(analyzer):
    stress = analyzer.stress
    # 不规则词形表优先
    r = stress.accent_word("руку", lemma="рука")
    assert r["source"] == "forms"
    assert r["accented"] == "ру" + ACUTE + "ку"
    # 核心词典原形
    r = stress.accent_word("компьютер")
    assert r["source"] in ("lexicon", "forms")
    assert r["accented"] == "компью" + ACUTE + "тер"
    # 由原形迁移到词形
    r = stress.accent_word("компьютерами", lemma="компьютер")
    assert r["source"] == "transfer"
    assert r["accented"] == "компью" + ACUTE + "терами"
    # ё 自带重音，不加符号
    r = stress.accent_word("всё")
    assert r["source"] == "yo"
    assert r["accented"] == "всё"
    # 词典里没有、又有多个元音 → 不瞎猜
    r = stress.accent_word("барабашками", lemma="барабашка")
    assert r["source"] == "unknown"
    assert ACUTE not in r["accented"]


def test_stress_keeps_capitalisation(analyzer):
    # 专名重音表 + 迁移：Москва́ -> Москве́
    r = analyzer.stress.accent_word("Москве", lemma="москва")
    assert r["source"] == "transfer"
    assert r["accented"] == "Москве" + ACUTE
    r = analyzer.stress.accent_word("Москва")
    assert r["accented"] == "Москва" + ACUTE


def test_stress_skips_all_caps_abbreviations(analyzer):
    r = analyzer.stress.accent_word("США")
    assert r["accented"] == "США"
    assert r["source"] == "unknown"


def test_stress_mobile_stress_forms(analyzer):
    # 这些词的复数重音会移动，必须在词形表里，不能靠迁移
    for word, expected in [
        ("голосами", "голоса" + ACUTE + "ми"),
        ("городами", "города" + ACUTE + "ми"),
        ("столами", "стола" + ACUTE + "ми"),
        ("глазами", "глаза" + ACUTE + "ми"),
        ("лесами", "леса" + ACUTE + "ми"),
        ("учителями", "учителя" + ACUTE + "ми"),
    ]:
        r = analyzer.stress.accent_word(word)
        assert r["source"] == "forms", word
        assert r["accented"] == expected, word


# ---------------------------------------------------------------- morph
def test_tokenize_and_is_russian():
    toks = tokenize("Привет, мир! 123")
    # 俄语词和非词片段交替返回；非词片段保留原样（空格/标点/数字）
    assert toks == ["Привет", ", ", "мир", "! 123"]
    assert is_russian_token("Привет")
    assert is_russian_token("что-то")
    assert not is_russian_token("123")
    assert not is_russian_token("hello")


def test_morph_instrumental_plural(morph):
    parses = morph.parses("красивыми")
    assert parses, "красивыми 应该有解析"
    best = parses[0]
    assert best["lemma"] == "красивый"
    assert best["pos"] == "ADJF"
    assert best["number"] == "复数"
    assert "ablt" in best["grammemes"]
    assert "plur" in best["grammemes"]
    assert "工具格" in best["grammar_zh"]


def test_morph_indeclinable_has_no_case(morph):
    best = morph.parses("кофе")[0]
    assert best["indeclinable"] is True
    assert best["case"] == ""
    assert not any(g.endswith("格") for g in best["grammar_zh"])


def test_morph_name_detection(morph):
    best = morph.parses("Пушкина")[0]
    assert best["is_name"] is True
    assert best["name_kind"]
    assert best["lemma"].lower() == "пушкин"
    # pymorphy 会给 весь/это 贴 Name 标签，这里已经过滤掉
    assert morph.parses("это")[0]["is_name"] is False
    assert not any("专名" in g for g in morph.parses("это")[0]["grammar_zh"])


def test_morph_pos_is_str(morph):
    best = morph.parses("студенты")[0]
    assert best["pos"] == "NOUN"
    assert best["number"] == "复数"
    assert best["case"] == "主格"


# ---------------------------------------------------------------- analyzer
def test_analyzer_card_core_dict(analyzer):
    card = analyzer.analyze_word("компьютер")
    assert card["is_russian"] is True
    assert card["lemma"] == "компьютер"
    assert card["zh"] == "计算机"
    assert card["gloss_source"] == "core-dict"
    assert card["pos_zh"] == "名词"
    assert ACUTE in card["lemma_accented"]
    assert card["parses"], "应附解析列表供界面展开"


def test_analyzer_inflected_word_restores_lemma(analyzer):
    card = analyzer.analyze_word("книги")
    assert card["lemma"] == "книга"
    assert card["zh"] == "书"
    assert card["grammar_zh"], "应给出中文语法标签"
    assert card["surface"] == "книги"


def test_analyzer_name_lookup_from_corpus(analyzer):
    from yasno_reader import dictionary as _dict_mod
    if _dict_mod._corpus_module() is None:
        pytest.skip("yasno-corpus 语料库未安装（可选依赖：pip install git+https://github.com/Ningqifeng2026/yasno-corpus.git）")
    card = analyzer.analyze_word("Пушкина")
    assert card["lemma"] == "Пушкин"            # 专名保留大写
    assert card["zh"] == "普希金"
    assert card["gloss_source"] == "corpus-names"
    assert card["is_name"] is True
    assert card["lemma_accented"] == "Пу" + ACUTE + "шкин"


def test_analyzer_place_lookup(analyzer):
    card = analyzer.analyze_word("Москве")
    assert card["lemma"] == "Москва"
    assert card["zh"] == "莫斯科"
    assert card["is_name"] is True


def test_analyzer_indeclinable_word(analyzer):
    card = analyzer.analyze_word("кофе")
    assert card["is_indeclinable"] is True
    assert card["zh"] == "咖啡"
    assert not any(g.endswith("格") for g in card["grammar_zh"])


def test_analyzer_unknown_word_has_no_gloss(analyzer):
    card = analyzer.analyze_word("барабашками")
    assert card["lemma"] == "барабашка"
    assert card["zh"] == ""
    assert card["gloss_source"] == ""


def test_analyzer_non_russian(analyzer):
    for w in ("hello", "", "123", "，"):
        card = analyzer.analyze_word(w)
        assert card["is_russian"] is False


def test_analyzer_vse_and_eto_prefer_pronoun(analyzer):
    # 单词调用（网页点词）也要走解析偏好
    vse = analyzer.analyze_word("всё")
    assert vse["lemma"] == "весь"
    assert vse["zh"], "всё 应该有释义"
    eto = analyzer.analyze_word("это")
    assert eto["lemma"] == "это"
    assert eto["zh"] == "这；这是"


def test_analyzer_context_vse_plural(analyzer):
    items = analyzer.analyze_text("Все студенты пришли.")
    words = {it["surface"]: it for it in items}
    assert words["Все"]["lemma"] == "весь"
    assert words["Все"]["grammar_zh"].count("复数") == 1
    # пришли 的首选解析是 прислать 命令式；前面是复数主语时应取 прийти 过去时复数
    assert words["пришли"]["lemma"] == "прийти"


def test_analyzer_context_vsyo_stays_vsyo(analyzer):
    items = analyzer.analyze_text("Всё хорошо.")
    words = {it["surface"]: it for it in items}
    assert words["Всё"]["lemma"] == "весь"
    assert "中性" in words["Всё"]["grammar_zh"]


def test_analyze_text_function_returns_words_only():
    items = analyze_text_fn("Привет, мир!", backend="lexicon")
    assert [it["surface"] for it in items] == ["Привет", "мир"]
    assert all(it["is_word"] for it in items)


def test_analyzer_abbreviation_keeps_caps(analyzer):
    card = analyzer.analyze_word("США")
    assert card["lemma"] == "США"
    assert card["zh"], "США 在译名库里"
    assert card["is_name"] is True


# ---------------------------------------------------------------- dictionary
def test_dictionary_lookup_is_case_insensitive(dictionary):
    assert isinstance(dictionary, Dictionary)
    assert dictionary.lookup("Компьютер")["zh"] == "计算机"
    assert dictionary.lookup("КОМПЬЮТЕР")["lemma"] == "компьютер"
    assert dictionary.lookup("нет-такого-слова") is None


def test_dictionary_search(dictionary):
    hits = dictionary.search("图书")
    assert any(h["lemma"] == "библиотека" for h in hits)


def test_dictionary_stats(dictionary):
    stats = dictionary.stats()
    assert sum(stats.values()) == len(dictionary)
    assert len(dictionary) >= 500


# ---------------------------------------------------------------- reader
def test_split_sentences_basic():
    assert split_sentences("Привет! Как дела? Хорошо.") == ["Привет!", "Как дела?", "Хорошо."]
    assert split_sentences("Одно предложение без точки") == ["Одно предложение без точки"]
    assert split_sentences("") == []


def test_split_sentences_abbreviation_and_quotes():
    sents = split_sentences("Он сказал: «Привет!» Потом ушёл. В г. Москве. И т. д. Всё.")
    assert sents[0] == "Он сказал: «Привет!»"
    assert sents[1] == "Потом ушёл."
    assert "В г. Москве." in sents
    assert len(sents) == 4


def test_parse_text_markdown_chapters():
    doc = parse_text(
        "# Глава 1\n\nПривет, мир! Как дела?\n\nВторой абзац.\n\n## Глава 2\n\nЕщё текст.",
        title="T",
    )
    assert [c.title for c in doc.chapters] == ["Глава 1", "Глава 2"]
    assert doc.chapters[0].paragraphs == ["Привет, мир! Как дела?", "Второй абзац."]
    assert doc.sentences() == ["Привет, мир!", "Как дела?", "Второй абзац.", "Ещё текст."]
    d = doc.to_dict()
    assert d["sentence_count"] == 4
    assert d["chapters"][0]["title"] == "Глава 1"


def test_parse_text_strips_markdown_inline():
    doc = parse_text("**Жирный** текст [ссылка](http://x) и `код`.")
    assert "**" not in doc.sentences()[0]
    assert "http" not in doc.sentences()[0]
    assert "Жирный" in doc.sentences()[0]


def test_extract_html_blocks():
    blocks = extract_html_blocks(
        "<html><head><style>x</style></head><body><h1>Заг</h1>"
        "<script>bad</script><p>Один <b>два</b>.</p><p>Три.</p></body></html>"
    )
    assert blocks == [("title", "Заг"), ("p", "Один два."), ("p", "Три.")]


def test_parse_epub_synthetic():
    doc = parse_epub(_epub_bytes())
    assert doc.title == "Тестовая книга"
    assert doc.source_format == "epub"
    assert [c.title for c in doc.chapters] == ["Глава 1", "第 2 节"]
    assert doc.sentences() == ["Привет, мир!", "Как дела?", "Второй раздел без заголовка."]


def test_parse_epub_errors():
    with pytest.raises(DocumentError):
        parse_epub(b"not a zip")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mimetype", "application/epub+zip")
    with pytest.raises(DocumentError):
        parse_epub(buf.getvalue())


def test_load_document_bytes_dispatch():
    cp = load_document_bytes("Привет!".encode("cp1251"), "a.txt")
    assert cp.sentences() == ["Привет!"]
    assert cp.source_format == "txt"
    html = load_document_bytes(
        "<html><body><h1>Заг</h1><p>Текст.</p></body></html>".encode("utf-8"), "a.html"
    )
    assert html.to_dict()["chapters"][0] == {"title": "Заг", "sentences": ["Текст."]}
    md = load_document_bytes("\ufeff# T\n\nТекст.".encode("utf-8"), "a.md")
    assert md.chapters[0].title == "T"
    # PDF 内容是垃圾 → DocumentError（pypdf 缺失或解析失败都会落到这里）
    with pytest.raises(DocumentError):
        load_document_bytes(b"%PDF-1.4 junk", "a.pdf")


def test_load_document_from_path(tmp_path):
    p = tmp_path / "sample.txt"
    p.write_text("Первое. Второе!", encoding="utf-8")
    doc = load_document(str(p))
    assert doc.sentences() == ["Первое.", "Второе!"]
    assert doc.title == "sample"


# ---------------------------------------------------------------- anki
def test_anki_card_fields(analyzer):
    card = analyzer.analyze_word("красивыми")
    front, back = card_fields(card)
    assert front == card["accented"]
    assert card["lemma_accented"] in back
    assert card["pos_zh"] in back
    assert card["zh"] in back
    assert "<br>" in back


def test_anki_escapes_html_and_alt(analyzer):
    card = analyzer.analyze_word("кофе")
    card["zh"] = "咖啡 <горячий>"
    card["zh_alt"] = "咖啡豆"
    _, back = card_fields(card)
    assert "&lt;горячий&gt;" in back
    assert "也作：咖啡豆" in back


def test_anki_fallback_without_gloss():
    # 只有词形、连原形都没有 → 正面用词形，背面提示未收录
    front, back = card_fields({"accented": "бла"})
    assert front == "бла"
    assert "未收录释义" in back
    # 有原形但没有释义 → 背面给原形，不写"未收录"
    front, back = card_fields({"accented": "бла́", "lemma": "бла", "lemma_accented": "бла́"})
    assert front == "бла́"
    assert "<b>бла́</b>" in back
    assert "未收录释义" not in back


def test_anki_tsv_and_write(analyzer, tmp_path):
    cards = [analyzer.analyze_word("компьютер"), analyzer.analyze_word("книги")]
    tsv = to_anki_tsv(cards)
    lines = tsv.splitlines()
    assert lines[:4] == list(HEADER_LINES)
    assert DECK_NAME == "Yasno Reader"
    assert len(lines) == 4 + 2
    assert lines[4].split("\t")[0] == cards[0]["accented"]
    assert all(len(l.split("\t")) == 2 for l in lines[4:])
    out = tmp_path / "anki.tsv"
    n = write_anki_tsv(cards, str(out))
    assert n == 2
    assert out.read_text(encoding="utf-8") == tsv


# ---------------------------------------------------------------- server
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    app = create_app(Analyzer(backend="lexicon"))
    return TestClient(app)


def test_server_index_and_health(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "<title>Yasno Reader" in r.text
    assert "俄语精读" in r.text
    assert "no-store" in r.headers.get("cache-control", "").lower()
    h = client.get("/api/health").json()
    assert h["ok"] is True
    assert h["dict_size"] >= 500


def test_server_analyze(client):
    r = client.post("/api/analyze", json={"text": "Привет, мир!"})
    assert r.status_code == 200
    body = r.json()
    # items 保留全部 token（含标点/空格），count 是俄语词数
    assert body["count"] == 2
    assert [it["surface"] for it in body["items"]] == ["Привет", ", ", "мир", "!"]
    words = [it for it in body["items"] if it.get("is_word")]
    assert [it["surface"] for it in words] == ["Привет", "мир"]
    assert words[0]["lemma"] == "привет"
    assert all(not it["is_word"] for it in body["items"] if not it.get("is_word"))


def test_server_analyze_validation(client):
    assert client.post("/api/analyze", content=b"not json").status_code == 400
    r = client.post("/api/analyze", json={"text": "а" * 20001})
    assert r.status_code == 413


def test_server_import_text(client):
    r = client.post("/api/import?name=a.txt", content="Первое предложение. Второе!".encode("utf-8"))
    assert r.status_code == 200
    body = r.json()
    assert body["sentence_count"] == 2
    assert body["chapters"][0]["sentences"] == ["Первое предложение.", "Второе!"]


def test_server_import_errors(client):
    assert client.post("/api/import?name=a.txt", content=b"").status_code == 400
    assert client.post("/api/import?name=a.pdf", content=b"%PDF-1.4 junk").status_code == 415


def test_server_export_anki(client, analyzer):
    card = analyzer.analyze_word("компьютер")
    r = client.post("/api/export/anki", json={"cards": [card]})
    assert r.status_code == 200
    assert "yasno_reader_anki.tsv" in r.headers.get("content-disposition", "")
    lines = r.text.splitlines()
    assert lines[:4] == list(HEADER_LINES)
    assert lines[4].startswith(card["accented"] + "\t")
    assert client.post("/api/export/anki", json={"cards": []}).status_code == 400
    assert client.post("/api/export/anki", json={"cards": "oops"}).status_code == 400


def test_server_translate_not_configured(client, monkeypatch):
    monkeypatch.delenv("YASNO_T5_MODEL", raising=False)
    r = client.post("/api/translate", json={"text": "Привет"})
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["reason"]


# ---------------------------------------------------------------- CLI
def test_cli_info(capsys):
    assert cli_main(["info"]) == 0
    out = capsys.readouterr().out
    assert '"morph"' in out
    assert '"dict_size"' in out


def test_cli_analyze_text_and_json(capsys):
    assert cli_main(["analyze", "компьютер", "--backend", "lexicon"]) == 0
    out = capsys.readouterr().out
    assert "компью" in out and "计算机" in out
    assert cli_main(["analyze", "компьютер", "--json", "--backend", "lexicon"]) == 0
    import json

    data = json.loads(capsys.readouterr().out)
    assert isinstance(data, list)
    assert data[0]["lemma"] == "компьютер"
    assert data[0]["zh"] == "计算机"


def test_cli_read(capsys, tmp_path):
    p = tmp_path / "t.txt"
    p.write_text("Привет! Как дела? Хорошо.", encoding="utf-8")
    assert cli_main(["read", str(p), "--limit", "2"]) == 0
    out = capsys.readouterr().out
    assert "Привет!" in out and "Как дела?" in out
    assert "Хорошо" not in out


def test_cli_export_anki(capsys, tmp_path):
    words = tmp_path / "words.txt"
    words.write_text("компьютер\nкниги\nкомпьютер\n", encoding="utf-8")
    out = tmp_path / "out.tsv"
    assert cli_main(["export-anki", str(words), "-o", str(out), "--backend", "lexicon"]) == 0
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[:4] == list(HEADER_LINES)
    assert len(lines) == 4 + 2  # 去重
    assert "компью" in lines[4]
