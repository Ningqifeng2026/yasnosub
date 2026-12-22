# -*- coding: utf-8 -*-
"""生词导出：Anki 可直接导入的 TSV。

Anki 导入步骤：文件 -> 导入 -> 选 .tsv 文件，Anki 会读取文件头的
#separator / #html / #notetype / #deck 指令，字段按「正面 / 背面」两列对应。

卡片字段：
    正面  <accented>                 （如 краси́выми）
    背面  <b>lemma</b> · 词性<br>中文释义<br>例句（俄 + 中）
"""

from __future__ import annotations

from typing import Dict, Iterable, List

DECK_NAME = "Yasno Reader"
HEADER_LINES = (
    "#separator:Tab",
    "#html:true",
    "#notetype:Basic",
    "#deck:" + DECK_NAME,
)


def html_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def card_fields(card: Dict[str, str]) -> tuple:
    """把一张生词卡（analyzer.analyze_word 的结果或手写 dict）变成 (正面, 背面)。"""
    accented = (card.get("accented") or card.get("word") or card.get("surface") or "").strip()
    lemma = (card.get("lemma") or "").strip()
    lemma_accented = (card.get("lemma_accented") or "").strip()
    pos_zh = (card.get("pos_zh") or "").strip()
    zh = (card.get("zh") or "").strip()
    zh_alt = (card.get("zh_alt") or "").strip()
    example = (card.get("example") or "").strip()
    example_zh = (card.get("example_zh") or "").strip()
    examples = card.get("examples") or []
    if not example and examples:
        example = str(examples[0].get("ru", ""))
        example_zh = str(examples[0].get("zh", ""))

    front = html_escape(accented or lemma or "—")

    back_lines: List[str] = []
    head = ""
    if lemma:
        shown = lemma_accented or lemma
        head = "<b>%s</b>" % html_escape(shown)
    if pos_zh:
        head = (head + " · " + html_escape(pos_zh)) if head else html_escape(pos_zh)
    if head:
        back_lines.append(head)
    if zh:
        meaning = html_escape(zh)
        if zh_alt:
            meaning += " （也作：%s）" % html_escape(zh_alt)
        back_lines.append(meaning)
    if example:
        ex = html_escape(example)
        if example_zh:
            ex += "<br><span style=\"color:#666\">%s</span>" % html_escape(example_zh)
        back_lines.append("<br>" + ex)
    back = "<br>".join(back_lines) if back_lines else "<i>未收录释义</i>"
    return front, back


def _clean_field(text: str) -> str:
    return (text or "").replace("\t", " ").replace("\r", " ").replace("\n", "<br>").strip()


def to_anki_tsv(cards: Iterable[Dict[str, str]]) -> str:
    """生成 Anki 导入用的 TSV 文本（含 # 指令头）。"""
    lines: List[str] = list(HEADER_LINES)
    for card in cards:
        front, back = card_fields(card)
        lines.append("%s\t%s" % (_clean_field(front), _clean_field(back)))
    return "\n".join(lines) + "\n"


def write_anki_tsv(cards: Iterable[Dict[str, str]], path: str) -> int:
    text = to_anki_tsv(cards)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return sum(1 for line in text.splitlines() if line and not line.startswith("#"))
