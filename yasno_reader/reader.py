# -*- coding: utf-8 -*-
"""文档读取：TXT / Markdown / HTML / EPUB / PDF -> 章节 -> 段落 -> 句子。

    load_document("book.epub")            -> Document
    load_document_bytes(data, "a.txt")    -> Document
    split_sentences("Привет! Как дела?")  -> ["Привет!", "Как дела?"]

PDF 需要可选的 pypdf（pip install pypdf），没装时会抛 DocumentError 并提示。
"""

from __future__ import annotations

import io
import os
import posixpath
import re
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import BinaryIO, List, Optional, Tuple
import xml.etree.ElementTree as ET


class DocumentError(Exception):
    """文档无法解析（格式不支持 / 文件损坏 / 缺少可选依赖）。"""


@dataclass
class Chapter:
    title: str
    paragraphs: List[str] = field(default_factory=list)


@dataclass
class Document:
    title: str
    chapters: List[Chapter] = field(default_factory=list)
    source_format: str = "txt"

    def sentences(self) -> List[str]:
        out: List[str] = []
        for ch in self.chapters:
            for para in ch.paragraphs:
                out.extend(split_sentences(para))
        return out

    def to_dict(self) -> dict:
        chapters = []
        total = 0
        for ch in self.chapters:
            sents: List[str] = []
            for para in ch.paragraphs:
                sents.extend(split_sentences(para))
            total += len(sents)
            chapters.append({"title": ch.title, "sentences": sents})
        return {
            "title": self.title,
            "source_format": self.source_format,
            "sentence_count": total,
            "chapters": chapters,
        }


# ---------------------------------------------------------------- 分句

#: 句号前如果是这些缩写就不切（小写比较）
ABBREVIATIONS = {
    "сша", "рф", "ссср", "оон", "мгу", "тасс", "дтп", "вич", "егэ", "гос",
    "им", "ул", "кв", "стр", "гг", "см", "ср", "напр", "др", "пр", "руб",
    "коп", "млн", "млрд", "тыс", "рис", "табл", "обл", "акад", "проф",
    "доц", "св", "т.е", "т.д", "т.п", "т.к", "д-р", "mr", "mrs", "ms", "dr",
    "st", "etc", "e.g", "i.e",
}

_TERMINATORS = ".!?…"
_CLOSERS = "»\"”'))]"
_OPENERS = "«\"„'([—–-"
_WORD_BEFORE_DOT = re.compile(r"[А-Яа-яЁёA-Za-z]+$")


def split_sentences(text: str) -> List[str]:
    """把一段文字切成句子。

    规则：
        * 句末符号（. ! ? …）后，下一个非空白字符是大写字母 / 引号 / 括号 / 破折号 / 结尾才切；
        * 单字母缩写（т. е., г. Москва）和常见缩写（США, т.д., руб.）不切；
        * 连续多个句末符号（?!, …, !!!）当作一个整体。
    """
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    out: List[str] = []
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _TERMINATORS:
            j = i
            while j + 1 < n and (text[j + 1] in _TERMINATORS or text[j + 1] in _CLOSERS):
                j += 1
            k = j + 1
            while k < n and text[k].isspace():
                k += 1
            at_end = k >= n
            if not at_end:
                nxt = text[k]
                # 只有下一个非空白字符是大写字母 / 引号 / 括号 / 破折号才断句
                if not (nxt.isupper() or nxt in _OPENERS or nxt in "«"):
                    i = j + 1
                    continue
            before = text[start:i]
            m = _WORD_BEFORE_DOT.search(before)
            if not at_end and m:
                word = m.group(0)
                low = word.lower()
                if low in ABBREVIATIONS:
                    i = j + 1
                    continue
                # 单字母缩写：г. / т. / д. 等（俄语里很常见）
                if len(word) == 1 and ch == ".":
                    i = j + 1
                    continue
            out.append(text[start:j + 1].strip())
            start = k
            i = k
            continue
        i += 1
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return [s for s in out if s]


# ---------------------------------------------------------------- HTML

class _BlockExtractor(HTMLParser):
    """把 HTML/XHTML 拆成 [(kind, text)]，kind 取 title / p。"""

    BLOCK = {
        "p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "br", "tr",
        "blockquote", "pre", "section", "article", "hr", "td", "th",
    }
    TITLE = {"h1", "h2", "h3"}
    SKIP = {"script", "style", "head", "svg", "title"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: List[Tuple[str, str]] = []
        self._buf: List[str] = []
        self._skip = 0
        self._kind: Optional[str] = None

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        if tag in self.BLOCK:
            self._flush()
            if tag in self.TITLE:
                self._kind = "title"

    def handle_startendtag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag.lower() in ("br", "hr"):
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag in self.BLOCK:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        self._buf.append(data)

    def _flush(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        self._buf = []
        if text:
            self.blocks.append((self._kind or "p", text))
        self._kind = None

    def close(self) -> None:  # noqa: D401
        super().close()
        self._flush()


def extract_html_blocks(html: str) -> List[Tuple[str, str]]:
    parser = _BlockExtractor()
    try:
        parser.feed(html or "")
        parser.close()
    except Exception:  # noqa: BLE001 - 畸形 HTML 尽量读出已经解析的部分
        parser._flush()
    return parser.blocks


def _chapter_from_blocks(blocks: List[Tuple[str, str]], default_title: str) -> Optional[Chapter]:
    title = ""
    paragraphs: List[str] = []
    for kind, text in blocks:
        if kind == "title" and not paragraphs and not title:
            title = text
        else:
            paragraphs.append(text)
    if not paragraphs:
        return None
    return Chapter(title=title or default_title, paragraphs=paragraphs)


# ---------------------------------------------------------------- 纯文本

def _decode_text(data: bytes) -> str:
    if data.startswith(b"\xef\xbb\xbf"):
        return data.decode("utf-8-sig", errors="replace")
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    for enc in ("utf-8", "cp1251", "koi8-r", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")  # pragma: no cover


def parse_text(text: str, title: str = "文本") -> Document:
    """纯文本 / Markdown -> Document。按空行分段；Markdown 的 # 标题当作章节名。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    raw_paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p and p.strip()]
    chapters: List[Chapter] = []
    cur_title = title
    cur_paras: List[str] = []
    for para in raw_paras:
        lines = [ln.rstrip() for ln in para.split("\n")]
        if len(lines) == 1 and re.match(r"^#{1,6}\s+\S", lines[0]):
            if cur_paras:
                chapters.append(Chapter(title=cur_title, paragraphs=cur_paras))
                cur_paras = []
            cur_title = re.sub(r"^#{1,6}\s+", "", lines[0]).strip()
            continue
        # 段内换行合并成空格；去掉 Markdown 的行内记号（**粗体**、`代码`、> 引用）
        merged = " ".join(
            re.sub(r"^>\s?", "", ln) for ln in lines if ln.strip()
        )
        merged = merged.replace("**", "").replace("__", "").replace("`", "")
        merged = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", merged)  # [文字](链接) -> 文字
        merged = re.sub(r"^[-*+]\s+", "", merged)                 # 列表符号
        merged = re.sub(r"\s+", " ", merged).strip()
        if merged:
            # 一行一个短句的纯文本（没有空行）也按句子成段
            cur_paras.append(merged)
    if cur_paras:
        chapters.append(Chapter(title=cur_title, paragraphs=cur_paras))
    if not chapters:
        chapters.append(Chapter(title=title, paragraphs=[]))
    return Document(title=title, chapters=chapters, source_format="txt")


# ---------------------------------------------------------------- EPUB

_XHTML_TYPES = {"application/xhtml+xml", "text/html", "application/xml"}


def parse_epub(data: bytes) -> Document:
    """解析 EPUB 2/3：container.xml -> OPF -> spine 顺序读 XHTML。"""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise DocumentError("EPUB 文件损坏或不是有效的 zip") from exc
    with zf:
        names = set(zf.namelist())
        if "META-INF/container.xml" not in names:
            raise DocumentError("EPUB 缺少 META-INF/container.xml")
        try:
            cont = ET.fromstring(zf.read("META-INF/container.xml"))
        except ET.ParseError as exc:
            raise DocumentError("container.xml 解析失败: %s" % exc) from exc
        rootfile = next((el for el in cont.iter() if el.tag.endswith("rootfile")), None)
        opf_path = rootfile.get("full-path") if rootfile is not None else None
        if not opf_path or opf_path not in names:
            raise DocumentError("EPUB 找不到 OPF 清单文件")
        try:
            opf = ET.fromstring(zf.read(opf_path))
        except ET.ParseError as exc:
            raise DocumentError("OPF 解析失败: %s" % exc) from exc
        dc_title = "{http://purl.org/dc/elements/1.1/}title"
        title = ""
        for el in opf.iter():
            if el.tag == dc_title and (el.text or "").strip():
                title = el.text.strip()
                break
        manifest: dict = {}
        spine: List[str] = []
        for el in opf.iter():
            tag = el.tag.split("}")[-1]
            if tag == "item":
                manifest[el.get("id") or ""] = (el.get("href") or "", el.get("media-type") or "")
            elif tag == "itemref":
                spine.append(el.get("idref") or "")
        opf_dir = posixpath.dirname(opf_path)
        candidates: List[Tuple[str, str]] = []
        for idref in spine:
            if idref in manifest:
                candidates.append(manifest[idref])
        if not candidates:
            candidates = [v for v in manifest.values() if v[1] in _XHTML_TYPES]
        chapters: List[Chapter] = []
        for href, mtype in candidates:
            if mtype and mtype not in _XHTML_TYPES:
                continue
            full = posixpath.normpath(posixpath.join(opf_dir, urllib.parse.unquote(href)))
            if full not in names:
                continue
            html = zf.read(full).decode("utf-8", errors="replace")
            blocks = extract_html_blocks(html)
            chapter = _chapter_from_blocks(blocks, "第 %d 节" % (len(chapters) + 1))
            if chapter is not None:
                chapters.append(chapter)
    if not chapters:
        raise DocumentError("EPUB 里没有找到可读的正文")
    return Document(title=title or "未命名 EPUB", chapters=chapters, source_format="epub")


# ---------------------------------------------------------------- PDF

def parse_pdf(data: bytes, title: str = "PDF") -> Document:
    try:
        from pypdf import PdfReader  # type: ignore
    except ImportError as exc:
        raise DocumentError("读取 PDF 需要可选依赖 pypdf：pip install pypdf") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        raise DocumentError("PDF 解析失败: %s" % exc) from exc
    texts: List[str] = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001 - 单页失败不影响整本
            continue
    text = "\n\n".join(t.strip() for t in texts if t.strip())
    doc = parse_text(text, title=title)
    doc.source_format = "pdf"
    return doc


# ---------------------------------------------------------------- 入口

def load_document_bytes(data: bytes, filename: str = "document.txt") -> Document:
    ext = os.path.splitext(filename or "")[1].lower()
    base = os.path.splitext(os.path.basename(filename or "document"))[0] or "document"
    if ext == ".epub":
        return parse_epub(data)
    if ext in (".html", ".htm", ".xhtml"):
        blocks = extract_html_blocks(_decode_text(data))
        chapter = _chapter_from_blocks(blocks, base)
        chapters = [chapter] if chapter else []
        return Document(title=base, chapters=chapters, source_format="html")
    if ext == ".pdf":
        return parse_pdf(data, title=base)
    # txt / md / 未知扩展名都按文本处理
    if not data and ext not in (".txt", ".md", ".markdown"):
        raise DocumentError("文件是空的")
    return parse_text(_decode_text(data), title=base)


def load_document(path: str) -> Document:
    if not os.path.exists(path):
        raise DocumentError("文件不存在: %s" % path)
    with open(path, "rb") as fh:
        data = fh.read()
    return load_document_bytes(data, path)
