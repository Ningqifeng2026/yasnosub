# -*- coding: utf-8 -*-
"""下载 Tatoeba 俄汉句子对（CC-BY-2.0-FR），清洗后写入 corpus/sources/tatoeba_ru_zh.tsv。

用法::

    python corpus/tools/fetch_tatoeba.py                # 最多 2000 对
    python corpus/tools/fetch_tatoeba.py --limit 500
    python corpus/tools/fetch_tatoeba.py --limit 100 --out D:\\tmp\\tat.tsv

来源：
    Tatoeba API v0：https://tatoeba.org/en/api_v0/search?from=rus&to=cmn&trans_filter=limit&page=N
    每页 10 条俄语句子及其中文译文（cmn，含简繁）。

网络不稳时的策略：
    * 请求超时 --timeout（默认 30s），失败最多重试 --retries 次（指数退避）
    * 页与页之间 --delay 秒，避免被限流
    * 中途失败会把已经拿到的句子写盘（--out），退出码 0 并提示已获取多少；
      一条都没拿到才返回 1。

许可证：Tatoeba 句子默认 CC-BY-2.0-FR，署名写在 source 列（tatoeba.org / 用户名）。
分发时必须保留署名与本说明。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

CORPUS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(CORPUS_DIR)
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)
from corpus import schema  # noqa: E402

DEFAULT_URL = "https://tatoeba.org/en/api_v0/search"
DEFAULT_OUT = os.path.join(CORPUS_DIR, "sources", "tatoeba_ru_zh.tsv")
SOURCE_LICENSE = "CC-BY-2.0-FR"
SOURCE_COLUMNS = ("id", "ru", "zh", "license", "source")

CYRILLIC_RE = re.compile(r"[\u0400-\u04FF]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
SPACES_RE = re.compile(r"\s+")
BAD_CHARS_RE = re.compile(r"[\t\r\n]")


def clean(text: str) -> str:
    return SPACES_RE.sub(" ", BAD_CHARS_RE.sub(" ", text or "")).strip()


def _flatten_translations(items: Iterable[object]) -> Iterator[Dict[str, object]]:
    """API 的 translations 是嵌套列表，逐层展开成译文对象。"""
    for it in items:
        if isinstance(it, list):
            yield from _flatten_translations(it)
        elif isinstance(it, dict):
            yield it


def extract_pairs(payload: Dict[str, object]) -> List[Tuple[str, str, str]]:
    """从 API 一页的 JSON 里抽出 (俄语, 中文, 署名)。"""
    out: List[Tuple[str, str, str]] = []
    for res in payload.get("results", []) or []:
        if not isinstance(res, dict):
            continue
        ru = clean(str(res.get("text", "")))
        if not ru:
            continue
        user = res.get("user") or {}
        ru_user = user.get("username") if isinstance(user, dict) else None
        for tr in _flatten_translations(res.get("translations") or []):
            if tr.get("lang") != "cmn":
                continue
            zh = clean(str(tr.get("text", "")))
            if not zh:
                continue
            tuser = tr.get("user") or {}
            zh_user = tuser.get("username") if isinstance(tuser, dict) else None
            attr = "tatoeba.org"
            if ru_user:
                attr += " ru:%s" % ru_user
            if zh_user:
                attr += " zh:%s" % zh_user
            out.append((ru, zh, attr))
    return out


def filter_pairs(
    pairs: Iterable[Tuple[str, str, str]], limit: int = 2000
) -> List[Tuple[str, str, str]]:
    """过滤 + 去重 + 截断。"""
    seen = set()
    out: List[Tuple[str, str, str]] = []
    for ru, zh, attr in pairs:
        if not CYRILLIC_RE.search(ru) or not CJK_RE.search(zh):
            continue
        if len(ru) < 3 or len(zh) < 1 or len(ru) > 300 or len(zh) > 200:
            continue
        key = (ru.casefold(), zh)
        if key in seen:
            continue
        seen.add(key)
        out.append((ru, zh, attr))
        if len(out) >= limit:
            break
    return out


def fetch_page(
    url: str, page: int, timeout: int = 30, retries: int = 3
) -> Optional[Dict[str, object]]:
    """取一页；重试用尽返回 None（由调用方决定是否继续/退出）。"""
    params = urllib.parse.urlencode(
        {"from": "rus", "to": "cmn", "trans_filter": "limit", "page": page}
    )
    full = "%s?%s" % (url, params)
    headers = {
        "User-Agent": "yasno-ruzh-corpus/1.0 (+https://github.com/Ningqifeng2026/yasnosub)",
        "Accept": "application/json",
    }
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(full, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            if attempt < retries:
                wait = 2 ** attempt
                print("第 %d 页失败(%d/%d): %s，%ds 后重试" % (page, attempt, retries, exc, wait),
                      file=sys.stderr)
                time.sleep(wait)
            else:
                print("第 %d 页重试用尽: %s" % (page, exc), file=sys.stderr)
    return None


def write_tsv(path: str, pairs: Iterable[Tuple[str, str, str]], prefix: str = "tat") -> int:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    n = 0
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\t".join(SOURCE_COLUMNS) + "\n")
        for i, (ru, zh, attr) in enumerate(pairs, start=1):
            fh.write("\t".join(("%s-%05d" % (prefix, i), ru, zh, SOURCE_LICENSE, attr)) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def collect(
    url: str,
    limit: int,
    timeout: int,
    retries: int,
    delay: float,
    max_pages: int = 0,
    log=None,
) -> List[Tuple[str, str, str]]:
    """按页抓取直到达到 limit 或没有下一页。"""
    collected: List[Tuple[str, str, str]] = []
    page = 1
    while len(collected) < limit:
        if max_pages and page > max_pages:
            break
        payload = fetch_page(url, page, timeout=timeout, retries=retries)
        if payload is None:
            break
        pairs = extract_pairs(payload)
        if not pairs:
            break
        collected.extend(pairs)
        if log:
            log("page %d: +%d, total %d" % (page, len(pairs), len(collected)))
        paging = payload.get("paging") or {}
        sents = paging.get("Sentences") if isinstance(paging, dict) else None
        page_count = sents.get("pageCount") if isinstance(sents, dict) else None
        if isinstance(page_count, int) and page >= page_count:
            break
        page += 1
        if delay > 0:
            time.sleep(delay)
    return filter_pairs(collected, limit)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="下载并清洗 Tatoeba 俄汉句子对")
    ap.add_argument("--url", default=DEFAULT_URL, help="Tatoeba API 搜索地址")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=2000)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.6, help="翻页间隔（秒）")
    ap.add_argument("--max-pages", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        pairs = collect(
            args.url, args.limit, args.timeout, args.retries, args.delay,
            args.max_pages, log=lambda m: print(m, file=sys.stderr),
        )
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130
    if not pairs:
        print("没有获取到任何句子（检查网络或稍后重试）", file=sys.stderr)
        return 1
    n = write_tsv(args.out, pairs)
    print("写入 %d 对 -> %s" % (n, args.out))
    print("许可证: %s（署名已写入 source 列，分发时必须保留）" % SOURCE_LICENSE)
    if schema.DATA_LICENSE not in schema.LICENSES:  # 防御性断言，正常不会触发
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
