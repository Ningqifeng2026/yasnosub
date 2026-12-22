# -*- coding: utf-8 -*-
"""把 TSV 打成可发布的分发文件（JSONL / SQLite / 清单）。

用法::

    python -m corpus.build                 # 输出到 corpus/dist/
    python -m corpus.build --out D:\\tmp\\ruzh
    python -m corpus.build --with-sources  # 顺带打包 corpus/sources/*.tsv

输出：
    dist/ru-zh-corpus-v1.jsonl    所有专名/术语/外来词/种子句，一行一条，带 kind 字段
    dist/benchmark-v1.jsonl       评测集
    dist/ru-zh-corpus-v1.sqlite   同样内容的 SQLite 库（方便离线查询）
    dist/manifest.json            条数、sha256、许可证、生成时间

先跑 `python -m corpus.validate`，校验不过不会产出。
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import sqlite3
import sys
from typing import Dict, Iterable, List, Optional

from . import schema
from .loaders import DATA_DIR, read_tsv
from .validate import validate

CORPUS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(CORPUS_DIR, "dist")
SOURCES_DIR = os.path.join(CORPUS_DIR, "sources")
SOURCE_COLUMNS = ("id", "ru", "zh", "license", "source")

KIND_ORDER = ("names", "terms", "loanwords", "sentences")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _records(kind: str, rows: Iterable[Dict[str, str]]) -> Iterable[Dict[str, str]]:
    for row in rows:
        rec = {"kind": kind}
        rec.update(row)
        yield rec


def read_sources(sources_dir: str = SOURCES_DIR) -> List[Dict[str, str]]:
    """读取 sources/*.tsv（外部来源的平行句，例如 Tatoeba）。

    每个文件的表头固定为 id / ru / zh / license / source。
    文件不存在就直接跳过 —— 没有外部来源也能正常打包。
    """
    out: List[Dict[str, str]] = []
    if not os.path.isdir(sources_dir):
        return out
    for name in sorted(os.listdir(sources_dir)):
        if not name.endswith(".tsv"):
            continue
        path = os.path.join(sources_dir, name)
        try:
            rows = read_tsv(path, SOURCE_COLUMNS)
        except ValueError as exc:
            print("跳过 %s: %s" % (name, exc), file=sys.stderr)
            continue
        for row in rows:
            if row.get("license") not in schema.LICENSES:
                print("跳过 %s 中 license=%r 的行 (%s)" % (name, row.get("license"), row.get("id")),
                      file=sys.stderr)
                continue
            out.append(dict(row))
    return out


def write_sqlite(path: str, tables: Dict[str, List[Dict[str, str]]]) -> None:
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    try:
        for kind, rows in tables.items():
            if not rows:
                continue
            cols = list(rows[0].keys())
            cols_sql = ", ".join('"%s" TEXT' % c for c in cols)
            conn.execute('CREATE TABLE "%s" (%s)' % (kind, cols_sql))
            conn.executemany(
                'INSERT INTO "%s" VALUES (%s)' % (kind, ", ".join("?" for _ in cols)),
                [[r.get(c, "") for c in cols] for r in rows],
            )
        conn.commit()
    finally:
        conn.close()


def build(out_dir: Optional[str] = None, with_sources: bool = False,
          data_dir: Optional[str] = None) -> Dict[str, object]:
    data_dir = data_dir or DATA_DIR
    rep = validate(data_dir)
    if not rep.ok:
        raise ValueError("语料校验未通过，共 %d 个错误；请先运行 python -m corpus.validate"
                         % len(rep.errors))
    out_dir = out_dir or DEFAULT_OUT
    os.makedirs(out_dir, exist_ok=True)

    tables: Dict[str, List[Dict[str, str]]] = {}
    for kind, spec in schema.TABLES.items():
        tables[kind] = read_tsv(os.path.join(data_dir, spec["file"]), spec["columns"])

    files: Dict[str, Dict[str, object]] = {}

    # 1) 主语料 JSONL
    main_path = os.path.join(out_dir, "ru-zh-corpus-v1.jsonl")
    n_main = 0
    with open(main_path, "w", encoding="utf-8", newline="\n") as fh:
        for kind in KIND_ORDER:
            for rec in _records(kind, tables[kind]):
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_main += 1
        if with_sources:
            for row in read_sources(os.path.join(CORPUS_DIR, "sources")):
                rec = {"kind": "external"}
                rec.update(row)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_main += 1
    files[os.path.basename(main_path)] = {"records": n_main, "sha256": sha256_file(main_path)}

    # 2) 评测集 JSONL
    bench_path = os.path.join(out_dir, "benchmark-v1.jsonl")
    with open(bench_path, "w", encoding="utf-8", newline="\n") as fh:
        for row in tables["eval"]:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    files[os.path.basename(bench_path)] = {
        "records": len(tables["eval"]),
        "sha256": sha256_file(bench_path),
    }

    # 3) SQLite
    db_path = os.path.join(out_dir, "ru-zh-corpus-v1.sqlite")
    sqlite_tables = {kind: tables[kind] for kind in KIND_ORDER}
    sqlite_tables["eval"] = tables["eval"]
    if with_sources:
        src = read_sources(os.path.join(CORPUS_DIR, "sources"))
        if src:
            sqlite_tables["external"] = src
    write_sqlite(db_path, sqlite_tables)
    files[os.path.basename(db_path)] = {"sha256": sha256_file(db_path)}

    # 4) 清单
    manifest: Dict[str, object] = {
        "corpus": schema.CORPUS_NAME,
        "version": schema.VERSION,
        "url": schema.CORPUS_URL,
        "license": schema.DATA_LICENSE,
        "license_url": schema.DATA_LICENSE_URL,
        "attribution": "© 2026 大连逍遥游咨询服务有限公司 (Yasno project) and contributors",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "counts": {kind: len(tables[kind]) for kind in schema.TABLES},
        "files": files,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="构建 ru-zh 语料分发文件")
    ap.add_argument("--out", default=None, help="输出目录，默认 corpus/dist")
    ap.add_argument("--with-sources", action="store_true", help="把 sources/*.tsv 一起打包")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)
    try:
        manifest = build(args.out, args.with_sources, args.data_dir)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
