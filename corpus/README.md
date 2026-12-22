# Yasno ru-zh corpus · 俄汉开放语料库

> 俄汉方向一直缺一套**能直接拿来用**的公共基础资产：规范的人名地名译名、术语对照、变格外来词表、可复现的翻译评测集。
> 这个目录把它们放到一起，纯文本 TSV，机器可读、可校验、可打包，任何人（包括 Yasno 自己）都能直接消费。

| 表 | 文件 | 条数 | 内容 |
|---|---|---|---|
| 专名 | [`data/names.tsv`](data/names.tsv) | 473 | 俄语人名/名字/地名/机构名 → 中文规范译名（含 `海参崴` 等传统名） |
| 术语 | [`data/terms.tsv`](data/terms.tsv) | 183 | IT / 商务 / 法律 / 语言学习 / 新闻 等领域俄中术语 |
| 外来词 | [`data/loanwords.tsv`](data/loanwords.tsv) | 82 | 不变格名词、缩写词的性与译法；可变化外来词的变格提示 |
| 平行句 | [`data/sentences.tsv`](data/sentences.tsv) | 65 | 俄汉句子对种子集（A1–B1，多领域，原创） |
| 评测集 | [`data/eval_benchmark_v1.tsv`](data/eval_benchmark_v1.tsv) | 32 | 带能力标签的翻译评测集 v1（专名/数词/否定/格/语序/成语…） |

所有数据以 **CC-BY-4.0** 发布（全文见 [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt)），
代码沿用仓库的 GPL-3.0。使用时请保留署名：

```
Yasno ru-zh corpus (https://github.com/Ningqifeng2026/yasnosub/tree/main/corpus)
© 2026 大连逍遥游咨询服务有限公司 (Yasno project) and contributors — CC-BY-4.0
```

外部来源（如 Tatoeba，CC-BY-2.0-FR）的句子**不**混进上面的 CC-BY-4.0 文件，
而是单独放在 `sources/`（已 gitignore，需自行下载），每行都带 `license` 和 `source`（署名）。

---

## 快速上手

```python
from corpus import get_corpus

c = get_corpus()
c.lookup_name("Пушкина")          # None（是变格形式，需要先词形还原；见下）
c.lookup_name("Пушкин")["zh"]     # '普希金'
c.lookup_term("сервер")["zh"]     # '服务器'
c.lookup("метро")                 # ('loanword', {...})
c.lookup_zh("莫斯科")             # [('name', {...}), ...]
c.search("海参崴")                # [('name', {'ru': 'Владивосток', 'alt': '海参崴', ...})]
c.stats()                         # {'names': 473, 'terms': 183, ...}
```

命令行（都在**仓库根目录**执行）：

```bash
# 1) 校验：表头、列数、主键、枚举值、俄文/汉字、重复行
python -m corpus.validate
python -m corpus.validate --strict        # warning 也算失败（CI 用）
python -m corpus.validate --json

# 2) 打包分发文件 -> corpus/dist/
python -m corpus.build
python -m corpus.build --with-sources     # 把 sources/*.tsv 一起打进去

# 3) 评测一套俄→中译文（字符级 BLEU + chrF，见下文）
python -m corpus.evaluate --hyp hyp.jsonl --out report.json

# 4) 拉 Tatoeba 俄汉句子对 -> corpus/sources/tatoeba_ru_zh.tsv（带重试，网络不稳也能跑）
python corpus/tools/fetch_tatoeba.py --limit 2000

# 5) 测试
python -m pytest corpus/tests -q
```

`corpus.build` 的输出（全部在 `corpus/dist/`，已 gitignore）：

| 文件 | 说明 |
|---|---|
| `ru-zh-corpus-v1.jsonl` | 专名/术语/外来词/种子句合并，一行一条，带 `kind` 字段 |
| `benchmark-v1.jsonl` | 评测集 |
| `ru-zh-corpus-v1.sqlite` | 同样内容的 SQLite，方便离线查询（表名：names / terms / loanwords / sentences / eval） |
| `manifest.json` | 条数、每个文件的 sha256、许可证、生成时间 |

---

## 字段说明

TSV 约定：UTF-8（允许 BOM）、LF 换行、第一行表头、**不做引号转义**（字段里不能有制表符/换行），`#` 开头的行是注释，空行跳过。
列顺序即表头顺序，`corpus validate` 会严格检查。`alt` 列的多译名用 `|` 分隔。

### names.tsv — 专名

| 列 | 取值 | 说明 |
|---|---|---|
| `ru` | 西里尔字母 | 主键。姓氏用主格阳性形式（`Пушкин` 而不是 `Пушкина`） |
| `zh` | 汉字 | 推荐中文译名 |
| `alt` | 汉字，`|` 分隔 | 备选译名/传统名（如 `海参崴`） |
| `type` | `person` / `given_m` / `given_f` / `place` / `org` / `other` | 人物姓氏 / 男性名字 / 女性名字 / 地名 / 机构 / 其他 |
| `gender` | `m` / `f` / `mf` / 空 | 人名性别；地名、机构为空 |
| `note` | 文本 | 备注（歧义、传统名来源、职业等） |
| `source` | 文本 | 目前都是 `manual`（人工整理） |
| `status` | `verified` / `review` | `review` 表示译名还不够确定，欢迎提 PR 复核 |

### terms.tsv — 术语

| 列 | 取值 | 说明 |
|---|---|---|
| `ru` | 西里尔字母 | 主键 |
| `zh` | 汉字 | 中文术语 |
| `alt` | 文本 | 其他常见译法 |
| `domain` | `tech` / `business` / `language` / `legal` / `travel` / `health` / `science` / `education` / `news` / `general` | 领域 |
| `note` | 文本 | 多义提示，例如 `слово` 兼「单词/话」 |
| `source` / `status` | 同上 | |

### loanwords.tsv — 外来词与不变格词

| 列 | 取值 | 说明 |
|---|---|---|
| `ru` | 西里尔字母 | 主键，原文形式 |
| `gender` | `m` / `f` / `mf` / `n` / `pl` / 空 | 语法性（`n` 中性，`pl` 只有复数） |
| `declension` | `indecl` / `decl` | `indecl` 不变格（метро, кофе, ООН…）；`decl` 正常变格（файл, сайт, здание…） |
| `zh` | 汉字 | 中文译名 |
| `example` | 俄语句子 | 带该词的例句 |
| `note` | 文本 | 性/格的用法说明（如 `кофе` 规范为阳性、口语中性） |
| `source` | 文本 | |

### sentences.tsv — 平行句种子集

| 列 | 取值 | 说明 |
|---|---|---|
| `id` | `sn-0001` | 主键，`sn-` 前缀 |
| `ru` / `zh` | 句子 | 俄语原文 / 中文译文 |
| `domain` | 同术语表 + `literature` / `daily` | 领域 |
| `level` | `A1` `A2` `B1` `B2` `C1` `C2` | 俄语难度（参照 CEFR 粗略标注） |
| `license` | `CC-BY-4.0` | 本表默认 CC-BY-4.0；字段必须写，方便将来并入外来来源 |
| `source` | `yasno-original` | 项目原创 |

### eval_benchmark_v1.tsv — 翻译评测集

| 列 | 取值 | 说明 |
|---|---|---|
| `id` | `ev-0001` | 主键 |
| `ru` / `zh` | 句子 | 源句 / 参考译文 |
| `tags` | `|` 分隔 | 考点标签：`name` `place` `term` `numeral` `negation` `case` `aspect` `word_order` `idiom` `colloquial` `long` `short` `punct` `polysemy` `preposition` `particle` |
| `license` / `source` | | 同种子句 |

---

## 评测：`corpus.evaluate`

中文没有空格，词级 BLEU 会被分词器绑架，所以这里提供**字符级 BLEU**（1–4 gram，标准 brevity penalty）和 **chrF**（n=1..6，β=2，语料级 P/R 累加后再算 F）。
评测前统一做 NFKC + 小写 + 去标点空白。

输入译文两种格式：

```jsonl
{"id": "ev-0001", "text": "昨天晚上我和朋友们去看电影了。"}
```

或者纯文本 `hyp.txt`：一行一条，顺序与评测集一致（行数不够的句子按空译文计分）。

```bash
python -m corpus.evaluate --hyp hyp.jsonl                    # 跑完整评测集
python -m corpus.evaluate --hyp hyp.jsonl --tag place        # 只看带 place 标签的句子
python -m corpus.evaluate --hyp hyp.txt --out report.json    # 完整报告（含逐句分数与按标签汇总）
```

输出示例（下面是参考译文自己评自己的上限，不是任何模型的成绩）：

```json
{
  "n": 32,
  "missing": [],
  "bleu_char": 100.0,
  "chrf_char": 100.0,
  "avg_sentence_chrf": 100.0,
  "exact_match": 32,
  "exact_match_pct": 100.0,
  "by_tag": {"name": {"n": 1, "avg_chrf": 100.0, "exact_pct": 100.0}, "...": {}}
}
```

> 当前评测集只有 32 句，**足以做方向性对比，不足以宣称 SOTA**。扩充方向：每类标签 ≥ 30 句、加入长句与文档级段落、公开各模型的报告。

---

## Tatoeba 句子对

```bash
python corpus/tools/fetch_tatoeba.py --limit 2000
# -> corpus/sources/tatoeba_ru_zh.tsv  (id / ru / zh / license / source)
```

- 数据来自 Tatoeba API v0 的 `from=rus&to=cmn` 搜索（每页 10 条），带超时、指数退避重试、翻页间隔。
- 漏掉的、过短的、非俄语/非中文的、重复的都会被过滤；署名写到 `source` 列。
- 许可证 **CC-BY-2.0-FR**；`sources/` 在 `.gitignore` 里，不会随仓库分发。
- 想合并进主语料：`python -m corpus.build --with-sources`，外部句会以 `kind: "external"` 写入 JSONL、以表 `external` 写入 SQLite。
- 已知局限：`cmn` 会混入繁体译文；搜索按相关度排序，前 N 页不是随机抽样；API 分页上限约 1000 句（`paging.Sentences.count`）。

---

## 目录结构

```
corpus/
├── README.md
├── LICENSE-CC-BY-4.0.txt     CC-BY-4.0 全文（数据许可证）
├── schema.py                 表结构、枚举值
├── loaders.py                读 TSV、查词（lookup_name / lookup_term / lookup_zh / search）
├── validate.py               校验（python -m corpus.validate）
├── build.py                  打包（python -m corpus.build）
├── evaluate.py               评测（python -m corpus.evaluate）
├── tools/fetch_tatoeba.py    下载 Tatoeba
├── data/                     数据（进仓库）
├── sources/                  外部来源（gitignore）
├── dist/                     构建产物（gitignore）
└── tests/test_corpus.py      24 个 pytest 用例
```

## 怎么参与

1. 改 `data/*.tsv`（新增行保持列数一致），或新增 `sources/*.tsv`。
2. `python -m corpus.validate --strict` 和 `python -m pytest corpus/tests -q` 必须全过。
3. 新增/修改译名请写清 `source`、`status`；不确定的标 `review` 并在 `note` 里说明。
4. 提交 PR，标题写 `corpus: ...`。

## 已知限制与待办

- 专名以俄罗斯/苏联/独联体为主，其他俄语区（中亚、高加索）覆盖有限；部分 `review` 条目的译名还需要对照新华社译名室规范复核。
- 术语表偏 IT/商务/语言学习，医学、法律细分、工程领域还很少。
- 评测集规模小，没有人工多参考译文；指标只衡量字面相似度，不衡量事实性与流畅度。
- 平行句目前是原创种子句（65 句），大规模语料需要结合 Tatoeba / OPUS 等外部来源并按各自许可证标注。
- `eval_benchmark_v1.tsv` 目前没有「参考译文 2」，后续可加 `zh2` 列或改为 JSONL 多参考。

## 许可

- 数据（`data/*.tsv`、`sources/*.tsv`）：[CC-BY-4.0](LICENSE-CC-BY-4.0.txt)，署名见文首。
- 代码（`*.py`、`tools/`、`tests/`）：GPL-3.0，见仓库根目录 [`LICENSE`](../LICENSE)。
