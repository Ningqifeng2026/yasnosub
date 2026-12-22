# Yasno Reader（Ясно Reader）· 俄语精读阅读器

> 把俄语文章、EPUB、PDF、TXT 丢进来，**点任何一个词**，立刻看到它的
> **原形（变格还原）+ 重音 + 中文释义 + 语法格**，顺手把生词一键导进 Anki。
>
> 与 Yasno 字幕主程序同一理念：**本地、离线、不上传文本**。它是仓库里的独立子包，
> 不影响字幕主程序；专名规范译名来自独立姊妹项目
> [**yasno-corpus**](https://github.com/Ningqifeng2026/yasno-corpus)（可选依赖，未安装时自动降级）。
>
> **Yasno 家族**：听（[Yasno / yasnosub](https://github.com/Ningqifeng2026/yasnosub)）· 读（**Yasno Reader**，本包）·
> 查（[yasno-corpus](https://github.com/Ningqifeng2026/yasno-corpus)）· 练（[yasno-drill](https://github.com/Ningqifeng2026/yasno-drill)）。

| | |
|---|---|
| 解决问题 | 读俄语原文时，每个词都要查"这个词是哪个词变的、重音在哪、什么意思" |
| 形态还原 | [pymorphy3](https://github.com/no-plagiarism/pymorphy3)（OpenCorpora 词典，俄语词形变化）|
| 重音 | 内置词形重音表 + 词典迁移 + 可选 [ruaccent](https://github.com/Neech Sainio/ruaccent)（不装也能用，见下文"重音来源"）|
| 中文释义 | 核心词典 578 词（`data/dict_core.tsv`）+ `yasno-corpus` 专名/地名/机构规范译名 734 条（可选）|
| 文档格式 | EPUB / TXT / Markdown / HTML / 纯文本型 PDF |
| 导出 | Anki 制表符 TSV（`#separator:Tab` 头，可直接"文件 → 导入"）|
| 界面 | 本地网页（FastAPI，单文件前端，无外部 CDN 资源），三栏：生词本 / 阅读 / 释义卡 |

---

## 安装

需要 Python 3.10+（开发环境 3.12）。在仓库根目录执行：

```bash
# 必需（约 60 MB）
pip install pymorphy3 pymorphy3-dicts-ru fastapi uvicorn

# 可选 1：自动重音（不装就只用内置重音表，约 150 MB，不需要显卡）
pip install ruaccent torch

# 可选 2：读 PDF（不装时读 .pdf 会给出安装提示）
pip install pypdf

# 可选 3：整句中文翻译（默认关闭；见下文"整句翻译"）
pip install torch transformers sentencepiece
```

一键版：`pip install -r requirements-reader.txt`。

> 测试还需要 `pytest` 和 `httpx`（FastAPI TestClient 用）。

---

## 快速开始

### 1. 网页版（推荐）

```bash
python -m yasno_reader serve            # 默认 http://127.0.0.1:8765
python -m yasno_reader serve --port 9000 --host 0.0.0.0
```

浏览器打开后：

1. **左侧**上传文件（`.epub / .txt / .md / .html / .pdf`）或直接粘贴一段俄语；
2. **中间**按句显示，俄语单词可点击；
3. **右侧**释义卡：重音词形、原形、词性/格/数/性（中文标签）、中文释义、例句、其它解析；
4. 点「**加入生词本**」把词收进左侧列表（存在浏览器 `localStorage`，键名 `yasno_reader_words_v1`）；
5. 点「**导出 Anki**」下载 `yasno_reader_anki.tsv`；Anki 里「文件 → 导入」：
   - 分隔符选 **Tab**，勾选「允许 HTML」
   - 字段映射：第 1 列 → 正面，第 2 列 → 背面
   - 牌组名：`Yasno Reader`（TSV 文件头已写好 `#deck:Yasno Reader`）
6. 「🔊」按钮用浏览器自带的 `speechSynthesis`（ru-RU）朗读词形（自动去掉重音符号）。

### 2. 命令行

```bash
# 环境与词典概况
python -m yasno_reader info

# 分析一段文字（每个词的：重音词形、原形、词性/格、中文释义）
python -m yasno_reader analyze "Все студенты красивыми голосами читали книги в библиотеке."
python -m yasno_reader analyze "Пушкин" --json        # 机器可读
python -m yasno_reader analyze "Пушкин" --backend lexicon   # 强制不用 ruaccent（快、可复现）

# 预览文档切章/切句
python -m yasno_reader read book.epub --limit 20

# 从单词表（每行一个词，任意大小写）生成 Anki TSV
python -m yasno_reader export-anki words.txt -o anki.tsv
```

`analyze` 不传文本时从标准输入读。

### 3. 作为 Python 库

```python
from yasno_reader import Analyzer, load_document_bytes

a = Analyzer()                                   # backend="auto"：有 ruaccent 就用
card = a.analyze_word("красивыми")
card["accented"]        # 'краси́выми'   词形 + 重音
card["lemma"]           # 'красивый'     原形（变格还原）
card["lemma_accented"]  # 'краси́вый'
card["pos_zh"]          # '形容词'
card["grammar_zh"]      # ['形容词', '工具格', '复数']（形如这样，按实际解析）
card["zh"]              # '' 或中文释义
card["stress_source"]   # 'forms' / 'lexicon' / 'transfer' / 'ruaccent' / 'yo' / 'single-vowel' / 'unknown'
card["parses"]          # pymorphy 的其它候选解析（网页里折叠显示）

words = a.analyze_text("Привет, мир!")           # 只返回俄语词
doc = load_document_bytes(open("book.epub", "rb").read(), "book.epub")
doc.title, doc.chapters, doc.sentences()
```

---

## 重音来源（宁缺毋滥）

`stress_source` 字段告诉你这个重音是哪来的；网页卡片上也有对应的中文小标签。
优先级从高到低：

| `stress_source` | 含义 | 可信度 |
|---|---|---|
| `forms` | 命中 `data/stress_forms.tsv` 词形表（不规则变格、移动重音、常用词形）| 人工整理，高 |
| `lexicon` | 词形恰好等于词典原形（`data/dict_core.tsv` 的 `accented` 列）| 人工整理，高 |
| `transfer` | 由词典原形的重音**迁移**到词形：重音落在公共词干范围内且那里是元音（`москва́ → москве́`）| 启发式，多数对；移动重音词已放进词形表 |
| `ruaccent` | 本地 ruaccent 神经网络标注（需安装 `ruaccent` + `torch`）| 常用词很准，生僻词/专名可能错 |
| `yo` | 词里写了 `ё` —— `ё` 永远重读，不再加符号 | 确定 |
| `single-vowel` | 只有一个元音（`до́м`、`я́`）| 确定 |
| `unknown` | 多音节且无可靠来源 —— **不标重音**，界面显示「重音待确认」| — |

补充规则：

- 全大写缩写（`США`、`МГУ`、`ООН`）不标重音，`stress_source` 为 `unknown`；
- 组合锐音符用 U+0301，加在重读元音**之后**（`а́`）；
- ruaccent 的输出是 `+` 放在重读元音**之前**（`б+ыл`），由 `stress.accent_from_plus()` 转换。

### 轻量上下文消歧

pymorphy 只看单词，有几个高频坑用简单规则修掉了（`Analyzer._context_parses`）：

| 表面形式 | 坑 | 规则 |
|---|---|---|
| `все`（不带 ё）| 默认当成 `всё`（语气词/一切）| 下一词任一高频解析为**复数** → 改判为 `весь` 复数（`Все студенты` → 原形 `весь`）|
| `всё` | 默认解析为语气词 PRCL | 优先取 `весь` 的形容词解析（中性单数）|
| `это` | PRCL 与 NPRO 同分且 PRCL 在前 | 统一取 NPRO 代词（「这；这是」）|
| `…ли` 结尾动词 | 过去时复数 vs 命令式单数同分（`пришли`）| 前一词为复数（`все / они / мы / вы / 名词复数`）→ 取过去时复数（`прийти`）|

规则写了注释，拿不准时维持 pymorphy 原判；卡片底部的「其它解析」可以看到全部候选。

---

## 截图之外的细节

### 文档解析（`reader.py`）

- **TXT / Markdown**：按空行分段；`#` / `##` / `###` 行当章节标题；去掉 `**粗体**`、`` `代码` ``、`[文字](链接)` 标记和列表符号。
- **HTML**：`HTMLParser` 抽块（`p / div / h1–h6 / li / br / tr / blockquote / pre / section / article / td / th`），跳过 `script / style / head / svg`；`h1–h3` 当章节标题。
- **EPUB**：标准 OPF 解析（`container.xml → rootfile → dm:title / manifest / spine`），按 spine 顺序取 XHTML；章节标题取每篇首个 `h1–h3`，没有就编号「第 N 节」。
- **PDF**：需要 `pypdf`，按页抽文本；扫描版（图片）PDF 抽不出文字，会提示无文本。
- 文本解码：BOM → UTF-16 → UTF-8 → cp1251 → koi8-r 依次回退。
- 分句 `split_sentences()`：处理 `т. е.`、`г.` 之类缩写、`«…!»` 引号内的句末标点等，保守优先（宁可少切）。

### 释义（`analyzer.py`）

查找顺序：

1. `data/dict_core.tsv`（按原形查）——`gloss_source = "core-dict"`；
2. `yasno-corpus` 的 `names.tsv`（仅当 pymorphy 判定为专名/地名/机构名）——`gloss_source = "corpus-names"`，
   带 `note`（说明）和 `alt`（旧称/别称，如 Владивосток 也作海参崴）；
3. 都没有 → `zh = ""`，界面显示「未收录」——**不编造释义**。

专名原形保留首字母大写（`Пушкина → Пу́шкин`），全大写缩写保留全大写（`США`）。

不变格词（`кофе`、`метро`）由 pymorphy 的 `Fixd` 标签判定为 `is_indeclinable = true`，
语法标签里**不写格**（不变格词没有格变化，pymorphy 给的格是任选的，不能当真）。

### 生词本与 Anki（`anki.py`）

- TSV 头 4 行：`#separator:Tab`、`#html:true`、`#notetype:Basic`、`#deck:Yasno Reader`；
- 正面 = 重音词形（`accented`）；背面 = `<b>原形（重音）</b> · 词性` + 中文释义（有 `alt` 时加「也作：…」）+ 例句（俄 / 中，灰色小字）；
- 所有内容做 HTML 转义；没有释义时背面写 `<i>未收录释义</i>`，不瞎填；
- 只有词形（连原形都没有）时正面用词形。

### 网页 API（`server.py`，FastAPI）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 单文件前端 `web/index.html` |
| GET | `/api/health` | `{ok, version, morph, stress_backend, dict_size, ruaccent_error, t5_configured}` |
| POST | `/api/analyze` | 请求 `{"text": "…"}`（≤ 20000 字符）；返回 `{items, count}`。`items` 保留全部 token（非俄语片段 `is_word=false`），`count` 是俄语词数 |
| POST | `/api/import?name=文件名` | 原始字节作为 body（≤ 30 MB）；返回 `Document.to_dict()`：`{title, source_format, sentence_count, chapters:[{title, sentences:[…]}]}` |
| POST | `/api/export/anki` | 请求 `{"cards": [释义卡…]}`；返回 `text/tab-separated-values` 附件 `yasno_reader_anki.tsv` |
| POST | `/api/translate` | 请求 `{"text": "…"}`；整句翻译（见下）|

错误：JSON 不合法 → 400；文本/文件过大 → 413；文件格式不支持或解析失败 → 415；缺 pymorphy → 503。
接口文档（FastAPI 自动生成）：`http://127.0.0.1:8765/api/docs`。

### 整句翻译（可选，默认关闭）

`translate.py` 只支持通过环境变量 `YASNO_T5_MODEL` 指定一个本地 HuggingFace T5 模型目录
（例如俄→中微调过的 T5；提示前缀 `translate Russian to Chinese: `）或模型名：

```bash
set YASNO_T5_MODEL=D:\models\t5-ru-zh      # PowerShell: $env:YASNO_T5_MODEL="D:\models\t5-ru-zh"
```

没设置时 `/api/translate` 返回 `{"ok": false, "reason": "…未配置…"}`，网页不显示翻译按钮的效果。
不随仓库分发模型（体积原因）。

---

## 数据文件（`yasno_reader/data/`）

| 文件 | 行数 | 列 | 说明 |
|---|---|---|---|
| `dict_core.tsv` | 578 | `lemma, accented, pos, zh, example_ru, example_zh` | 核心词典。`accented` 必须带 U+0301 重音（单音节词也标，`ё` 词可省）；`pos` 取值 `noun/verb/adj/adv/pron/num/prep/conj/part/interj/pred`；例句**不标重音**、可以为空（行尾保留空 Tab）|
| `stress_forms.tsv` | 596 | `word, accented` | 不规则的词形重音（移动重音、常用变格）：`голоса́ми`、`ру́ку`、`города́ми`…。第一列必须**不带重音**（查表时 fold 掉重音与 ё）|
| `stress_lemmas.tsv` | 68 | `lemma, accented` | 专名/地名的原形重音（`москва → Москва́`、`пушкин → Пу́шкин`），供 `transfer` 迁移到各格；不覆盖 `dict_core` |

数据约定：UTF-8、LF、制表符分隔、首行表头、不引用。读表用 `dictionary.read_tsv()`，会校验列数。

**扩充词典**：往 `dict_core.tsv` 加一行即可，然后 `python -m pytest yasno_reader/tests -q` 确认没写错列。
组合重音用 `\u0301`（在 Python 里 `"а\u0301"`，或直接输入 `а́`）。

共享语料来自独立项目 [**yasno-corpus**](https://github.com/Ningqifeng2026/yasno-corpus)（v1.4.0 规模，数据 CC-BY-4.0）：
`names.tsv`（专名/地名/机构，734 条）、`terms.tsv`（术语，362 条）、`loanwords.tsv`（不变格/外来词，170 条）、
`sentences.tsv`（俄汉平行句，380 条，A1–C2）、`eval_benchmark_v1.tsv`（评测集，144 条）。
本包目前只查其中的 **`names.tsv`**（专名规范译名）；通过 `dictionary._corpus_module()` 按需导入
（查找顺序：已安装的 `yasno_corpus` 包 → 同级目录 `..\yasno-corpus`），没有语料库时也能独立运行，只是查不到译名。
安装：`pip install git+https://github.com/Ningqifeng2026/yasno-corpus.git`。

---

## 目录结构

```
yasno_reader/
├── __init__.py        # 公开 API：Analyzer, Morph, Dictionary, StressEngine, load_document…
├── __main__.py        # CLI：info / analyze / read / export-anki / serve
├── morph.py           # pymorphy3 封装：词形解析、中文语法标签
├── stress.py          # 重音引擎：forms → lexicon/transfer → ruaccent → ё → 单元音 → unknown
├── dictionary.py      # 核心词典 + 词表读取 + corpus 译名查询
├── analyzer.py        # 释义卡组装 + 轻量上下文消歧
├── reader.py          # 文档解析：TXT/MD/HTML/EPUB/PDF + 分句
├── anki.py            # Anki TSV 导出
├── translate.py       # 可选 T5 整句翻译（默认关闭）
├── server.py          # FastAPI 应用与接口
├── web/index.html     # 单文件前端（无外部依赖）
├── data/              # dict_core.tsv / stress_forms.tsv / stress_lemmas.tsv
├── tests/test_reader.py
└── README.md
```

---

## 测试

```bash
python -m pytest yasno_reader/tests -q      # 50 个测试，几秒
```

测试全部用 `backend="lexicon"`（不加载 ruaccent 模型），覆盖：重音转换与来源优先级、
移动重音词形、形态解析（工具格复数、不变格词、专名）、上下文消歧（все/всё/это/пришли）、
词典与译名查询、分句、Markdown / HTML / 合成 EPUB 解析、Anki TSV、FastAPI 全部接口、CLI。

---

## 已知限制

- **词典只有 578 词**：这是"核心词典 + 语料库"，不是全量俄汉词典。未收录的词仍能还原原形、给语法标签和重音，但没有中文释义（界面显示「未收录」）。欢迎按上文格式补词。
- **多义**：卡片主显示 pymorphy 的首选解析（`книги` 可能先给"单数属格"而不是"复数主格/宾格"），其它候选在「其它解析」里；上下文消歧只覆盖上表那几种情况，没有真正的句法分析器。
- **重音**：`transfer` 与 `ruaccent` 是推测性的（卡片会标出来源）；`unknown` 表示"不知道"，不会乱标。
- **PDF**：只能抽文本型 PDF（需要 `pypdf`）；扫描件、公式、表格顺序可能不好。
- **EPUB**：只读文字，不显示图片/样式/脚注弹窗。
- **整句翻译**：需自备 T5 模型目录，默认关闭；不保证质量。
- **网页生词本** 存在浏览器 `localStorage`，换浏览器/清缓存会丢 —— 请及时「导出 Anki」。
- 朗读依赖系统/浏览器的 ru-RU 语音，Linux 上可能没有。

---

## 许可

- 代码：**GPL-3.0**（与仓库根 `LICENSE` 一致），© 2026 大连逍遥游咨询服务有限公司（Yasno project）。
- 本文档与 `data/` 下的自建数据：**CC-BY-4.0**（署名：Yasno project / 大连逍遥游咨询服务有限公司 and contributors）。
- 通过 [yasno-corpus](https://github.com/Ningqifeng2026/yasno-corpus) 提供的译名/术语/例句：见其 [README](https://github.com/Ningqifeng2026/yasno-corpus#readme)（数据 CC-BY-4.0；Tatoeba 来源 CC-BY-2.0-FR）。
- 第三方：pymorphy3（MIT）、OpenCorpora 词典（CC-BY-SA 3.0）、ruaccent（MIT，仅作为可选依赖，不随仓库分发模型权重）、pypdf（BSD-3）。
