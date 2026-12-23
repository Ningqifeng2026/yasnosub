# Yasno（ясно）· 俄语实时双语字幕

![Yasno（ясно）· 俄语实时双语字幕 · 纯 CPU · 100% 本地运行](docs/banner.png)

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Ningqifeng2026/yasnosub?label=release&color=0ea5e9)](https://github.com/Ningqifeng2026/yasnosub/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/Ningqifeng2026/yasnosub/total?label=downloads&color=22c55e)](https://github.com/Ningqifeng2026/yasnosub/releases)
[![Stars](https://img.shields.io/github/stars/Ningqifeng2026/yasnosub?color=f59e0b)](https://github.com/Ningqifeng2026/yasnosub/stargazers)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-64748b)](#下载与安装)
[![CPU only](https://img.shields.io/badge/GPU-not%20required-16a34a)](#三个核心卖点)
[![100% local](https://img.shields.io/badge/data-100%25%20local-0891b2)](#隐私与免责)
[![Russian](https://img.shields.io/badge/%E4%BF%84%E8%AF%AD%E4%B8%93%E9%A1%B9%E9%80%82%E9%85%8D-GigaAM--v3_%2B_T5-7c3aed)](#三个核心卖点)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)](#环境要求)

**听完，就 ясно。** Yasno（俄语 `ясно`，读作“亚斯诺”，意思是**“明白了”**）——
抓系统声音或麦克风 → 本地识别 + 翻译 → 置顶半透明悬浮窗实时看中文字幕。

**俄语专项适配**（GigaAM-v3 识别 + T5 俄→中）· **也支持 74 种语种**（中 / 英 / 日 / 韩 / 德 / 法 / 西 / 阿……）· **纯 CPU** · **全部本地** · **GPL-3.0**

> 不占显卡，不上传任何音频或文本。**装好后运行时不联网**；首次安装需联网下载依赖与模型（约 2–3 GB），预留约 6–7 GB 磁盘。

**适合**：在俄留学、学俄语，想实时看懂俄语课、组会、访谈的人；也适合 Windows 网课 / 会议 / 视频字幕。
**不适合**：需要逐字准确的会议纪要、专业同传，或强噪声远场多人场景 —— 见[已知限制](#已知限制)。

**直接下载**：[Windows x64 · 18.6 MB](https://github.com/Ningqifeng2026/yasnosub/releases/latest/download/yasnosub-windows.zip) ｜ [macOS / Linux `.tar.gz` · 56.0 MB](https://github.com/Ningqifeng2026/yasnosub/releases/latest/download/yasnosub-macos.tar.gz) ｜ [macOS / Linux `.zip` · 56.3 MB](https://github.com/Ningqifeng2026/yasnosub/releases/latest/download/yasnosub-macos.zip) ｜ [全部发行版](https://github.com/Ningqifeng2026/yasnosub/releases)

### 目录

- [下载与安装](#下载与安装)
- [三个核心卖点](#三个核心卖点)
- [为什么做这个](#为什么做这个)
- [实测性能](#实测性能)
- [功能](#功能)
- [macOS / Linux 说明](#macos--linux-说明)
- [环境要求](#环境要求)
- [架构](#架构)
- [配套项目：Yasno Reader 与独立俄汉语料库](#配套项目yasno-reader-与独立俄汉语料库)
- [扩展：接入你自己的模型](#扩展接入你自己的模型)
- [外观自定义](#外观自定义)
- [踩过的坑（可能对你有用）](#踩过的坑可能对你有用)
- [已知限制](#已知限制)
- [隐私与免责](#隐私与免责)
- [许可](#许可)
- [作者](#作者)
- [贡献](#贡献)
- [致谢](#致谢)

---

## 三个核心卖点

### 一、俄语深度优化 —— 不是"顺便支持"

**没有用通用模型将就，而是专门接了俄语专用引擎。**

| | |
|---|---|
| 识别引擎 | **GigaAM-v3**（Sber 出品，MIT 许可）|
| 为什么它快 | `subsampling_factor=4` + CTC 非自回归 —— **没有 Whisper 的 30 秒固定开销** |
| 效果 | 比通用 Whisper **快 10–18 倍**，而且更准（WER **12–25%** vs 28–50%）|
| 实测 | 3.5 秒分段 **280ms**（whisper-small 要 3880ms）|

> **为什么不能直接用 Whisper？**
> Whisper 的编码器固定处理 **30 秒窗口** —— 哪怕你只喂 3.5 秒的音频，它也要付 30 秒的代价。
> 实测 **RTF ≈ 1.1，比实时还慢**。所以俄语实时字幕这条路，通用方案根本走不通。

同样地，中/英/日/韩/粤 接了 **SenseVoice**（也是非自回归，短分段同样快 14 倍）。

### 二、模块化接入 —— 任何模型都能接

**三类引擎全部可插拔，代码里没有写死任何模型。**

| 引擎类型 | 内置 | 你可以接 |
|---|---|---|
| **语音识别** | GigaAM-v3 / SenseVoice / faster-whisper | 任何 ASR —— ONNX、PyTorch、甚至云端 API |
| **翻译** | T5 / opus 中转 / NLLB-200 | 任何 MT |
| **语种识别** | faster-whisper-tiny | 任何 LID |

写一个插件只要两个方法：

```python
# plugins/my_asr.py   —— 放进目录即生效，不用改主程序
from engines import ASREngine, register_asr

@register_asr("my_asr")
class MyASR(ASREngine):
    description = "我自己的识别引擎"
    languages = ("ru",)                      # 声明支持的语种

    def load(self, cfg):                     # cfg 来自 engines.json
        self.model = load_your_model(cfg.get("model_path"))

    def transcribe(self, audio, lang):       # audio 已切好段、16k 单声道
        return self.model.run(audio)
```

- **同名注册可覆盖内置引擎** —— 想把 `sensevoice` 换掉，就用同样的名字注册
- 单个插件出错不会影响主程序，只打印警告
- 完整模板见 [`plugins/example_engine.py`](plugins/example_engine.py)（含 ONNX 接法骨架）
- 查看全部引擎：`python live_subtitle.py --list-engines`

### 三、高度自定义 —— 从模型到配色

| 可自定义 | 怎么改 |
|---|---|
| **语种**（74 种） | 启动界面勾选 + 搜索添加；或 `--langs zh,en,ru` |
| **引擎与模型** | 改 `engines.json` 的路由，不用动代码 |
| **外观** | **可视化面板**：字体、字号、12 项颜色、版式 —— **带实时预览** |
| **延迟 / 质量权衡** | `--max-speech`（分段长度）、`--min-silence`、`--lid-conf`、`--mt-beam` |
| **流式行为** | `--interim-interval`、`--interim-min`、`--no-interim` |
| **全部参数** | `--help` 有 40+ 个开关 |

> **改外观示例**：想把字幕换成电影字幕风格（单行大字），
> 一条命令 `--appearance-preset cinema`，或者在面板里拖滑杆。

---


## 为什么做这个

**我在莫斯科国立大学上学。**

课堂上、组会里、和同学聊天，都是俄语。我需要的是**能实时看懂俄语的东西** ——
试了一圈，都不行：

- **Windows 自带的「实时字幕」不支持俄语** —— 试过了，没用
- **Whisper 跑不动实时**：它的编码器固定处理 **30 秒窗口**，所以哪怕只处理 3.5 秒的分段，
  也要付 30 秒的代价 —— 实测 **RTF ≈ 1.1，比实时还慢**
- **云端方案不想用**：课堂和组会的内容我不想往上传；而且要么收费，要么要联网

> **但这个工具本身是通用的。**
> 俄语只是我最初的需求 —— 而它在俄语上恰好做得比较深（没用通用的 Whisper，
> 而是接了俄语专用的 GigaAM-v3）。**其他 73 种语言照样能用，引擎也随时能换。**
> 如果你需要的是别的语言组合，改 `engines.json` 就行。

所以自己写了一个。技术选型见上文 [三个核心卖点](#三个核心卖点)。

---

## 实测性能

插电、CPU 为 Ryzen AI 9 H 365（10 核）的轻薄本：

| 指标 | 结果 |
|---|---|
| **开口 → 看到字（临时）** | **1.3–1.6 秒** |
| 开口 → 正式字幕 | avg 2.2 秒 / max 3.2 秒 |
| 说完 → 字幕（纯处理） | 0.7–1.3 秒 |
| 启动（全部语种都勾上） | 约 17 秒 |
| 启动（只选中文） | **约 4 秒** |
| 超 5 秒的段 | **0** |

> 参考：学术界这个问题（流式 Whisper）的标杆项目
> [`ufal/whisper_streaming`](https://github.com/ufal/whisper_streaming) 报告 **3.3 秒延迟**。
> 分块方案的天花板就在 3 秒左右，要再低只能靠流式临时结果。

---


## 下载与安装

### 选哪个文件

| 平台 | 文件 | 大小（v1.0.0） | 启动方式 |
|---|---|---|---|
| **Windows 10 / 11 x64** | `yasnosub-windows.zip` | 18.4 MB | 解压后双击 `启动字幕.bat` |
| **macOS / Linux**（推荐） | `yasnosub-macos.tar.gz` | 55.8 MB | 保留脚本可执行位 |
| **macOS / Linux**（zip） | `yasnosub-macos.zip` | 56.1 MB | 解压后按下方命令补权限 |

三个文件都在 [Releases](https://github.com/Ningqifeng2026/yasnosub/releases/latest) 页面；发行说明里有 SHA-256 校验和。

> **GitHub 的 zip 下载可能丢失可执行位**。macOS / Linux 首选 `.tar.gz`；若用 `.zip` 解压后双击 `启动字幕.command` 提示没有权限，在终端执行：
> `chmod +x 启动字幕.command 启动字幕.sh run-macos.sh install-macos.sh`

### 双击就行

```
Windows       双击「启动字幕.bat」
macOS         双击「启动字幕.command」        ← 注意不是 .sh（那个不能双击）
Linux         chmod +x 启动字幕.sh && ./启动字幕.sh
```

**首次运行会自己把环境装好**，不需要你先装 Python、不需要 Homebrew、
不需要管理员权限：

```
① 认平台
② 用包里自带的 uv 装一个独立的 Python 3.12
③ 建虚拟环境、装依赖
④ 下载模型
⑤ 自检
⑥ 启动字幕
```

首次约 2~3 GB 下载。中断了直接重新双击，**已下好的会跳过**。

> 依赖源和 Python 源都是自动选的（先探 pypi.org / GitHub，不通就换国内镜像），
> 也可以自己指定：`PIP_INDEX=... `、`UV_PYTHON_INSTALL_MIRROR=...`。

### 为什么不用你自己装 Python

包里带了 [`uv`](https://github.com/astral-sh/uv) —— 一个独立单文件二进制，
**不依赖系统上装了任何东西**，而且它自己能下载一个 Python 出来。
这样"这台机器上完全没有 Python"也能开箱即用，省掉一大堆环境问题。

### 想手动控制 / 从源码跑

```powershell
# Windows：自带的分步安装（会建 .venv、装依赖、下模型）
右键「安装环境.ps1」→ 使用 PowerShell 运行
```

```bash
# macOS / Linux：同上的等价物
chmod +x install-macos.sh && ./install-macos.sh
```

这两个脚本是"想自己看着办"的路径；日常用双击就够了。

---

## macOS / Linux 说明

**macOS 和 Linux 上识别、翻译、悬浮字幕窗、麦克风全部可用，开箱即用。**
只有**实时抓系统声音**（会议声音）需要先装一个虚拟声卡（见下一节）；在那之前可以直接用麦克风，或用「喂文件」的方式跑：

```bash
# 双击「启动字幕.command」即可（会自动装好环境、下好模型，然后用样例演示）

# 想用自己的音频：
./启动字幕.command ~/Downloads/某段俄语听力.mp3

# 想手动控制环境（等价的分步脚本）：
chmod +x install-macos.sh && ./install-macos.sh
./run-macos.sh
```

`--realtime` 会按真实速度播放音频，悬浮字幕窗的行为和 Windows 上完全一致，
延迟、临时结果、语种切换都照常。

### 在 macOS / Linux 上抓系统声音（挂会议用）

**可以挂会议**，但这两个系统不像 Windows 那样有系统级的回环接口，
所以要先装一个**虚拟声卡**把"正在播放的声音"变成一个**普通输入设备**。

**macOS** → [BlackHole](https://github.com/ExistentialAudio/BlackHole)（免费、开源）

**不用你自己装。** 双击启动脚本时它会检测到没有虚拟声卡，
然后**自动下载并安装** —— 会弹一个 macOS 原生的密码框（装驱动必须
管理员权限），输开机密码就行，不需要开终端、不需要懂 Homebrew：

```
正在下载 BlackHole（约 100 KB，官方源）…
  校验通过 ✅
正在安装（会弹出系统密码框）…
  安装完成 ✅
```

用的是官方公布的 SHA256 校验；没有把安装包打进本项目（见「许可」一节）。

装完还剩一步，**只做一次**：让「你听到的」和「程序听到的」是同一个声音。
macOS 需要建一个**多输出设备**（否则你要么自己听不到会议、要么程序听不到）。
启动脚本会把这几步原样打在屏幕上：

```
1. Command + 空格，输入「音频 MIDI 设置」，回车
2. 点左下角 + 号 → 「创建多输出设备」
3. 在设备列表里把这两个都打勾：
      · BlackHole 2ch
      · 你平时出声的那个（如「MacBook Pro 扬声器」）
4. 右键那个「多输出设备」→ 「将此设备用作系统输出」
   （或：系统设置 → 声音 → 输出 → 选它）
```

> 这一步目前**还没有自动化** —— 自动创建要调 CoreAudio 的
> `AudioHardwareCreateAggregateDevice`，改错了会让人听不到会议声音。
> 所以宁可给清楚的步骤，也不去动系统默认输出。
> 万一做完听不到声音：系统设置 → 声音 → 输出，选回原来的设备即可。

**Linux** → 用 PulseAudio 自带的 monitor 源，一般不用装东西：

```bash
pactl list short sources | grep monitor     # 找到 <设备>.monitor
```

> 两个平台都不需要额外配置 —— 程序会自动认这类设备
> （名字里有 `blackhole` / `loopback` / `monitor` 之类的特征）。
> 想看当前认到了哪些设备：`--list-audio-devices`。
> 双击启动脚本时也会自己判断：有虚拟声卡就走实时，没有就先帮你装。

| | Windows | macOS / Linux |
|---|---|---|
| 实时抓系统声音（Zoom 等）| ✅ WASAPI loopback（系统自带）| ✅ 需先装虚拟声卡（见上）|
| 实时抓麦克风 | ✅ | ✅ 开箱可用 |
| 识别 / 翻译 / 语种识别 | ✅ | ✅ |
| 悬浮字幕窗 + 外观设置 | ✅ | ✅ |
| 离线跑音频文件 | ✅ | ✅ |
| 设备热插拔 / 停投自动重连 | ✅ | ✅ |

> **macOS 上没装虚拟声卡也能用** —— 只是只能抓麦克风（`--source mic`）。

> **不需要自己装 Python。** 包里的 uv 会下载一个独立的 Python 3.12，
> 所以也就不存在"Homebrew 的 Python 缺 tkinter"这类问题了 —— 自检那一步
> 会检查 tkinter，缺了会直接告诉你怎么办。

> 国内网络下 pip 可以指定镜像：
> `PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple ./install-macos.sh`
> 模型下载源会自动挑（`huggingface.co` 和 `hf-mirror.com` 谁通用谁），
> 也可以自己设 `HF_ENDPOINT` 强制指定。

> 仓库里的 `sampleaudio/` 示例音频是 `tools/benchmarks/build_sample.py`
> 用本机语音合成的，**不含任何第三方版权音频**，随便用。
> macOS 上它会调系统自带的 `say`，中英俄三语都能生成（俄语需要
> 系统设置 → 辅助功能 → 朗读内容 → 系统声音 里装一个俄语声音）。

---


## 功能

- **74 种语种** —— 常用四种有专用优化通路；其余走通用识别 + NLLB-200 翻译（**按需加载**，不选就不下载）
- **流式临时结果** —— 边说边出字（暗色），说完定稿（白色）。**开口→看到字约 1.4 秒**
- **悬浮窗** —— 置顶、半透明、可拖动、位置记忆，支持键盘微调
- **可视化管理** —— 启动界面选语种 / 音源；外观设置面板调字体字号颜色版式
- **设备自动重连** —— 换耳机、插拔、蓝牙断连都不用重启（实测重连仅 65ms）
- **可插拔引擎** —— 识别 / 翻译 / 语种识别三类引擎都能换成你自己的
- **中文处理到位** —— 简繁统一、中英混说、语气词保留都做过
- **纯 CPU** —— 不需要独立显卡，核显和 NPU 完全不占用
- **下载源自动挑** —— pip 源可指定；模型源在 huggingface.co 和 hf-mirror.com 之间自动选通的，国内不用翻墙，海外也不用绕路
- **跨平台** —— Windows 开箱即用完整功能；macOS / Linux 的识别 / 翻译 / 字幕窗 / 麦克风全可用，实时抓系统声音需虚拟声卡（见 [macOS / Linux 说明](#macos--linux-说明)）
- **可诊断** —— 每 2 秒记录电平、VAD 状态、延迟分解、丢弃计数，出问题查得出来


---


## 环境要求

| | |
|---|---|
| 系统 | Windows 10 / 11（完整功能）；macOS / Linux（识别、翻译、字幕窗、麦克风、离线文件全可用；实时抓系统声音需虚拟声卡，见 [macOS / Linux 说明](#macos--linux-说明)）|
| Python | **3.10+**（实测 3.14 可用）；正常使用**不用自己装**，自带 uv 会准备独立的 Python 3.12 |
| 内存 | 建议 16GB+（32GB 更宽裕）|
| 显卡 | **不需要** —— 纯 CPU 运行 |
| 电源 | **建议插电** —— 实测电池模式下性能差约 **3 倍** |
| 磁盘 | 约 6–7 GB（依赖 1.3GB + 模型 1.6GB + 缓存 3GB）|
| 网络 | **首次安装需联网**（依赖 + 模型约 2–3 GB）；装好后运行时无需联网 |

---

## 架构

```mermaid
flowchart TD
    A["采集：WASAPI loopback / 麦克风 / 虚拟声卡"] --> B["重采样到 16 kHz 单声道"]
    B --> C["VAD 分段（sherpa-onnx silero）+ 低能量切分 + 强制切断"]
    C -.->|快照| I["流式临时结果（暗色字幕）"]
    C --> D["语种识别（faster-whisper-tiny；单语种时跳过）"]
    D -->|俄语| E["GigaAM-v3"]
    D -->|中 / 英 / 日 / 韩 / 粤| F["SenseVoice"]
    D -->|其他语种| G["faster-whisper"]
    E --> H["翻译（仅需要时；中文直通）"]
    F --> H
    G --> H
    H -->|en / ru| J["T5（beam=2）"]
    H -->|tr| K["opus-mt-tr-en → T5"]
    H -->|其他语种| L["NLLB-200（按需加载）"]
    J --> M["置顶悬浮字幕窗（tkinter）"]
    K --> M
    L --> M
    I --> M
```

**按需加载**：没选中的语种，对应引擎根本不会加载 —— 只选中文时启动只要 4 秒。

---

## 配套项目：Yasno Reader 与独立俄汉语料库

主程序负责"听"，另外三个姊妹项目负责"读 / 查 / 练"（各有独立仓库，用 yasnosub 的精读功能时按需安装），同样**本地离线、不上传文本**：

| 项目 | 做什么 | 入口 |
|---|---|---|
| [**yasno-reader**](https://github.com/Ningqifeng2026/yasno-reader)（独立仓库） | **俄语精读阅读器**：导入 EPUB / TXT / Markdown / HTML / PDF，点词看 **变格还原 + 重音 + 中文释义 + 语法格**，生词一键导出 Anki；v0.2.0 起还会用 `yasno-corpus` 的 4000 条带重音详细词库给核心词典没覆盖的词做重音与释义 / 例句兜底（未安装自动降级） | `pip install git+https://github.com/Ningqifeng2026/yasno-reader.git`<br>`yasno-reader serve`（浏览器）<br>`yasno-reader analyze "…"`（命令行）|
| [**yasno-corpus**](https://github.com/Ningqifeng2026/yasno-corpus)（独立仓库） | **开放俄汉平行语料库（数据 CC-BY-4.0）**：平行句 601（A1–C2）/ 评测集 180 / 专名 1000 / 术语 500 / 外来词 250 / 带重音的详细词库 4000 + 分布统计 `yasno-stats` + 质量体检 `yasno-audit` + BLEU/chrF 评测脚本 + SQLite/JSONL 发行产物。阅读器的专名规范译名与带重音详细词库兜底（v0.2.0 起）即来自这里（可选依赖，未安装时自动降级） | `pip install git+https://github.com/Ningqifeng2026/yasno-corpus.git`<br>`python -m yasno_corpus.validate`<br>`python -m yasno_corpus.stats`<br>`python -m yasno_corpus.audit` |
| [**yasno-drill**](https://github.com/Ningqifeng2026/yasno-drill)（独立仓库） | **俄语词形填空练习生成器**：从句子自动挖空可练词形（格/数/性/时/人称），导出单文件离线 HTML 测验、Anki 友好 TSV、JSON；句源可用本仓库语料或任意文本，可选调用 `yasno_reader` 词典取释义；v0.2.0 起新增**词库专项练习**（`--source lexicon`）：用 `yasno-corpus` 的 4000 条带重音详细词库出重音填空 / 体对应 / 例句挖空三类题；v0.3.0 起再增**名词变格 / 形容词比较级 / 形容词短尾**三类形态题；v0.4.0 支持 `--words` 生词表过滤（与阅读器生词本联动）；v0.5.0 起再增**动词变位 / 动词过去时**，词库专项共八种题型 | `pip install git+https://github.com/Ningqifeng2026/yasno-drill.git`<br>`python -m yasno_drill generate --source corpus --count 20 --out drill.html`<br>`python -m yasno_drill generate --source lexicon --count 20 --out lexicon.html` |

用精读功能只需装阅读器本体（约 60 MB，不需要显卡）：

```bash
pip install -r requirements-reader.txt          # 安装 yasno-reader（独立项目）及其必需依赖
yasno-reader serve                              # 或：python -m yasno_reader serve
pip install "yasno-reader[accent]"              # 可选：自动标重音；不装就只用内置重音表
pip install "yasno-reader[pdf]"                 # 可选：读 PDF
```

> 只有在阅读器里点词查询时才依赖这些包；**字幕主程序的安装与运行完全不受影响**。
> 详细说明：[yasno-reader README](https://github.com/Ningqifeng2026/yasno-reader#readme) ｜ [yasno-corpus README](https://github.com/Ningqifeng2026/yasno-corpus#readme) ｜ [yasno-drill README](https://github.com/Ningqifeng2026/yasno-drill#readme)。

> 注：`pip install "yasno-reader[...]"` 需要先从 GitHub 装过（见上表）；若想直接带 extras 安装：
> `pip install "yasno-reader[accent] @ git+https://github.com/Ningqifeng2026/yasno-reader.git"`。

---

## 扩展：接入你自己的模型

三个引擎都可以替换，**不用改主程序**。

```bash
python live_subtitle.py --list-engines      # 列出所有已注册引擎（含插件）
```

### 改配置（零代码）

`engines.json` 里 `语种 → 引擎名`：

```json
{
  "asr": { "zh": "sensevoice", "ru": "gigaam", "default": "whisper" },
  "mt":  { "ru": "t5", "default": "nllb" },
  "lid": "whisper_tiny"
}
```

想把中英换成 whisper-large-v3？把 `"zh": "sensevoice"` 改成 `"whisper"`，
再在 `engine_options` 里指向那个模型即可。

### 写插件

完整写法与代码见上文 [二、模块化接入](#二模块化接入--任何模型都能接)。补充几点：

- 单个插件出错**不会影响主程序**，只打印警告
- 引擎可选实现 `warm()` —— 启动后在后台线程预热（翻译类引擎用得上）
- 引擎可选实现 `score()` —— 用于低置信度时的语种投票重排
- `--list-engines` 列出全部已注册引擎（含插件）

完整模板见 [`plugins/example_engine.py`](plugins/example_engine.py)。

---


## 外观自定义

**可视化面板**：启动界面左下角点「⚙ 外观设置」，
或 `python live_subtitle.py --tune`

面板里可调：字体（下拉列出系统所有字体）、8 项字号与版式滑杆、
12 个颜色（点色块弹系统取色器）、**带实时预览**。

也可以直接编辑 `appearance.json`：

```powershell
python live_subtitle.py --write-appearance      # 生成带全部可调项的配置
python live_subtitle.py --appearance-preset cinema   # 电影字幕风
# 可选预设：cinema / compact / light / large
```

---


## 踩过的坑（可能对你有用）

这些坑都很隐蔽，**不报错、只是静默失败**：

| 坑 | 症状 | 根因 |
|---|---|---|
| **sherpa-onnx 的 Whisper 中文会系统性丢字** | `会议→会`、`项目→目`、`材料→料` | 它的中文 BPE 拼装有问题；**但同一模型的 `translate` 任务完全正常**，所以是解码实现的问题，不是模型能力 |
| **faster-whisper × PyAV 19 不兼容** | `av.open() got an unexpected keyword 'metadata_errors'` | 不要传文件路径，先自己解码成 numpy 数组再 `transcribe()` |
| **Whisper 不指定 language 会「翻译」而非「转写」** | 中文语音输出英文 | 默认退化成 translate 任务；必须先做语种识别再显式指定 |
| **`.bat` 用 LF 行尾** | 双击无反应，命令根本没执行 | cmd 解析需要 **CRLF**；Write 工具默认写 LF |
| **`.ps1` 无 UTF-8 BOM** | 输出乱码 + **字符串引号被吃掉**导致语法错误 | PowerShell 5.1 按 GBK 解析无 BOM 脚本 |
| **tkinter 在 175% DPI 下滑块/拖动错位** | 拖不动、窗口尺寸怪 | 必须 `SetProcessDpiAwareness(2)`；拖动要用「指针在窗口内的坐标」而非 `winfo_x()` |
| **`tk.Scale` 的滑块颜色 = 背景色** | 滑块完全看不见 | 经典 Scale 没有独立的滑块颜色选项，只能自绘 |
| **能量检测被短凹陷清零** | 强制切断永远不触发 | 加 hangover：只有 >0.35s 的真静音才重置计数 |
| **切换音频设备后彻底失效** | 有进度条但没字幕 | WASAPI 流绑定设备编号；需看门狗 + 重建 PyAudio |

---


## 已知限制

诚实地列出来：

- **识别质量强依赖素材**。在俄语新闻 / 访谈上表现良好（完整从句、语气词、人名与数字都能识别）；
  但在 2dB 信噪比的强噪声下 WER 会飙到 160%、语种识别降到 30%
- **翻译是逐句独立的**，跨句术语一致性有限；长句偶有丢词
- **未验证的真实场景**（这才是重点）：
  - **教室 / 大教室**：老师离麦克风远（远场拾音）、有回响 —— 目前只在耳机近距离音频上验证过
  - **多人组会**：抢话、话题切换快
  - 带重口音的俄语、语速快的讲课
  - **麦克风路径**（`--source mic`）—— 目前只用系统声音（loopback）验证过
  - 超过 10 分钟的连续运行
- 段长上限 2.2 秒（可在 `--max-speech` 调）—— 连续不停说话时会在低能量处强制切断
- **不是专业同传**：定位是「实时辅助看懂」，不是「准确记录」
- 非常用语种走 NLLB 翻译，质量弱于有专用通路的语种

---


## 隐私与免责

- ✅ **完全本地运行**：所有识别与翻译都在本机完成，**不上传任何音频或文本**
- ✅ **只被动采集，绝不播放任何声音**
- ⚠️ **录音他人对话在多数地区需要征得同意**，请自行确认你所处地区的法律规定
- ⚠️ `live_log.txt` **会记录识别出的原文与译文**，分享日志前请先检查内容
- ⚠️ 使用「非常用语种翻译」功能会用到 **NLLB-200 模型，其许可为 CC-BY-NC-4.0（仅限非商业）**。
  本项目不打包该模型，由用户自行下载

---


## 许可

**GPL-3.0** —— 见 [LICENSE](LICENSE)。`LICENSE` 为 GNU GPL v3.0 官方原文（逐字未改动），
中文版权与授权声明见 [COPYRIGHT.md](COPYRIGHT.md)。

```
Copyright (C) 2026 大连逍遥游咨询服务有限公司
```

选 GPL-3.0 的原因很直接：本项目依赖 `zhconv`（GPLv2+），GPL 是传染性的；
同时我也希望**改进能回流**，而不是被闭源拿走。

> 如果你需要宽松许可（MIT / Apache-2.0）用于商业场景，
> 需要先把 `zhconv` 换成 `opencc` 系（Apache-2.0），并移除 NLLB 通路。

### 没有打进包里的第三方组件

**BlackHole**（macOS 上抓系统声音用的虚拟声卡）**没有随本项目分发** ——
首次运行时由脚本从官方源下载安装。

原因：BlackHole 的**源代码**是 GPL-3.0，但
[其官方发布的编译好的安装包](https://github.com/ExistentialAudio/BlackHole/blob/master/LICENSE)
是 `Copyright © 2019–2026 Existential Audio Inc. All rights reserved.`，
并且 GPL-3.0 **不授予**在未获书面许可时将其名称 / logo / 商标 / 品牌
用于第三方分发的权利。把官方 pkg 打进我们的发行包属于转发他们的
"保留所有权利"安装包，因此改成让用户从官方源下载。

> 注：BlackHole 仓库在 GitHub 上被标成 `NOASSERTION / Other`，只看仓库首页看不出这些限制。
> 本项目自身的 `LICENSE` 为 GPL-3.0 官方原文（逐字未改）。

---

## 作者

**宁岐风** · 版权归 **大连逍遥游咨询服务有限公司** 所有

---

## 贡献

欢迎提 Issue 和 PR。特别欢迎这几类：

- **接入新引擎**：`plugins/` 目录 + `engines.json` 就能加，不用改主程序
  （参考 [`plugins/example_engine.py`](plugins/example_engine.py)）
- **新的踩坑记录**：你在这个技术栈上遇到的坑，对别人很有价值
- **真实场景的测试反馈**：尤其是多人抢话、口音、强噪声下的表现 —— 这些我还没数据


---


## 致谢

[`sherpa-onnx`](https://github.com/k2-fsa/sherpa-onnx) ·
[`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) ·
[`onnx-asr`](https://github.com/istupakov/onnx-asr) ·
[GigaAM-v3](https://huggingface.co/ai-sage/GigaAM-v3)（Sber，MIT）·
[SenseVoice](https://github.com/FunAudioLLM/SenseVoice)（阿里）·
[`t5_translate_en_ru_zh`](https://huggingface.co/utrobinmv/t5_translate_en_ru_zh_small_1024)（Apache-2.0）·
[`pyaudiowpatch`](https://github.com/s0d3s/PyAudioWPatch) ·
[`zhconv`](https://github.com/gumblex/zhconv)
