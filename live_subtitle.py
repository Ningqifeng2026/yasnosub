#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
live_subtitle.py -- 中/英/俄 实时双语字幕（本地 · 纯 CPU · 绝不播放任何声音）

用法
----
  python live_subtitle.py                      # 抓系统声音（Zoom 等）
  python live_subtitle.py --source mic         # 只抓麦克风
  python live_subtitle.py --source both        # 系统声音 + 麦克风
  python live_subtitle.py --file a.wav         # 离线自测，喂文件（不播放声音）

流水线
------
  采集 -> 16k 单声道 -> silero VAD 分段（自实现 2.5s 强制切断）
    -> whisper-tiny 语种识别
         ru    -> GigaAM-v3 e2e_rnnt
         zh/en -> faster-whisper small
    -> T5 翻译（ru->zh / en->zh；中文直通）
    -> 控制台：原文 + 译文 + 延迟分解

铁律：只被动采集，绝不向任何输出设备播放声音。
"""
from __future__ import annotations

import argparse
import inspect
import json
import queue
import re
import sys
import threading
import time
import warnings
from collections import deque

warnings.filterwarnings("ignore")

import os

# 模型下载源不写死：国内直连 huggingface.co 基本不通，海外用户反过来嫌 hf-mirror 慢。
# 谁来跑就按谁的网络选，第一次真正要下模型时才探测（见 _pick_hf_endpoint）。
# 想强制指定就自己设 HF_ENDPOINT，设了之后程序完全不插手。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# onnxruntime 的日志级别：3 = 只报 ERROR。
# 默认会把 W 级的刷屏打出来，最典型的一条是
#   [W:onnxruntime:, coreml_execution_provider.cc] CoreMLExecutionProvider::
#   GetCapability, number of partitions supported by CoreML: 257 ...
# 它**只是加载时评估**，不是出错，但一屏 W 看起来就像崩了。
os.environ.setdefault("ORT_LOGGING_LEVEL", "3")

import numpy as np  # noqa: E402

SR = 16000
HERE = os.path.dirname(os.path.abspath(__file__))
VAD_MODEL_DEFAULT = os.path.join(HERE, "models", "vad", "silero_vad.onnx")


_LOG_FH = None


try:
    from zhconv import convert as _zh_convert
except Exception:  # noqa: BLE001
    _zh_convert = None


_CJK = r"\u4e00-\u9fff\u3400-\u4dbf"

# ---------------------------------------------------------------------------
# 语种表：(Whisper 代码, NLLB 代码, 中文名)
#   · Whisper 负责「识别」，覆盖约 99 种语言 —— 表里任意一种都能识别
#   · NLLB 负责「非常用语言 -> 中文」的翻译（200 语种直连）
#   · 常用四种另有更优通路：zh 直通 / en・ru 走 T5 / tr 走 opus 中转
# ---------------------------------------------------------------------------
LANGS_ALL = [
    ("zh", "zho_Hans", "中文"),          ("en", "eng_Latn", "英语"),
    ("ru", "rus_Cyrl", "俄语"),          ("tr", "tur_Latn", "土耳其语"),
    ("ja", "jpn_Jpan", "日语"),          ("ko", "kor_Hang", "韩语"),
    ("de", "deu_Latn", "德语"),          ("fr", "fra_Latn", "法语"),
    ("es", "spa_Latn", "西班牙语"),      ("it", "ita_Latn", "意大利语"),
    ("pt", "por_Latn", "葡萄牙语"),      ("nl", "nld_Latn", "荷兰语"),
    ("pl", "pol_Latn", "波兰语"),        ("sv", "swe_Latn", "瑞典语"),
    ("no", "nob_Latn", "挪威语"),        ("da", "dan_Latn", "丹麦语"),
    ("fi", "fin_Latn", "芬兰语"),        ("is", "isl_Latn", "冰岛语"),
    ("cs", "ces_Latn", "捷克语"),        ("sk", "slk_Latn", "斯洛伐克语"),
    ("hu", "hun_Latn", "匈牙利语"),      ("ro", "ron_Latn", "罗马尼亚语"),
    ("bg", "bul_Cyrl", "保加利亚语"),    ("uk", "ukr_Cyrl", "乌克兰语"),
    ("be", "bel_Cyrl", "白俄罗斯语"),    ("sr", "srp_Cyrl", "塞尔维亚语"),
    ("hr", "hrv_Latn", "克罗地亚语"),    ("sl", "slv_Latn", "斯洛文尼亚语"),
    ("mk", "mkd_Cyrl", "马其顿语"),      ("bs", "bos_Latn", "波斯尼亚语"),
    ("sq", "als_Latn", "阿尔巴尼亚语"),  ("et", "est_Latn", "爱沙尼亚语"),
    ("lv", "lvs_Latn", "拉脱维亚语"),    ("lt", "lit_Latn", "立陶宛语"),
    ("el", "ell_Grek", "希腊语"),        ("hy", "hye_Armn", "亚美尼亚语"),
    ("ka", "kat_Geor", "格鲁吉亚语"),    ("az", "azj_Latn", "阿塞拜疆语"),
    ("kk", "kaz_Cyrl", "哈萨克语"),      ("uz", "uzn_Latn", "乌兹别克语"),
    ("mn", "khk_Cyrl", "蒙古语"),        ("he", "heb_Hebr", "希伯来语"),
    ("ar", "arb_Arab", "阿拉伯语"),      ("fa", "pes_Arab", "波斯语"),
    ("ur", "urd_Arab", "乌尔都语"),      ("hi", "hin_Deva", "印地语"),
    ("bn", "ben_Beng", "孟加拉语"),      ("ta", "tam_Taml", "泰米尔语"),
    ("te", "tel_Telu", "泰卢固语"),      ("ml", "mal_Mlym", "马拉雅拉姆语"),
    ("mr", "mar_Deva", "马拉地语"),      ("gu", "guj_Gujr", "古吉拉特语"),
    ("pa", "pan_Guru", "旁遮普语"),      ("ne", "npi_Deva", "尼泊尔语"),
    ("si", "sin_Sinh", "僧伽罗语"),      ("th", "tha_Thai", "泰语"),
    ("vi", "vie_Latn", "越南语"),        ("id", "ind_Latn", "印尼语"),
    ("ms", "zsm_Latn", "马来语"),        ("fil", "tgl_Latn", "菲律宾语"),
    ("my", "mya_Mymr", "缅甸语"),        ("km", "khm_Khmr", "高棉语"),
    ("lo", "lao_Laoo", "老挝语"),        ("sw", "swh_Latn", "斯瓦希里语"),
    ("am", "amh_Ethi", "阿姆哈拉语"),    ("ha", "hau_Latn", "豪萨语"),
    ("zu", "zul_Latn", "祖鲁语"),        ("af", "afr_Latn", "南非荷兰语"),
    ("ca", "cat_Latn", "加泰罗尼亚语"),  ("gl", "glg_Latn", "加利西亚语"),
    ("eu", "eus_Latn", "巴斯克语"),      ("cy", "cym_Latn", "威尔士语"),
    ("ga", "gle_Latn", "爱尔兰语"),      ("yue", "yue_Hant", "粤语"),
]
NLLB_CODE = {w: n for w, n, _ in LANGS_ALL}
LANG_NAME = {w: nm for w, _, nm in LANGS_ALL}
COMMON_LANGS = {"zh", "en", "ru", "tr"}          # 有专用优化通路的四种
T5_LANGS = {"en", "ru"}                          # 走 T5 直译
PIVOT_LANGS = {"tr"}                             # 走 tr->en->zh 中转
SPECIAL_LANGS = COMMON_LANGS                     # 不走 NLLB
# SenseVoice 覆盖的语种：非自回归 CTC，**没有 Whisper 的 30 秒固定编码器开销**。
# 实测 3.5s 分段：SenseVoice 280ms vs whisper-small 3880ms（快约 14 倍）。
SENSEVOICE_LANGS = {"zh", "en", "ja", "ko", "yue"}

# 假名 / 谚文。用来拦「没启用日语却有日语」这类串味输出。
_RE_KANA = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_RE_HANGUL = re.compile(r"[\uac00-\ud7af]")
# 书写系统，用来判断"识别结果的文字和判定语种对不对得上"
_RE_LATIN = re.compile(r"[A-Za-z]")
_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_CYRILLIC = re.compile(r"[\u0400-\u04ff]")


def _to_simplified(t: str) -> str:
    """强制简体中文 + 中文标点规范化（Whisper 与 T5 都会混出繁体/半角标点）。"""
    if not t:
        return t
    if _zh_convert is not None:
        try:
            t = _zh_convert(t, "zh-cn")
        except Exception:  # noqa: BLE001
            pass
    try:
        # 只在"中文之间"把半角标点换成全角，避免破坏英文/数字内容
        t = re.sub(rf"([{_CJK}]),(?=\s*[{_CJK}]?)", r"\1，", t)
        t = re.sub(rf"([{_CJK}])\.(?=\s*[{_CJK}]?)", r"\1。", t)
        t = re.sub(rf"([{_CJK}])\?(?=\s*[{_CJK}]?)", r"\1？", t)
        t = re.sub(rf"([{_CJK}])!(?=\s*[{_CJK}]?)", r"\1！", t)
        t = re.sub(rf"([{_CJK}]);(?=\s*[{_CJK}]?)", r"\1；", t)
        t = re.sub(rf"([{_CJK}]):(?=\s*[{_CJK}]?)", r"\1：", t)
    except Exception:  # noqa: BLE001
        pass
    return t


def _is_degenerate(t: str) -> bool:
    """检测 ASR 的重复循环幻觉，例如一大串 "эээээээээ" 或字符种类极少的输出。"""
    if len(t) < 8:
        return False
    best = run = 1
    for i in range(1, len(t)):
        if t[i] == t[i - 1]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    if best >= 9:
        return True
    return len(set(t)) / len(t) < 0.12


def log(msg: str = "") -> None:
    print(msg, flush=True)
    if _LOG_FH is not None:
        try:
            _LOG_FH.write(msg + "\n")
            _LOG_FH.flush()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# HuggingFace 下载源：自动挑一个通的
# ----------------------------------------------------------------------------
# 官方源和国内镜像各有各的连不通场景，所以两边都试，谁通用谁。
# 探测是懒加载的：模型已经在本地缓存时压根不会触发，不拖慢启动。
_HF_CHOICE = None
_HF_ENDPOINTS = (
    ("https://huggingface.co", "huggingface.co"),
    ("https://hf-mirror.com", "hf-mirror.com"),
)
# 是不是用户自己指定的源？必须在程序动 os.environ 之前问一次并记下来。
# 不能每次去读 os.environ —— 我们自己也往里写，写完就分不清是谁设的了，
# 结果就是只有第一次加载会做失败切换，后面全都不切。
_HF_USER_SET = bool(os.environ.get("HF_ENDPOINT"))

# 探测放在后台线程里跑：import 的时候顺手起一个，等真的要下模型时通常早就
# 探完了，所以对启动时间是 0 开销；同时也不用每次加载都傻等两秒超时。
_HF_PROBE_URL = None
_HF_PROBE_DONE = threading.Event()


def _hf_probe_worker() -> None:
    global _HF_PROBE_URL
    import socket

    for url, host in _HF_ENDPOINTS:
        try:
            socket.create_connection((host, 443), timeout=2.0).close()
            _HF_PROBE_URL = url
            break
        except OSError:
            continue
    if _HF_PROBE_URL is None:
        _HF_PROBE_URL = _HF_ENDPOINTS[0][0]  # 都不通，先按官方源报错
    _HF_PROBE_DONE.set()


if not _HF_USER_SET:
    threading.Thread(target=_hf_probe_worker, name="hf-probe",
                     daemon=True).start()


def _pick_hf_endpoint() -> str:
    """选一个能连上的 HF 源，写进 HF_ENDPOINT，并记住结果。"""
    global _HF_CHOICE
    if _HF_CHOICE is not None:
        return _HF_CHOICE

    if _HF_USER_SET:
        _HF_CHOICE = os.environ["HF_ENDPOINT"]
        return _HF_CHOICE

    # 后台探测一般已经完了；万一没有（比如启动后立刻就加载模型），
    # 等一小会儿，别无限等。
    _HF_PROBE_DONE.wait(timeout=5.0)
    _HF_CHOICE = _HF_PROBE_URL or _HF_ENDPOINTS[0][0]
    os.environ["HF_ENDPOINT"] = _HF_CHOICE
    return _HF_CHOICE


def hf_load(fn, *args, **kwargs):
    """加载 HuggingFace 模型，连不上就自动换个源再来一次。

    调用点把要加载的模型原样传进来：
        hf_load(AutoModelForSeq2SeqLM.from_pretrained, "某个/模型")

    用户显式设了 HF_ENDPOINT 的话就完全照办，不做任何自动切换 —— 免得
    「我说了用某个源」结果程序偷偷换了另一个，排查起来莫名其妙。
    """
    if _HF_USER_SET:
        return fn(*args, **kwargs)

    # ① 先试**纯离线**（只用本地缓存）。
    #
    #    这一步必须排在最前面。模型下过一次就躺在本地缓存里了，但
    #    `from_pretrained` **即使缓存命中也会联网**去解析 revision 和元数据 ——
    #    网络一抖整个加载就失败。
    #
    #    实测代价：网络不通时先试两个源会各等一次超时，**共 107 秒**才回退
    #    成功。而翻译模型是后台加载的，那 107 秒里**所有译文都是空的** ——
    #    用户看到的就是"运行中有些段没有译文"。
    #    先查缓存的话，缓存命中瞬间返回，压根不碰网络。
    #
    #    ⚠️ 只能用 `local_files_only=True`（每次调用都生效），不能用
    #    `HF_HUB_OFFLINE=1` 环境变量 —— 那个是 huggingface_hub 在 import
    #    时读一次就定死的，之后再设没用（我第一版就栽在这，回退悄悄失效）。
    if "local_files_only" not in kwargs:
        try:
            return fn(*args, local_files_only=True, **kwargs)
        except TypeError:
            pass          # 这个函数不吃这个参数
        except Exception:
            pass          # 缓存里没有 -> 只能走网络

    # ② 缓存里没有，才联网去下。
    #    先探一次，把大概率通的那个排在前面 —— 否则国内用户每次都要先等
    #    huggingface.co 超时一轮才轮到镜像，白等几十秒。
    preferred = _pick_hf_endpoint()
    order = [preferred] + [u for u, _ in _HF_ENDPOINTS if u != preferred]

    last = None
    for url in order:
        os.environ["HF_ENDPOINT"] = url
        try:
            result = fn(*args, **kwargs)
            global _HF_CHOICE
            _HF_CHOICE = url
            return result
        except Exception as exc:  # noqa: BLE001
            last = exc
            if len(order) > 1:
                log(f"  [hf] {url} 取不到模型（{type(exc).__name__}），换下一个源…")
    raise last


# ----------------------------------------------------------------------------
# 1. 流式重采样
# ----------------------------------------------------------------------------
class StreamResampler:
    """任意采样率单声道 float32 -> 16 kHz。整数倍用 FIR 抽取，否则线性插值。"""

    def __init__(self, in_rate: int, out_rate: int = SR):
        self.ratio = in_rate / out_rate
        self.integer = (in_rate % out_rate == 0)
        self.step = in_rate // out_rate if self.integer else 0
        self.tail = np.zeros(0, dtype=np.float32)
        self.pos = 0.0
        if self.integer and self.step > 1:
            taps = 8 * self.step + 1
            n = np.arange(taps) - (taps - 1) / 2
            h = np.sinc(2 * (0.5 / self.step) * n) * np.hamming(taps)
            self.fir = (h / h.sum()).astype(np.float32)
        else:
            self.fir = None

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.fir is not None:
            buf = np.concatenate([self.tail, x]) if self.tail.size else x
            need = len(self.fir)
            if buf.size < need:
                self.tail = buf
                return np.zeros(0, dtype=np.float32)
            y = np.convolve(buf, self.fir, mode="valid")
            self.tail = buf[-(need - 1):].copy()
            return y[:: self.step].astype(np.float32)
        if self.tail.size:
            x = np.concatenate([self.tail, x])
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        n_out = int((x.size - self.pos) / self.ratio)
        if n_out <= 0:
            self.tail = x
            return np.zeros(0, dtype=np.float32)
        idx = self.pos + np.arange(n_out) * self.ratio
        out = np.interp(idx, np.arange(x.size), x).astype(np.float32)
        self.pos = idx[-1] + self.ratio
        keep = int(self.pos)
        self.tail = x[keep:].copy() if keep < x.size else np.zeros(0, dtype=np.float32)
        self.pos -= keep
        return out


# ----------------------------------------------------------------------------
# 2. VAD 分段（sherpa-onnx VAD + 人工静音注入实现强制切断）
# ----------------------------------------------------------------------------
class VadSegmenter:
    """
    用 sherpa-onnx 的 silero VAD（已验证可靠）。
    它的 max_speech_duration 不生效，因此我们自己实现强制切断：
    当检测到连续有声时长超过 max_speech 时，向 VAD 注入一小段人工静音，
    迫使它立即收尾当前语音段。
    """

    def __init__(self, model_path: str, frame: int = 512, min_speech: float = 0.20,
                 min_silence: float = 0.20, max_speech: float = 2.2, threshold: float = 0.5,
                 energy_fallback: bool = True):
        import sherpa_onnx

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"VAD 模型不存在: {model_path}")
        cfg = sherpa_onnx.VadModelConfig()
        # 显式钉 CPU：macOS 上 onnxruntime 可能挑 CoreML EP，而这类模型
        # 在 CoreML 上跑不起来的例子已经踩过一次（见 GigaAMASR.load）。
        # 默认就是 cpu，写出来是为了别哪天被环境改掉。
        cfg.provider = "cpu"
        cfg.silero_vad.model = model_path
        cfg.silero_vad.threshold = threshold
        cfg.silero_vad.min_silence_duration = min_silence
        cfg.silero_vad.min_speech_duration = min_speech
        cfg.silero_vad.max_speech_duration = 1800.0   # 交给我们自己控制
        cfg.silero_vad.window_size = frame
        cfg.sample_rate = SR

        self.vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=300)
        self.frame = frame
        self.max_speech = max_speech
        # 注入的人工静音要明显长于 min_silence，才能可靠地逼 VAD 收尾
        self.sil_frames = max(2, int((min_silence + 0.40) * SR / frame))
        self.min_seg = int(0.25 * SR)
        self.speech_run = 0.0
        self.dip = 0.0
        self.since_emit = 0.0
        self.n_force = 0
        self.n_silence = 0
        self.n_quiet_cut = 0
        # 自己留一份最近音频：万一 VAD 判不出语音（音乐 / 非语音），用它兜底出段
        self.pending: list = []
        self.pending_len = 0
        self.n_energy = 0
        self.seq = 0                 # 每出一段 +1；用于丢弃"过期"的临时结果
        self.energy_fallback = bool(energy_fallback)

    def snapshot(self, min_sec: float = 0.7):
        """当前正在累积的语音（供流式临时结果用）。

        返回 (audio, seq)；不在说话或太短则返回 None。
        seq 用于判断：算完临时结果时这一段是否已经结束（结束了就丢弃结果）。
        """
        # 注意：判断"正在说话"要用 speech_run（能量累积），
        # 不能用 in_speech —— 那是早期手写 VAD 版本的遗留属性，本类里并不存在。
        if self.speech_run <= 0.0 or self.pending_len < int(min_sec * SR):
            return None
        try:
            return np.concatenate(self.pending).astype(np.float32), self.seq
        except Exception:  # noqa: BLE001
            return None

    def _drain(self, audio_t: float):
        """取出 VAD 已收尾的语音段，并计算每个切片的真实等待时间。"""
        out = []
        while not self.vad.empty():
            seg = np.array(self.vad.front.samples, dtype=np.float32)
            self.vad.pop()
            seg_start = audio_t - seg.size / SR
            off = 0
            chunks = self._split(seg)
            for i, chunk in enumerate(chunks):
                c_start = seg_start + off / SR
                off += chunk.size
                # 该切片的末尾到"实际被交付"之间的等待 —— 这才是真实延迟的隐藏部分
                wait = max(0.0, audio_t - (c_start + chunk.size / SR))
                out.append((chunk, c_start, wait, i < len(chunks) - 1))
            self.seq += 1
            self.since_emit = 0.0
            self.speech_run = 0.0
            self.dip = 0.0
        return out

    def _quietest_cut(self, seg: np.ndarray, lo: int, hi: int) -> int:
        """在 [lo, hi) 里找能量最低的 20ms 窗口中心，作为切点。

        死板地按固定时长切会切在词中间（曾把残缺的 "кот" 译成「猫」）；
        在附近找个安静位置切，效果好得多。
        """
        w = int(0.02 * SR)
        if hi - lo < w * 2:
            return hi
        hop = max(1, w // 2)
        best, best_i = None, hi
        for i in range(lo, hi - w, hop):
            e = float(np.mean(seg[i:i + w] ** 2))
            if best is None or e < best:
                best, best_i = e, i + w // 2
        self.n_quiet_cut += 1
        return best_i

    def _split(self, seg: np.ndarray):
        """超长段切分。切点选在低能量处，避免切在词中间。"""
        max_n = int(self.max_speech * SR)
        if seg.size <= int(max_n * 1.2):
            return [seg] if seg.size >= self.min_seg else []
        parts = []
        start = 0
        while seg.size - start > max_n * 1.2:
            lo = start + int(max_n * 0.75)
            hi = min(start + int(max_n * 1.15), seg.size - self.min_seg)
            cut = self._quietest_cut(seg, lo, hi) if hi > lo else start + max_n
            parts.append(seg[start:cut])
            start = cut
        tail = seg[start:]
        if tail.size >= self.min_seg:
            parts.append(tail)
        return [p for p in parts if p.size >= self.min_seg]

    def feed(self, frame: np.ndarray, audio_t: float):
        frame = np.ascontiguousarray(frame, dtype=np.float32)
        rms = float(np.sqrt(np.mean(frame ** 2))) if frame.size else 0.0
        dt = frame.size / SR

        # 自己留一份最近音频（VAD 判不出语音时用它兜底）
        self.pending.append(frame)
        self.pending_len += frame.size
        cap = int((self.max_speech + 1.2) * SR)
        while self.pending_len > cap and len(self.pending) > 1:
            self.pending_len -= self.pending.pop(0).size

        # 带 hangover 的有声时长累积：句内塞音/闭音造成的短促凹陷不清零，
        # 只有真正的静音间隙（>0.35s）才重置。否则计数永远累不起来。
        if rms > 0.004:
            self.speech_run += dt
            self.dip = 0.0
        else:
            self.dip += dt
            if self.dip >= 0.35:
                self.speech_run = 0.0
        self.since_emit += dt

        # 连续有声达到 max_speech -> 注入人工静音，逼 VAD 立即收尾
        injected = False
        if self.speech_run >= self.max_speech:
            z = np.zeros(self.frame, dtype=np.float32)
            for _ in range(self.sil_frames):
                self.vad.accept_waveform(z)
            self.n_force += 1
            injected = True
            self.speech_run = 0.0

        self.vad.accept_waveform(frame)
        out = self._drain(audio_t)

        if injected:
            self.since_emit = 0.0
            if not out and self.energy_fallback and self.pending_len >= self.min_seg:
                # VAD 全程没判为语音 —— 常见于音乐 / 非语音内容。
                # 用能量兜底自己出段，否则会出现"有声音、进度条在动，却永远没字幕"。
                #
                # ⚠️ 这里必须包成和 _drain() 一样的 4 元组 (chunk, c_start, wait, force)。
                #    调用方是 `for item in feed(): q.put(item)`，而 worker 那边是
                #    `self.handle(*item)`。直接塞裸数组的话，handle() 会收到几万个
                #    位置参数、每段都抛 TypeError 被丢掉 —— 长独白时尤其致命
                #    （实测一场会议触发 42 次，每次都丢一整段字幕）。
                buf = np.concatenate(self.pending).astype(np.float32)
                chunks = self._split(buf)
                seg_start = audio_t - buf.size / SR
                off = 0
                for i, chunk in enumerate(chunks):
                    c_start = seg_start + off / SR
                    off += chunk.size
                    wait = max(0.0, audio_t - (c_start + chunk.size / SR))
                    out.append((chunk, c_start, wait, i < len(chunks) - 1))
                self.n_energy += 1
                self.seq += 1
        if out:
            self.pending = []
            self.pending_len = 0
        elif rms <= 0.004:
            self.n_silence += 1
        return out

    def flush(self, audio_t: float = 0.0):
        self.vad.flush()
        return self._drain(audio_t)

    def progress(self) -> float:
        """当前这一段累积到什么程度（0-1），用于底部进度条。"""
        return min(1.0, self.since_emit / max(self.max_speech, 1e-6))



# ---------------------------------------------------------------------------
# 3. 内置引擎
#
# 全部注册进 engines.REGISTRY。plugins/ 目录里的同名引擎会**覆盖**它们，
# 所以想换掉某个内置引擎，只要在插件里用同样的名字注册即可。
# ---------------------------------------------------------------------------
import engines as _eng
from engines import ASREngine, LIDEngine, MTEngine, register_asr, register_lid, register_mt


# ===========================================================================
# 语音识别引擎
# ===========================================================================
@register_asr("sensevoice")
class SenseVoiceASR(ASREngine):
    """阿里 SenseVoice —— 非自回归 CTC，没有 Whisper 的 30 秒固定编码器。"""

    description = "SenseVoice（中/英/日/韩/粤），实测比 whisper-small 快约 14 倍"
    languages = ("zh", "en", "ja", "ko", "yue")

    def load(self, cfg: dict) -> None:
        import sherpa_onnx

        d = cfg.get("model_dir") or os.path.join(HERE, "models", "sensevoice")
        self.rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=os.path.join(d, "model.int8.onnx"),
            tokens=os.path.join(d, "tokens.txt"),
            num_threads=int(cfg.get("num_threads", 4)),
            provider=cfg.get("provider", "cpu"),   # 同上：钉死 CPU
            use_itn=bool(cfg.get("use_itn", True)),
            language=cfg.get("language", "auto"),
            debug=False,
        )

    def transcribe(self, audio: np.ndarray, lang: str) -> str:
        st = self.rec.create_stream()
        st.accept_waveform(SR, audio)
        self.rec.decode_stream(st)
        return (st.result.text or "").strip()


@register_asr("gigaam")
class GigaAMASR(ASREngine):
    """Sber GigaAM-v3 —— 俄语专用，subsampling_factor=4 + CTC，天然低延迟。"""

    description = "GigaAM-v3（俄语/英语），实测比 Whisper 快 10–18 倍且更准"
    languages = ("ru", "en")

    def load(self, cfg: dict) -> None:
        import onnx_asr

        # 显式指定 CPU 执行提供器 —— 不加这句在 macOS 上会出问题：
        # onnxruntime 在那里会挑 CoreML EP，而 GigaAM 的模型在 CoreML 上
        # 跑不起来，每段都报
        #     Error executing model: Unable to compute the prediction using
        #     a neural network model (error code: -1)
        # 于是**所有俄语段都变成「（未识别到内容）」**，而且报错刷满屏幕。
        # 指定 CPU 后与 Windows 行为一致，也避免这类平台差异。
        self.m = hf_load(onnx_asr.load_model,
                         cfg.get("model", "gigaam-v3-e2e-rnnt"),
                         providers=["CPUExecutionProvider"])

    def transcribe(self, audio: np.ndarray, lang: str) -> str:
        r = self.m.recognize(audio)
        if isinstance(r, (list, tuple)):
            r = r[0] if r else ""
        return str(r).strip()


@register_asr("whisper")
class WhisperASR(ASREngine):
    """faster-whisper —— 覆盖约 99 种语言，作为通用兜底。

    注意：Whisper 的编码器**固定处理 30 秒窗口**，所以短分段的 RTF 会很高
    （实测 3.5 秒分段 RTF≈1.1，比实时还慢）。能用专用引擎就别用它。
    """

    description = "faster-whisper（约 99 种语言，通用兜底；短分段较慢）"
    languages = ()

    def load(self, cfg: dict) -> None:
        from faster_whisper import WhisperModel

        self.m = hf_load(
            WhisperModel,
            cfg.get("model", "Systran/faster-whisper-small"),
            device="cpu",
            compute_type=cfg.get("compute_type", "int8"),
            cpu_threads=int(cfg.get("cpu_threads", 4)),
        )
        # 是否支持限制生成长度 —— 用于压制重复幻觉导致的解码失控
        self._cap_ok = "max_new_tokens" in inspect.signature(
            self.m.transcribe).parameters
        self._prompt = cfg.get("initial_prompt", "以下是普通话的句子。")

    def transcribe(self, audio: np.ndarray, lang: str) -> str:
        kw = dict(beam_size=1, language=lang, condition_on_previous_text=False,
                  no_speech_threshold=0.6, log_prob_threshold=-1.0, temperature=0.0)
        if lang == "zh":          # 中文提示只喂给中文，避免污染其它语言
            kw["initial_prompt"] = self._prompt
        if self._cap_ok:
            kw["max_new_tokens"] = max(16, int(len(audio) / SR * 12))
        segs, _ = self.m.transcribe(audio, **kw)
        t = "".join(s.text for s in segs).strip()
        return _to_simplified(t) if lang == "zh" else t

    def score(self, audio: np.ndarray, lang: str):
        """返回 (文本, 平均对数概率)。用于低置信度时的语种投票重排。"""
        kw = dict(beam_size=1, language=lang, condition_on_previous_text=False,
                  no_speech_threshold=0.6, log_prob_threshold=-1.0, temperature=0.0)
        if lang == "zh":
            kw["initial_prompt"] = self._prompt
        segs = list(self.m.transcribe(audio, **kw)[0])
        text = "".join(s.text for s in segs).strip()
        if not segs or not text:
            return text, -9.9
        w = sum(len(s.text) for s in segs) or 1
        return text, sum(s.avg_logprob * len(s.text) for s in segs) / w


# ===========================================================================
# 翻译引擎
# ===========================================================================
# T5 是共享实例：t5 与 opus_pivot 都用它，避免加载两份（每份约 9 秒）
_T5 = {
    "inst": None, "tok": None, "torch": None, "model": None, "beam": 2,
    "ready": False, "failed": False,
    "lock": threading.Lock(), "event": threading.Event(),
}


def t5_warm(model: str, beam: int = 2) -> None:
    """后台加载 T5（含 torch/transformers 导入，约 9 秒）。"""
    if _T5["ready"] or _T5["failed"]:
        return
    with _T5["lock"]:
        if _T5["ready"] or _T5["failed"]:
            return
        try:
            t0 = time.perf_counter()
            log("加载 翻译模型 (T5) ...")
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            torch.set_num_threads(4)
            _T5["torch"] = torch
            _T5["tok"] = hf_load(AutoTokenizer.from_pretrained, model)
            _T5["inst"] = hf_load(AutoModelForSeq2SeqLM.from_pretrained, model)
            _T5["inst"].eval()
            _T5["beam"] = max(1, int(beam))
            _T5["model"] = model
            _T5["ready"] = True
            log(f"翻译模型就绪（{time.perf_counter()-t0:.1f}s，beam={_T5['beam']}）")
        except Exception as exc:  # noqa: BLE001
            log(f"[warn] T5 加载失败: {type(exc).__name__}: {str(exc)[:110]}")
            log("        → 之后所有段落都会「有原文、没有译文」，"
                "字幕里会标「翻译模型不可用」")
            log("        → 常见原因：模型没下全（网络断过）。"
                "重新双击一次启动脚本会让它补齐再试。")
            _T5["failed"] = True
        finally:
            _T5["event"].set()


def t5_ready(wait: float = 0.0) -> bool:
    """wait>0 时最多等这么多秒 —— 有界等待，避免单段被加载卡住 20 多秒。"""
    if _T5["ready"]:
        return True
    if _T5["failed"]:
        return False
    if wait > 0:
        _T5["event"].wait(timeout=wait)
    return _T5["ready"]


def t5_state() -> str:
    """T5 现在处于什么状态：ready / loading / failed。

    为什么要单独问这个：**"翻译模型还在后台加载"和"翻译模型加载失败"
    表现完全一样 —— 都是只有原文、没有译文**。但一个等一下就好、
    另一个得去看日志。静默留白会让人以为是 bug，所以要把这两种分开说。
    """
    if _T5["ready"]:
        return "ready"
    if _T5["failed"]:
        return "failed"
    return "loading"


def t5_run(inp: str, cap: int) -> str:
    b = _T5["tok"]([inp], return_tensors="pt", truncation=True, max_length=512)
    with _T5["torch"].inference_mode():
        g = _T5["inst"].generate(**b, max_new_tokens=cap,
                                 num_beams=_T5["beam"], do_sample=False)
    return _T5["tok"].batch_decode(g, skip_special_tokens=True)[0].strip()


@register_mt("t5")
class T5MT(MTEngine):
    """utrobinmv T5 —— en/ru → zh 直译。比 NLLB 快 4 倍，且俄语专名正确。"""

    description = "T5（en/ru→zh 直译），快且俄语专有名词准"
    languages = ("en", "ru")

    def load(self, cfg: dict) -> None:
        self.model = cfg.get("model", "utrobinmv/t5_translate_en_ru_zh_small_1024")
        self.beam = int(cfg.get("beam", 2))

    def warm(self) -> None:
        t5_warm(self.model, self.beam)

    def translate(self, text: str, lang: str) -> str:
        if not t5_ready(wait=2.0):
            return ""
        cap = min(200, max(24, len(text) * 3))
        return _to_simplified(t5_run("translate to zh: " + text, cap))


@register_mt("opus_pivot")
class OpusPivotMT(MTEngine):
    """先 opus 译成英文，再交给 T5 —— 用于 T5 不支持的语种（目前是土耳其语）。"""

    description = "opus-mt-tr-en + T5 两段中转（土耳其语等 T5 不支持的语种）"
    languages = ("tr",)

    def load(self, cfg: dict) -> None:
        self.model = cfg.get("model", "Helsinki-NLP/opus-mt-tr-en")
        self.t5_model = cfg.get("t5_model", "utrobinmv/t5_translate_en_ru_zh_small_1024")
        self.beam = int(cfg.get("beam", 2))
        self.tok = None
        self.m = None
        self._torch = None
        self._lock = threading.Lock()

    def _load_opus(self) -> None:
        if self.m is not None:
            return
        with self._lock:
            if self.m is not None:
                return
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            torch.set_num_threads(4)
            self._torch = torch
            self.tok = hf_load(AutoTokenizer.from_pretrained, self.model)
            self.m = hf_load(AutoModelForSeq2SeqLM.from_pretrained, self.model)
            self.m.eval()

    def warm(self) -> None:
        try:
            self._load_opus()
        except Exception as exc:  # noqa: BLE001
            log(f"  [warn] {self.model} 加载失败: {str(exc)[:90]}")
        t5_warm(self.t5_model, self.beam)

    def translate(self, text: str, lang: str) -> str:
        self._load_opus()
        cap = min(200, max(24, len(text) * 3))
        b = self.tok([text], return_tensors="pt", truncation=True, max_length=512)
        with self._torch.inference_mode():
            g = self.m.generate(**b, max_new_tokens=cap, num_beams=1, do_sample=False)
        en = self.tok.batch_decode(g, skip_special_tokens=True)[0].strip()
        if not t5_ready(wait=2.0):
            return ""
        return _to_simplified(t5_run("translate to zh: " + en, cap))


@register_mt("nllb")
class NLLBMT(MTEngine):
    """NLLB-200 —— 200 语种直连中文。**按需加载**，只有选了它才下载。

    ⚠️ 模型许可是 CC-BY-NC-4.0，**仅限非商业使用**。本项目不打包该模型，
    由用户自行下载。
    """

    description = "NLLB-200（200 语种→中文，按需加载；模型为 CC-BY-NC 非商业）"
    languages = ()

    def load(self, cfg: dict) -> None:
        self.model = cfg.get("model", "facebook/nllb-200-distilled-600M")
        self.inst = None
        self.tok = None
        self.zh = None
        self.torch = None
        self.failed = False
        self.lock = threading.Lock()

    def _ensure(self) -> bool:
        if self.inst is not None:
            return True
        if self.failed:
            return False
        with self.lock:
            if self.inst is not None or self.failed:
                return self.inst is not None
            try:
                log(f"首次遇到非常用语言，加载 NLLB-200（约 2.4GB，仅需一次）…")
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                torch.set_num_threads(4)
                self.torch = torch
                self.tok = hf_load(AutoTokenizer.from_pretrained, self.model,
                                   src_lang="eng_Latn")
                self.inst = hf_load(AutoModelForSeq2SeqLM.from_pretrained,
                                    self.model)
                self.inst.eval()
                self.zh = self.tok.convert_tokens_to_ids("zho_Hans")
                log("NLLB-200 就绪")
                return True
            except Exception as exc:  # noqa: BLE001
                log(f"[warn] NLLB 加载失败: {type(exc).__name__}: {str(exc)[:110]}")
                self.failed = True
                return False

    def translate(self, text: str, lang: str) -> str:
        code = NLLB_CODE.get(lang)
        if code is None or not self._ensure():
            return ""
        cap = min(200, max(24, len(text) * 3))
        try:
            try:
                self.tok.src_lang = code
                b = self.tok([text], return_tensors="pt", truncation=True, max_length=512)
            except Exception:  # noqa: BLE001
                b = self.tok([text], return_tensors="pt", truncation=True,
                             max_length=512, src_lang=code)
            with self.torch.inference_mode():
                g = self.inst.generate(**b, forced_bos_token_id=self.zh,
                                       max_new_tokens=cap, num_beams=1, do_sample=False)
            return _to_simplified(
                self.tok.batch_decode(g, skip_special_tokens=True)[0].strip())
        except Exception as exc:  # noqa: BLE001
            log(f"[warn] NLLB 翻译失败({lang}): {type(exc).__name__}: {str(exc)[:80]}")
            return ""


# ===========================================================================
# 语种识别引擎
# ===========================================================================
@register_lid("whisper_tiny")
class WhisperTinyLID(LIDEngine):
    """faster-whisper-tiny 做语种识别（约 0.4s/次，含 30 秒窗口的固定开销）。"""

    description = "faster-whisper-tiny 语种识别（覆盖约 99 种语言）"

    def load(self, cfg: dict) -> None:
        from faster_whisper import WhisperModel

        self.m = hf_load(
            WhisperModel,
            cfg.get("model", "Systran/faster-whisper-tiny"),
            device="cpu",
            compute_type=cfg.get("compute_type", "int8"),
            cpu_threads=int(cfg.get("cpu_threads", 4)),
        )

    def detect_probs(self, audio: np.ndarray) -> list:
        a = audio[: SR * 5] if audio.size > SR * 5 else audio
        res = self.m.detect_language(a)
        allp = res[2] if len(res) > 2 else None
        if allp:
            return [(x[0], float(x[1])) for x in allp]
        return [(res[0], float(res[1]))]

    def detect(self, audio: np.ndarray) -> tuple:
        a = audio[: SR * 5] if audio.size > SR * 5 else audio
        res = self.m.detect_language(a)
        return res[0], float(res[1])

    def score(self, audio: np.ndarray, lang: str):
        """用这个**小模型**给某语种打分，用于低置信度时的语种投票重排。

        用 tiny 而不是正式引擎：编码器小 9 倍，投票够用且便宜得多
        （曾用 whisper-small 跑两遍投票，单段被拖到 3.4 秒）。
        """
        segs = list(self.m.transcribe(
            audio, beam_size=1, language=lang, condition_on_previous_text=False,
            no_speech_threshold=0.6, log_prob_threshold=-1.0, temperature=0.0)[0])
        text = "".join(s.text for s in segs).strip()
        if not segs or not text:
            return text, -9.9
        w = sum(len(s.text) for s in segs) or 1
        return text, sum(s.avg_logprob * len(s.text) for s in segs) / w


# ===========================================================================
# 模型路由
# ===========================================================================
class Models:
    """
    按 engines.json 的路由把请求分发到各引擎，并保持**按需加载**。

    · 语种 -> 识别引擎 / 翻译引擎 的映射全部来自配置，不写死在代码里
    · 没被选中的语种，对应引擎根本不会加载（启动更快、内存更省）
    · plugins/ 里的同名引擎会覆盖内置的同名引擎
    """

    def __init__(self, args, on_progress=None):
        self.langs = tuple(x.strip() for x in
                           str(getattr(args, "langs", "zh,en,ru")).split(",") if x.strip())
        self.ru_prior = float(getattr(args, "ru_prior", 0.0) or 0.0)
        self.conf_threshold = float(getattr(args, "lid_conf", 0.7) or 0.7)
        # 主导语种先验：最近 lid_window 段的语种分布，作为低置信度时的加权。
        # 这是防"系统性判错"的，和 _stabilize 的"防抖动"是两件事。
        self.lang_hist = deque(
            maxlen=max(2, int(getattr(args, "lid_window", 40) or 40)))
        self.lid_prior = float(getattr(args, "lid_prior", 0.6) or 0.0)
        # LID 不必每段都跑：实测它占「识别+转写」的 70%（244ms/351ms）。
        # 详见 _lid_fast_ok()。
        self.lid_every = max(1, int(getattr(args, "lid_every", 3) or 3))
        self._lid_since = 0
        self._lid_force = True      # 第一段一定要真跑一次

        cfg = _eng.load_config(getattr(args, "engines_config", None))
        self.cfg = cfg
        opts = cfg.get("engine_options", {})
        loaded = _eng.load_plugins(os.path.join(HERE, "plugins"))
        if loaded:
            log(f"已加载插件: {', '.join(loaded)}")

        langs = set(self.langs)
        self.only_lang = next(iter(langs)) if len(langs) == 1 else None
        self.lid_name = cfg.get("lid")
        self.need_lid = bool(len(langs) > 1 and self.lid_name)

        # 语种 -> 引擎名
        self.asr_map = {l: _eng.pick(cfg.get("asr", {}), l) for l in self.langs}
        self.need_mt = bool(langs - {"zh"})
        # 中文是目标语言，不需要翻译引擎（不给它分配，避免无谓实例化 NLLB）
        self.mt_map = ({l: _eng.pick(cfg.get("mt", {}), l)
                       for l in self.langs if l != "zh"} if self.need_mt else {})

        log(f"支持的语种: {list(self.langs)}")
        log("识别路由: " + ", ".join(f"{k}→{v}" for k, v in self.asr_map.items()))
        if self.need_mt:
            log("翻译路由: " + ", ".join(f"{k}→{v}" for k, v in self.mt_map.items()))
        else:
            log("只选中文，无需翻译模型")

        def step(msg):
            log(msg)
            if on_progress:
                try:
                    on_progress(msg)
                except Exception:
                    pass

        t0 = time.perf_counter()

        # ---- 只实例化用得到的引擎 ----
        self.asr_engines = {}
        for name in dict.fromkeys(self.asr_map.values()):     # 去重且保序
            if not name:
                continue
            step(f"加载 识别引擎 {name} ...")
            try:
                self.asr_engines[name] = _eng.create("asr", name, opts)
            except Exception as exc:  # noqa: BLE001
                log(f"  [warn] 识别引擎 {name} 加载失败: {type(exc).__name__}: {str(exc)[:110]}")

        self.mt_engines = {}
        for name in dict.fromkeys(self.mt_map.values()):
            if not name:
                continue
            step(f"加载 翻译引擎 {name} ...")
            try:
                self.mt_engines[name] = _eng.create("mt", name, opts)
            except Exception as exc:  # noqa: BLE001
                log(f"  [warn] 翻译引擎 {name} 加载失败: {type(exc).__name__}: {str(exc)[:110]}")

        self.lid = None
        if self.need_lid:
            step(f"加载 语种识别 {self.lid_name} ...")
            try:
                self.lid = _eng.create("lid", self.lid_name, opts)
            except Exception as exc:  # noqa: BLE001
                log(f"  [warn] 语种识别加载失败，改为单语种模式: {str(exc)[:90]}")
                self.lid = None
        else:
            log(f"跳过语种识别（{'单语种' if self.only_lang else '配置为 null'}）")

        # 状态
        self.infer_lock = threading.RLock()
        self.last_lang = None
        self.n_ctx = 0
        self.n_ctx_fail = 0
        self.n_mt_pending = 0
        self.mt_context = bool(getattr(args, "mt_context", False))

        # 语种粘滞（见 _stabilize）：hold_lang 是当前认账的语种，
        # hold_streak 是"连续多少段低置信度地想换成别的语种"。
        self.hold_lang = None
        self.hold_streak = 0
        self.lid_hold = max(1, int(getattr(args, "lid_hold", 2) or 2))
        # 路由告警只提示一次，否则每个片段刷一行把日志淹了
        self._route_warned: set = set()

        step(f"模型就绪（共 {time.perf_counter()-t0:.1f}s）")

    # ---------------- 预热 ----------------
    def warm_mt(self) -> None:
        """后台预热翻译引擎（T5 含 torch 导入约 9s，不该阻塞字幕启动）。

        注意：**加载完成之前那几段会只有原文、没有译文**（translate() 里
        t5_ready 有界等待，等不到就先返回空）。这个行为本身没问题 ——
        为了不阻塞字幕启动，值得。但必须让用户知道，否则会以为是 bug。
        所以这里明确说一句，字幕那边也会标「翻译模型加载中…」。
        """
        log("  翻译模型后台加载中（约 10 秒）—— 这期间的段落只显示原文，"
            "就绪后自动恢复")
        for eng in self.mt_engines.values():
            try:
                eng.warm()
            except Exception:  # noqa: BLE001
                pass

    # ---------------- 语种识别 ----------------
    def detect_lang(self, audio: np.ndarray):
        """返回 (语种, 原始置信度, 未支持语种提示, 候选列表)。

        这里有一条**快速路径**：语种不会每句变，所以不必每段都跑 LID。

        为什么这条很重要：实测 LID（Whisper-tiny）单次要 **244ms**，而整段
        「识别+转写」是 351ms —— 也就是说 **70% 的时间花在语种识别上**，
        真正的识别（SenseVoice）只要 107ms。根因还是 Whisper 那个固定
        30 秒编码器：2 秒的音频也要付满一整趟编码成本。

        快速路径下直接沿用上一个稳定语种、并当作高置信度返回，
        于是连"低置信度重排"也不会触发（那一步每段还要 256ms，最多 3 次）。
        """
        if self._lid_fast_ok():
            return (self.hold_lang, 0.95, None, [(self.hold_lang, 0.95)])
        if self.lid is None:
            return self.only_lang, 1.0, None, [(self.only_lang, 1.0)]
        self._lid_since = 0
        try:
            probs = self.lid.detect_probs(audio)
        except Exception:  # noqa: BLE001
            return self.langs[0], 0.0, None, [(self.langs[0], 0.0)]
        cand = {l: 0.0 for l in self.langs}
        for name, p in probs:
            if name in cand:
                cand[name] = p
        scored = dict(cand)
        # 主导语种先验：最近一段时间里哪个语种占多数，就给谁加成。
        #
        # 为什么必须有这个：只靠「上一段」粘滞（_stabilize）只能防**抖动**，
        # 防不住**系统性漂移**。实测一场俄语为主的会议里 538 段被判成 en ——
        # Whisper-tiny 在远场 / 压缩音频上会把俄语听成英语。而 en 会路由到
        # SenseVoice（不支持俄语），它吐出一串"看着像正常英文"的垃圾，再经
        # en→T5→zh 变成"看着很正常"的中文错译 —— 屏幕上完全看不出问题。
        #
        # 会议里语种不会每句变，所以"最近 N 段的分布"是很强的先验。
        # 注意：置信度高时先验压不过它（en 0.95 仍然赢），只有本来就摇摆
        # 的低置信度段才会被拉回来 —— 正好是我们想修的那部分。
        if self.lid_prior > 0 and self.lang_hist:
            n = len(self.lang_hist)
            counts: dict = {}
            for l in self.lang_hist:
                counts[l] = counts.get(l, 0) + 1
            for l, c in counts.items():
                # 至少出现 2 次才算"有证据"，免得刚启动时被单段带偏
                if l in scored and c >= 2:
                    scored[l] += self.lid_prior * (c / n)
        # 固定加成（可选）。保留原来那条防护：只有本来就有一点证据时才加，
        # 否则所有概率都在噪声区间，先验会变成"无脑偏向"，反而制造错误。
        if self.ru_prior > 0 and "ru" in scored and max(cand.values()) >= 0.10:
            scored["ru"] += self.ru_prior
        ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        best = ranked[0]
        g_lang, g_prob = (max(probs, key=lambda x: x[1]) if probs else (best[0], 0.0))
        unsupported = None
        if g_lang not in self.langs and g_prob > max(best[1], 0.25):
            unsupported = f"{g_lang}({g_prob:.2f})"
        return best[0], cand.get(best[0], 0.0), unsupported, \
            [(l, cand.get(l, 0.0)) for l, _ in ranked]

    # ---------------- 识别 ----------------
    def _engine_name(self, lang: str) -> str | None:
        """按语种挑识别引擎，顺带做一次「能力校验」。

        引擎自己声明了会哪些语种（`languages`），但路由表是启动时按配置写死的，
        如果 LID 把一个语种判给了不支持的引擎，就会拿到一堆乱码。
        所以这里再确认一次：引擎声明了能力、而 lang 不在其中 -> 退回 default。

        （注意：这条**挡不住**「俄语被误判成 en」那种情况 —— SenseVoice 确实
        声明支持 en，所以校验会通过。那种要靠 recognize() 的粘滞 + 输出复核。）
        """
        name = (self.asr_map.get(lang)
                or self.asr_map.get(self.langs[0])
                or self.asr_map.get("default"))
        eng = self.asr_engines.get(name)
        if eng is not None and not self._supported(eng, lang):
            fb = self.asr_map.get("default")
            if fb and fb != name and fb in self.asr_engines:
                key = (name, lang)
                if key not in self._route_warned:
                    self._route_warned.add(key)
                    log(f"  [路由] {name} 不支持 {lang} -> 改用 {fb}")
                return fb
        return name

    @staticmethod
    def _supported(eng, lang: str) -> bool:
        """引擎是否支持该语种。

        优先用引擎自己的 `supports()`（engines.Engine 提供的接口，插件可以
        重写它去做更细的判断）；没有就用 `languages` 声明。
        空 `languages` 表示不限制 —— Whisper 那种全语种引擎就是这个语义。
        """
        checker = getattr(eng, "supports", None)
        if callable(checker):
            try:
                return bool(checker(lang))
            except Exception:  # noqa: BLE001
                pass
        sup = getattr(eng, "languages", ()) or ()
        return (not sup) or (lang in sup)

    def _script_mismatch(self, text: str, lang: str = None,
                         low_conf: bool = False) -> bool:
        """识别结果的文字，和"该出什么"对不对得上。分两层：

        A. **出现了没启用的语种的文字**（假名 / 谚文）—— 无条件算错。
           这就是「没开日语却有日语」的直接来源：SenseVoice 构造时写死
           `language="auto"`，遇到它不支持的语种（典型是俄语）时内部判断乱走，
           直接吐日语假名。而我们的 LID 结果按段传不进去
           （实测 `has_option("language")==False`），所以只能事后拦。

        B. **书写系统与判定语种明显不符**（判成中文却整句拉丁字母 / 判成英文
           却整句汉字）—— 只在 `low_conf` 时才查。
           这一层必须有条件：高置信度时该信 LID，而且无条件查会误伤正常情况 ——
           俄罗斯人说 "Google Docs"、中国人说 "OK" 都是纯拉丁，不该被当成乱码。
           低置信度时我们本来就不信它，这时不符才是强信号。
        """
        if not text:
            return False

        # --- A：没启用的语种文字，永远算错 ---
        if "ja" not in self.langs and _RE_KANA.search(text):
            return True
        if "ko" not in self.langs and _RE_HANGUL.search(text):
            return True

        # --- B：只在本来就不可信的时候查。太短的不判（"OK" 这种没法判）---
        if not low_conf or not lang or len(text) < 4:
            return False
        has_latin = bool(_RE_LATIN.search(text))
        has_cjk = bool(_RE_CJK.search(text))
        has_cyr = bool(_RE_CYRILLIC.search(text))
        if lang == "zh":
            return (not has_cjk) and has_latin
        if lang == "ru":
            return (not has_cyr) and (has_latin or has_cjk)
        if lang == "en":
            return has_cjk and (not has_latin)
        return False

    def _fallback_asr(self, audio, lang: str, broken: str) -> str:
        """某个引擎挂了时的兜底：改用 default 引擎再认一次。

        宁可慢一点、质量差一点，也别让整段变成空白 —— 用户看到的是
        "这段没字幕"，而不是"引擎坏了"，前者体验差得多。
        """
        fb = self.asr_map.get("default")
        if not fb or fb == broken:
            return ""
        eng = self.asr_engines.get(fb)
        if eng is None:
            return ""
        try:
            with self.infer_lock:
                text = eng.transcribe(audio, lang) or ""
        except Exception:  # noqa: BLE001
            return ""
        if text:
            key = ("fb", fb, lang)
            if key not in self._route_warned:
                self._route_warned.add(key)
                log(f"  [路由] {broken} 不可用，已用 {fb} 兜底识别 {lang}")
        return text

    def asr(self, audio: np.ndarray, lang: str, low_conf: bool = False) -> str:
        name = self._engine_name(lang)
        eng = self.asr_engines.get(name)
        if eng is None:
            return ""
        with self.infer_lock:
            try:
                text = eng.transcribe(audio, lang) or ""
            except Exception as exc:  # noqa: BLE001
                # 一个引擎坏掉不该让整个语种变哑巴。
                # 实测在 macOS 上 GigaAM 因为走 CoreML EP 而每段都抛异常
                # （见 GigaAMASR.load 的注释），结果所有俄语段都是空的。
                # 所以：报一次（不刷屏）+ 换 default 引擎兜底。
                key = ("fail", name)
                if key not in self._route_warned:
                    self._route_warned.add(key)
                    log(f"  [warn] {name} 识别失败：{type(exc).__name__}: "
                        f"{str(exc)[:90]}")
                    log("         同一引擎只提示这一次；已改用兜底引擎继续。")
                text = self._fallback_asr(audio, lang, name)
                if not text:
                    return ""
        if not self._script_mismatch(text, lang, low_conf):
            return text

        # 输出和假定语种对不上 —— 说明快速路径可能选错了语种。
        # 下一段强制真跑一次 LID，别继续沿用错的。
        self._lid_force = True

        # 串味了。这里**不能**拿原来那个语种再试一次：
        #   1. LID 会"自信地错" —— 实测有置信度 0.72 却把俄语判成 en 的段，
        #      再拿 en 去认只会得到英文垃圾；
        #   2. WhisperASR 是 `language=lang` 直传 faster-whisper 的，传 None
        #      会触发它的"翻译成英文"行为，不是转写。
        # 1) 先用便宜的小模型给**其它已启用语种**打分，挑出最像的那个
        best_lang, best_score = None, None
        for alt_lang in self.langs:
            if alt_lang == lang:
                continue
            # 必须换成**另一个引擎**才有意义。zh/en 都路由到 SenseVoice，
            # 而 SenseVoice 压根不看我们传的语种（构造时写死 auto），再认一遍
            # 只会得到一模一样的输出 —— 那样"复核通过"只是给同一坨乱码换个
            # 语种标签放行，比不修还糟。所以同引擎的候选直接跳过。
            if self._engine_name(alt_lang) == name:
                continue
            alt_text, alt_lp = self._vote(audio, alt_lang)
            if not alt_text or self._script_mismatch(alt_text, alt_lang, low_conf):
                continue
            if best_score is None or alt_lp > best_score:
                best_lang, best_score = alt_lang, alt_lp

        # 2) 用那个语种对应的**正式引擎**重新转写。
        #    小模型只负责选语种，不拿它的文本当结果 —— 它比正式引擎差不少。
        if best_lang is not None:
            alt_name = self._engine_name(best_lang)
            alt_eng = self.asr_engines.get(alt_name)
            if alt_eng is not None:
                try:
                    with self.infer_lock:
                        alt = alt_eng.transcribe(audio, best_lang) or ""
                except Exception:  # noqa: BLE001
                    alt = ""
                if alt and not self._script_mismatch(alt, best_lang, low_conf):
                    key = ("mismatch", name)
                    if key not in self._route_warned:
                        self._route_warned.add(key)
                        log(f"  [路由] {name} 输出与判定语种不符，"
                            f"已按 {best_lang} 用 {alt_name} 复核")
                    return alt

        key = ("drop", name)
        if key not in self._route_warned:
            self._route_warned.add(key)
            log(f"  [路由] {name} 输出串味且复核也失败，本段丢弃")
        return ""

    def _vote(self, audio: np.ndarray, lang: str):
        """给某语种打分（用于低置信度重排）。

        优先用**语种识别那个 tiny 模型**打分 —— 它便宜得多；
        只有拿不到时才退回正式识别引擎。
        """
        if self.lid is not None and hasattr(self.lid, "score"):
            try:
                with self.infer_lock:
                    return self.lid.score(audio, lang)
            except Exception:  # noqa: BLE001
                pass
        name = self._engine_name(lang)
        eng = self.asr_engines.get(name)
        if eng is None:
            return "", -9.9
        try:
            with self.infer_lock:
                return eng.transcribe(audio, lang) or "", 0.0
        except Exception:  # noqa: BLE001
            return "", -9.9

    def recognize(self, audio: np.ndarray, lang_hint: str = None):
        """识别 + 转写。返回 (语种, 置信度, 未支持提示, 文本, 是否重排过)。

        lang_hint 给「流式临时结果」用：1 秒级短片段 LID 很不可靠，
        沿用上一段的语种更稳（对话里不会每句换语言）。

        这里还带两层「别被 LID 带沟里」的保护，因为会议音频（短、有压缩）
        上 LID 置信度常年只有 0.0x，单段决策基本等于掷骰子：
          1. 重排：低置信度时在**前 3 个候选**之间做一次复核投票
             （原来只比前 2 个，真语种排第 3 就永远没机会）
          2. 粘滞：复核后仍然低置信度的话，沿用上一段的语种；
             只有连续 `lid_hold` 段都指向同一个别的语种才真正切换
        """
        lang, prob, unsupported, cands = self.detect_lang(audio)
        low = prob < self.conf_threshold
        if lang_hint and low:
            return (lang_hint, prob, unsupported,
                    self.asr(audio, lang_hint, low), False)

        reranked = False
        if self.lid is not None and low and len(cands) >= 2:
            votes = []
            for l in [c[0] for c in cands[:3]]:
                t, lp = self._vote(audio, l)
                if t:
                    votes.append((l, lp))
            if votes:
                votes.sort(key=lambda x: x[1], reverse=True)
                reranked = votes[0][0] != lang
                lang = votes[0][0]

        lang = self._stabilize(lang, low)
        self.last_lang = lang
        # 记进滚动直方图（用**最终**决定，不是原始 LID 结果）——
        # 否则先验会被自己的误判污染
        if self.lang_hist is not None:
            self.lang_hist.append(lang)
        return (lang, prob, unsupported,
                self.asr(audio, lang, low), reranked)

    def _lid_fast_ok(self) -> bool:
        """这一段的 LID 能不能省掉？

        语种不会每句变，所以没必要每段都跑 —— 而 LID 恰恰是整条链上最贵的
        一环（实测 244ms / 整段 351ms）。

        条件：
          1. 已经有一个稳定语种（hold_lang）
          2. 距上次真正跑 LID 还没到 lid_every 段
          3. 没被"识别结果与语种不符"打过脸（_lid_force）

        安全网：`_script_mismatch` 一旦发现输出和假定语种对不上，就会把
        _lid_force 置起来，下一段立刻恢复跑 LID —— 所以语种真的切换时，
        最多滞后 lid_every 段（默认 3 段，约 6 秒）就会被发现。
        """
        if self.lid is None or self.hold_lang is None:
            return False
        # 用 getattr 兜底：这是热路径，不该因为某个字段没设就整条链崩掉
        if getattr(self, "_lid_force", False):
            self._lid_force = False
            return False
        every = max(1, int(getattr(self, "lid_every", 3) or 3))
        if getattr(self, "_lid_since", 0) >= every:
            return False
        self._lid_since = getattr(self, "_lid_since", 0) + 1
        return True

    def _stabilize(self, lang: str, low: bool) -> str:
        """低置信度时别抖：沿用上一段的语种，连续 N 段一致才认账。

        俄语占多数的会议里，这一条比什么都管用 —— 之前 LID 在 ru/en 之间
        来回跳，路由跟着在 GigaAM（俄语专用）和 SenseVoice（不支持俄语）
        之间跳，所以时好时坏、还冒出假名。
        """
        if not low:
            self.hold_lang, self.hold_streak = lang, 0
            return lang

        if self.hold_lang is None:
            self.hold_lang, self.hold_streak = lang, 0
            return lang

        if lang == self.hold_lang:
            self.hold_streak = 0
            return lang

        self.hold_streak += 1
        if self.hold_streak < max(1, self.lid_hold):
            return self.hold_lang
        self.hold_lang, self.hold_streak = lang, 0
        return lang

    # ---------------- 翻译 ----------------
    def translate(self, text: str, lang: str = "en", prev_src: str = "",
                  prev_zh: str = "") -> str:
        src = (text or "").strip()
        if not src:
            return ""
        name = self.mt_map.get(lang) or self.mt_map.get("default")
        eng = self.mt_engines.get(name) if name else None
        if eng is None:
            nm = LANG_NAME.get(lang, lang)
            return f"[{nm} 无可用翻译引擎]" if lang not in ("zh",) else ""
        with self.infer_lock:
            try:
                out = eng.translate(src, lang) or ""
            except Exception as exc:  # noqa: BLE001
                log(f"  [warn] {name} 翻译失败: {type(exc).__name__}: {str(exc)[:80]}")
                return ""
        if not out and lang not in ("zh",):
            self.n_mt_pending += 1
            # 把"为什么没有译文"直接写在字幕里 —— 静默留白最容易被当成 bug，
            # 而这两种情况的处理方式完全不同（等一下 / 去查日志）。
            if name in ("t5", "opus_pivot"):
                st = t5_state()
                if st == "failed":
                    return "（翻译模型不可用，详见日志）"
                if st == "loading":
                    return "（翻译模型加载中…）"
        return out


# ----------------------------------------------------------------------------
# 4. 处理线程
# ----------------------------------------------------------------------------
class Worker(threading.Thread):
    def __init__(self, models: Models, q: "queue.Queue", stats: dict, lock: threading.Lock,
                 do_translate: bool, silence_wait: float = 0.25, on_segment=None):
        super().__init__(daemon=True)
        self.models, self.q, self.stats, self.lock, self.do_translate = models, q, stats, lock, do_translate
        self.silence_wait = silence_wait
        self.on_segment = on_segment
        self.prev_src = ""
        self.prev_zh = ""
        self.stop_flag = False

    def run(self) -> None:
        while not self.stop_flag:
            try:
                item = self.q.get(timeout=0.3)
            except queue.Empty:
                continue
            if item is None:
                break
            try:
                self.handle(*item)
            except Exception as exc:  # noqa: BLE001
                log(f"  [error] 处理失败: {type(exc).__name__}: {str(exc)[:120]}")

    def handle(self, seg: np.ndarray, seg_start, wait: float, force: bool) -> None:
        dur = seg.size / SR
        rms = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0

        # 太短/太弱的段直接丢，避免 Whisper 在碎音频上幻觉
        if dur < 0.4 or rms < 0.003:
            with self.lock:
                self.stats["skipped"] = self.stats.get("skipped", 0) + 1
            return

        t0 = time.perf_counter()
        lang, prob, unsupported, text, reranked = self.models.recognize(seg)
        t_lid = time.perf_counter() - t0

        # ---- 幻觉防护：0.8 秒的片段不可能吐出几十个字符 ----
        # 实测见过："Эээээээээ…"（93 字符）把 ASR 拖到 5.1s、MT 拖到 1.6s，总计 6.7s 超预算
        halluc = False
        if text and (len(text) > max(40, int(dur * 25)) or _is_degenerate(text)):
            with self.lock:
                self.stats["halluc"] = self.stats.get("halluc", 0) + 1
            halluc = True
            text = ""

        zh, t_mt = "", 0.0
        if self.do_translate and lang != "zh" and text:
            t2 = time.perf_counter()
            zh = self.models.translate(text, lang, self.prev_src, self.prev_zh)
            t_mt = time.perf_counter() - t2
        # 只记住翻译成功的句子，供下一句做上下文
        if text and zh and not zh.startswith("["):
            self.prev_src, self.prev_zh = text, zh
        total = time.perf_counter() - t0
        # 真实端到端 = 说完该段最后一个字 -> 字幕可用
        e2e = wait + total

        # 推送悬浮窗（回调只做入队，tkinter 必须在主线程更新）
        if self.on_segment:
            tech = (f"{lang} {prob:.2f}{' ✦' if reranked else ''} · "
                    f"识别 {t_lid*1000:.0f}ms · 翻译 {t_mt*1000:.0f}ms · 端到端 {e2e*1000:.0f}ms")
            try:
                self.on_segment(text or "", zh or "", lang, tech)
            except Exception:
                pass

        with self.lock:
            self.stats["n"] += 1
            self.stats["lat"].append(e2e)
            self.stats["wait"].append(wait)
            self.stats["lang"][lang] = self.stats["lang"].get(lang, 0) + 1
            log("")
            log(f"  ┌─ 段 #{self.stats['n']}  时长 {dur:.2f}s{'  [强制切断]' if force else ''}")
            rk = "  [语种已重排]" if reranked else ""
            log(f"  │  LID {lang}({prob:.2f}){rk} │ 识别+转写 {t_lid*1000:.0f}ms │ MT {t_mt*1000:.0f}ms")
            if halluc:
                log("  │  ⚠ 疑似 ASR 重复幻觉（输出长度与时长严重不符）—— 本段已丢弃")
            if unsupported:
                log(f"  │  ⚠ Whisper 认为更强的是未支持语种 {unsupported} —— 本段可能不准")
                log(f"  │    如确实存在该语言，用 --langs zh,en,ru,{unsupported.split('(')[0]},... 把它加进来")
            log(f"  │  端到端 {e2e*1000:.0f}ms = 等待 {wait*1000:.0f}ms + 处理 {total*1000:.0f}ms")
            log(f"  │  ★ 开口→字幕 {dur + e2e:.2f}s  （= 说话 {dur:.2f}s + 等待 {wait:.2f}s + 处理 {total:.2f}s）")
            self.stats["percept"].append(dur + e2e)
            if not text:
                log("  └─ （未识别到内容）")
            else:
                log(f"  │  原文[{lang}]: {text}")
                log(f"  └─ 译文[zh]: {zh}" if zh else "  └─ （中文，无需翻译）")


def _init_dpi() -> float:
    """
    让 tkinter 感知 DPI（文字清晰），并返回缩放系数。

    在 175% 缩放的屏幕上，若不做这一步：
      · 拖动时的坐标换算会错位 1.75 倍 —— 表现为"拖不动"或窗口乱跳
      · 窗口尺寸按物理像素计算 —— 表现为"窗口太大"
    """
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware
        return ctypes.windll.shcore.GetScaleFactorForDevice(0) / 100.0
    except Exception:
        try:
            import ctypes

            return ctypes.windll.user32.GetDpiForSystem() / 96.0
        except Exception:
            return 1.0


class StartupDialog:
    """
    启动选择界面（可折叠紧凑版）。

    设计依据（ui-ux-pro-max）
    ------------------------
    风格 : Dark Mode (OLED)
    配色 : 技能色板（BG/SURFACE/FG/MUTED/ACCENT…）
    字体 : 技能推荐 Inter，本机未装 -> Microsoft YaHei UI（覆盖中英）
    密度 : --density 9 紧凑刻度（4/6/8/12）
    规则 : 对比度>=4.5:1、可见 focus、单一主 CTA、cursor=pointer、无 emoji 图标
    偏离 : 技能建议优先用原生控件，但 tkinter 原生带 3D 浮雕与暗色扁平冲突，
           故用 Label 自绘芯片 / 分段控件。

    布局取舍（用户反馈"字号太大、内容太多"）
    ----------------------------------------
    · 「其他语种」默认收起，点击才展开搜索+网格  -> 收起时省约 130px
    · 去掉「语种」「音频来源」两个自明标签
    · 窗口高度随折叠状态自适应
    """

    # ---- 设计 tokens ----
    BG        = "#0F172A"
    SURFACE   = "#1E293B"
    SURFACE2  = "#272F42"
    BORDER    = "#334155"
    BORDER_HI = "#475569"
    FG        = "#F8FAFC"
    MUTED     = "#94A3B8"
    ACCENT    = "#22C55E"
    ACCENT_HI = "#4ADE80"
    ON_ACCENT = "#04240F"
    DANGER    = "#EF4444"

    FONT_STACK = ("Inter", "Microsoft YaHei UI", "Microsoft YaHei",
                  "Segoe UI", "Noto Sans SC")

    SOURCES = [("loopback", "系统声音"), ("mic", "麦克风"), ("both", "两者")]

    # 字阶（比上一版整体下调）
    F_TITLE, F_CHIP, F_SMALL, F_BTN = 11, 8.5, 8, 9.5

    def __init__(self, source: str, langs: str, settings_path: str,
                 appearance: dict = None, appearance_path: str = None):
        self.appearance = appearance or {}
        self.appearance_path = appearance_path or os.path.join(HERE, "appearance.json")
        self.settings_path = settings_path
        self.result = None
        st = self._load()
        self.sel_source = str(st.get("source") or source)
        raw = str(st.get("langs") or langs)
        chosen = [x.strip() for x in raw.split(",") if x.strip()]
        self.sel_common = {c for c in chosen if c in COMMON_LANGS}
        self.sel_extra = {c for c in chosen if c not in COMMON_LANGS and c in LANG_NAME}
        self._visible: list = []
        self._chips: dict = {}
        self._common: dict = {}
        self._src: dict = {}
        self._count = None
        self._err = None
        self._fam = "Microsoft YaHei UI"
        self._expanded = bool(self.sel_extra)   # 有已选的非常用语言 -> 默认展开

    # ---------- 持久化 ----------
    def _load(self):
        try:
            with open(self.settings_path, encoding="utf-8") as fh:
                d = json.load(fh)
            return d if isinstance(d, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    def _save(self, source: str, langs: str) -> None:
        try:
            with open(self.settings_path, "w", encoding="utf-8") as fh:
                json.dump({"source": source, "langs": langs}, fh,
                          ensure_ascii=False, indent=2)
        except Exception:  # noqa: BLE001
            pass

    # ---------- 界面 ----------
    def show(self, auto_ms: int = 0):
        """显示并返回 (source, langs)；取消返回 None。auto_ms>0 时自动确认。"""
        import tkinter as tk
        from tkinter import font as tkfont

        sc = _init_dpi()
        _d = (self.appearance.get("dialog") or {})
        BG, SUR, SUR2 = (_d.get("bg", self.BG), _d.get("surface", self.SURFACE),
                         _d.get("surface2", self.SURFACE2))
        BD, BDH = _d.get("border", self.BORDER), _d.get("border_hi", self.BORDER_HI)
        FG, MU = _d.get("fg", self.FG), _d.get("muted", self.MUTED)
        AC, ACH = _d.get("accent", self.ACCENT), _d.get("accent_hi", self.ACCENT_HI)
        ONA, DANGER = _d.get("on_accent", self.ON_ACCENT), _d.get("danger", self.DANGER)
        self.F_TITLE = float(_d.get("font_title", self.F_TITLE))
        self.F_CHIP = float(_d.get("font_body", self.F_CHIP))
        self.F_SMALL = float(_d.get("font_small", self.F_SMALL))
        self.F_BTN = float(_d.get("font_btn", self.F_BTN))

        root = tk.Tk()
        root.withdraw()
        self._fam = resolve_font(self.appearance)

        def F(sz, bold=False):
            return (self._fam, int(round(sz * sc))) + (("bold",) if bold else ())

        U = lambda n: max(1, int(round(n * sc)))
        W = U(_d.get("width", 420))
        P = U(_d.get("pad", 12))
        root.title("实时字幕 · 设置")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        self._pos = (max(0, (sw - W) // 2), max(0, (sh - U(190)) // 4))

        def lab(parent, text, sz=None, fg=FG, bold=False, **kw):
            return tk.Label(parent, text=text, font=F(self.F_SMALL if sz is None else sz),
                            fg=fg, bg=parent["bg"], anchor="w", justify="left", **kw)

        # ══ 标题行（无副标题）══
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", padx=P, pady=(P, 0))
        tk.Frame(top, bg=AC, width=U(3), height=U(15)).pack(side="left", padx=(0, U(7)))
        lab(top, "实时字幕", self.F_TITLE, FG, True).pack(side="left")

        def chip(parent, text, px=8, py=4):
            c = tk.Label(parent, text=text, font=F(self.F_CHIP), fg=FG, bg=SUR,
                         padx=U(px), pady=U(py), cursor="hand2",
                         highlightthickness=1, highlightbackground=BD)
            c.bind("<Enter>", lambda _e: c.config(highlightbackground=BDH)
                   if c.cget("bg") == SUR else None)
            c.bind("<Leave>", lambda _e: c.config(highlightbackground=BD)
                   if c.cget("bg") == SUR else None)
            return c

        # ══ 常用语种（无标签，芯片自明）══
        r1 = tk.Frame(root, bg=BG)
        r1.pack(fill="x", padx=P, pady=(U(9), 0))
        for code, _n, name in LANGS_ALL:
            if code not in COMMON_LANGS:
                continue
            c = chip(r1, name)
            c.pack(side="left", padx=(0, U(5)))
            self._common[code] = c

            def mk(cd=code):
                def _t():
                    if cd in self.sel_common:
                        self.sel_common.discard(cd)
                    else:
                        self.sel_common.add(cd)
                    self._sync()
                return _t
            c.on_click = mk()
            c.bind("<Button-1>", lambda _e, f=c.on_click: f())

        # ══ 折叠开关 + 已选计数 ══
        r2 = tk.Frame(root, bg=BG)
        r2.pack(fill="x", padx=P, pady=(U(4), 0))
        self._toggle = chip(r2, "＋ 其他语种")
        self._toggle.pack(side="left")
        self._count = lab(r2, "", self.F_SMALL, MU)
        self._count.pack(side="right")

        # ══ 可折叠区：搜索 + 网格 ══
        self._box = tk.Frame(root, bg=BG)
        sf = tk.Frame(self._box, bg=SUR2, highlightthickness=1, highlightbackground=BD)
        sf.pack(fill="x")
        lab(sf, "⌕", self.F_CHIP, MU).pack(side="left", padx=(U(7), 0))
        self.search = tk.Entry(sf, font=F(self.F_CHIP), bg=SUR2, fg=FG, insertbackground=AC,
                               bd=0, highlightthickness=0)
        self.search.pack(side="left", fill="x", expand=True, padx=U(5), ipady=U(3))
        self._ph = "搜索 日語 / ja / jpn_Jpan"
        self.search.insert(0, self._ph)
        self.search.config(fg=MU)

        def fin(_e):
            sf.config(highlightbackground=AC)
            if self.search.get() == self._ph:
                self.search.delete(0, "end")
                self.search.config(fg=FG)

        def fout(_e):
            sf.config(highlightbackground=BD)
            if not self.search.get().strip():
                self.search.insert(0, self._ph)
                self.search.config(fg=MU)
                self._refill()

        self.search.bind("<FocusIn>", fin)
        self.search.bind("<FocusOut>", fout)
        self.search.bind("<KeyRelease>", lambda _e: self._refill())

        wrap = tk.Frame(self._box, bg=SUR, highlightthickness=1, highlightbackground=BD,
                        height=U(88))
        wrap.pack(fill="x", pady=(U(4), 0))
        wrap.pack_propagate(False)
        self.cv = tk.Canvas(wrap, bg=SUR, highlightthickness=0, bd=0, height=U(86))
        self.sb = tk.Scrollbar(wrap, orient="vertical", command=self.cv.yview, width=U(7))
        self.inner = tk.Frame(self.cv, bg=SUR)
        self._win = self.cv.create_window((0, 0), window=self.inner, anchor="nw")
        self.cv.configure(yscrollcommand=self.sb.set)
        self.cv.pack(side="left", fill="both", expand=True)
        self.sb.pack(side="right", fill="y")
        self.inner.bind("<Configure>",
                        lambda _e: self.cv.configure(scrollregion=self.cv.bbox("all")))
        self.cv.bind("<Configure>", lambda e: self.cv.itemconfigure(self._win, width=e.width))
        for w in (self.cv, self.inner, wrap):
            w.bind("<MouseWheel>",
                   lambda e: self.cv.yview_scroll(-1 if e.delta > 0 else 1, "units"))

        # ══ 音频来源（无标签）══
        self._seg = tk.Frame(root, bg=SUR, highlightthickness=1, highlightbackground=BD)
        self._seg.pack(fill="x", padx=P, pady=(U(9), 0))
        for i, (code, name) in enumerate(self.SOURCES):
            if i:
                tk.Frame(self._seg, bg=BD, width=1).pack(side="left", fill="y")
            c = chip(self._seg, name)
            c.config(anchor="center")
            c.pack(side="left", fill="both", expand=True)
            self._src[code] = c

            def ms(cd=code):
                def _t():
                    self.sel_source = cd
                    self._sync()
                return _t
            c.on_click = ms()
            c.bind("<Button-1>", lambda _e, f=c.on_click: f())

        # ══ 状态 + 按钮 ══
        self._err = lab(root, "", self.F_SMALL, DANGER)
        self._err.pack(fill="x", padx=P, pady=(U(6), 0))
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=P, pady=(0, P))

        def selected():
            return [c for c, _, _ in LANGS_ALL
                    if c in self.sel_common or c in self.sel_extra]

        def on_start(_e=None):
            ch = selected()
            if not ch:
                self._err.config(text="请至少选一个语种")
                return
            langs = ",".join(ch)
            self._save(self.sel_source, langs)
            self.result = (self.sel_source, langs)
            root.quit()
            root.destroy()

        def on_cancel(_e=None):
            self.result = None
            root.quit()
            root.destroy()

        def on_tune(_e=None):
            """弹出外观设置面板；保存后立即写入 appearance.json。"""
            try:
                tuner = AppearanceTuner(self.appearance, self.appearance_path)
                res = tuner.show()
            except Exception as exc:  # noqa: BLE001
                self._err.config(text=f"外观设置打开失败: {type(exc).__name__}")
                return
            if res:
                self.appearance = res
                self._err.config(
                    text="外观已保存到 appearance.json（字幕窗下次启动生效）", fg=MU)

        tune = tk.Label(bar, text="⚙ 外观设置", font=F(self.F_SMALL), fg=MU, bg=BG,
                        padx=U(8), pady=U(5), cursor="hand2")
        tune.pack(side="left")
        tune.bind("<Button-1>", on_tune)
        tune.bind("<Enter>", lambda _e: tune.config(fg=FG))
        tune.bind("<Leave>", lambda _e: tune.config(fg=MU))

        go = tk.Label(bar, text="开始", font=F(self.F_BTN, True), fg=ONA, bg=AC,
                      padx=U(20), pady=U(5), cursor="hand2")
        go.pack(side="right")
        go.bind("<Button-1>", on_start)
        go.bind("<Enter>", lambda _e: go.config(bg=ACH))
        go.bind("<Leave>", lambda _e: go.config(bg=AC))
        ex = tk.Label(bar, text="退出", font=F(self.F_BTN), fg=MU, bg=BG,
                      padx=U(10), pady=U(5), cursor="hand2")
        ex.pack(side="right", padx=(0, U(4)))
        ex.bind("<Button-1>", on_cancel)
        ex.bind("<Enter>", lambda _e: ex.config(fg=FG))
        ex.bind("<Leave>", lambda _e: ex.config(fg=MU))

        # ══ 折叠逻辑 ══
        def set_expanded(on: bool):
            self._expanded = on
            if on:
                self._box.pack(fill="x", padx=P, pady=(U(6), 0),
                               before=self._seg)          # 插到音频来源之前
                self._toggle.config(text="－ 收起")
                self.search.focus_set()
                self.search.select_range(0, "end")
            else:
                self._box.pack_forget()
                self._toggle.config(text="＋ 其他语种")
            root.update_idletasks()
            h = root.winfo_reqheight()
            root.geometry(f"{W}x{h}+{self._pos[0]}+{self._pos[1]}")

        def on_toggle(_e=None):
            set_expanded(not self._expanded)

        self._toggle.bind("<Button-1>", on_toggle)

        self._refill()
        self._sync()
        set_expanded(self._expanded)
        root.deiconify()
        root.bind("<Escape>", on_cancel)
        root.bind("<Control-Return>", on_start)
        self.search.bind("<Return>", lambda _e: on_start())
        if auto_ms > 0:
            root.after(auto_ms, on_start)
        try:
            root.focus_force()
        except Exception:  # noqa: BLE001
            pass
        root.mainloop()
        return self.result

    # ---------- 状态同步 ----------
    def _sync(self):
        for cd, c in self._src.items():
            on = (cd == self.sel_source)
            c.config(bg=self.ACCENT if on else self.SURFACE,
                     fg=self.ON_ACCENT if on else self.MUTED,
                     highlightbackground=self.ACCENT if on else self.BORDER)
        for cd, c in self._common.items():
            on = cd in self.sel_common
            c.config(bg=self.ACCENT if on else self.SURFACE,
                     fg=self.ON_ACCENT if on else self.FG,
                     highlightbackground=self.ACCENT if on else self.BORDER)
        for cd, c in self._chips.items():
            on = cd in self.sel_extra
            c.config(bg=self.ACCENT if on else self.SURFACE,
                     fg=self.ON_ACCENT if on else self.FG,
                     highlightbackground=self.ACCENT if on else self.BORDER)
        n = sum(1 for c, _, _ in LANGS_ALL if c in self.sel_extra)
        if self._count is not None:
            self._count.config(text=f"另选 {n}" if n else "",
                               fg=self.ACCENT if n else self.MUTED)

    @staticmethod
    def filter_langs(keyword: str):
        """按关键词过滤「其他语种」，返回代码列表。纯函数，便于测试。"""
        kw = (keyword or "").strip().lower()
        out = []
        for code, ncode, name in LANGS_ALL:
            if code in COMMON_LANGS:
                continue
            if kw and kw not in code and kw not in name and kw not in ncode.lower():
                continue
            out.append(code)
        return out

    def _refill(self):
        """按搜索词重建芯片网格。"""
        import tkinter as tk

        kw = self.search.get()
        kw = "" if kw == self._ph else kw
        for w in self.inner.winfo_children():
            w.destroy()
        self._chips = {}
        self._visible = self.filter_langs(kw)
        fnt = (self._fam, int(round(self.F_CHIP * 0.94)))
        for i, code in enumerate(self._visible):
            c = tk.Label(self.inner, text=LANG_NAME.get(code, code), font=fnt,
                         fg=self.FG, bg=self.SURFACE, padx=4, pady=1, cursor="hand2",
                         highlightthickness=1, highlightbackground=self.BORDER)
            c.grid(row=i // 5, column=i % 5, sticky="ew", padx=2, pady=2)

            def tg(cd=code):
                if cd in self.sel_extra:
                    self.sel_extra.discard(cd)
                else:
                    self.sel_extra.add(cd)
                self._sync()
            c.on_click = tg
            c.bind("<Button-1>", lambda _e, f=tg: f())
            c.bind("<MouseWheel>",
                   lambda e: self.cv.yview_scroll(-1 if e.delta > 0 else 1, "units"))
            self._chips[code] = c
        for col in range(5):
            self.inner.columnconfigure(col, weight=1)
        if not self._visible:
            tk.Label(self.inner, text="没有匹配的语种", font=fnt,
                     fg=self.MUTED, bg=self.SURFACE).grid(row=0, column=0, pady=10)
        self.cv.yview_moveto(0)
        self._sync()



# ---------------------------------------------------------------------------
# 外观配置（字号 / 字体 / 颜色 / 尺寸 全部可调）
#
# 改 appearance.json 即可，不用动代码。
# 生成一份带注释的默认配置：  python live_subtitle.py --write-appearance
# 套用预设：                  python live_subtitle.py --appearance-preset cinema
# ---------------------------------------------------------------------------
FONT_STACK = ("Inter", "Microsoft YaHei UI", "Microsoft YaHei",
              "PingFang SC", "Hiragino Sans GB",   # macOS 中文字体
              "Segoe UI", "Noto Sans SC")

DEFAULT_APPEARANCE = {
    "_说明": "外观配置。改完重启生效。命令行参数（--overlay-font 等）会覆盖这里的值。",

    # 字体：填具体字体名，或 null = 从 FONT_STACK 里自动挑第一个可用的
    "font_family": None,
    "font_stack": list(FONT_STACK),

    "overlay": {
        "lines": 2,             # 左栏显示最近几条（双语）
        "history_lines": 5,     # 右栏显示最近几条中文译文（0 = 关闭右栏）
        "width_ratio": 0.56,    # 宽度占屏幕比例
        "alpha": 0.85,          # 不透明度 0–1

        "font_zh": 11,          # 译文
        "font_src": 7,          # 原文
        "font_hist": 8,         # 右栏历史
        "font_tech": 7.5,       # 顶栏技术信息
        "font_hint": 7.5,       # 顶栏拖动提示

        "colors": {
            "bg":           "#0C0C0C",   # 背景
            "zh":           "#FFFFFF",   # 译文（正式）
            "src":          "#7FD1AE",   # 原文（正式）
            "interim":      "#E3C55A",   # 临时译文（琥珀色 = 还没定稿）
            "interim_sub":  "#B99A3E",   # 临时原文
            "hist":         "#787878",   # 右栏历史
            "hist_latest":  "#FFFFFF",   # 右栏最新一条
            "tech":         "#D0D0D0",   # 顶栏技术信息
            "hint":         "#585858",   # 顶栏拖动提示
            "sep":          "#2A2A2A",   # 分隔线
            "bar":          "#B8B8B8",   # 进度条
            "bar_bg":       "#1C1C1C",   # 进度条底槽
            "bar_min":      70,          # 进度条最暗灰阶（0-255）
            "bar_max":      255,         # 进度条最亮灰阶
        },
    },

    "dialog": {
        "bg":        "#0F172A",
        "surface":   "#1E293B",
        "surface2":  "#272F42",
        "border":    "#334155",
        "border_hi": "#475569",
        "fg":        "#F8FAFC",
        "muted":     "#94A3B8",
        "accent":    "#22C55E",
        "accent_hi": "#4ADE80",
        "on_accent": "#04240F",
        "danger":    "#EF4444",
        "width":     420,
        "pad":       12,
        "font_title": 11,
        "font_body":  8.5,
        "font_small": 8,
        "font_btn":   9.5,
    },
}

# 几套现成风格，用 --appearance-preset 名字 套用
APPEARANCE_PRESETS = {
    # 电影字幕风：单行、大字、无历史栏
    "cinema": {"overlay": {"lines": 1, "history_lines": 0, "font_zh": 20, "font_src": 11,
                           "width_ratio": 0.62, "alpha": 0.78}},
    # 紧凑风：小字多行
    "compact": {"overlay": {"lines": 3, "history_lines": 8, "font_zh": 9.5,
                            "font_src": 6.5, "font_hist": 7, "width_ratio": 0.52,
                            "alpha": 0.9}},
    # 高对比：白底黑字（浅色环境 / 投影）
    "light": {"overlay": {"alpha": 0.94, "colors": {
        "bg": "#F2F2F2", "zh": "#101010", "src": "#3F6B54",
        "interim": "#8A6D1A", "interim_sub": "#A08530",
        "hist": "#6A6A6A", "hist_latest": "#101010", "tech": "#444444",
        "hint": "#9A9A9A", "sep": "#CCCCCC",
        "bar": "#303030", "bar_bg": "#DDDDDD"}}},
    # 大字辅助：视力不佳 / 远距离观看
    "large": {"overlay": {"lines": 2, "history_lines": 4, "font_zh": 16, "font_src": 10,
                          "font_hist": 10, "width_ratio": 0.7, "alpha": 0.92}},
}


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_appearance(path: str | None, preset: str | None = None) -> dict:
    """读 appearance.json，套用预设，返回合并后的配置。"""
    cfg = json.loads(json.dumps(DEFAULT_APPEARANCE))        # 深拷贝
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                cfg = _deep_merge(cfg, json.load(fh))
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] 读取外观配置失败，用默认: {type(exc).__name__}: {exc}",
                  flush=True)
    if preset:
        if preset in APPEARANCE_PRESETS:
            cfg = _deep_merge(cfg, APPEARANCE_PRESETS[preset])
        else:
            print(f"  [warn] 未知外观预设 {preset!r}；可选: "
                  f"{', '.join(APPEARANCE_PRESETS)}", flush=True)
    return cfg


def resolve_font(cfg: dict) -> str:
    """决定实际用哪个字族：显式指定 > font_stack 里第一个可用的 > 系统默认。"""
    import tkinter.font as tkfont

    want = cfg.get("font_family")
    fams = set(tkfont.families())
    if want:
        if want in fams:
            return want
        print(f"  [warn] 字体 {want!r} 未安装，改用自动挑选", flush=True)
    for f in (cfg.get("font_stack") or FONT_STACK):
        if f in fams:
            return f
    return "TkDefaultFont"


def _fmt(key: str, v) -> str:
    """行数这类整数值不显示小数点。"""
    if key in ("lines", "history_lines"):
        return str(int(round(float(v))))
    return f"{float(v):g}"


class Slider:
    """
    Canvas 自绘滑杆。

    为什么不用 tk.Scale：经典 Scale 的**滑块颜色就是 -background**，
    跟控件背景同色；再去掉立体边（sliderrelief=flat）就完全看不出滑块在哪。
    这里自己画三层 —— 深灰轨道 / 强调色已选段 / 白心描边滑块 —— 对比清楚。
    """

    def __init__(self, parent, lo, hi, step, value, on_change,
                 accent="#22C55E", bg="#1C222A", width=130, height=22):
        import tkinter as tk

        self.lo, self.hi, self.step = float(lo), float(hi), float(step or 1)
        self.val = min(self.hi, max(self.lo, float(value)))
        self.on_change = on_change
        self.accent = accent or "#22C55E"
        self.bg = bg
        self.w = int(width)
        self.h = int(height)
        self.cv = tk.Canvas(parent, width=self.w, height=self.h, bg=bg,
                            highlightthickness=0, bd=0, cursor="hand2")
        self._draw()
        self.cv.bind("<Button-1>", self._set)
        self.cv.bind("<B1-Motion>", self._set)
        self.cv.bind("<MouseWheel>",
                     lambda e: self.set(self.val + (self.step if e.delta > 0
                                                    else -self.step)))

    def grid(self, **kw):
        self.cv.grid(**kw)
        return self

    def pack(self, **kw):
        self.cv.pack(**kw)
        return self

    # --- 兼容 tk.Variable 的接口，这样外面代码不用改 ---
    def get(self):
        return self.val

    def set(self, v, notify=True):
        v = float(v)
        if self.step:
            v = round(v / self.step) * self.step
        v = min(self.hi, max(self.lo, v))
        self.val = v
        self._draw()
        if notify and self.on_change:
            self.on_change(v)

    def _x(self):
        f = (self.val - self.lo) / max(self.hi - self.lo, 1e-9)
        return 7 + f * (self.w - 14)

    def _draw(self):
        pad, y = 7, self.h // 2
        self.cv.delete("all")
        self.cv.create_line(pad, y, self.w - pad, y, width=4,
                            fill="#3A4550", capstyle="round")
        x = self._x()
        if x > pad:
            self.cv.create_line(pad, y, x, y, width=4,
                                fill=self.accent, capstyle="round")
        r = 6
        self.cv.create_oval(x - r, y - r, x + r, y + r, fill="#FFFFFF",
                            outline=self.accent, width=2)

    def _set(self, e):
        f = min(1.0, max(0.0, (e.x - 7) / max(self.w - 14, 1)))
        self.set(self.lo + f * (self.hi - self.lo))


class AppearanceTuner:
    """
    外观设置面板 —— 字体 / 字号 / 颜色 / 版式，全部可视化调整，**带实时预览**。

    入口
    ----
    · 命令行： python live_subtitle.py --tune
    · 启动界面右下角的「外观设置」按钮
    · 调完点保存 -> 写回 appearance.json（会保留文件里其它未显示的键）
    """

    # (键, 显示名, 最小, 最大, 步长)
    NUMS = [
        ("font_zh",       "译文字号",   6, 36, 0.5),
        ("font_src",      "原文字号",   5, 26, 0.5),
        ("font_hist",     "历史字号",   5, 22, 0.5),
        ("font_tech",     "信息栏字号", 5, 18, 0.5),
        ("lines",         "左栏行数",   1, 6, 1),
        ("history_lines", "右栏条数",   0, 15, 1),
        ("width_ratio",   "宽度占比",   0.35, 0.95, 0.01),
        ("alpha",         "不透明度",   0.30, 1.00, 0.01),
    ]
    COLORS = [
        ("bg", "背景"), ("zh", "译文"), ("src", "原文"),
        ("interim", "临时译文"), ("interim_sub", "临时原文"),
        ("hist", "历史"), ("hist_latest", "历史·最新"),
        ("tech", "信息栏"), ("hint", "拖动提示"), ("sep", "分隔线"),
        ("bar", "进度条"), ("bar_bg", "进度条底槽"),
    ]
    PRESETS = ["(不改)", "cinema", "compact", "light", "large"]

    def __init__(self, appearance: dict, path: str):
        self.appearance = json.loads(json.dumps(appearance))   # 深拷贝，取消时不污染
        self.path = path
        self.result = None

    # ------------------------------------------------------------------
    def show(self, auto_ms: int = 0):
        """显示面板；返回保存后的 appearance，取消则返回 None。

        auto_ms > 0 时在该毫秒数后自动保存（测试/无人值守用）。
        """
        import tkinter as tk
        from tkinter import colorchooser, ttk

        sc = _init_dpi()
        ov = self.appearance.setdefault("overlay", {})
        cols = ov.setdefault("colors", {})

        root = tk.Tk()
        root.withdraw()
        self._fam = resolve_font(self.appearance)
        root.title("外观设置")
        root.configure(bg="#14181E")
        root.attributes("-topmost", True)

        def F(sz, bold=False):
            return (self._fam, int(round(sz * sc))) + (("bold",) if bold else ())

        U = lambda n: max(1, int(round(n * sc)))
        W = U(600)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.geometry(f"{W}x{U(700)}+{max(0, (sw - W) // 2)}+{max(0, (sh - U(700)) // 8)}")
        BG, PANEL, LINE, FG, MU, ACC = "#14181E", "#1C222A", "#2C343E", "#E8EDF3", "#8A94A0", "#22C55E"

        def lab(p, t, sz=9, fg=FG, bold=False, **kw):
            return tk.Label(p, text=t, font=F(sz, bold), fg=fg, bg=p["bg"],
                            anchor="w", justify="left", **kw)

        def group(title):
            box = tk.Frame(root, bg=PANEL, highlightthickness=1, highlightbackground=LINE)
            box.pack(fill="x", padx=U(12), pady=(U(8), 0))
            lab(box, title, 8.5, MU).pack(anchor="w", padx=U(10), pady=(U(6), 0))
            return box

        # ───────── 顶部 ─────────
        top = tk.Frame(root, bg=BG)
        top.pack(fill="x", padx=U(12), pady=(U(12), 0))
        tk.Frame(top, bg=ACC, width=U(3), height=U(16)).pack(side="left", padx=(0, U(8)))
        lab(top, "外观设置", 12, FG, True).pack(side="left")

        # ───────── 预设 + 字体 ─────────
        g1 = group("预设 / 字体")
        r1 = tk.Frame(g1, bg=PANEL)
        r1.pack(fill="x", padx=U(10), pady=(U(4), U(8)))
        lab(r1, "预设", 8.5, MU).pack(side="left")
        pv = tk.StringVar(value=self.PRESETS[0])
        ttk.Combobox(r1, textvariable=pv, values=self.PRESETS, state="readonly",
                     width=10).pack(side="left", padx=U(6))
        lab(r1, "字体", 8.5, MU).pack(side="left", padx=(U(16), 0))
        import tkinter.font as tkfont

        allfonts = sorted({f for f in tkfont.families() if not f.startswith("@")})
        fv = tk.StringVar(value=self._fam)
        ttk.Combobox(r1, textvariable=fv, values=allfonts, width=26).pack(side="left", padx=U(6))

        # ───────── 字号 / 版式 ─────────
        g2 = group("字号 / 版式")
        grid = tk.Frame(g2, bg=PANEL)
        grid.pack(fill="x", padx=U(10), pady=(0, U(8)))
        num_vars = {}
        num_labs = {}
        for i, (key, name, lo, hi, step) in enumerate(self.NUMS):
            cur = float(ov.get(key, 0) or 0) or float(lo)
            col = (i % 2) * 3
            lab(grid, name, 8.5, FG).grid(row=i // 2, column=col, sticky="w",
                                          padx=(0, U(6)), pady=U(3))

            def mk(k=key):
                def on_ch(v):
                    if k in num_labs:
                        num_labs[k].config(text=_fmt(k, v))
                    preview()
                return on_ch

            sl = Slider(grid, lo, hi, step, cur, mk(), accent=ACC, bg=PANEL,
                        width=U(118))
            sl.grid(row=i // 2, column=col + 1, sticky="w", padx=(0, U(4)),
                    pady=U(3))
            num_vars[key] = sl
            vl = tk.Label(grid, text=_fmt(key, cur), font=F(8.5), fg=ACC, bg=PANEL,
                          width=4, anchor="w")
            vl.grid(row=i // 2, column=col + 2, sticky="w", padx=(0, U(16)))
            num_labs[key] = vl

        # ───────── 颜色 ─────────
        g3 = group("颜色（点方块改色）")
        cgrid = tk.Frame(g3, bg=PANEL)
        cgrid.pack(fill="x", padx=U(10), pady=(0, U(8)))
        swatches = {}

        def pick(key, name):
            cur = cols.get(key) or DEFAULT_APPEARANCE["overlay"]["colors"].get(key, "#808080")
            res = colorchooser.askcolor(color=cur, title=f"选择「{name}」的颜色")
            if res and res[1]:
                cols[key] = res[1].upper()
                swatches[key].config(bg=cols[key])
                preview()

        for i, (key, name) in enumerate(self.COLORS):
            cell = tk.Frame(cgrid, bg=PANEL)
            cell.grid(row=i // 4, column=i % 4, sticky="w", padx=(0, U(12)), pady=U(3))
            sw = tk.Label(cell, text="  ", width=2, bg=cols.get(key, "#808080"),
                          cursor="hand2", highlightthickness=1, highlightbackground=LINE)
            sw.pack(side="left")
            sw.bind("<Button-1>", lambda _e, k=key, n=name: pick(k, n))
            swatches[key] = sw
            lab(cell, name, 8, MU).pack(side="left", padx=(U(4), 0))

        # ───────── 实时预览 ─────────
        g4 = group("实时预览")
        self.prev = tk.Frame(g4, bg=cols.get("bg", "#0C0C0C"))
        self.prev.pack(fill="x", padx=U(10), pady=(U(2), U(10)), ipady=U(6))
        p_top = tk.Frame(self.prev, bg=cols.get("bg", "#0C0C0C"))
        p_top.pack(fill="x", padx=U(8), pady=(U(3), 0))
        p_hint = tk.Label(p_top, text="⠿ 拖动 · 右键/Esc 关闭", anchor="w",
                          bg=cols.get("bg"), fg=cols.get("hint"))
        p_hint.pack(side="left")
        p_tech = tk.Label(p_top, text="ru 0.91 · 识别 379ms · 翻译 238ms", anchor="e",
                          bg=cols.get("bg"), fg=cols.get("tech"))
        p_tech.pack(side="right")
        tk.Frame(self.prev, bg=cols.get("sep"), height=1).pack(fill="x")
        p_z = tk.Label(self.prev, text="兄弟，弟兄们！", anchor="w", justify="left",
                       bg=cols.get("bg"), fg=cols.get("zh"))
        p_z.pack(fill="x", padx=U(8))
        p_s = tk.Label(self.prev, text="Брат! Брат! Братья.", anchor="w", justify="left",
                       bg=cols.get("bg"), fg=cols.get("src"))
        p_s.pack(fill="x", padx=U(8))
        p_i = tk.Label(self.prev, text="完全野蛮的攻击，是的（临时）", anchor="w",
                       justify="left", bg=cols.get("bg"), fg=cols.get("interim"))
        p_i.pack(fill="x", padx=U(8), pady=(U(3), 0))
        p_bar = tk.Frame(self.prev, bg=cols.get("bar", "#B8B8B8"), height=U(3))
        p_bar.pack(fill="x", pady=(U(5), 0))

        def preview():
            f_zh = float(num_vars["font_zh"].get())
            f_src = float(num_vars["font_src"].get())
            f_tech = float(num_vars["font_tech"].get())
            bg = cols.get("bg", "#0C0C0C")
            for w in (self.prev, p_top, p_hint, p_tech, p_z, p_s, p_i):
                w.config(bg=bg)
            p_hint.config(fg=cols.get("hint"), font=F(f_tech * 0.95))
            p_tech.config(fg=cols.get("tech"), font=F(f_tech))
            p_z.config(fg=cols.get("zh"), font=F(f_zh, True))
            p_s.config(fg=cols.get("src"), font=F(f_src))
            p_i.config(fg=cols.get("interim"), font=F(f_zh * 0.9))
            p_bar.config(bg=cols.get("bar"))
            try:
                root.attributes("-alpha", 1.0)
            except Exception:  # noqa: BLE001
                pass

        def apply_preset(_e=None):
            name = pv.get()
            if name == "(不改)":
                return
            preset = APPEARANCE_PRESETS.get(name)
            if not preset:
                return
            p_ov = preset.get("overlay", {})
            for key, var in num_vars.items():
                if key in p_ov:
                    var.set(float(p_ov[key]))
            for k, v in (p_ov.get("colors") or {}).items():
                cols[k] = v
                if k in swatches:
                    swatches[k].config(bg=v)
            preview()

        pv.trace_add("write", lambda *_: apply_preset())

        # ───────── 底部按钮 ─────────
        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=U(12), pady=(U(10), U(14)))

        def on_save(_e=None):
            for key, var in num_vars.items():
                v = float(var.get())
                ov[key] = int(v) if key in ("lines", "history_lines") else round(v, 3)
            ov["colors"] = cols
            self.appearance.setdefault("dialog", {})     # 保留选择界面的配置
            try:
                merged = {}
                if os.path.exists(self.path):
                    with open(self.path, encoding="utf-8") as fh:
                        merged = json.load(fh)
                merged = _deep_merge(merged, self.appearance)
                with open(self.path, "w", encoding="utf-8") as fh:
                    json.dump(merged, fh, ensure_ascii=False, indent=2)
                self.result = merged
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] 保存外观失败: {exc}", flush=True)
            root.quit()
            root.destroy()

        def on_reset(_e=None):
            base = DEFAULT_APPEARANCE["overlay"]
            for key, var in num_vars.items():
                if key in base:
                    var.set(float(base[key]))
            for k, v in base["colors"].items():
                cols[k] = v
                if k in swatches:
                    swatches[k].config(bg=v)
            preview()

        def on_cancel(_e=None):
            self.result = None
            root.quit()
            root.destroy()

        go = tk.Label(bar, text="保存", font=F(10, True), fg="#04240F", bg=ACC,
                      padx=U(22), pady=U(6), cursor="hand2")
        go.pack(side="right")
        go.bind("<Button-1>", on_save)
        rs = tk.Label(bar, text="恢复默认", font=F(9.5), fg=MU, bg=BG,
                      padx=U(12), pady=U(6), cursor="hand2")
        rs.pack(side="right", padx=(0, U(6)))
        rs.bind("<Button-1>", on_reset)
        rs.bind("<Enter>", lambda _e: rs.config(fg=FG))
        rs.bind("<Leave>", lambda _e: rs.config(fg=MU))
        cx = tk.Label(bar, text="取消", font=F(9.5), fg=MU, bg=BG,
                      padx=U(12), pady=U(6), cursor="hand2")
        cx.pack(side="right", padx=(0, U(6)))
        cx.bind("<Button-1>", on_cancel)
        cx.bind("<Enter>", lambda _e: cx.config(fg=FG))
        cx.bind("<Leave>", lambda _e: cx.config(fg=MU))

        info = lab(root, f"保存到：{self.path}", 8, "#5A636E")
        info.pack(fill="x", padx=U(12), pady=(0, U(6)))

        preview()
        root.deiconify()
        if auto_ms > 0:
            root.after(auto_ms, on_save)
        root.bind("<Escape>", on_cancel)
        root.bind("<Control-Return>", on_save)
        try:
            root.focus_force()
        except Exception:  # noqa: BLE001
            pass
        root.mainloop()
        return self.result


class SubtitleOverlay:
    """
    半透明 / 置顶 / 无边框 / 可拖动 的悬浮字幕窗。

    字号、字体、颜色、尺寸全部来自 appearance（见文件顶部的 DEFAULT_APPEARANCE）。
    拖动用「指针在窗口内的坐标」做基准 —— DPI 安全的标准写法。
    操作：左键拖动 · 方向键微调 · 右键 / Esc 关闭。
    """

    def __init__(self, n_lines: int = None, alpha: float = None,
                 width_ratio: float = None, font_zh: int = None,
                 font_src: int = None, history_lines: int = None,
                 font_hist: int = None, pos_file: str = None,
                 appearance: dict = None):
        import tkinter as tk

        sc = _init_dpi()
        self.tk = tk
        A = appearance or DEFAULT_APPEARANCE
        ov = A.get("overlay", {})
        self.C = dict(ov.get("colors", DEFAULT_APPEARANCE["overlay"]["colors"]))
        self.S = ov

        # 参数优先于配置（命令行直接指定时以命令行为准）
        self.n = max(1, int(n_lines if n_lines is not None else ov.get("lines", 2)))
        alpha = float(alpha if alpha is not None else ov.get("alpha", 0.85))
        width_ratio = float(width_ratio if width_ratio is not None
                            else ov.get("width_ratio", 0.56))
        hist_n = int(history_lines if history_lines is not None
                     else ov.get("history_lines", 5))
        self._fsize = {
            "zh": float(font_zh if font_zh is not None else ov.get("font_zh", 11)),
            "src": float(font_src if font_src is not None else ov.get("font_src", 7)),
            "hist": float(font_hist if font_hist is not None else ov.get("font_hist", 8)),
        }

        self.items = deque(maxlen=self.n)
        self.interim = None          # 正在说的那一句的临时结果（暗色，占最后一行）
        self.on_quit = None
        self.pos_file = pos_file

        self.root = tk.Tk()
        self.root.withdraw()
        self.FAM = resolve_font(A)                # 需要 root 才能查字体
        self.root.title("实时字幕")
        self.root.overrideredirect(True)          # 无标题栏
        self.root.attributes("-topmost", True)    # 置顶
        try:
            self.root.attributes("-alpha", alpha)  # 半透明
        except Exception:
            pass
        self.root.configure(bg=self.C["bg"])

        def F(sz, bold=False):
            return (self.FAM, int(round(sz * sc))) + (("bold",) if bold else ())

        U = lambda n: max(1, int(round(n * sc)))
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        w = max(int(620 * sc), min(int(sw * width_ratio), int(1360 * sc)))

        # ---- 顶条：左=拖动提示，右=技术信息 ----
        topbar = tk.Frame(self.root, bg=self.C["bg"])
        topbar.pack(fill="x", padx=U(12), pady=(U(1), 0))
        bar = tk.Label(topbar, text="⠿ 拖动 · 右键/Esc 关闭",
                       font=F(float(ov.get("font_hint", 7.5))),
                       fg=self.C["hint"], bg=self.C["bg"], anchor="w")
        bar.pack(side="left")
        self.tech_label = tk.Label(topbar, text="", anchor="e",
                                   font=F(float(ov.get("font_tech", 7.5))),
                                   fg=self.C["tech"], bg=self.C["bg"])
        self.tech_label.pack(side="right")
        tk.Frame(self.root, bg=self.C["sep"], height=1).pack(fill="x")

        # ---- 底部整宽进度条：长度 = 当前段累积进度，亮度 = 当前音量 ----
        self._bar_h = max(3, U(3))
        self.pbar = tk.Canvas(self.root, height=self._bar_h, bg=self.C["bar_bg"],
                              highlightthickness=0, bd=0)
        self.pbar.pack(fill="x", side="bottom")
        self.pbar_rect = self.pbar.create_rectangle(0, 0, 0, self._bar_h,
                                                    fill=self.C["bar"], outline="")

        # ---- 左右分栏：左=双语，右=中文译文滚动历史 ----
        outer = tk.Frame(self.root, bg=self.C["bg"])
        outer.pack(fill="both", expand=True)
        if hist_n > 0:
            outer.columnconfigure(0, weight=100)
            outer.columnconfigure(1, weight=0, minsize=1)
            outer.columnconfigure(2, weight=62)
            self._wrap_l = int(w * 0.58) - U(18)
            self._wrap_r = int(w * 0.36) - U(14)
        else:                                     # 关掉右栏：左栏独占
            outer.columnconfigure(0, weight=100)
            self._wrap_l = int(w * 0.98) - U(18)
            self._wrap_r = 0
        left = tk.Frame(outer, bg=self.C["bg"])
        left.grid(row=0, column=0, sticky="nsew")
        right = None
        if hist_n > 0:
            tk.Frame(outer, bg=self.C["sep"], width=1).grid(row=0, column=1, sticky="ns")
            right = tk.Frame(outer, bg=self.C["bg"])
            right.grid(row=0, column=2, sticky="nsew")

        self.pairs = []
        for _ in range(self.n):
            zl = tk.Label(left, text="", font=F(self._fsize["zh"], True),
                          fg=self.C["zh"], bg=self.C["bg"], anchor="w", justify="left",
                          wraplength=self._wrap_l)
            sl = tk.Label(left, text="", font=F(self._fsize["src"]),
                          fg=self.C["src"], bg=self.C["bg"], anchor="w", justify="left",
                          wraplength=self._wrap_l)
            zl.pack(fill="x", padx=(U(12), U(5)))
            sl.pack(fill="x", padx=(U(12), U(5)))
            self.pairs.append((sl, zl))

        self.hist_labels = []
        self.hist = deque(maxlen=max(1, hist_n))
        for _ in range(max(0, hist_n)):
            hl = tk.Label(right, text="", anchor="w", justify="left",
                          font=F(self._fsize["hist"]),
                          fg=self.C["hist"], bg=self.C["bg"], wraplength=self._wrap_r)
            hl.pack(fill="x", padx=U(10))
            self.hist_labels.append(hl)

        # 高度按内容自适应，去掉多余空白
        self.root.update_idletasks()
        h = self.root.winfo_reqheight()
        x, y = self._load_pos(sw, sh, w, h)
        self.root.geometry(f"{w}x{h}+{x}+{y}")
        self.root.deiconify()

        # ---- 拖动（DPI 安全：以指针在窗口内的坐标为准）----
        self._off = None

        def on_press(e):
            self._off = (e.x, e.y)

        def on_move(e):
            if self._off is not None:
                self.root.geometry(f"+{e.x_root - self._off[0]}+{e.y_root - self._off[1]}")

        def on_release(_e):
            self._off = None
            self._save_pos()

        widgets = [self.root, bar] + [x2 for p in self.pairs for x2 in p]
        for wdg in widgets:
            wdg.bind("<Button-1>", on_press)
            wdg.bind("<B1-Motion>", on_move)
            wdg.bind("<ButtonRelease-1>", on_release)
            wdg.bind("<Button-3>", lambda _e: self.close())

        for key, dx, dy in (("<Left>", -24, 0), ("<Right>", 24, 0),
                            ("<Up>", 0, -24), ("<Down>", 0, 24)):
            self.root.bind(key, lambda _e, dx=dx, dy=dy: self._nudge(dx, dy))
        self.root.bind("<Escape>", lambda _e: self.close())
        try:
            self.root.focus_force()   # 让 Esc / 方向键生效
        except Exception:
            pass

    def _nudge(self, dx: int, dy: int) -> None:
        self.root.geometry(f"+{self.root.winfo_x() + dx}+{self.root.winfo_y() + dy}")
        self._save_pos()

    def _load_pos(self, sw: int, sh: int, w: int, h: int):
        if self.pos_file and os.path.exists(self.pos_file):
            try:
                with open(self.pos_file, encoding="utf-8") as fh:
                    a, b = (int(v) for v in fh.read().strip().split(","))
                return max(0, min(a, sw - 120)), max(0, min(b, sh - 60))
            except Exception:
                pass
        return (sw - w) // 2, sh - h - int(0.10 * sh)

    def _save_pos(self) -> None:
        if not self.pos_file:
            return
        try:
            with open(self.pos_file, "w", encoding="utf-8") as fh:
                fh.write(f"{self.root.winfo_x()},{self.root.winfo_y()}")
        except Exception:
            pass

    def push(self, src: str, zh: str, tech: str = "") -> None:
        src = src or ""
        zh = zh or ""
        self.interim = None            # 正式结果一到，临时行自然被替换掉
        if tech:
            self.tech_label.config(text=tech)
        # 左栏：译文为主、原文为副（中文段没译文时就把原文当主行）
        main_txt = zh if zh else src
        sub_txt = src if zh else ""
        self.items.append((sub_txt, main_txt))
        self._render()

        # 右栏：只滚动中文（有译文用译文，中文段用原文）
        if self.hist_labels:
            entry = zh if zh else src
            if entry:
                self.hist.append(entry)
            rows_h = [""] * (len(self.hist_labels) - len(self.hist)) + list(self.hist)
            for i, (hl, txt) in enumerate(zip(self.hist_labels, rows_h)):
                is_last = (i == len(self.hist_labels) - 1)
                hl.config(text=txt,
                          fg=self.C["hist_latest"] if is_last else self.C["hist"])
        self._autosize()

    def push_interim(self, src: str, zh: str) -> None:
        """**流式临时结果**：对方还在说时就把已识别部分显示出来（暗色），
        正式结果到来时被 push() 覆盖。开口→看到字从约 3.1s 降到约 1.4s。"""
        self.interim = (src or "", zh or "")
        self._render()

    def _render(self) -> None:
        """重画左栏。最后一行若存在临时结果，用暗色显示。"""
        rows = [("", "")] * (self.n - len(self.items)) + list(self.items)
        n = len(rows)
        for i, ((src_t, zh_t), (sl, zl)) in enumerate(zip(rows, self.pairs)):
            if self.interim is not None and i == n - 1:
                isrc, izh = self.interim
                zl.config(text=izh if izh else isrc, fg=self.C["interim"])
                sl.config(text=isrc if izh else "", fg=self.C["interim_sub"])
            else:
                sl.config(text=src_t, fg=self.C["src"])
                zl.config(text=zh_t, fg=self.C["zh"])

    def set_progress(self, level: float, progress: float) -> None:
        """底部整宽进度条：长度 = progress(0-1)，亮度 = level(音量)。"""
        w = self.pbar.winfo_width()
        if w <= 1:
            return
        frac = max(0.0, min(1.0, progress))
        lo = int(self.C.get("bar_min", 70))
        hi = int(self.C.get("bar_max", 255))
        shade = int(lo + min(max(level, 0.0) * 900, 1.0) * (hi - lo))
        self.pbar.coords(self.pbar_rect, 0, 0, int(w * frac), self._bar_h)
        self.pbar.itemconfig(self.pbar_rect, fill=f"#{shade:02X}{shade:02X}{shade:02X}")

    def _autosize(self) -> None:
        """让窗口高度跟着内容走：长段文字撑开，滚走之后收回去。

        窗口高度是在标签还空着时算的，内容换行后必须重新量，否则最后一行
        会被裁掉半截 —— 所以长了要撑开。

        但**只增不减是个 bug**：某一段特别长（整段译文换行）把窗口撑高之后，
        那段滚走了窗口也回不去，一直顶着一大块空白（实测 265px 被撑到 707px
        就再也没回来）。所以必须双向调整。

        留 2px 滞回：内容高度只差一两像素时不折腾，免得窗口一直抖。
        """
        self.root.update_idletasks()
        need = self.root.winfo_reqheight()
        if abs(need - self.root.winfo_height()) > 2:
            self.root.geometry(f"{self.root.winfo_width()}x{need}")

    def close(self) -> None:
        self._save_pos()
        if self.on_quit:
            try:
                self.on_quit()
            except Exception:
                pass
        try:
            self.root.quit()
            self.root.destroy()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# 5. 采集
# ----------------------------------------------------------------------------
# ============================================================================
#  采集层：按平台选后端
#
#  ┌─ _SourceBase   公共部分：停投检测 / 退避重连 / 看门狗
#  ├─ PaSource      Windows：pyaudiowpatch，能抓 WASAPI loopback（系统声音）
#  └─ SdSource      macOS / Linux：sounddevice（PortAudio），读普通输入设备
#
#  为什么 macOS 要单开一个后端：
#    Windows 有 WASAPI loopback —— 系统层面就能把"正在播放的声音"暴露成一个
#    输入设备。macOS 没有这个机制，所以只能靠虚拟声卡（BlackHole 之类）把
#    系统声音变成一个**普通输入设备**，然后用常规方式去读。
#    Linux 上对应的是 PulseAudio 的 monitor 源，同样是普通输入设备。
#
#  两个后端的约定完全一致，capture_loop 不用关心用的是哪个：
#      self.streams = [ {label, name, ch, rs, stop, q, state, fails}, ... ]
#  其中 q 里装的是 **int16 原始字节**，由 to_mono_f32() 消费。
# ============================================================================

# 虚拟声卡的特征名（装了其中一个，就能像抓麦克风一样抓到系统声音）
_VIRTUAL_HINTS = (
    "blackhole",            # macOS 上最常用的那款（免费、开源）
    "loopback",             # Rogue Amoeba Loopback
    "soundflower",          # 老的，但还有人用
    "existential audio",
    "virtual audio",
    "vb-audio", "cable output",     # Windows 上的 VB-Cable
    "monitor of",           # PulseAudio：<设备>.monitor
    ".monitor",
    "stereo mix", "立体声混音", "what u hear",
)


class _SourceBase:
    """采集源公共部分。

    子类只需要实现两件事：
        _defaults() -> [(label, key, name, rate, ch), ...]   有哪些设备可选
        _open()     -> 建流并往 self.streams 里塞 dict       怎么打开
    可选：
        _probe()    -> 便宜地重新枚举一次默认设备（给看门狗用）。
                       拿不到就返回 None，看门狗自动失效，只靠停投检测。
    """

    def __init__(self, source: str):
        self.source = source
        self.streams: list = []
        self.opened: dict = {}
        self.needs_reopen = threading.Event()
        # ---- 停投检测 / 重连退避 ----
        # 关键：采集走 callback 模式，不再有线程阻塞在 read() 里。
        # 设备一失效（典型的：默认输出切到蓝牙耳机，旧设备端点变空闲），
        # 就不再回调 —— 这是可检测的"多久没来数据"，而不是死锁。
        self.stall_secs = 3.0          # 超过这么久没有回调 -> 判定停投
        self.reopen_fails = 0          # 连续重连失败次数（拿到数据就归零）
        self.next_reopen_at = 0.0      # 退避：在这个时刻之前不重连
        self.stall_reported = False
        self.last_audio_at = time.perf_counter()
        self._open()

    # ---------------- 子类接口 ----------------
    def _defaults(self):
        raise NotImplementedError

    def _open(self) -> None:
        raise NotImplementedError

    def _probe(self):
        """重新枚举一次默认设备。拿不到就返回 None（看门狗失效）。"""
        return None

    # ---------------- 公共实现 ----------------
    def _close(self) -> None:
        for s in self.streams:
            try:
                s["stop"]()
            except Exception:
                pass
        self.streams = []

    def _signature(self):
        try:
            return self._probe()
        except Exception:
            return None

    # ---------------- 对外 ----------------
    def reopen(self) -> None:
        log("[设备变化] 重新连接音频设备…")
        try:
            self._close()
            self._open()
            log(f"[设备变化] 重连完成，当前 {len(self.streams)} 路输入")
        except Exception as exc:  # noqa: BLE001
            log(f"  [warn] 重连失败: {type(exc).__name__}: {str(exc)[:90]}")

    def watch(self, stop: threading.Event, period: float = 3.0) -> None:
        while not stop.is_set():
            for _ in range(max(1, int(period * 2))):
                if stop.is_set():
                    return
                time.sleep(0.5)
            cur = self._signature()
            if cur is not None and cur != self.opened:
                log(f"\n[设备变化] {self.opened} -> {cur}")
                # 这是**确定**的设备变化，不是"可能空闲"，所以清掉退避立刻重连
                self.reopen_fails = 0
                self.next_reopen_at = 0.0
                self.stall_reported = False
                self.needs_reopen.set()
                time.sleep(2.0)   # 给 capture 循环时间处理

    def close(self) -> None:
        self._close()


class PaSource(_SourceBase):
    """Windows：pyaudiowpatch（WASAPI）。

    只有它能抓 loopback —— 也就是"系统正在播放的声音"，开会时最需要的那路。
    """

    def __init__(self, source: str):
        self.pa = None
        super().__init__(source)

    @staticmethod
    def _import():
        import pyaudiowpatch as pyaudio
        return pyaudio

    def _defaults(self, pa=None, pyaudio=None):
        pa = pa or self.pa
        pyaudio = pyaudio or self._import()
        out = []
        if self.source in ("loopback", "both"):
            lb = pa.get_default_wasapi_loopback()
            out.append(("loopback", int(lb["index"]), str(lb.get("name")),
                        int(lb["defaultSampleRate"]),
                        max(1, int(lb["maxInputChannels"]))))
        if self.source in ("mic", "both"):
            d = pa.get_default_input_device_info()
            out.append(("mic", int(d["index"]), str(d.get("name")),
                        int(d["defaultSampleRate"]),
                        max(1, int(d["maxInputChannels"]))))
        return out

    def _open(self) -> None:
        try:
            pyaudio = self._import()
        except ImportError:
            log("")
            log("  ┌─ 实时音频采集不可用 ────────────────────────────────")
            log("  │  Windows 上抓系统声音用的是 WASAPI loopback")
            log("  │  （pyaudiowpatch），这个包没装上。")
            log("  │")
            log("  │  重新双击「启动字幕.bat」会自动补齐依赖。")
            log("  └─────────────────────────────────────────────────────")
            log("")
            raise SystemExit(2)

        self._close()
        if self.pa is not None:
            try:
                self.pa.terminate()
            except Exception:
                pass
        # 必须重建 PyAudio：它的设备列表是初始化时缓存的，不重建就看不到新设备
        self.pa = pyaudio.PyAudio()
        self.opened = {}
        for label, idx, name, rate, ch in self._defaults(pyaudio=pyaudio):
            # 每路流一个队列 + 一个"最后一次回调"时间戳。
            # callback 里只做两件事：塞队列入、记时间 —— 必须快，
            # 因为它跑在 PortAudio 自己的音频线程上，慢一点就爆音/丢帧。
            q: "queue.Queue" = queue.Queue(maxsize=64)
            state = {"q": q, "last_cb": time.perf_counter()}

            def _cb(in_data, frame_count, time_info, status, _st=state):
                _st["last_cb"] = time.perf_counter()
                try:
                    _st["q"].put_nowait(in_data)
                except queue.Full:
                    # 下游跟不上：丢最旧的一帧，绝不阻塞回调线程
                    try:
                        _st["q"].get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        _st["q"].put_nowait(in_data)
                    except queue.Full:
                        pass
                return (None, pyaudio.paContinue)

            try:
                st = self.pa.open(format=pyaudio.paInt16, channels=ch, rate=SR,
                                  input=True, input_device_index=idx,
                                  frames_per_buffer=512, stream_callback=_cb)
                rs, used = None, SR
            except Exception:
                try:
                    st = self.pa.open(format=pyaudio.paInt16, channels=ch,
                                      rate=rate, input=True,
                                      input_device_index=idx,
                                      frames_per_buffer=1024,
                                      stream_callback=_cb)
                    rs, used = StreamResampler(rate, SR), rate
                except Exception as exc:  # noqa: BLE001
                    log(f"  [warn] 打不开 {label} ({name}): {str(exc)[:80]}")
                    continue

            def _stop(_st=st):
                try:
                    _st.stop_stream()
                    _st.close()
                except Exception:
                    pass

            self.streams.append({"st": st, "ch": ch, "rs": rs,
                                 "label": label, "name": name, "fails": 0,
                                 "q": q, "state": state, "stop": _stop})
            self.opened[label] = (idx, name)
            log(f"  已连接 {label}: {name}  ({used} Hz -> 16k, {ch} ch)")
        self.last_audio_at = time.perf_counter()

    def _probe(self):
        try:
            pyaudio = self._import()
        except ImportError:
            return None
        try:
            tmp = pyaudio.PyAudio()
        except Exception:
            return None
        try:
            return {lbl: (idx, nm)
                    for lbl, idx, nm, _r, _c in self._defaults(pa=tmp)}
        finally:
            try:
                tmp.terminate()
            except Exception:
                pass

    def close(self) -> None:
        self._close()
        if self.pa is not None:
            try:
                self.pa.terminate()
            except Exception:
                pass
            self.pa = None


class SdSource(_SourceBase):
    """macOS / Linux：sounddevice（PortAudio），读普通输入设备。

    macOS 上没有系统级的回环接口，所以要抓会议声音必须先装一个虚拟声卡
    （[BlackHole](https://github.com/ExistentialAudio/BlackHole)，免费开源）。
    装完之后它在系统里就是一个**普通输入设备**，这里按普通输入设备读就行。
    Linux 上对应 PulseAudio 的 `.monitor` 源，同样是普通输入设备。

    没装虚拟声卡时退回默认输入设备（麦克风）—— 至少能抓自己说话。
    """

    @staticmethod
    def _import():
        import sounddevice as sd
        return sd

    def _pick(self, sd):
        """挑出要用的设备，返回 [(label, idx, name, rate, ch), ...]。"""
        devs = list(sd.query_devices())
        ins = [(i, d) for i, d in enumerate(devs)
               if int(d.get("max_input_channels") or 0) > 0]

        def virt():
            for i, d in ins:
                low = str(d["name"]).lower()
                if any(h in low for h in _VIRTUAL_HINTS):
                    return i, d
            return None, None

        out = []
        if self.source in ("loopback", "both"):
            i, d = virt()
            if d is None:
                if self.source == "loopback":
                    self._no_virtual(sd, ins)
                # source == "both" 时没有虚拟声卡也不致命，只抓麦克风
            else:
                out.append(self._entry("loopback", i, d))
        if self.source in ("mic", "both"):
            try:
                idx = sd.default.device[0]
                d = devs[idx] if idx is not None and idx >= 0 else None
            except Exception:
                d = None
            if d is None and ins:
                idx, d = ins[0]
            if d is not None:
                out.append(self._entry("mic", idx, d))
        return out

    @staticmethod
    def _entry(label, idx, d):
        ch = max(1, min(2, int(d.get("max_input_channels") or 1)))
        return (label, int(idx), str(d["name"]),
                int(d.get("default_samplerate") or SR), ch)

    @staticmethod
    def _no_virtual(sd, ins):
        log("")
        log("  ┌─ 抓不到系统声音：没有找到虚拟声卡 ──────────────────")
        log("  │  macOS 不像 Windows 那样有系统级的回环接口，")
        log("  │  要抓会议/系统声音必须装一个虚拟声卡：")
        log("  │")
        log("  │      brew install --cask blackhole-2ch")
        log("  │")
        log("  │  装完还要在「音频 MIDI 设置」里建一个**多输出设备**")
        log("  │  （把「你的扬声器」和「BlackHole 2ch」勾在一起），")
        log("  │  否则你要么自己听不到会议、要么程序听不到。")
        log("  │")
        log("  │  想先抓麦克风：改用 --source mic")
        log("  └─────────────────────────────────────────────────────")
        if ins:
            log("  当前可用的输入设备：")
            for i, d in ins:
                log("    [%2d] %s" % (i, str(d["name"])[:60]))
        log("")
        raise SystemExit(2)

    def _open(self) -> None:
        try:
            sd = self._import()
        except ImportError:
            log("")
            log("  ┌─ 实时音频采集不可用 ────────────────────────────────")
            log("  │  缺少 sounddevice（PortAudio 的 Python 绑定）。")
            log("  │  重新双击启动脚本会自动补齐依赖。")
            log("  └─────────────────────────────────────────────────────")
            log("")
            raise SystemExit(2)

        self._close()
        self.opened = {}
        for label, idx, name, rate, ch in self._pick(sd):
            q: "queue.Queue" = queue.Queue(maxsize=64)
            state = {"q": q, "last_cb": time.perf_counter()}

            def _cb(indata, frames, time_info, status, _st=state):
                _st["last_cb"] = time.perf_counter()
                # 注意：sounddevice 给的 indata 只在回调期间有效，
                # 必须拷成 bytes 再进队列，否则读到的是被复用的缓冲区
                try:
                    _st["q"].put_nowait(indata.tobytes())
                except queue.Full:
                    try:
                        _st["q"].get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        _st["q"].put_nowait(indata.tobytes())
                    except queue.Full:
                        pass

            try:
                st = sd.InputStream(device=idx, channels=ch, samplerate=rate,
                                    dtype="int16", blocksize=1024,
                                    callback=_cb)
                st.start()
            except Exception as exc:  # noqa: BLE001
                log(f"  [warn] 打不开 {label} ({name}): {str(exc)[:90]}")
                continue

            def _stop(_st=st):
                try:
                    _st.stop()
                    _st.close()
                except Exception:
                    pass

            rs = None if rate == SR else StreamResampler(rate, SR)
            self.streams.append({"st": st, "ch": ch, "rs": rs,
                                 "label": label, "name": name, "fails": 0,
                                 "q": q, "state": state, "stop": _stop})
            self.opened[label] = (idx, name)
            log(f"  已连接 {label}: {name}  ({rate} Hz -> 16k, {ch} ch)")
        self.last_audio_at = time.perf_counter()


def open_audio_source(source: str) -> _SourceBase:
    """按平台挑采集后端。

    Windows 用 pyaudiowpatch（能抓 WASAPI loopback，也就是系统声音）；
    其它平台用 sounddevice（黑 macOS 靠 BlackHole 这类虚拟声卡把系统声音
    变成普通输入设备）。
    """
    if sys.platform == "win32":
        return PaSource(source)
    return SdSource(source)


def list_audio_devices() -> None:
    """打印当前平台的输入设备清单，排查"抓不到声音"时先看这个。"""
    print("平台: %s" % sys.platform)
    if sys.platform == "win32":
        try:
            import pyaudiowpatch as pa
        except ImportError:
            print("  pyaudiowpatch 未安装（Windows 上抓系统声音需要它）")
            return
        p = pa.PyAudio()
        try:
            print("\n--- WASAPI ---")
            for i in range(p.get_device_count()):
                d = p.get_device_info_by_index(i)
                api = p.get_host_api_info_by_index(d["hostApi"])["name"]
                if "WASAPI" not in api:
                    continue
                print("  [%2d] in=%d out=%d sr=%-6d %s"
                      % (i, int(d["maxInputChannels"]),
                         int(d["maxOutputChannels"]),
                         int(d["defaultSampleRate"]), str(d["name"])[:60]))
            try:
                lb = p.get_default_wasapi_loopback()
                print("  默认 loopback: [%d] %s" % (lb["index"], lb["name"]))
            except Exception as exc:
                print("  默认 loopback: 取不到（%s）" % type(exc).__name__)
            try:
                mi = p.get_default_input_device_info()
                print("  默认麦克风  : [%d] %s" % (mi["index"], mi["name"]))
            except Exception as exc:
                print("  默认麦克风  : 取不到（%s）" % type(exc).__name__)
        finally:
            p.terminate()
        return

    try:
        import sounddevice as sd
    except ImportError:
        print("  sounddevice 未安装（macOS/Linux 上需要它）")
        return
    print("\n--- sounddevice (PortAudio %s) ---" % sd.get_portaudio_version()[1])
    for i, d in enumerate(sd.query_devices()):
        if int(d.get("max_input_channels") or 0) <= 0:
            continue
        low = str(d["name"]).lower()
        mark = "  <-- 像虚拟声卡" if any(h in low for h in _VIRTUAL_HINTS) else ""
        print("  [%2d] ch=%d sr=%-6d %s%s"
              % (i, int(d["max_input_channels"]), int(d["default_samplerate"]),
                 str(d["name"])[:56], mark))
    try:
        print("  默认输入: %s" % sd.query_devices(kind="input")["name"])
    except Exception as exc:
        print("  默认输入: 取不到（%s）" % type(exc).__name__)

def _quiet_onnxruntime() -> None:
    """把 onnxruntime 的日志级别压到只报 ERROR。

    环境变量 ORT_LOGGING_LEVEL 已经在本文件开头设了，但那只在
    onnxruntime **首次初始化之前** 生效；万一被别处提前导入了就白设。
    这里再显式钉一次 —— 纯属防御，成本几乎为零。
    """
    try:
        import onnxruntime
        onnxruntime.set_default_logger_severity(3)   # 3 = 只报 ERROR
    except Exception:  # noqa: BLE001
        pass


def _make_segmenter(args) -> "VadSegmenter":
    return VadSegmenter(args.vad_model, min_speech=args.min_speech,
                        min_silence=args.min_silence, max_speech=args.max_speech,
                        threshold=args.vad_threshold,
                        energy_fallback=getattr(args, "energy_fallback", True))


def to_mono_f32(raw: bytes, channels: int) -> np.ndarray:
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        a = a.reshape(-1, channels).mean(axis=1)
    return a


def level_bar(rms: float, width: int = 18) -> str:
    return "▇" * int(min(rms * 400, 1.0) * width) + "░" * (width - int(min(rms * 400, 1.0) * width))


def summarise(stats, lock, wall: float) -> None:
    with lock:
        lat = stats["lat"]
        log("")
        log("=" * 80)
        if not lat:
            log("没有产生任何语音段。（检查音频源是否有声音、或 VAD 阈值）")
        else:
            log(f"共 {len(lat)} 段 | 墙钟 {wall:.1f}s")
            log(f"端到端延迟: avg={sum(lat)/len(lat)*1000:.0f}ms  "
                f"中位={sorted(lat)[len(lat)//2]*1000:.0f}ms  max={max(lat)*1000:.0f}ms")
            wt = stats.get("wait") or [0.0]
            log(f"  其中『等待』部分: avg={sum(wt)/len(wt)*1000:.0f}ms  max={max(wt)*1000:.0f}ms")
            log(f"  其中『计算』部分: avg={(sum(lat)-sum(wt))/len(lat)*1000:.0f}ms")
            pc = stats.get("percept") or []
            if pc:
                log(f"  ★ 开口→字幕（真实感知延迟）: avg={sum(pc)/len(pc):.2f}s  "
                    f"中位={sorted(pc)[len(pc)//2]:.2f}s  max={max(pc):.2f}s")
            log(f"超过 5s 的段: {sum(1 for x in lat if x > 5.0)} 个")
            log(f"语种分布: {stats['lang']}")
            log(f"跳过(过短/过弱)的段: {stats.get('skipped', 0)} 个")
            log(f"丢弃(疑似 ASR 幻觉)的段: {stats.get('halluc', 0)} 个")
        log("=" * 80)


# ----------------------------------------------------------------------------
# 6. 主流程
# ----------------------------------------------------------------------------
def _interim_loop(models, args, int_q, get_segs, stop, ov_q) -> None:
    """流式临时结果线程（live 与 file 共用）。

    对方还在说时就把已识别的部分显示出来（暗色临时行）。
    段一结束就丢弃（靠 segments 的 seq 判断），正式结果由 Worker 负责输出。
    这条路径让「开口→看到字」从约 3.1s 降到约 1.4s。
    """
    while not stop.is_set():
        try:
            audio, seq, idx = int_q.get(timeout=0.3)
        except queue.Empty:
            continue
        if audio is None:
            break
        segs = get_segs()
        if idx >= len(segs) or segs[idx].seq != seq:
            continue                                  # 段已结束，丢弃
        t_int = time.perf_counter()
        try:
            lang, _p, _u, text, _r = models.recognize(audio, lang_hint=models.last_lang)
        except Exception:  # noqa: BLE001
            continue
        segs = get_segs()
        if not text or idx >= len(segs) or segs[idx].seq != seq:
            continue                                  # 算完了但段已结束 -> 丢弃
        # 太短的临时结果没意义（会是「。」「I.」「Ты」这种），干脆不显示
        if len(text.strip(" .,，。、；;：:！!？?、-—「」『』()（）")) < 3:
            continue
        zh = ""
        if args.translate and lang != "zh":
            try:
                zh = models.translate(text, lang, "", "")
            except Exception:  # noqa: BLE001
                zh = ""
        try:
            if args.overlay and ov_q is not None:
                ov_q.put(("__INTERIM__", text, zh))
            dur = audio.size / SR
            log(f"[临时] 说了 {dur:.2f}s -> 开口→临时字幕 "
                f"{dur + (time.perf_counter()-t_int):.2f}s  {text[:44]}")
        except Exception:  # noqa: BLE001
            pass


def run_file(args, models, stats, lock) -> None:
    import soundfile as sf

    log(f"离线模式: {args.file}  （不会播放声音）")
    d, sr = sf.read(args.file, dtype="float32", always_2d=False)
    if d.ndim > 1:
        d = d.mean(axis=1)
    if sr != SR:
        n = int(round(len(d) * SR / sr))
        d = np.interp(np.linspace(0, len(d) - 1, n), np.arange(len(d)), d).astype(np.float32)
        sr = SR
    log(f"音频 {len(d)/sr:.2f}s，{'真实速度' if args.realtime else '全速'}处理\n")

    seg = VadSegmenter(args.vad_model, min_speech=args.min_speech, min_silence=args.min_silence,
                       max_speech=args.max_speech, threshold=args.vad_threshold)
    q: queue.Queue = queue.Queue()
    int_q: "queue.Queue" = queue.Queue(maxsize=1)
    stop = threading.Event()
    if args.interim:
        threading.Thread(target=_interim_loop,
                         args=(models, args, int_q, lambda: [seg], stop, None),
                         daemon=True).start()
    w = Worker(models, q, stats, lock, args.translate, args.min_silence)
    w.start()

    t_start = time.perf_counter()
    int_last = 0.0
    F = seg.frame
    for i in range(len(d) // F):
        frame = d[i * F:(i + 1) * F]
        audio_t = (i + 1) * F / SR
        for item in seg.feed(frame, audio_t):
            q.put(item)
        # ---- 流式临时结果 ----
        if args.interim and audio_t - int_last > args.interim_interval:
            snap = seg.snapshot(args.interim_min)
            if snap is not None:
                int_last = audio_t
                try:
                    int_q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    int_q.put_nowait((snap[0], snap[1], 0))
                except queue.Full:
                    pass
        if args.realtime:
            slack = (t_start + audio_t) - time.perf_counter()
            if slack > 0:
                time.sleep(slack)

    stop.set()
    for item in seg.flush(len(d) / SR):
        q.put(item)
    q.put(None)
    w.join()
    log(f"\n(VAD 强制切断 {seg.n_force} 次 · 能量兜底 {seg.n_energy} 次 "
        f"· 低能量切分 {seg.n_quiet_cut} 次)")
    log(f"(翻译带上下文: 成功 {models.n_ctx} 次 / 退回单独翻译 {models.n_ctx_fail} 次)")
    if models.n_mt_pending:
        log(f"(翻译模型就绪前跳过的段: {models.n_mt_pending} 个 —— 那些段只显示了原文)")
    summarise(stats, lock, time.perf_counter() - t_start)


def run_live(args, models, stats, lock, overlay=None) -> None:
    # 按平台挑采集后端：Windows 走 pyaudiowpatch（能抓 WASAPI loopback），
    # macOS/Linux 走 sounddevice（靠 BlackHole 这类虚拟声卡读普通输入设备）
    src = open_audio_source(args.source)
    segs = [_make_segmenter(args) for _ in src.streams]

    q: queue.Queue = queue.Queue()
    ov_q: "queue.Queue" = queue.Queue()
    hud_q: "queue.Queue" = queue.Queue(maxsize=1)
    int_q: "queue.Queue" = queue.Queue(maxsize=1)    # 流式临时结果，只保留最新的一个
    int_last = [0.0] * max(1, len(src.streams))
    stop = threading.Event()
    on_seg = (lambda s, z, l, t: ov_q.put((s, z, t))) if args.overlay else None
    w = Worker(models, q, stats, lock, args.translate, args.min_silence, on_seg)
    w.start()
    threading.Thread(target=src.watch, args=(stop,), daemon=True).start()

    want_interim = bool(args.interim)
    log("流式临时结果: " + ("开（暗色行显示，边说边出字）" if want_interim else "关"))

    if want_interim:
        threading.Thread(target=_interim_loop,
                         args=(models, args, int_q, lambda: segs, stop, ov_q),
                         daemon=True).start()

    t0 = time.perf_counter()

    def capture_loop() -> None:
        nonlocal segs, int_last
        last_hud = 0.0
        last_bar = 0.0
        last_dbg = 0.0
        warned = False
        while not stop.is_set():
            # ---- 设备变化 / 停投 -> 重连并重建分段器 ----
            if src.needs_reopen.is_set():
                src.needs_reopen.clear()
                now_r = time.perf_counter()
                if now_r < src.next_reopen_at:
                    time.sleep(0.2)          # 退避中，别疯狂重连
                    continue
                src.reopen()
                src.reopen_fails += 1
                # 2s / 4s / 5s，上限 5s。
                # 上限刻意压得低：设备只是暂时空闲（没人说话、没在放音）时，
                # loopback 本来就不产出数据，但**音频一回来我们就该立刻跟上**。
                # 退避到 30s 的话，那段空窗看起来和"卡死"一模一样，会让人
                # 误判成没修好。5s 的代价是设备空闲时每 5 秒重开一次流，
                # 实测可忽略（每次几毫秒，且此时没有数据流要处理）。
                src.next_reopen_at = now_r + min(5.0, 2.0 ** min(src.reopen_fails, 3))
                segs = [_make_segmenter(args) for _ in src.streams]
                int_last = [0.0] * max(1, len(src.streams))
                last_hud = last_bar = 0.0
                warned = False
                if src.reopen_fails == 4:
                    log("  [warn] 连续重连 4 次仍未收到音频数据。两种可能：")
                    log("         1) 当前默认输出设备上没有任何声音在播放 ——")
                    log("            WASAPI loopback 对空闲设备不产出数据，这是正常的，")
                    log("            一有声音就会自动恢复；")
                    log("         2) 默认设备不可用（被独占 / 驱动异常）。")
                    log("         将以最多 5 秒为间隔继续重试，不再刷屏。")
                if not src.streams:
                    time.sleep(0.5)
                continue
            if not src.streams:
                time.sleep(0.5)
                src.needs_reopen.set()
                continue

            for idx, s in enumerate(src.streams):
                if idx >= len(segs):
                    continue
                # callback 模式：从队列取。这里**永远不会**无限阻塞 ——
                # 这正是修掉"卡死"的关键：设备失效时只是没有数据进来，
                # 而不是有个线程永远卡在 read() 里出不来。
                try:
                    raw = s["q"].get(timeout=0.25)
                except queue.Empty:
                    quiet = time.perf_counter() - s["state"]["last_cb"]
                    if quiet > src.stall_secs:
                        if not src.stall_reported:
                            src.stall_reported = True
                            log(f"  [warn] {s['label']} 已 {quiet:.1f}s 没有音频数据"
                                f"（默认设备被切换 / 端点变空闲），尝试重连…")
                        src.needs_reopen.set()
                    continue
                s["fails"] = 0
                src.last_audio_at = time.perf_counter()
                if src.stall_reported:
                    log(f"  [ok] {s['label']} 音频已恢复（{s['name']}）")
                src.reopen_fails = 0
                src.next_reopen_at = 0.0
                src.stall_reported = False
                a = to_mono_f32(raw, s["ch"])
                if s["rs"] is not None:
                    a = s["rs"].process(a)
                if a.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(a ** 2)))
                now = time.perf_counter() - t0
                for item in segs[idx].feed(a, now):
                    q.put(item)
                # ---- 流式临时结果：边说边出字 ----
                if want_interim and now - int_last[idx] > args.interim_interval:
                    snap = segs[idx].snapshot(args.interim_min)
                    if snap is not None:
                        int_last[idx] = now
                        try:
                            int_q.get_nowait()          # 丢掉旧的，只留最新
                        except queue.Empty:
                            pass
                        try:
                            int_q.put_nowait((snap[0], snap[1], idx))
                        except queue.Full:
                            pass
                t_now = time.perf_counter()
                if t_now - last_bar > 0.12:
                    last_bar = t_now
                    try:
                        hud_q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        hud_q.put_nowait((rms, segs[idx].progress()))
                    except queue.Full:
                        pass
                if t_now - last_hud > 0.5:
                    last_hud = t_now
                    with lock:
                        sys.stdout.write(
                            f"\r  [{now:7.2f}s] {s['label'][:8]:<8} {level_bar(rms)} {rms:.4f}  "
                            f"队列={q.qsize():2d}  已完成={stats['n']:3d}   "
                        )
                        sys.stdout.flush()
                # 每 2 秒把电平/VAD 状态写进日志 —— 排查"没输出"时靠这个
                if t_now - last_dbg > 2.0:
                    last_dbg = t_now
                    sg = segs[idx]
                    log(f"[电平] {s['label']} rms={rms:.4f} 进度={sg.progress():.2f} "
                        f"语音累计={sg.speech_run:.2f}s 强制切断={sg.n_force} "
                        f"能量兜底={sg.n_energy} 已出段={stats['n']}")

    th = threading.Thread(target=capture_loop, daemon=True)
    th.start()

    # overlay 由 main() 提前创建并传入（这样窗口在加载模型前就已可见）
    if overlay is not None:

        def drain() -> None:
            while True:
                try:
                    s, z, t = ov_q.get_nowait()
                except queue.Empty:
                    break
                if s == "__INTERIM__":
                    overlay.push_interim(z, t)      # z=原文, t=译文（暗色临时行）
                else:
                    overlay.push(s, z, t)
                    overlay.set_progress(0.0, 0.0)  # 新字幕出来，进度条归零
            try:
                lvl, prg = hud_q.get_nowait()
            except queue.Empty:
                pass
            else:
                overlay.set_progress(lvl, prg)
            overlay.root.after(80, drain)

        def on_quit() -> None:
            stop.set()

        overlay.on_quit = on_quit
        overlay.root.after(120, drain)
        log("悬浮字幕窗已打开：左键拖动移动 · 右键 / Esc 关闭\n")
        try:
            overlay.root.mainloop()
        except KeyboardInterrupt:
            pass
        log("悬浮窗已关闭，收尾中……")
    else:
        log("采集中…… Ctrl+C 停止\n")
        try:
            while th.is_alive():
                th.join(timeout=0.5)
        except KeyboardInterrupt:
            log("\n\n停止中……")

    stop.set()
    for sg in segs:
        for item in sg.flush(time.perf_counter() - t0):
            q.put(item)
    log(f"\n(VAD 强制切断 {sum(s.n_force for s in segs)} 次 · "
        f"能量兜底出段 {sum(s.n_energy for s in segs)} 次 · "
        f"低能量切分 {sum(s.n_quiet_cut for s in segs)} 次)")
    log(f"(翻译带上下文: 成功 {models.n_ctx} 次 / 退回单独翻译 {models.n_ctx_fail} 次)")
    if models.n_mt_pending:
        log(f"(翻译模型就绪前跳过的段: {models.n_mt_pending} 个 —— 那些段只显示了原文)")
    q.put(None)
    w.join(timeout=180)
    src.close()
    summarise(stats, lock, time.perf_counter() - t0)


def main() -> int:
    _quiet_onnxruntime()
    ap = argparse.ArgumentParser(description="中/英/俄 实时双语字幕（本地 · 绝不播放声音）")
    ap.add_argument("--source", choices=["loopback", "mic", "both"], default="loopback")
    ap.add_argument("--file", help="离线自测：读取音频文件（不播放声音）")
    ap.add_argument("--realtime", action="store_true", help="离线模式按真实速度处理")
    ap.add_argument("--no-translate", dest="translate", action="store_false", default=True)
    ap.add_argument("--vad-model", default=VAD_MODEL_DEFAULT)
    ap.add_argument("--vad-threshold", type=float, default=0.25,
                    help="语音判定阈值。音乐/弱人声识别不出来时可以调低（如 0.15）")
    ap.add_argument("--no-energy-fallback", dest="energy_fallback", action="store_false",
                    default=True,
                    help="关闭能量兜底分段（默认开：VAD 判不出语音时仍按能量出段）")
    ap.add_argument("--min-speech", type=float, default=0.20)
    ap.add_argument("--no-interim", dest="interim", action="store_false", default=True,
                    help="关闭流式临时结果。默认开：边说边出暗色字幕，"
                         "把开口到看到字的等待从约 3.1s 降到约 1.4s（代价是文字会随说话刷新）")
    ap.add_argument("--interim-interval", type=float, default=1.0,
                    help="临时结果刷新间隔（秒）")
    ap.add_argument("--interim-min", type=float, default=1.0,
                    help="至少累积多久才出临时结果（秒）。太小会出「。」这类无意义片段")
    ap.add_argument("--min-silence", type=float, default=0.20,
                    help="静音多久算一句结束。越大字幕越完整，但延迟越高")
    ap.add_argument("--max-speech", type=float, default=1.4,
                    help="单段最长时长 —— **这是延迟最大的那个旋钮**。"
                         "实测（同一段样例，定稿字幕的中位延迟）："
                         "2.2s→1.93s  1.6s→1.83s  1.4s→1.52s  1.2s→1.41s  1.0s→1.22s。"
                         "调小=更快，但句子更容易从中间被切开。"
                         "注意：只在连续说话、没有自然停顿时才起作用")
    ap.add_argument("--engines-config", default=os.path.join(HERE, "engines.json"),
                    help="引擎路由配置（语种→引擎 的映射、各引擎参数）。改这里就能换引擎，不用动代码")
    ap.add_argument("--appearance", default=os.path.join(HERE, "appearance.json"),
                    help="外观配置（字号/字体/颜色/尺寸）。改这里就能换皮肤，不用动代码")
    ap.add_argument("--appearance-preset", default=None,
                    help="套用现成外观预设：cinema（电影字幕）/ compact（紧凑）/ "
                         "light（浅色）/ large（大字）")
    ap.add_argument("--write-appearance", action="store_true",
                    help="把默认外观配置写到文件（含全部可调项与注释），然后退出")
    ap.add_argument("--tune", action="store_true",
                    help="打开可视化外观设置面板（字号/字体/颜色/版式，带实时预览）后退出")
    ap.add_argument("--list-engines", action="store_true",
                    help="列出所有已注册的引擎（含 plugins/ 里的插件）后退出")
    ap.add_argument("--gigaam-model", default="gigaam-v3-e2e-rnnt",
                    help="（已被 engines.json 取代）")
    ap.add_argument("--mt-model", default="utrobinmv/t5_translate_en_ru_zh_small_1024")
    ap.add_argument("--nllb-model", default="facebook/nllb-200-distilled-600M",
                    help="非常用语言的翻译模型（按需加载，约 2.4GB）")
    ap.add_argument("--sensevoice-dir", default=os.path.join(HERE, "models", "sensevoice"),
                    help="SenseVoice 模型目录（中/英/日/韩/粤，比 whisper 快约 14 倍）")
    ap.add_argument("--no-sensevoice", dest="sensevoice", action="store_false", default=True,
                    help="禁用 SenseVoice，中/英回退到 whisper-small（更准但慢约 14 倍）")
    ap.add_argument("--mt-beam", type=int, default=2,
                    help="翻译的 beam search 宽度。实测 1->2 是质变（修繁体、保住人名/术语），再往上收益很小")
    ap.add_argument("--mt-context", dest="mt_context", action="store_true", default=False,
                    help="翻译时带上一句作为上下文。实测成功率仅约 38%%，且译文不一致时会留下残留片段，默认关闭")
    ap.add_argument("--langs", default="zh,en,ru,tr",
                    help="支持的语种，逗号分隔；不在其中的语种会被明确提示，而不是硬掰成已知语种")
    ap.add_argument("--ru-prior", type=float, default=0.0,
                    help="额外给俄语的固定加成（默认 0；一般 --lid-prior 就够，"
                         "这个是给「就是确定俄语为主」的场景兜底用的）")
    ap.add_argument("--lid-prior", type=float, default=0.6,
                    help="主导语种先验强度：按最近 --lid-window 段的语种分布加权。"
                         "0 关闭。会议里语种不会每句变，这个用来压住"
                         "「俄语被系统性判成英语」那类误判（防漂移；"
                         "--lid-hold 只防抖动，两件事）")
    ap.add_argument("--lid-window", type=int, default=40,
                    help="主导语种先验看最近多少段（默认 40；调大更稳但切换更迟钝）")
    ap.add_argument("--lid-every", type=int, default=3,
                    help="每隔几段才真跑一次语种识别（默认 3）。语种不会每句变，"
                         "而 LID 占「识别+转写」约 70%% —— 调大更快，"
                         "但语种切换最多滞后这么多段才发现。1 = 每段都跑")
    ap.add_argument("--lid-conf", type=float, default=0.7,
                    help="低于此置信度就做小模型投票重排（重排很便宜，调高更稳）")
    ap.add_argument("--lid-hold", type=int, default=2,
                    help="低置信度时沿用上一段的语种，连续这么多段都指向别的语种"
                         "才真的切换（默认 2；1 表示不粘滞，调大更稳但切语种更迟钝）")
    ap.add_argument("--overlay", dest="overlay", action="store_true", default=True,
                    help="显示悬浮字幕窗（默认开）")
    ap.add_argument("--no-overlay", dest="overlay", action="store_false",
                    help="只用控制台显示，不开悬浮窗")
    ap.add_argument("--ask", action="store_true", default=False,
                    help="启动时弹出选择界面（选语种与音频来源，选择会被记住）")
    ap.add_argument("--list-audio-devices", action="store_true", default=False,
                    help="只打印当前平台的输入设备清单然后退出（排查抓不到声音用）")
    ap.add_argument("--overlay-lines", type=int, default=None,
                    help="左栏显示最近几条（双语）。不填则用 appearance.json")
    ap.add_argument("--overlay-alpha", type=float, default=None,
                    help="悬浮窗不透明度 0-1。不填则用 appearance.json")
    ap.add_argument("--overlay-width", type=float, default=None,
                    help="悬浮窗宽度占屏幕比例。不填则用 appearance.json")
    ap.add_argument("--overlay-font", type=float, default=None,
                    help="左栏译文基准字号。不填则用 appearance.json")
    ap.add_argument("--overlay-history", type=int, default=None,
                    help="右栏显示最近几条中文译文（0=关闭右栏）。不填则用 appearance.json")
    ap.add_argument("--overlay-hist-font", type=float, default=None,
                    help="右栏基准字号。不填则用 appearance.json")
    ap.add_argument("--log", default="live_log.txt", help="UTF-8 日志文件（程序自己写，避免编码问题）")
    args = ap.parse_args()

    # ---- 导出默认外观配置 ----
    if args.write_appearance:
        p = args.appearance
        if os.path.exists(p) and not args.appearance_preset:
            print(f"已存在，未覆盖: {p}")
            print(f"（想重新生成就先删掉它）")
        else:
            with open(p, "w", encoding="utf-8") as fh:
                json.dump(DEFAULT_APPEARANCE, fh, ensure_ascii=False, indent=2)
            print(f"已写出默认外观配置: {p}")
        print(f"\n可调项：字体 font_family / 字号 font_* / 颜色 overlay.colors / "
              f"尺寸 lines·width_ratio·alpha")
        print(f"预设：{', '.join(APPEARANCE_PRESETS)}"
              f"   （用法：--appearance-preset cinema）")
        return 0

    # ---- 列出可用引擎（含 plugins/ 里的插件）----
    if args.list_engines:
        import engines as _e

        opts = _e.load_config(args.engines_config).get("engine_options", {})
        _e.load_plugins(os.path.join(HERE, "plugins"))
        print("已注册的引擎（标 ★ 的是 plugins/ 加载的）\n")
        for kind, cn in (("asr", "语音识别"), ("mt", "翻译"), ("lid", "语种识别")):
            print(f"【{cn}】")
            for name, cls in sorted(_e.REGISTRY[kind].items()):
                langs = "、".join(cls.languages) if cls.languages else "不限定"
                plug = "★" if getattr(cls, "__module__", "").startswith("ls_plugin_") else " "
                print(f"  {plug} {name:16s} {getattr(cls, 'description', ''):<44s} 支持: {langs}")
            print()
        print(f"配置文件: {args.engines_config}")
        print(f"已配置参数的引擎: {', '.join(sorted(opts)) or '（无）'}")
        print("\n自定义引擎：把 .py 放进 plugins/ 目录，参考 plugins/example_engine.py")
        return 0

    # ---- 只列出音频设备（排查"抓不到声音"第一步就看这个）----
    if args.list_audio_devices:
        list_audio_devices()
        return 0

    # ---- 可视化外观设置面板 ----
    if args.tune:
        tuner = AppearanceTuner(
            load_appearance(args.appearance, None), args.appearance)
        res = tuner.show()
        if res is None:
            print("已取消，未修改。")
        else:
            o = res.get("overlay", {})
            print(f"已保存到 {args.appearance}")
            print(f"  译文字号 {o.get('font_zh')} / 原文字号 {o.get('font_src')} "
                  f"/ 行数 {o.get('lines')} / 历史 {o.get('history_lines')}")
            print(f"  背景 {o.get('colors', {}).get('bg')}")
            print("重启程序生效。")
        return 0

    # ---- 外观配置（字号/字体/颜色/尺寸）----
    # 必须在弹出选择界面**之前**加载：界面本身也要用这套外观。
    appearance = load_appearance(args.appearance, args.appearance_preset)

    # ---- 启动选择界面（在加载模型之前，让用户不用干等）----
    if args.ask:
        dlg = StartupDialog(args.source, args.langs,
                            os.path.join(HERE, "settings.json"),
                            appearance, args.appearance)
        res = dlg.show()
        if res is None:
            print("已取消。", flush=True)
            return 0
        args.source, args.langs = res

    global _LOG_FH
    try:
        _LOG_FH = open(args.log, "w", encoding="utf-8")
    except Exception:
        _LOG_FH = None

    log(f"启动设置: 音频源={args.source}  语种={args.langs}")

    log("=" * 80)
    log("中 / 英 / 俄  实时双语字幕")
    log("  本地 · 纯 CPU · 只被动采集，绝不播放任何声音")
    log("=" * 80)

    # ---- 外观配置（字号/字体/颜色/尺寸）----
    _ov = appearance.get("overlay", {})

    # ---- 先把悬浮窗显示出来，再加载模型 ----
    # 之前是"先加载 15s 才出现窗口"，用户会以为卡死了。现在窗口立刻可见并显示进度。
    overlay = None
    if args.overlay:
        try:
            overlay = SubtitleOverlay(
                n_lines=args.overlay_lines if args.overlay_lines is not None else _ov.get("lines"),
                alpha=args.overlay_alpha if args.overlay_alpha is not None else _ov.get("alpha"),
                width_ratio=(args.overlay_width if args.overlay_width is not None
                             else _ov.get("width_ratio")),
                font_zh=args.overlay_font if args.overlay_font is not None else _ov.get("font_zh"),
                font_src=_ov.get("font_src"),
                history_lines=(args.overlay_history if args.overlay_history is not None
                               else _ov.get("history_lines")),
                font_hist=(args.overlay_hist_font if args.overlay_hist_font is not None
                           else _ov.get("font_hist")),
                pos_file=os.path.join(HERE, "overlay_pos.txt"),
                appearance=appearance,
            )
            overlay.push("", "正在加载模型…", "")
            overlay.root.update()
            log(f"外观: 字体={overlay.FAM} 译文={overlay._fsize['zh']}pt "
                f"原文={overlay._fsize['src']}pt 行数={overlay.n} "
                f"历史={len(overlay.hist_labels)}")
        except Exception as exc:  # noqa: BLE001
            log(f"悬浮窗创建失败，回退控制台: {type(exc).__name__}: {str(exc)[:110]}")
            overlay = None

    def on_progress(msg: str) -> None:
        if overlay is not None:
            try:
                overlay.push("", msg, "")
                overlay.root.update()     # 立刻重绘，让加载进度可见
            except Exception:  # noqa: BLE001
                pass

    models = Models(args, on_progress=on_progress)
    # 翻译模型后台预热：不阻塞采集启动
    threading.Thread(target=models.warm_mt, daemon=True).start()
    stats = {"n": 0, "lat": [], "wait": [], "percept": [], "lang": {}}
    lock = threading.Lock()

    if args.file:
        run_file(args, models, stats, lock)
    else:
        run_live(args, models, stats, lock, overlay=overlay)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
