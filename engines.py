# -*- coding: utf-8 -*-
"""
引擎插件接口 —— 让任何人都能接自己的模型，不必改动主程序。

三种可扩展的引擎
----------------
· ASREngine —— 语音识别（音频 -> 文本）
· MTEngine  —— 翻译（文本 -> 中文）
· LIDEngine —— 语种识别（音频 -> 语种）

**它们都是可选的**：你没接的，就用内置的。

------------------------------------------------------------
怎么写一个插件
------------------------------------------------------------
1. 在 `plugins/` 目录下新建一个 .py 文件（文件名随意）
2. 继承对应的基类，用装饰器注册
3. 在 `engines.json` 里把某个语种指向你的引擎

完整示例见 `plugins/example_engine.py`，最小示例如下：

    import numpy as np
    from engines import ASREngine, register_asr

    @register_asr("my_asr")
    class MyASR(ASREngine):
        # 声明支持的语种；留空 () 表示"全部语种都归我"，由你自己在
        # transcribe() 里判断
        languages = ("zh", "en")

        def load(self, cfg):
            # cfg 就是 engines.json 里 engine_options["my_asr"] 那一块
            self.model = load_something(cfg.get("model_path"))

        def transcribe(self, audio, lang):
            # audio: float32 numpy 数组，16kHz 单声道，已经切好段（约 1–3.5 秒）
            # lang : 期望的语种代码（zh/en/ru/...）
            return "识别出的文本"

        # 可选：显存/内存吃紧时实现它
        # def close(self): ...

------------------------------------------------------------
engines.json 的结构
------------------------------------------------------------
    {
      "asr":  { "zh": "sensevoice", "ru": "gigaam", "default": "whisper" },
      "mt":   { "ru": "t5", "default": "nllb" },
      "lid":  "whisper_tiny",
      "engine_options": {
        "sensevoice": { "model_dir": "models/sensevoice", "num_threads": 4 },
        "my_asr":     { "model_path": "D:/models/whatever.onnx" }
      }
    }

· `asr` / `mt`：语种 -> 引擎名。查不到就用 `default`。
· `lid`：语种识别引擎名；填 `null` 表示不做语种识别（单语种场景）。
· `engine_options`：每个引擎自己解析的参数，接口不管内容。
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import traceback

# ---------------------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------------------
REGISTRY: dict = {"asr": {}, "mt": {}, "lid": {}}

_KIND_CN = {"asr": "语音识别", "mt": "翻译", "lid": "语种识别"}


# ---------------------------------------------------------------------------
# 基类
# ---------------------------------------------------------------------------
class Engine:
    """所有引擎的公共基类。"""

    #: 引擎名（注册时用的名字）
    name: str = "?"
    #: 一句话说明，会显示在 --list-engines 里
    description: str = ""
    #: 支持的语种；空元组表示"不限定，自己处理"
    languages: tuple = ()

    def __init__(self, cfg: dict | None = None):
        self.cfg = dict(cfg or {})
        self.load(self.cfg)

    def load(self, cfg: dict) -> None:
        """在这里加载模型。cfg 来自 engines.json 的 engine_options[name]。"""

    def close(self) -> None:
        """释放资源（可选）。"""

    def supports(self, lang: str) -> bool:
        return (not self.languages) or (lang in self.languages)


class ASREngine(Engine):
    """语音识别引擎。"""

    def transcribe(self, audio, lang: str) -> str:
        """audio: float32 numpy，16kHz 单声道；返回识别文本（可为空字符串）。"""
        raise NotImplementedError


class MTEngine(Engine):
    """翻译引擎（把任意源语言翻成中文）。"""

    def translate(self, text: str, lang: str) -> str:
        """返回中文译文；返回空字符串表示本次跳过。"""
        raise NotImplementedError


class LIDEngine(Engine):
    """语种识别引擎。"""

    def detect(self, audio) -> tuple:
        """返回 (语种代码, 置信度 0-1)。"""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# 注册装饰器
# ---------------------------------------------------------------------------
def _make_register(kind: str):
    def _deco(name: str):
        def _wrap(cls):
            cls.name = name
            REGISTRY[kind][name] = cls
            return cls
        return _wrap
    return _deco


register_asr = _make_register("asr")
register_mt = _make_register("mt")
register_lid = _make_register("lid")


# ---------------------------------------------------------------------------
# 插件加载
# ---------------------------------------------------------------------------
def load_plugins(folder: str, verbose: bool = True) -> list:
    """扫描并导入 folder 下所有 .py（除 _ 开头的），返回成功加载的文件名列表。

    单个插件出错不会影响其它插件，也不会让主程序崩 —— 只会打印警告。
    """
    loaded = []
    if not folder or not os.path.isdir(folder):
        return loaded
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".py") or fn.startswith("_"):
            continue
        path = os.path.join(folder, fn)
        mod_name = f"ls_plugin_{os.path.splitext(fn)[0]}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            loaded.append(fn)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  [warn] 插件 {fn} 加载失败: {type(exc).__name__}: {exc}",
                      flush=True)
                traceback.print_exc()
    return loaded


# ---------------------------------------------------------------------------
# 创建实例
# ---------------------------------------------------------------------------
def create(kind: str, name: str, engine_options: dict | None = None):
    """按名字创建引擎实例。名字不存在则抛 KeyError。"""
    cls = REGISTRY[kind].get(name)
    if cls is None:
        avail = ", ".join(sorted(REGISTRY[kind])) or "（无）"
        raise KeyError(f"未知的{_KIND_CN.get(kind, kind)}引擎 {name!r}；"
                       f"已注册的有: {avail}")
    cfg = (engine_options or {}).get(name, {})
    return cls(cfg)


def list_engines() -> dict:
    """返回 {kind: {name: cls}}，供 --list-engines 用。"""
    return {k: dict(v) for k, v in REGISTRY.items()}


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
DEFAULT_CONFIG = {
    "asr": {"default": "whisper"},
    "mt": {"default": "t5"},
    "lid": "whisper_tiny",
    "engine_options": {},
}


def load_config(path: str | None) -> dict:
    """读 engines.json；不存在或出错就用内置默认值（并提示）。"""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))     # 深拷贝
    if path and os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as fh:
                user = json.load(fh)
            for k in ("asr", "mt", "engine_options"):
                if isinstance(user.get(k), dict):
                    cfg[k].update(user[k])
            if "lid" in user:
                cfg["lid"] = user["lid"]
        except Exception as exc:  # noqa: BLE001
            print(f"  [warn] 读取 {path} 失败，使用默认配置: "
                  f"{type(exc).__name__}: {exc}", flush=True)
    return cfg


def save_default_config(path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(DEFAULT_CONFIG, fh, ensure_ascii=False, indent=2)


def pick(mapping: dict, lang: str):
    """从 {lang: engine} 里取；没有就取 default。"""
    if not isinstance(mapping, dict):
        return None
    return mapping.get(lang) or mapping.get("default")
