# -*- coding: utf-8 -*-
"""可选：调用本地 transformers T5 模型做整句俄→中翻译。

默认不启用。设置环境变量后，阅读页点「翻译整句」会走这里：

    set YASNO_T5_MODEL=D:\\models\\yasno-t5        （本地目录）
    set YASNO_T5_MODEL=utrobinmv/t5_translate_en_ru_zh_small_1024  （HuggingFace 名称）

没装 transformers / torch，或模型路径不存在，就返回 {"ok": False, "reason": ...}，
界面会提示原因，不影响点词查释义。
"""

from __future__ import annotations

import os
import threading
from typing import Dict, Optional

ENV_VAR = "YASNO_T5_MODEL"
PROMPT_PREFIX = "translate Russian to Chinese: "

_lock = threading.Lock()
_pipeline = None
_pipeline_model: Optional[str] = None
_load_failed: Dict[str, str] = {}


def model_name() -> str:
    return (os.environ.get(ENV_VAR) or "").strip()


def _looks_like_local_path(name: str) -> bool:
    return (
        os.path.isabs(name)
        or name.startswith((".", "~"))
        or os.path.sep in name and (":" in name or name.startswith(os.path.sep))
        or "/" in name and os.path.exists(name)
    )


def _get_pipeline():
    """惰性加载并缓存 pipeline；失败原因记在 _load_failed 里。"""
    global _pipeline, _pipeline_model
    name = model_name()
    if not name:
        return None, "未配置环境变量 %s（指向本地 T5 模型目录或 HuggingFace 模型名）" % ENV_VAR
    if _pipeline is not None and _pipeline_model == name:
        return _pipeline, ""
    if name in _load_failed:
        return None, _load_failed[name]
    with _lock:
        if _pipeline is not None and _pipeline_model == name:
            return _pipeline, ""
        # 看起来是本地路径但不存在：直接报错，别让 transformers 去联网瞎找
        if _looks_like_local_path(name) and not os.path.isdir(name):
            reason = "模型目录不存在: %s" % name
            _load_failed[name] = reason
            return None, reason
        try:
            import torch  # noqa: F401  # type: ignore
            from transformers import pipeline  # type: ignore
        except ImportError as exc:
            reason = "缺少依赖（%s）。需要：pip install transformers torch" % exc
            _load_failed[name] = reason
            return None, reason
        try:
            pipe = pipeline(
                "text2text-generation",
                model=name,
                device=-1,  # CPU
            )
        except Exception as exc:  # noqa: BLE001 - 加载失败原因直接透出
            reason = "加载模型失败: %s: %s" % (type(exc).__name__, exc)
            _load_failed[name] = reason
            return None, reason
        _pipeline = pipe
        _pipeline_model = name
        return _pipeline, ""


def translate_sentence(text: str) -> Dict[str, object]:
    """翻译一句俄语；返回 {'ok': bool, 'text': str, 'reason': str}。"""
    text = (text or "").strip()
    if not text:
        return {"ok": False, "text": "", "reason": "原文为空"}
    pipe, reason = _get_pipeline()
    if pipe is None:
        return {"ok": False, "text": "", "reason": reason}
    try:
        out = pipe(PROMPT_PREFIX + text, max_new_tokens=256, do_sample=False)
        translated = ""
        if isinstance(out, list) and out and isinstance(out[0], dict):
            translated = str(out[0].get("generated_text", "")).strip()
        if not translated:
            return {"ok": False, "text": "", "reason": "模型没有返回译文"}
        return {"ok": True, "text": translated, "reason": ""}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "text": "", "reason": "翻译失败: %s: %s" % (type(exc).__name__, exc)}
