# -*- coding: utf-8 -*-
"""
插件示例 —— 把本文件复制成 my_xxx.py 就能改成你自己的引擎。

这个例子里两个"引擎"都是占位的，能跑通但不做真正的识别/翻译，
目的是让你看清**接口长什么样、要填哪几个方法**。

要真正接入一个模型，通常只需要：
  1. load() 里加载模型
  2. transcribe() / translate() 里调用它
就这么两步。
"""

import numpy as np

from engines import ASREngine, MTEngine, LIDEngine, register_asr, register_mt, register_lid


# ===========================================================================
# 示例 1：语音识别引擎
# ===========================================================================
@register_asr("example_asr")
class ExampleASR(ASREngine):
    """演示用：不做真识别，只按能量大小返回固定文本。"""

    description = "示例引擎（占位，不做真识别）"
    # 声明支持的语种；留空 () 表示"不限定，由你自己在 transcribe 里处理"
    languages = ("zh", "en")

    def load(self, cfg: dict) -> None:
        """加载模型。cfg 就是 engines.json 里 engine_options["example_asr"]。

        真实引擎在这里应该做：
            import onnxruntime as ort
            self.sess = ort.InferenceSession(cfg["model_path"])
        """
        self.model_path = cfg.get("model_path", "（未指定）")
        self.threshold = float(cfg.get("threshold", 0.01))

    def transcribe(self, audio: np.ndarray, lang: str) -> str:
        """audio: float32 numpy 数组，16kHz 单声道，已切成 1–3.5 秒的段。

        返回识别文本；返回空字符串表示"这段我没听出东西"。
        """
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
        if rms < self.threshold:
            return ""
        return f"[example_asr 收到了 {audio.size / 16000:.2f}s 音频, rms={rms:.4f}]"

    def close(self) -> None:
        """可选：释放资源。主程序退出时会调用。"""
        pass


# ===========================================================================
# 示例 2：翻译引擎
# ===========================================================================
@register_mt("example_mt")
class ExampleMT(MTEngine):
    """演示用：把文本原样返回，前面加个标记。"""

    description = "示例翻译引擎（占位，不做真翻译）"

    def load(self, cfg: dict) -> None:
        self.prefix = cfg.get("prefix", "（示例未翻译）")

    def translate(self, text: str, lang: str) -> str:
        """text 是要翻译的原文；lang 是它的语种。返回中文译文。

        返回空字符串表示"这次跳过翻译"，主程序会只显示原文。
        """
        return f"{self.prefix}{text}"


# ===========================================================================
# 示例 3：语种识别引擎
# ===========================================================================
@register_lid("example_lid")
class ExampleLID(LIDEngine):
    """演示用：永远返回中文。"""

    description = "示例语种识别（永远返回 zh）"

    def load(self, cfg: dict) -> None:
        self.always = cfg.get("always", "zh")

    def detect(self, audio: np.ndarray) -> tuple:
        """返回 (语种代码, 置信度 0–1)。"""
        return self.always, 1.0


# ===========================================================================
# 更实际的例子：接入一个 ONNX 模型（骨架，按需取消注释）
# ===========================================================================
# @register_asr("my_onnx_asr")
# class MyOnnxASR(ASREngine):
#     description = "我自己的 ONNX 语音识别模型"
#     languages = ("ru",)
#
#     def load(self, cfg):
#         import onnxruntime as ort
#         so = ort.SessionOptions()
#         so.intra_op_num_threads = int(cfg.get("threads", 4))
#         self.sess = ort.InferenceSession(
#             cfg["model_path"], sess_options=so,
#             providers=cfg.get("providers", ["CPUExecutionProvider"]))
#         self.in_name = self.sess.get_inputs()[0].name
#
#     def transcribe(self, audio, lang):
#         logits = self.sess.run(None, {self.in_name: audio[None, :].astype("float32")})[0]
#         return my_ctc_greedy_decode(logits)      # 自己写解码
