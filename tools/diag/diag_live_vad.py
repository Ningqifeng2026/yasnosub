# -*- coding: utf-8 -*-
"""决定性诊断：实时采集的音频，用两种"喂块大小"分别喂同一个 VAD。

  模式 A：按实际链路喂（重采样后每块约 342 样本）
  模式 B：先攒成 512 样本一块再喂

若 A 出不了段、B 能出段 —— 就证明是"喂块大小"的问题。
全程只被动采集，不播放任何声音。
"""
import time

import numpy as np
import sherpa_onnx

import live_subtitle as ls

SR = 16000
src = ls.AudioSource("loopback")
s = src.streams[0]
print(f"设备: {s['name']}   通道={s['ch']}   重采样={s['rs'] is not None}")

cfg = sherpa_onnx.VadModelConfig()
cfg.silero_vad.model = ls.VAD_MODEL_DEFAULT
cfg.silero_vad.threshold = 0.5
cfg.silero_vad.min_silence_duration = 0.25
cfg.silero_vad.min_speech_duration = 0.2
cfg.silero_vad.max_speech_duration = 1800.0
cfg.silero_vad.window_size = 512
cfg.sample_rate = SR


def make_vad():
    return sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=60)


def collect(seconds: float):
    """按实际链路采集，返回重采样后的 16k 音频数组（拼接好）。"""
    buf = []
    t0 = time.time()
    sizes = []
    while time.time() - t0 < seconds:
        raw = s["st"].read(1024, exception_on_overflow=False)
        a = ls.to_mono_f32(raw, s["ch"])
        if s["rs"] is not None:
            a = s["rs"].process(a)
        if a.size:
            buf.append(a)
            sizes.append(a.size)
    arr = np.concatenate(buf) if buf else np.zeros(0, np.float32)
    print(f"  采集 {seconds}s -> {len(arr)} 样本 ({len(arr)/SR:.2f}s)")
    if sizes:
        print(f"  每块大小: min={min(sizes)} max={max(sizes)} 典型={sizes[len(sizes)//2]}")
    return arr


def feed(vad, arr, chunk):
    """按给定块大小喂 VAD，返回出段数。"""
    segs, off = [], 0
    while off + chunk <= len(arr):
        vad.accept_waveform(np.ascontiguousarray(arr[off:off + chunk], dtype=np.float32))
        off += chunk
        while not vad.empty():
            segs.append(np.array(vad.front.samples, dtype=np.float32))
            vad.pop()
    if off < len(arr):
        vad.accept_waveform(np.ascontiguousarray(arr[off:], dtype=np.float32))
    vad.flush()
    while not vad.empty():
        segs.append(np.array(vad.front.samples, dtype=np.float32))
        vad.pop()
    return segs


print("\n采集 14 秒真实音频…")
audio = collect(14.0)
if audio.size < SR * 3:
    print("  采集太少，退出")
    src.close()
    raise SystemExit(1)
print(f"  整体 rms={np.sqrt(np.mean(audio**2)):.4f}  峰值={np.abs(audio).max():.4f}")

print("\n--- 模式 A：按实际链路块大小（≈342）喂 ---")
vad_a = make_vad()
got_a = feed(vad_a, audio, 342)
print(f"  VAD 出段 {len(got_a)} 个: {[round(len(x)/SR,2) for x in got_a[:10]]}")
del vad_a

print("\n--- 模式 B：攒成 512 样本一块喂 ---")
vad_b = make_vad()
got_b = feed(vad_b, audio, 512)
print(f"  VAD 出段 {len(got_b)} 个: {[round(len(x)/SR,2) for x in got_b[:10]]}")
del vad_b

print("\n--- 模式 C：整段一次性喂 ---")
vad_c = make_vad()
got_c = feed(vad_c, audio, len(audio))
print(f"  VAD 出段 {len(got_c)} 个: {[round(len(x)/SR,2) for x in got_c[:10]]}")

print("\n=== 结论 ===")
if len(got_a) == 0 and len(got_b) > 0:
    print("  ★ 确认：问题就是喂给 VAD 的块大小（342 不行，512 可以）")
elif len(got_a) == 0 and len(got_b) == 0:
    print("  ★ 三种模式都不出段 —— 这段音频里 VAD 检测不到语音（可能是音乐/纯噪音）")
else:
    print("  ★ 块大小不是问题")

src.close()
