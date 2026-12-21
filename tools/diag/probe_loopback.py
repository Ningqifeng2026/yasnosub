"""Passive WASAPI loopback probe -- CAPTURE ONLY, never plays any audio.

Opens the default render device's loopback stream, samples the signal level for a
few seconds, and reports it. Safe to run at any time: it cannot produce sound.

Usage: python probe_loopback.py [seconds]
"""
import sys
import time

import numpy as np
import pyaudiowpatch as pyaudio

DURATION = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0


def line(s=""):
    print(s, flush=True)


pa = pyaudio.PyAudio()
try:
    lb = pa.get_default_wasapi_loopback()
except Exception as exc:  # noqa: BLE001
    line(f"无法获取 loopback 设备: {exc}")
    raise SystemExit(1)

line("=== loopback 设备（被动采集，不播放任何声音）===")
for k in ("index", "name", "hostApi", "maxInputChannels", "defaultSampleRate", "isLoopbackDevice"):
    line(f"  {k:20s} = {lb.get(k)}")

rate = int(lb["defaultSampleRate"])
ch = int(lb["maxInputChannels"])
line()
line(f"开始采集 {DURATION:.1f} 秒 ...")
line()

stream = pa.open(
    format=pyaudio.paInt16,
    channels=ch,
    rate=rate,
    input=True,
    input_device_index=lb["index"],
    frames_per_buffer=1024,
)
stream.start_stream()

frames = []
t0 = time.time()
buckets = []
cur_rms, cur_peak, cur_n = 0.0, 0.0, 0
bucket_start = t0
while time.time() - t0 < DURATION:
    try:
        raw = stream.read(1024, exception_on_overflow=False)
    except Exception as exc:  # noqa: BLE001
        line(f"读取错误: {exc}")
        break
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    frames.append(raw)
    rms = float(np.sqrt(np.mean(a**2))) if len(a) else 0.0
    pk = float(np.max(np.abs(a))) if len(a) else 0.0
    cur_rms += rms
    cur_peak = max(cur_peak, pk)
    cur_n += 1
    now = time.time()
    if now - bucket_start >= 0.5:
        buckets.append((now - t0, cur_rms / max(cur_n, 1), cur_peak))
        cur_rms, cur_peak, cur_n = 0.0, 0.0, 0
        bucket_start = now

stream.stop_stream()
stream.close()

line("  时间(s)   平均RMS    峰值")
for t, r, p in buckets:
    bar = "#" * min(int(r * 3000), 40)
    line(f"  {t:6.2f}  {r:9.5f}  {p:7.5f}  {bar}")

total = len(frames) * 1024 / rate
line()
line(f"共采集 ~{total:.2f} 秒数据")
if buckets and max(b[2] for b in buckets) < 0.002:
    line("结论：当前系统输出完全静音（没有音频在播放）——采集链路已打开且正常，")
    line("      但需要有声音经过默认输出设备时才能验证真实抓取效果。")
else:
    line("结论：检测到音频信号 —— ★ loopback 采集链路验证通过 ★")

pa.terminate()
