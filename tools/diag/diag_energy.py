"""Diagnose why the artificial-silence force-cut never fires."""
import numpy as np
import soundfile as sf

HERE = r"C:\temp\asr"
SR = 16000

for f in ("mixed.wav", "zh.wav", "en.wav"):
    try:
        d, sr = sf.read(f"{HERE}\\testaudio\\{f}", dtype="float32", always_2d=False)
        if d.ndim > 1:
            d = d.mean(axis=1)
        print(f"{f:12s} rms={np.sqrt(np.mean(d**2)):.5f} peak={np.abs(d).max():.4f} dur={len(d)/sr:.1f}s")
    except Exception as exc:  # noqa: BLE001
        print(f"{f:12s} failed: {exc}")

print()
d, sr = sf.read(f"{HERE}\\testaudio\\mixed.wav", dtype="float32", always_2d=False)
if d.ndim > 1:
    d = d.mean(axis=1)

F = 512
# per-100ms rms profile so we can see whether the russian part passes 0.005
step = int(0.5 * SR)
print("0.5s 粒度的 RMS：")
line = []
for i in range(0, len(d), step):
    seg = d[i:i + step]
    line.append(f"{i/sr:5.1f}s:{np.sqrt(np.mean(seg**2)):.4f}")
print("  " + "  ".join(line))

# replicate the energy accumulator
rms_th = 0.005
energy_run = 0.0
max_speech = 2.5
events = []
for i in range(len(d) // F):
    frame = d[i * F:(i + 1) * F]
    rms = float(np.sqrt(np.mean(frame ** 2))) if frame.size else 0.0
    if rms > rms_th:
        energy_run += F / SR
    else:
        energy_run = 0.0
    if energy_run >= max_speech:
        events.append((i * F / SR, energy_run))
        energy_run = 0.0

print()
print(f"按 rms>{rms_th} 的判定，应触发注入 {len(events)} 次：")
for t, e in events[:15]:
    print(f"   t={t:.2f}s  energy_run={e:.2f}s")
