"""Diagnose the silero VAD: is it producing sensible speech probabilities?"""
import numpy as np
import onnxruntime as ort
import soundfile as sf

MODEL = r"C:\temp\asr\models\vad\silero_vad.onnx"
WAV = r"C:\temp\asr\testaudio\mixed.wav"
F = 512

d, sr = sf.read(WAV, dtype="float32", always_2d=False)
if d.ndim > 1:
    d = d.mean(axis=1)
print(f"audio {len(d)} samples @ {sr} Hz = {len(d)/sr:.2f}s")

sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
for i in sess.get_inputs():
    print(f"  IN  {i.name} {i.shape} {i.type}")
for o in sess.get_outputs():
    print(f"  OUT {o.name} {o.shape} {o.type}")


def run(state_shape, use_sr, label):
    state = np.zeros(state_shape, dtype=np.float32)
    probs = []
    n = len(d) // F
    for i in range(n):
        x = d[i * F : (i + 1) * F].reshape(1, -1).astype(np.float32)
        feed = {"input": x, "state": state}
        if use_sr:
            feed["sr"] = np.array(sr, dtype=np.int64)
        try:
            out = sess.run(None, feed)
        except Exception as exc:  # noqa: BLE001
            print(f"  [{label}] run failed: {type(exc).__name__}: {str(exc)[:160]}")
            return None
        state = out[1]
        probs.append(float(np.asarray(out[0]).reshape(-1)[0]))
    p = np.array(probs)
    print(f"  [{label}] frames={len(p)} min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f} "
          f"count>0.5={int((p>0.5).sum())} count>0.1={int((p>0.1).sum())}")
    print(f"        first 30: {np.round(p[:30],3)}")
    print(f"        t=2..3s : {np.round(p[62:94],3)}")
    return p


print("\n--- variant A: state (2,1,128), with sr ---")
run((2, 1, 128), True, "A")

print("\n--- variant B: state (2,1,128), no sr ---")
run((2, 1, 128), False, "B")

print("\n--- variant C: state (2,128) ---")
run((2, 128), True, "C")

# reference: sherpa-onnx VAD on the same audio
print("\n--- reference: sherpa-onnx VAD ---")
try:
    import sherpa_onnx

    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = MODEL
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.2
    cfg.silero_vad.max_speech_duration = 2.5
    cfg.silero_vad.window_size = F
    cfg.sample_rate = sr
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=120)
    got = []
    for i in range(len(d) // F):
        vad.accept_waveform(d[i * F : (i + 1) * F])
        while not vad.empty():
            got.append(np.array(vad.front.samples, dtype=np.float32))
            vad.pop()
    vad.flush()
    while not vad.empty():
        got.append(np.array(vad.front.samples, dtype=np.float32))
        vad.pop()
    print(f"  sherpa-onnx 切出 {len(got)} 段，时长: {[round(len(x)/sr,2) for x in got]}")
except Exception as exc:  # noqa: BLE001
    print(f"  sherpa-onnx 失败: {exc}")
