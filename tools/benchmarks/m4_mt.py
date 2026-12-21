"""M4: local MT for en->zh and ru->zh.

Tries Argos Translate (CTranslate2 based, no torch). Falls back to reporting what
is unavailable so we can pick another engine.
No audio is played.
"""
import time

TESTS = [
    ("en", "Today we will cover three topics.", "今天我们将讨论三个议题。"),
    ("en", "Second, budget adjustments.", "第二，预算调整。"),
    ("en", "and we will go through each item shortly.", "我们会很快逐项讨论。"),
    ("ru", "Это набор голосовых аудиоданных, который можно использовать для обучения систем искусственного интеллекта.",
     "这是一套语音音频数据集，可用于训练人工智能系统。"),
    ("ru", "Каждая запись была тщательно подготовлена.", "每段录音都经过精心准备。"),
]

OUT = r"C:\temp\asr\m4_out.txt"
lines = []


def L(s=""):
    print(s, flush=True)
    lines.append(s)
    try:
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    except OSError:
        pass


L("=== M4: 本地翻译 (en/ru -> zh) ===")

try:
    import argostranslate.package as ap
    import argostranslate.translate as at
except Exception as exc:  # noqa: BLE001
    L(f"argostranslate 导入失败: {type(exc).__name__}: {exc}")
    raise SystemExit(1)

L("argostranslate 导入 OK")
L()

t0 = time.perf_counter()
try:
    ap.update_package_index()
    avail = ap.get_available_packages()
    L(f"包索引更新 {time.perf_counter()-t0:.1f}s，可用包 {len(avail)} 个")
except Exception as exc:  # noqa: BLE001
    L(f"更新包索引失败: {type(exc).__name__}: {str(exc)[:200]}")
    raise SystemExit(1)

WANT = [("en", "zh"), ("ru", "zh"), ("ru", "en")]
L()
L("--- 目标语言包可用性 ---")
for frm, to in WANT:
    hit = [p for p in avail if p.from_code == frm and p.to_code == to]
    L(f"  {frm} -> {to} : {'✅ ' + str(len(hit)) + ' 个' if hit else '❌ 无'}")

# install what we need (en->zh definitely; ru->en enables a pivot for ru->zh)
L()
for frm, to in WANT:
    pkgs = [p for p in avail if p.from_code == frm and p.to_code == to]
    if not pkgs:
        continue
    try:
        t0 = time.perf_counter()
        path = pkgs[0].download()
        ap.install_from_path(path)
        L(f"  已安装 {frm}->{to}  ({time.perf_counter()-t0:.1f}s)")
    except Exception as exc:  # noqa: BLE001
        L(f"  安装 {frm}->{to} 失败: {type(exc).__name__}: {str(exc)[:160]}")

L()
L("--- 可用的本地翻译对 ---")
try:
    import argostranslate.settings as _s
    from argostranslate.translate import get_installed_languages

    langs = get_installed_languages()
    pairs = []
    for a in langs:
        for b in langs:
            try:
                a.get_translation(b)
                pairs.append(f"{a.code}->{b.code}")
            except Exception:  # noqa: BLE001
                pass
    L(f"  {pairs}")
except Exception as exc:  # noqa: BLE001
    L(f"  列举失败: {exc}")

L()
L("=" * 92)
L(f"{'方向':<8} {'耗时':>8} {'原文':<44} 译文")
L("=" * 92)

# warm up
try:
    at.translate("hello", "en", "zh")
except Exception:  # noqa: BLE001
    pass

times = []
for src, text, ref in TESTS:
    t0 = time.perf_counter()
    try:
        out = at.translate(text, src, "zh")
        dt = time.perf_counter() - t0
        times.append(dt)
        L(f"{src}->zh  {dt*1000:>7.0f}m {text[:42]:<44} {out}")
        L(f"{'':16} 参考译文: {ref}")
    except Exception as exc:  # noqa: BLE001
        L(f"{src}->zh  FAILED: {type(exc).__name__}: {str(exc)[:120]}")

L()
if times:
    L(f"翻译耗时: avg={sum(times)/len(times)*1000:.0f}ms  max={max(times)*1000:.0f}ms")
    L(f"5s 预算核算: ASR MAX 3.19s + 翻译 MAX {max(times):.2f}s = {3.19+max(times):.2f}s")
L()
L("=== M4 done ===")
