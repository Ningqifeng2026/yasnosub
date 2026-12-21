"""M5a result summary: translation engine selection for the zh/en/ru subtitle pipeline.

Conclusion (measured, AC power, 4 threads):
  WINNER  utrobinmv/t5_translate_en_ru_zh_small_1024   avg 302ms  max 350ms  (110.7M params, 211MB)
  runner  Opus-MT pivot ru->en->zh                      avg 510ms  max 584ms  (2 x ~77M)
  dropped facebook/nllb-200-distilled-600M              avg 1943ms max 2340ms (615M, blows budget)

Quality notes (ru->zh):
  T5    : 这是一组语音音频数据,可用于训练人工智能系统。        <- correct term "训练"
  pivot : 这是一个语音音频组,可用于培训人工智能系统。          <- wrong term "培训"
  T5    : 会议将于上午10点在三楼的谈判室开始。                 <- 谈判室 wrong for 会议室
  pivot : 会议将于上午10:00在三楼会议室开始。                  <- better here
  NLLB  : 会议将于上午10点开始,                              <- truncated
No audio is played in this file (it only records the findings).
"""

# Final budget with T5 (russian-dominant scenario, after 2.5s force-cut):
#   0.25 (silence wait) + 0.41 (tiny LID) + 2.00 (ASR) + 0.35 (T5) = 3.01s / 5.00s  -> 1.99s margin
print(__doc__)
