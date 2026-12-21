# sampleaudio —— 示例音频（自产，无第三方版权）

这些音频由 `tools/benchmarks/build_sample.py` 用**本机语音合成**生成，
不含任何第三方数据集音频。随便用。

| 文件 | 语言 | 时长 |
| --- | --- | --- |
| `zh.wav` | 中文 | 15.7s |
| `en.wav` | 英文 | 16.4s |
| `mixed.wav` | 混合（中→英→俄→中） | 41.7s |

## Ground truth（对照用）

**中文 `zh.wav`**

> 我们今天的会议主要讨论三个问题。第一是项目进度，第二是预算调整，第三是人员安排。请各位先看一下材料，稍后我们逐项讨论。

**英文 `en.wav`**

> Today we will cover three topics. First, project progress. Second, budget adjustments. Third, staffing arrangements. Please review the material first, and we will go through each item shortly.

`mixed.wav` 就是上面几段按 中文 → 英文 → 俄文 → 中文 的顺序拼起来的，
段与段之间留 0.8 秒静音，用来验证语种自动切换。

## 用别的音频

想试自己的材料，直接：

```bash
python live_subtitle.py --file 你的音频.wav --realtime
```

支持 wav / mp3 / flac / m4a（能解码多长就解多长）。
