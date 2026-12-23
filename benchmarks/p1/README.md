# P1 CPU benchmark: two sounds and their start times

**Keep whole-clip CED-Tiny for candidate labels. Do not enable nearest-boundary timing by default.** On scenes with measured overlap, the whole clip identified both labels 40/61 times (65.6%). The one-second window approach got 27/61 (44.3%). Moving its timestamps to audio-mcp boundaries reduced correct label-plus-onset matches within 100 ms from 27 to 23 out of 122. No scene had both labels and both times correct within 100 ms under either primary timing method.

## Evidence

[Primary protocol](PROTOCOL.md) | [Summary](summary.json) | [Per-scene predictions](predictions.jsonl) | [Reference events, detector output and timing](runs.jsonl) | [Exploratory analysis](exploratory.json)

| Verified active overlap, 61 scenes | Whole clip | Sliding windows | Windows + audio-mcp |
| --- | ---: | ---: | ---: |
| Exact pair | 40 | 27 | 27 |
| Correct labels out of 122 | 100 | 84 | 84 |
| Median absolute onset error for matching labels | unavailable | 350 ms | 420 ms |
| Label and start within 100 ms | unavailable | 27/122 | 23/122 |
| Within 250 ms | unavailable | 30/122 | 31/122 |
| Within 500 ms | unavailable | 45/122 | 45/122 |

Two predictions and two unique reference labels per scene make label-plus-time F1 equal to hits / 122. The overlap subset has at least one shared active 10 ms frame. Across all 64 scheduled pairs the respective exact pair counts were 43, 30 and 30. Median timing errors were 350 and 400 ms. Both results point to the same decision. On the 16 solo controls the 0.1 gate returned exactly the correct set nine times, with six extra labels and three missing labels overall. The single digital silence control returned no gated labels. The forced top-two score should not be interpreted as automatic source counting.

## Why timing failed

The detector produced 553 acoustic starts on the 61 active mixes. At least one was within 100 ms of 101/106 distinct source start times, counting simultaneous starts once. That is candidate coverage, not labeled event accuracy. Internal pulses and repeated sounds are valid acoustic events but may be poor markers of a new source. The primary rule can only shift a label's timestamp. It cannot fix its identity. The 250 ms stride and earliest possible window center of 500 ms also limit resolution.

[Exploratory rule](explore.py), devised after seeing the results, holds the full-clip top two fixed. When the first window crosses half peak, use the first detected start in that window. Otherwise estimate the center of newly added audio on the first crossing and try the nearest boundary. This produced only 25/122 hits at 100 ms on the overlap subset and 905 ms median error over 100 correctly identified labels. It is not an improvement in overall localization. [Predictions](exploratory_predictions.jsonl) use [before, after] seconds for each label.

## Resource cost

Windows 11 Home, Core i9-13900HX. CPUExecutionProvider only, four intra-op threads, one inter-op, CUDA hidden. The pinned waveform model from P0 and audio-mcp 0.4.0 ran in one Python process. Each component was warmed once. One pass over 81 four-second scenes, times measured sequentially in memory.

| Component | Median ms | p95 ms |
| --- | ---: | ---: |
| Whole clip CED | 92.4 | 108.4 |
| 13 CED windows | 354.8 | 416.7 |
| audio-mcp detect_events | 72.7 | 87.5 |
| 13 windows plus detector | 433.4 | 493.6 |

Combined cost uses paired per-scene sums, excludes the separate whole-clip baseline, offline assignment, mixing, decoding, transport and disk access. Peak observed process working set was 202.2 MiB including libraries and retained measurements. This is not incremental model memory. No live capture, client or GPU inference.

## Reproduction and limits

From the repository root use the [P0 preparation and decode steps](../p0/METHOD.md) if the .p0 cache is missing. Then run in PowerShell.

~~~powershell
uv venv .p1 --python 3.12
uv pip install --python .p1\Scripts\python.exe -r benchmarks/p1/requirements.txt
.p1\Scripts\python.exe benchmarks/p1/measure.py
.p1\Scripts\python.exe benchmarks/p1/explore.py
~~~

The last command also runs score.py. It can rescore the committed scores.npz with the P0 cache. Array axes are scene ID, whole clip then 13 windows, and 527 native labels. The primary predictions use [grid, snapped] seconds. Durations in truth are excerpt bounds, not human-annotated offsets.

[Generator](measure.py) uses eight P0 fold-1 examples each of dog, rain, wood knock, helicopter, siren, engine, vacuum cleaner and cough. It crops at the first 10 ms frame within 20 dB of the source maximum frame RMS, retains up to 2.4 seconds, applies 5 ms edge fades and normalizes excerpt RMS. First source starts at 0.4 s. Second starts 0, 0.4, 0.8 or 1.2 s later at equal RMS or 6 dB lower. Peak amplitude is normalized to 0.9. Activity uses the same frame threshold on the original sources before fades. Ground truth is controlled insertion, not a manual annotation of when a human first hears the target. Three scheduled pairs lacked simultaneous above-threshold frames.

Source clips recur. This small closed vocabulary, reused P0 fold, artificial starts, limited controls and one timing pass cannot establish field accuracy. No AudioLens production changes. Next test a frame-level classifier against the same references, then verify on fresh sources with varied first starts and manually annotated multi-event audio.
