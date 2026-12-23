# P0 results on the i9-13900HX

**Choose CED-Tiny for recorded clips.** It identified 53 more sounds in the shared-choice test and had a smaller process working set. YAMNet was faster in every paired trial. Keep it as a candidate for continuous short windows. The live use case remains untested.

[Protocol and reproduction](METHOD.md) | [Summary](summary.json) | [By category](by-class.csv) | [Paired predictions](predictions.csv)

## Recognition

| Metric | CED-Tiny | YAMNet |
| --- | ---: | ---: |
| Mapped top 1 | 330/368 (89.7%) | 277/368 (75.3%) |
| Mapped top 3 | 361/368 (98.1%) | 340/368 (92.4%) |
| Macro F1 | 0.884 | 0.716 |
| Native top label matches an accepted alias | 221/368 (60.1%) | 91/368 (24.7%) |

The 14.4 percentage point mapped advantage has an exploratory 95% source bootstrap interval of +9.9 to +18.9 points (281 sources). CED alone got 59 clips right and YAMNet alone got six right. Both got all eight knocks, dogs, sirens and engines right under the mapped test. The helicopter scores were 8/8 and 5/8. Eight examples per class cannot establish a category winner.

The native result matters for AudioLens. Restricting answers to a known list makes recognition look much easier. Without that list, broader parent tags can outrank the requested source. Preserve multiple candidates and measure false positives on background-only audio before promising automatic sound identification.

## CPU and RAM

Four isolated runs per model, 400 timed five-second inputs per run (3,200 timed requests in total). Values are medians of trial statistics. Peak figures include the interpreter and runtime. Times exclude shared preprocessing.

| Metric | CED-Tiny | YAMNet |
| --- | ---: | ---: |
| Warm median per 5 s | 111.1 ms | 28.8 ms |
| Range of trial medians | 76.0-125.4 ms | 22.7-36.9 ms |
| Warm p95 | 133.9 ms | 35.1 ms |
| Session load | 278.9 ms | 113.4 ms |
| First inference | 115.9 ms | 39.3 ms |
| Median peak working set | 80.6 MiB | 98.1 MiB |
| Highest peak observed | 80.9 MiB | 98.9 MiB |
| Before model load | 50.4 MiB | 50.3 MiB |

YAMNet took about one quarter of the inference time (111.10 / 28.78 = 3.86). CED saved 17.5 MiB of median peak RAM. Both varied across trials. The later slowdown has no confirmed cause. Native scores repeated within the numerical tolerance in score.py.

## Scope

These results apply to the pinned ONNX files and this laptop configuration. They do not measure microphone delay, energy use, melody, precise onset detection, overlapping sounds or end-to-end LLM performance. This classification benchmark supplements the planned mixed-audio pilot. No backend was added to the server.
