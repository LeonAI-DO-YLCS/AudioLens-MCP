# P1.1 DecisionLevelMax on Core i9-13900HX

Keep CED whole-clip for identities. PANNs improves coarse localization over P1 sliding methods but misses the precise timing goal. No production changes.

| 61 verified overlaps | CED whole | CED windows | Windows + audio-mcp | PANNs |
|---|---:|---:|---:|---:|
| Both labels /61 |40|27|27|34|
| Correct labels /122 |100|84|84|94|
| Within 100 ms /122 |NA|27|23|19|
| Within 250 ms /122 |NA|30|31|37|
| Within 500 ms /122 |NA|45|45|57|
| Median onset error ms |NA|350|420|400|
| Both within 100 ms /61 |NA|0|0|1|
| Median ms per four seconds |92.4|354.8|433.4|337.7|
| p95 ms |108.4|416.7|493.6|418.3|

PANNs peaked at 960.6 MiB vs 202.2 MiB for the entire P1 process. Before model creation PANNs used 279.7 MiB. Model initialization took 4.98 seconds. The 0.1 gate retained both labels on just 8/61 active pairs, gave exactly the right set for 10/16 solo controls and rejected the silent clip. Raw top two on all scheduled pairs got 37/64. Do not transfer thresholds between models without calibration. Reported medians cover different sets of correctly identified events. The score file uses win for the forced pair and pred for onset times.

## Reproduce on Windows

Use the P0 cache and P1 branch assets (commit fad8c16). From the repository root, prepare Python 3.12 with uv. The model downloader uses the requests package in P0. No audio or weights are published.

~~~powershell
uv venv .p11 --python 3.12
uv pip install --python .p11/Scripts/python.exe torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu --no-deps
uv pip install --python .p11/Scripts/python.exe -r benchmarks/p11/requirements.txt
mkdir .p11/weights
.p0/Scripts/python.exe benchmarks/p11/mirror.py
.p0/Scripts/python.exe -c "import requests,pathlib;r=requests.get('https://raw.githubusercontent.com/qiuqiangkong/audioset_tagging_cnn/master/metadata/class_labels_indices.csv');r.raise_for_status();pathlib.Path('.p11/labels.csv').write_bytes(r.content)"
.p11/Scripts/python.exe benchmarks/p11/run.py
.p11/Scripts/python.exe benchmarks/p11/score.py
~~~

[Published weights](https://zenodo.org/records/3987831) via [mirror](https://huggingface.co/FerventOrange/cutpoint-models). Check the published MD5 and pinned SHA-256. For this legacy pre-zip checkpoint only, run.py restricts pickle globals to tensor reconstruction, two storage types and OrderedDict. Do not use this reader on arbitrary files.

Four CPU threads, one inter-op thread, CPU PyTorch with CUDA hidden. Regenerate and verify all 81 P1 waveform hashes before respective inference. Upsample 16 to 32 kHz via SciPy polyphase filtering. No recovered upper-band content. One warmup, one timed pass in P1 order. Times include resampling and model output conversion, exclude scene generation, imports, initialization and offline scoring. Windows peak working set includes loading, libraries and accumulated outputs. Compare with prior P1 timings, not a concurrent rerun. Hardware load and runtime stacks may differ.

For all eight classes reuse the P0 alias groups and verify their PANNs indices against CED. Take two highest clip scores after max pooling aliases. For each use the first frame at half its own peak (same relative threshold as P1). No alignment correction. The [model](https://github.com/qiuqiangkong/panns_inference/blob/master/panns_inference/models.py) upsamples by 32 with nearest repetition. A 10 ms output stride yields 320 ms independent steps. Identical-label matching is unique within each pair. Joint F1 is hits divided by 122 since there are two reference and two predicted labels per scene. Timing error excludes missed identities. Gated scores apply 0.1 to the two predicted scores. Use P1 active_ms > 0 for the primary subset. The same eight categories, reused recordings, artificial onset positions and forced two-label setup limit generalization.

[Resource log](resources.json) | [Scores](scores.npz) in scene order with clips and frames arrays | [Predictions](predictions.jsonl) in seconds | [Summary](summary.json) | [P1 reference](../p1/README.md)
