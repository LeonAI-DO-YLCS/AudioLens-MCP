# P0 CPU benchmark protocol

Captured 2026-12-23 on Windows 11 Home, Intel Core i9-13900HX (24 cores, 32 logical processors), 64 GiB installed, Balanced power scheme observed during the run. Python 3.12.15, ONNX Runtime 1.32.0. No changes to power settings, affinity or other workloads. System load and temperature were not controlled.

## Exact comparison

- [ESC-50](https://github.com/karolpiczak/ESC-50) fold 1, all 400 five-second recordings. Eight per category. Metadata, weights, vocabularies and WAV checksums are in [manifest.csv](manifest.csv). See [prepare.py](prepare.py) for pinned URLs. ESC-50 is a research dataset with noncommercial restrictions. No audio or model weights are committed.
- [CED-Tiny](https://huggingface.co/mispeech/ced-tiny) hosted waveform-input ONNX, 527 outputs. [YAMNet](https://huggingface.co/zeropointnine/yamnet-onnx) third-party waveform-input ONNX, 521 outputs. These are deployment artifacts. No parity claim against training frameworks or full precision checkpoints. The CED artifact accepts waveform directly, unlike the separate filterbank example considered during planning.
- Resample mono 44.1 kHz to 16 kHz float32 with SciPy polyphase resampling (160/441). Each request is one contiguous 80,000-sample clip. No augmentation or training. Only CPUExecutionProvider allowed, CUDA hidden. Four intra-op threads, one inter-op, spinning disabled for intra-op. Times include graph frontend and arithmetic mean of output rows (YAMNet window scores, CED single row). No external activation. Exclude file I/O, shared decoding and resampling, client transport and scoring.
- Four fresh processes per model, sequential order CY, YC, CY, YC. Match shuffled file order within each pair. Time session initialization and first inference separately. Five additional warmups, then 400 timed inferences per process. Report median across the four trial medians, p95s and peaks separately. Real-time factor is trial mean wall time divided by five seconds. Load excludes Python startup and imports. Model files may already be in the OS cache.
- RAM is the Windows peak working set of the model process, including Python, ONNX Runtime, libraries, buffers and shared resident pages. The baseline is RSS after imports before session creation. This is not VRAM, private bytes, model size or machine-wide consumption. Preprocessing is separate. See per-trial JSON for baseline, loaded and peak values.

## Accuracy definitions

[Mapping](mapping.txt) is indexed by zero-based ESC target ID, fixed before timed trials. First comma-delimited component reconciles abbreviated CED names with longer YAMNet names. Pipe-separated aliases use maximum score within each group. Exclude drinking/sipping, mouse click, can opening and washing machine because close shared labels were unclear. All remain in resource measurements. Some accepted labels are broader than the target (e.g. Glass for glass breaking).

1. Mapped top-1 and top-3 rank only the 46 candidate groups. This gives the model a known list of possibilities. Macro F1 averages per-class F1 over the same groups.
2. Unrestricted hit requires the highest score across the entire native vocabulary to match an accepted alias. A valid parent or background tag can fail this strict test. Neither metric establishes real-world open-set recognition.
3. Use each of 368 recordings once for accuracy. Repeats measure stability. The exact two-sided paired binomial test uses discordant mapped hits only. It assumes independent clips, so repeated source material can make it optimistic. This single fold is not an official ESC-50 cross-validation result or AudioSet mAP.

## Reproduce from the repository root in PowerShell

Use a disposable checkout because these commands regenerate tracked reports. The local .p0 directory holds the isolated environment, assets and decoded arrays. No microphone access is needed.

~~~powershell
uv venv .p0 --python 3.12
uv pip install --python .p0\Scripts\python.exe -r benchmarks/p0/requirements.txt
.p0\Scripts\python.exe benchmarks/p0/prepare.py
git diff --exit-code -- benchmarks/p0/manifest.csv
if ($LASTEXITCODE) { throw 'Input hashes changed' }
.p0\Scripts\python.exe benchmarks/p0/run.py decode
foreach ($n in 1,2,3,4) {
  $pair = if ($n % 2) { 'ced','yam' } else { 'yam','ced' }
  foreach ($m in $pair) {
    .p0\Scripts\python.exe benchmarks/p0/run.py $m $n
    if ($LASTEXITCODE) { throw 'Trial failed' }
  }
}
.p0\Scripts\python.exe benchmarks/p0/score.py
~~~

Each trial CSV gives filenames, truth, milliseconds and sampled RSS. Matching NPZ arrays contain native scores in CSV order, key scores. JSON files hold per-process summaries. [score.py](score.py) checks repeated predictions by filename and generates the summary, paired predictions and per-class breakdown. The frozen environment includes an unused filterbank package from preliminary frontend inspection.

The exploratory 95% interval for the mapped accuracy difference resamples scored source IDs with replacement 10,000 times (seed 20261223), retaining all clips in each selected source. It addresses repeated sources within this fold, not label-map bias or generalization to new environments.
