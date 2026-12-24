# Evaluation and delivery plan

All checks are proposed. No results have been collected.

## Phase 0 - Reuse decision

- Pin candidate revisions and record licenses for code, weights and fixtures separately. Confirm Windows support, dependency conflicts, model download behavior and MCP image transport.
- Run the same three smoke clips through audio-mcp and hear-music. Inspect a scale, a door knock and a scale with a knock. Save redacted outputs and exact commands.
- If an existing tool passes the acceptance tests, document configuration only. If one feature is missing, prefer an upstream contribution or small adapter. Build a separate server only for a demonstrated integration gap.

## Phase 1 - Controlled comparison

Use 30 rights-cleared 10-second clips, six each of isolated sounds, single-instrument melodies, overlapping sounds and music, speech with background sounds, and silence or ambiguous noise. Reserve two per group for tuning and four for a locked pilot. Keep source recordings disjoint. Record hashes, licenses, human labels, onset times and known MIDI where available.

Compare identical questions using the same model, settings and time spans across four conditions.

1. Spectrograms alone.
2. Existing MCP output without changes.
3. Timed labels and notes alone.
4. Images plus timed labels and notes.

Use fresh sessions and blind scoring. Ask for source, order, approximate timing, pitch direction and uncertainty. Count wrong confident answers and abstentions separately. Report per-clip differences and raw counts. Do not generalize from this small pilot.

## Phase 2 - Proposed acceptance gates

| Check | Proposed test |
| --- | --- |
| Sound identity | Report macro F1 on a fixed label vocabulary and false positives on silence. Do not treat an acoustic onset as an identified source. |
| Timing | Match same-class events one to one within 0.5 s. Report missed events and median absolute onset error. |
| Music | Match MIDI pitch and onset within 100 ms one to one. Report note F1 and rising/falling accuracy separately for clean and mixed clips. |
| Added value | Require at least 10 percentage points improvement in correct source-plus-order answers over the existing MCP baseline on eligible clips, with no increase in false claims on silence. Confirm on a larger set before shipping. |
| Cost | Measure cold and warm latency, peak RAM and VRAM, image bytes and model input cost on Windows CPU and optional RTX 4090 Laptop. Preserve 500 MiB free VRAM or fall back to CPU. |
| Reliability | Check corrupt, oversized, silent, stereo, clipped and out-of-root input, missing weights, cancellation, offline operation and unsupported image clients. Verify no leftover recordings. |

## Phase 3 - Review

Publish a results table, reproduction steps and decision in a PR. Choose configuration, upstream change, adapter or stop. If structured data performs equally well, make images optional. Keep the original model and prompt fixed until the first comparison is complete.

Open decisions after the pilot include target client, acceptable latency, distribution license and whether live microphone support warrants a separate milestone.

## Classifier selection before the controlled comparison

Compare CED-Tiny with YAMNet on CPU using the [classifier pilot](docs/research/sound-classifier.md). Keep CLAP optional for free-text queries. No production backend has been validated.
