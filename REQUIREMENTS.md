# Requirements and design proposal

## Decision to make

Given a 10-second recording, can an agent answer "What sound interrupted the melody, when did it start, and did the tune rise or fall?" Provide evidence for each answer and allow unknown. A time boundary alone cannot tell us whether a sound was a knock or a bark.

## Existing work reviewed

| Candidate | Documented capability | First experiment |
| --- | --- | --- |
| [audio-mcp](https://github.com/mshark1/audio-mcp) | Spectrogram images, note lists, acoustic event descriptions and transcripts over MCP | Use as the baseline. Check whether event descriptions include reliable source identities. Exclude editing tools. |
| [hear-music](https://github.com/nekyialabs/hear-music) | CLI visual summaries, JSON and approximate MIDI | Compare its note timing on isolated and mixed music. |
| [audio-analysis-mcp](https://github.com/uribrecher/audio-analysis-mcp) | Spectrum, stems and transcription | Check whether isolated stems improve difficult mixes enough to justify the cost. |
| [YAMNet](https://www.tensorflow.org/hub/tutorials/yamnet) | Scores for 521 sound classes | Map frame scores to original clip times. Preserve competing labels. |
| [Basic Pitch](https://github.com/spotify/basic-pitch) | Polyphonic transcription and pitch bends | Try if baseline notes miss the melody. Start with one instrument. |
| [librosa](https://librosa.org/doc/latest/display.html) | Spectral displays | Use only for missing views. |

This is a documentation review. No candidate has been benchmarked. The [spectrogram classification study](https://arxiv.org/abs/2411.12058) motivates an image-only control. Its ESC-10 result cannot establish accuracy on music or overlapping sounds.

## Proposed minimum

1. Accept a local WAV file under a configured input root on Windows 11. Start with mono or stereo PCM, at most 30 seconds and 32 MiB. Validate decoded size and duration. Reject URLs, devices, path escapes, junction escapes and unsupported formats with actionable errors.
2. Use one source clock in seconds. Decode once where possible, then adapt sample rates per engine. Include offsets when trimming or resampling. Preserve overlapping events. Never infer a unique lead melody from simultaneous notes without evidence.
3. Return a labeled mel spectrogram for general sound and a constant-Q view with note labels for music. Split into aligned 10-second panels. Include time range, frequency or note axis and decibel reference. Prefer existing renderers.
4. Report likely sound sources with start, end, model score and model version. Scores are not calibrated probabilities. Include pitch, onset and duration for notes. Abstain when evidence is weak. Distinguish silence from unavailable analysis.
5. Verify image delivery in a vision-capable MCP client and structured output in a text client. Test the Cloud2Local route separately. If images cannot pass through, return measurements and an explicit warning.
6. Run locally after explicit dependency and weight setup. No network during analysis, recording retention, raw audio logs or automatic uploads. Explain that the selected MCP host may send returned evidence to its model provider. Keep recordings out of Git.

## Proposed interface if integration is needed

Start with one read-only tool, audio_analyze(path, views, start_s, duration_s). Return MCP image blocks alongside structured content. Example below is illustrative.

~~~json
{
  "range_s": [0, 10],
  "events": [{"label":"Knock","start_s":3.1,"end_s":3.6,"score":0.72,"engine":"example-v1"}],
  "notes": [{"midi":69,"start_s":2.8,"end_s":3.4,"engine":"example-v1"}],
  "images": [{"index":0,"view":"mel","range_s":[0,10]}],
  "warnings": ["Lead instrument uncertain"]
}
~~~

Use stable error codes for invalid input, unavailable engines and timeout. Cap response size and mark truncation. Cancel workers and clear temporary files on completion, cancellation or failure. Avoid exposing absolute host paths.

## Deferred

Microphone capture requires explicit per-session consent, a visible recording indicator, a hard stop and cancellation. Defer live streaming, video, speech transcripts, editing and training. Revisit separate listen, music and spectrogram tools only if client tests justify them.
