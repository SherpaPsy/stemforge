# Phase 0 results: HTDemucs export and feasibility

Measured 2026-12-22 on an Apple M5 Pro (24 GB), macOS 27.3.1, ONNX Runtime
1.32.0, PyTorch 2.16.0, Demucs 4.1.0.

**Status:** all targets pass on synthetic audio and on two full real tracks.
This shows the export matches PyTorch, not how good the separation sounds.

## Decision

Default to **Core ML, `MLProgram` format, `CPUAndGPU` compute units, with a
persistent `ModelCacheDirectory`**. Fall back to the CPU EP if Core ML fails to
load, and consider using CPU while the first Core ML compile runs.

`MLProgram` + `ALL` is about 20% faster per segment, but takes 5.7 s to load
even when cached. It only catches up after roughly 100 segments (10 minutes of
audio).

## Benchmark

One 7.8 s segment, network only (no STFT/iSTFT), median of 8 runs.

| Configuration | First load | Cached load | Per segment | Speed | Worst stem error | Peak memory* |
|---|---|---|---|---|---|---|
| CPU | 0.1 s | 0.1 s | 0.465 s | 16.8x | -89 dB | 5.2 GB |
| **MLProgram, CPUAndGPU** | 20.3 s | 0.3 s | 0.271 s | 28.8x | -124 dB | 2.7 GB |
| MLProgram, ALL | 31.3 s | 5.6 s | 0.221 s | 35.3x | -124 dB | 3.0 GB |
| MLProgram, CPUAndNeuralEngine | 21.0 s | 5.7 s | 0.540 s | 14.4x | -110 dB | 3.3 GB |
| NeuralNetwork, ALL | 17.1 s | 1.5 s | 3.831 s | 2.0x | invalid output | 8.0 GB |
| NeuralNetwork, CPUAndNeuralEngine | 17.0 s | 1.3 s | 3.537 s | 2.2x | invalid output | 12.6 GB |
| NeuralNetwork, CPUAndGPU | no result within 150 s | | | | | |

*Of the benchmark process. May not include memory held by the GPU or by system
services.

Error is RMS difference from PyTorch, relative to the mix. "Invalid output"
means the error was infinite. `NeuralNetwork` is ONNX Runtime's default Core ML
format, so **`MLProgram` must be set explicitly**.

## Full-track check

20 s synthetic track, using Demucs' own segmenting and overlap-add.

| Configuration | Worst stem error | Target | Largest sample error | Speed incl. STFT and overlap |
|---|---|---|---|---|
| CPU | -89.1 dB | -60 dB | -79.7 dB | 8.5x |
| MLProgram, CPUAndGPU | -124.7 dB | -40 dB | -116.0 dB | 13.5x |
| MLProgram, ALL | -124.7 dB | -40 dB | -116.0 dB | 15.5x |

Cached loads were confirmed in fresh processes: 0.2-0.3 s for `CPUAndGPU` and
5.7 s for `ALL`.

## Real music

Two full electronic tracks, with the same targets as above. Core ML is
`MLProgram`, `CPUAndGPU`.

| Track | Configuration | Worst stem error | Target | Largest sample error | Processing time |
|---|---|---|---|---|---|
| A (8:38) | Core ML | -123 dB | -40 dB | -105 dB | 27 s |
| A (8:38) | CPU | -85 dB | -60 dB | -64 dB | 50 s |
| B (7:40) | Core ML | -123 dB | -40 dB | -84 dB | 26 s |
| B (7:40) | CPU | -91 dB | -60 dB | -54 dB | 43 s |

The four stems add up to the original mix to within -31 dB (A) and -35 dB (B).

## CPU fallback

With `MLProgram`, 1,479 of 1,504 nodes run in Core ML. The other 25 (23 `Conv`,
2 `ConvTranspose`) run on CPU and split the graph into 26 Core ML partitions.
All are in the time branch: ONNX Runtime rejects Core ML convolutions with a
dimension over 16,384, and that branch starts at 343,980 samples. Avoiding this
would mean chunking those layers, or using Core ML directly without ONNX Runtime.

## Model contract for Phase 1

44.1 kHz stereo, float32, fixed shapes, 171 MB.

| Tensor | Shape | Contents |
|---|---|---|
| `mix` (in) | `[1, 2, 343980]` | Waveform, 7.8 s |
| `spec` (in) | `[1, 4, 2048, 336]` | STFT of `mix`; channels L.re, L.im, R.re, R.im |
| `freq_out` (out) | `[1, 4, 4, 2048, 336]` | Stem, channel (as `spec`), bin, frame |
| `time_out` (out) | `[1, 4, 2, 343980]` | Stem, channel, sample |

- **Stem order:** drums, bass, other, vocals.
- **Result:** `stems = iSTFT(freq_out) + time_out`.
- **STFT:** size 4096, hop 1024, periodic Hann window, scaled by 1/sqrt(4096).
  Reflect-pad the segment by 1536 samples on the left, and by 1536 plus enough
  to reach a multiple of 1024 on the right. Then take a centred STFT (which
  reflect-pads by a further 2048), drop the Nyquist bin, and drop the first 2
  and last 2 frames. The iSTFT reverses this, with zeros in the dropped places.
- **Normalisation:** subtract the mean and divide by the standard deviation of
  the whole track's mono mix. Undo both on the stems.
- **Segments:** 25% overlap (stride 257,985 samples) with triangular weights,
  divided by the summed weights.

## Open items

- Listen to the real-music stems for artefacts. Only the numbers are checked so far.
- The Core ML cache takes about 640 MB. Decide where it lives, and clear it
  whenever the model file changes so a stale compile is never used.
- Weights: do not redistribute. Their licence is unclear, and the author is
  reported to have described them as for research purposes only
  (https://huggingface.co/adefossez/HTDemucs/discussions/1).

## Reproduce

```sh
cd tools/export
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip sync requirements.txt
.venv/bin/python save_reference.py      # add 44.1 kHz stereo files as arguments
.venv/bin/python export_htdemucs.py
.venv/bin/python verify_parity.py cpu MLProgram-CPUAndGPU
.venv/bin/python benchmark.py
```
