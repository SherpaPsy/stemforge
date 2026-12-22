# StemForge

StemForge is an offline stem splitter for electronic music on Apple Silicon
Macs. It is being built to separate dense club and progressive tracks into
drums, bass, vocals and other, for study, remixing and reference analysis.

**Status: early development.** There is no app or plugin to install yet. So far
the repo contains the tooling that exports the separation model, HTDemucs, to
ONNX and tests it.

## Roadmap

- [ ] **Phase 0: Model export.** HTDemucs runs through ONNX Runtime and matches
  PyTorch on synthetic audio. Testing on real music is still to do.
- [ ] **Phase 1: Command-line tool.** A C++ program that turns an audio file
  into four stems.
- [ ] **Phase 2: Plugin.** Drag-and-drop AU and VST3 versions, built with JUCE.
- [ ] **Phase 3: Electronic music processing.** Finer control over kick
  transients, sub-bass tails and stereo width.

On an Apple M5 Pro, the model currently runs at about 29x real time with Core ML
and 17x on CPU, not counting loading or audio processing around the model. See
the [Phase 0 results](docs/phase0-results.md) for the full measurements.

## Try the export tools

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/) and about 3 GB
of free disk space.

```sh
git clone https://github.com/SherpaPsy/stemforge.git
cd stemforge/tools/export
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip sync requirements.txt

.venv/bin/python save_reference.py    # downloads the weights, saves PyTorch output
.venv/bin/python export_htdemucs.py   # exports the ONNX model and checks it
.venv/bin/python verify_parity.py cpu MLProgram-CPUAndGPU
```

The first Core ML run takes about 20 seconds longer while the model compiles.
Everything generated goes in `tools/export/out/`, which git ignores.

## Model weights

This repo does not include the HTDemucs weights. The export tools download them
from [their Hugging Face page](https://huggingface.co/adefossez/HTDemucs).

The weights are not covered by StemForge's license, and
[their own terms are unclear](https://huggingface.co/adefossez/HTDemucs/discussions/1).
Check them before redistributing the weights or using them commercially.

## License

Copyright (C) 2026 John Grasett

StemForge is licensed under the [GNU Affero General Public License v3](LICENSE).

## Acknowledgements

StemForge builds on [Demucs](https://github.com/adefossez/demucs) by Alexandre
Défossez and contributors, and on [ONNX Runtime](https://onnxruntime.ai).
