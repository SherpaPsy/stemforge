# StemForge

StemForge takes electronic tracks apart so you can study, recreate and remix
them. Its main job is splitting the `other` stem, where most stem splitters
leave the synths tangled together, into **chords** and **melody**, as both audio
and MIDI. It runs offline on Apple Silicon Macs.

**Status: early development.** There is no app or plugin to install yet. There
is a working Python prototype that runs on Ableton Live projects. So far the
chord and melody split has been tried on one real track, with promising results.

## Roadmap

- [x] **Phase 0: Model export.** The HTDemucs separation model runs through ONNX
  Runtime and matches PyTorch on synthetic audio and two full tracks.
- [ ] **Phase 0b: Chords and melody.** Find out how reliably they can be
  separated on real tracks. In progress.
- [ ] **Phase 1: Command-line tool.** A C++ program that separates a track, or
  takes stems you already have, and splits out the chords and melody.
- [ ] **Phase 2: Plugin.** Drag-and-drop AU and VST3 versions, built with JUCE.
- [ ] **Phase 3: Electronic music processing.** Finer control over kick
  transients, sub-bass tails and stereo width.

## Try the Ableton prototype

You need an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), and a version
of Ableton Live that has Separate Stems.

**In Live:**

1. Put the whole track on an audio track with Warp off, and set the project to
   its tempo. Line up its first downbeat with a bar line.
2. Run Separate Stems on the clip.
3. Add a locator at the start of each section you want, such as `Intro`, `Build`,
   `Drop` and `Break`. Each section is 16 bars long.
4. Add a locator called `chords only` (or just `chords`) where the chords play
   one full loop without the melody. If the chords change later on, add another.
   Each section uses the latest one at or before its start, and sections before
   the first one do not get `other` split.
5. Save the set.

**In a terminal:**

```sh
git clone https://github.com/SherpaPsy/stemforge.git
cd stemforge/tools/feasibility
uv venv --python 3.11 .venv
VIRTUAL_ENV=.venv uv pip install -r requirements.in

.venv/bin/python stemforge_project.py "/path/to/My Project"
```

The results go in a `stemforge` folder inside your Ableton project. Your set and
samples are only read, never changed.

```text
My Project/stemforge/
  report.txt    which stems have sound in each section
  drums/        Intro_drums.wav, ...
  bass/         Intro_bass.wav, .mid, .json, _notes.txt, _sound.txt, ...
  vocals/       Intro_vocals.wav, ...
  other/        Intro_other.wav, plus Intro_chords and Intro_melody
                (.wav, .mid, .json, _notes.txt, _sound.txt) and Intro_rest.wav
```

`_notes.txt` lists the notes as text. `_sound.txt` describes the sound, including
its brightness and stereo width, and for bass and melody its harmonics, to help
you rebuild it on a synth. The `.json` file holds both, ready to give to an AI
assistant or a script.

By default it expects an 8-bar chord loop with a new chord every 2 bars. Change
that with `--loop-bars` and `--chord-bars`, or see `--help` for every option.

**Current limits:**

- It needs a steady tempo and a chord progression that repeats. Each section must
  use the same progression as its `chords only` loop.
- Separated chords sound thinner than the melody, and some of each part bleeds
  into the other.
- The MIDI needs some cleanup: expect a few missing or extra notes, more on busy
  melodies.
- It makes no drum or vocal MIDI. Live's Convert Drums can handle the drums.

## Try the export tools

These export HTDemucs to ONNX and test it. The Ableton prototype does not need
them.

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

On an Apple M5 Pro, the model runs at about 29x real time with Core ML and 17x on
CPU, not counting loading or audio processing around the model. See the
[Phase 0 results](docs/phase0-results.md) for the full measurements.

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
