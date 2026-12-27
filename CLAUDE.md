# StemForge

StemForge is a macOS-first, offline tool for taking electronic tracks apart so they can be studied, recreated and remixed. It works on the stems of dense club/progressive tracks, and concentrates on the part other tools leave tangled: the `other` stem.

**Core goal: extract the chords and the melody.** In electronic music both usually end up together in the `other` stem, so the standard four-stem split is only the first stage. Judge design decisions by whether they help isolate chords and melody.

**Deliver both audio and MIDI for each part.** MIDI is for replaying and studying the part. Audio is for remixing and for recreating the sound as a synth patch. Neither is optional.

**Do not compete on the four-stem split.** Ableton Live and Logic already do it well enough, so accept their stems as input. Our own HTDemucs stage is an alternative source, not the selling point.

## Current Workflow (Phase 0b prototype)
`tools/feasibility/stemforge_project.py` works on an Ableton Live project folder:

1. The user separates the whole track with Live's Separate Stems, adds a named locator at the start of each section, and saves the set.
2. The tool reads the tempo, locators and stem clip positions from the newest `.als` that contains separated stems. A locator called `chords only` (or `chords`) marks one full chord loop without the melody, which the splitter learns from. There can be several: each section uses the latest one at or before its start, and `other` is not split in sections before the first.
3. It writes audio, MIDI, a readable note list and a sound sheet (harmonics, width, pitch movement and so on) for each part, plus a JSON file holding both the notes and the sound measurements.
4. The user gives the JSON files to an AI assistant to help build synth patches, for example over MCP in Warsaw Wave Revolt. This step is untested.

Rules for this workflow:
- **Output always goes in `<Ableton project>/stemforge/`**, in `drums/`, `bass/`, `vocals/` and `other/`. Files are named `<Section>_<part>`, for example `Intro_drums.wav`. Chords, melody and rest go in `other/`.
- **Never modify the `.als` file or anything outside `stemforge/`.** Do not replace earlier output unless the user passes `--overwrite`.
- Sections are all the same length (16 bars by default).
- Separate the full track before cutting sections, because the chords-only loop may be in a different section.
- Files start on the musical downbeat, so audio and MIDI line up when dropped on the bar line. Tracks that sit off Live's grid need `--offset`, unless the clip was repositioned before separating.
- Drum MIDI is left to Live's Convert Drums. Vocals get no MIDI.

## Architecture & Development Phases
Build in strict phases. Do not jump ahead until the current phase compiles and passes verification.

- **Phase 0 — Model Export & Feasibility**
  - Produce a working HTDemucs 4-stem ONNX model. Assume no official export exists; STFT/iSTFT may need to move out of the graph and into C++.
  - Check the ONNX output against the reference Python Demucs output on the same input.
  - Benchmark the Core ML EP against the CPU EP, and record which operators fall back to CPU. Choose the default EP from these results.
- **Phase 0b — Chords & Melody Feasibility**
  - Find out whether chords and melody can be usefully extracted from real electronic tracks. This is the riskiest part of the project: no off-the-shelf open model is known to do it reliably. Settle it before starting Phase 1.
  - Test on short sections of real tracks where chords and melody overlap. Judge by ear, and measure wherever multitrack references exist.
  - Audio route (separate `chords` and `melody` stems). Candidates: SAM Audio (text and time-span prompts), the MVSep 53-stem BS-RoFormer, and loop/repetition-based DSP.
  - Note route (chords and melody as MIDI). Candidate: Basic Pitch, run on the `other` stem, plus logic to divide the notes into chords and melody.
  - Compare first-stage models on `other` quality (HTDemucs vs SCNet XL), since errors there carry into the second stage.
  - Record results, licenses, and a go/no-go for each route in `docs/`. If neither route is usable, rethink the scope before building further.
  - **Status (2026-12-27): in progress, no go/no-go yet.** A repetition-based DSP splitter gave usable chords and melody audio (judged by ear) and mostly correct MIDI on one 32-bar clip of a real track. It needs a steady tempo, a repeating progression and a chords-only loop, whose position the user supplies. SAM Audio, the 53-stem model and Basic Pitch have not been tried.
  - **Next:** run full tracks with several sections, test a track where the chords never play alone, and check that the sound sheets lead to useful patches.
- **Phase 1 — Standalone C++ CLI Prototype**
  - Minimal command-line tool that loads an input audio file (WAV/AIFF/FLAC), runs an ONNX stem separation model (HTDemucs 4-stem as the baseline) via ONNX Runtime (**Core ML** execution provider on Apple Silicon, with CPU fallback), and exports `drums.wav`, `bass.wav`, `vocals.wav`, and `other.wav`.
  - Resample input to the model rate and stems back to the source rate. Convert mono input to stereo.
  - Normalize input as the reference implementation does, and undo it on the output.
  - Process long files in fixed-length segments (about 7.8 s for HTDemucs; confirm against the exported model) with windowed overlap-add.
  - Accept existing stems (for example from Live or Logic) as input, skipping the first stage.
  - Support a second stage that takes `other` as input, and any number of named outputs. Do not hardcode four stems or a single model. Add the chords/melody stage using whichever route passed Phase 0b.
  - Keep all inference logic decoupled from UI/DAW code inside `src/core/` so it can be reused directly in Phase 2.
- **Phase 2 — JUCE Offline Drag-and-Drop Plugin (AU & VST3)**
  - Wrap `src/core/` in a JUCE plugin (CMake-based).
  - Run all file I/O and model inference on a dedicated background worker thread (`juce::Thread`), never on the audio or message thread.
  - Start headless/minimal UI (drop zone, progress bar, per-stem Mute/Solo, drag-out stems) before designing custom graphics.
  - Build a JUCE Standalone target alongside AU/VST3 for faster debugging.
  - Decide before starting: effect or instrument plugin type, where model weights are stored, and how the ONNX Runtime library is bundled (it must load from inside the plugin bundle, not a Homebrew path).
- **Phase 3 — Electronic Music Post-Processing**
  - Add targeted DSP refinement on top of separated stems:
    - Transient detection combined with a multiband crossover to separate kick transients from sub-bass tails (40–100 Hz). A crossover alone is not enough: the kick's click sits much higher and its body overlaps the bass.
    - Mid/Side processing on `other` as a helper for chords/melody extraction. It splits center from sides, not one part from another, so it does not meet the core goal by itself.

## Tech Stack & Environment
- **OS:** macOS (Apple Silicon)
- **Compiler / Build:** Clang (via Xcode Command Line Tools), CMake (`CMakeLists.txt` with `Ninja` or `Xcode` generator)
- **Inference:** ONNX Runtime (C++ API) with Core ML EP enabled
- **Audio File I/O & Resampling (Phase 1):** libsndfile and soxr (proposed; confirm before installing)
- **Plugin Framework (Phase 2):** JUCE 8 + CMake (AU, VST3 & Standalone targets)
- **Target Install Path (Local Testing):** `~/Library/Audio/Plug-Ins/Components/` (AU) and `~/Library/Audio/Plug-Ins/VST3/` (VST3)

## Build & Verification Rules
- For changes in `tools/feasibility/`, run `test_project.py` and `test_synthetic.py` (also with `--high`) from that folder with its `.venv`. After changing the splitter, compare the synthetic scores with those from before the change.
- Always verify changes by compiling from the terminal (`cmake -B build && cmake --build build`) and fixing any warnings or errors before handing back.
- For Phase 1, also verify that:
  - Stems match the Python Demucs reference within a documented tolerance.
  - Stem length, sample rate, and alignment match the input.
  - There are no clicks or level jumps at segment boundaries.
  - The four stems sum to approximately the original mix.
- For Phase 2 plugin builds:
  - Ad-hoc codesign local `.component` and `.vst3` bundles after build, signing nested libraries first.
  - Run `auval` (for AU) and `pluginval` (if installed) to verify API compliance.

## Real-Time Audio Safety Rules (Phase 2+)
- **Zero blocking on the audio thread:** No heap allocations, mutex locks, file I/O, logging, or inference inside `processBlock()`.
- **Parameter smoothing:** Smooth gain, mix, and crossover parameters (10–50 ms) to prevent zipper noise and clicks.
- **Sample-rate independence:** Never hardcode 44.1 kHz or 48 kHz; derive all DSP coefficients and resampling ratios from the host sample rate.
  - **Exception:** HTDemucs only accepts 44.1 kHz stereo. Define that rate once as a named constant (e.g. `kModelSampleRate`) in `src/core/`, and resample at the model boundary.
- **Safety clamps & denormals:** Clamp feedback/gain ranges appropriately and protect filters against denormal CPU spikes.

## Licensing
- StemForge is licensed under AGPLv3 (see `LICENSE`). This matches JUCE 8's open-source license option.
- Before adding any dependency, check its license and confirm it is compatible with AGPLv3. State the license when proposing the dependency, and keep any required notices.
- Never commit model weights (`.onnx`, `.th`, `.pt`, etc.) or bundle them in releases. Their redistribution terms are unconfirmed; users download or export them separately.
- Never commit copyrighted audio, including test tracks and separated stems. Use synthetic or freely licensed audio for test fixtures.

## Working Style with Claude
- Before writing large modules, propose a brief plan (files to create/edit, dependencies, and how we will verify it).
- Explain macOS dependency installs (e.g., `brew install`) clearly before running them.
- Keep code modular, readable, and well-commented around DSP and tensor-shape conversions.
