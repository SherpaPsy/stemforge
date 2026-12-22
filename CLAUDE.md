# StemForge

StemForge is a macOS-first, offline electronic music stem splitter designed to separate dense club/progressive tracks cleanly into usable stems for study, remixing, and reference analysis.

**Core goal: extract the chords and the melody.** In electronic music both usually end up together in the `other` stem, so the standard four-stem split is only the first stage. Judge design decisions by whether they help isolate chords and melody.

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
- **Phase 1 — Standalone C++ CLI Prototype**
  - Minimal command-line tool that loads an input audio file (WAV/AIFF/FLAC), runs an ONNX stem separation model (HTDemucs 4-stem as the baseline) via ONNX Runtime (**Core ML** execution provider on Apple Silicon, with CPU fallback), and exports `drums.wav`, `bass.wav`, `vocals.wav`, and `other.wav`.
  - Resample input to the model rate and stems back to the source rate. Convert mono input to stereo.
  - Normalize input as the reference implementation does, and undo it on the output.
  - Process long files in fixed-length segments (about 7.8 s for HTDemucs; confirm against the exported model) with windowed overlap-add.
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
