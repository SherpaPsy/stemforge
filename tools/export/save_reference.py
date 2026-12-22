"""Step 2: save repeatable PyTorch CPU reference output.

Usage: python save_reference.py [track.wav ...]
With no arguments, uses a synthetic test track. Writes to out/reference/.
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model

from htdemucs_core import (MODEL_SAMPLE_RATE, SEGMENT_SAMPLES,
                           STEMS, load_model, pre_process)

OUT = Path(__file__).parent / "out" / "reference"


def synthetic_track(seconds: float = 20.0) -> np.ndarray:
    """A crude 128 BPM loop, [2, T]: kick, hats, sub-bass, wide pad, 'voice'."""
    sr = MODEL_SAMPLE_RATE
    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * sr)) / sr
    beat = 60 / 128
    since_kick = t % beat
    since_hat = (t + beat / 2) % beat
    # Kick: pitch falls from 200 Hz to 50 Hz. Phase is the integral of pitch.
    kick = np.sin(2 * np.pi * (50 * since_kick + 150 * 0.03 *
                               (1 - np.exp(-since_kick / 0.03))))
    kick *= np.exp(-since_kick / 0.12)
    hats = rng.standard_normal(t.size) * np.exp(-since_hat / 0.03)
    sub = np.sin(2 * np.pi * 55 * t) * np.minimum(1, since_kick / 0.15)
    pad_l = sum(np.sin(2 * np.pi * f * t) for f in (220.0, 277.2, 329.6))
    pad_r = sum(np.sin(2 * np.pi * f * 1.003 * t) for f in (220.0, 277.2, 329.6))
    vibrato = 440 * t + 0.8 * np.sin(2 * np.pi * 5.5 * t)
    voice = sum(np.sin(2 * np.pi * k * vibrato) / k for k in range(1, 9))
    voice *= (np.sin(2 * np.pi * t / 4) > 0)
    centre = 0.5 * kick + 0.08 * hats + 0.25 * sub + 0.08 * voice
    track = np.stack([centre + 0.05 * pad_l, centre + 0.05 * pad_r])
    return (track / np.abs(track).max() * 0.9).astype(np.float32)


def save(name: str, track: np.ndarray, model) -> None:
    mix = torch.from_numpy(track)
    # Same normalisation as demucs.api.Separator: mono mean/std over the track.
    mono = mix.mean(0)
    mean, std = mono.mean(), mono.std() + 1e-8
    normed = ((mix - mean) / std)[None]

    # shifts=0 disables the random time shift, which makes this repeatable.
    stems = apply_model(model, normed, shifts=0, split=True, overlap=0.25)
    assert torch.equal(
        stems, apply_model(model, normed, shifts=0, split=True, overlap=0.25)
    ), "reference is not repeatable"
    stems = stems[0] * std + mean

    # Intermediate tensors for one full segment, for checking each stage alone.
    segment = normed[..., :SEGMENT_SAMPLES]
    assert segment.shape[-1] == SEGMENT_SAMPLES, "track is shorter than 7.8 s"
    segment_stems = model(segment)
    spec = pre_process(model, segment)

    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "reference.npz", mix=track, stems=stems.numpy(),
             segment_mix=segment.numpy(), segment_spec=spec.numpy(),
             segment_stems=segment_stems.numpy())
    sf.write(folder / "mix.wav", track.T, MODEL_SAMPLE_RATE, subtype="FLOAT")
    for stem, audio in zip(STEMS, stems.numpy()):
        sf.write(folder / f"{stem}.wav", audio.T, MODEL_SAMPLE_RATE, subtype="FLOAT")
        print(f"  {stem:7s} rms {20 * np.log10(np.sqrt((audio ** 2).mean()) + 1e-12):6.1f} dBFS")
    residual = track - stems.numpy().sum(0)
    print(f"  mix minus sum of stems: "
          f"{20 * np.log10(np.sqrt((residual ** 2).mean() / (track ** 2).mean())):.1f} dB vs mix")
    print(f"  saved {folder}")


@torch.no_grad()
def main() -> None:
    model = load_model()
    if len(sys.argv) == 1:
        print("synthetic")
        save("synthetic", synthetic_track(), model)
    for arg in sys.argv[1:]:
        audio, sr = sf.read(arg, dtype="float32", always_2d=True)
        if sr != MODEL_SAMPLE_RATE or audio.shape[1] != 2:
            sys.exit(f"{arg}: need 44.1 kHz stereo, got {sr} Hz, {audio.shape[1]} ch")
        print(Path(arg).stem)
        save(Path(arg).stem, audio.T, model)


if __name__ == "__main__":
    main()
