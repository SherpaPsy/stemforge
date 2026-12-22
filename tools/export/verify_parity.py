"""Step 4: compare full tracks through ONNX with the saved PyTorch reference.

Usage: python verify_parity.py [config ...]     (default: cpu; see onnx_runner.py)
Checks every folder in out/reference/ and saves the stems for listening in
out/stems/<config>/<track>/. Exits non-zero if a target is missed.
"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from demucs.apply import apply_model

from htdemucs_core import MODEL_SAMPLE_RATE, STEMS, error_db, load_model
from onnx_runner import make_session, separate_segment

OUT = Path(__file__).parent / "out"
REFERENCE = OUT / "reference"
TARGET_DB = {"cpu": -60.0}
COREML_TARGET_DB = -40.0


@torch.no_grad()
def main() -> None:
    failed = False
    original = load_model()
    for config in sys.argv[1:] or ["cpu"]:
        target = TARGET_DB.get(config, COREML_TARGET_DB)
        # Persistent cache: the first run compiles, later runs show relaunch time.
        cache = OUT / "coreml_cache" / config
        cache.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        session = make_session(config, cache_dir=str(cache))
        print(f"{config}: loaded in {time.perf_counter() - start:.2f} s")
        # Demucs' own apply_model still does the segmenting and overlap-add, so
        # any difference comes from the exported network alone.
        model = load_model()
        model.forward = lambda x: separate_segment(original, session, x)
        for path in sorted(REFERENCE.glob("*/reference.npz")):
            data = np.load(path)
            mix, ref = torch.from_numpy(data["mix"]), torch.from_numpy(data["stems"])
            mono = mix.mean(0)
            mean, std = mono.mean(), mono.std() + 1e-8
            start = time.perf_counter()
            out = apply_model(model, ((mix - mean) / std)[None], shifts=0,
                              split=True, overlap=0.25)[0] * std + mean
            took = time.perf_counter() - start
            seconds = mix.shape[-1] / MODEL_SAMPLE_RATE
            errors = error_db(out, ref, mix)
            # Loudest single-sample error, which would expose a click.
            peak = 20 * np.log10(float((out - ref).abs().max() / mix.abs().max()) + 1e-12)
            ok = out.shape == ref.shape and max(errors.values()) <= target
            failed |= not ok
            print(f"{'PASS' if ok else 'FAIL'} {config} / {path.parent.name} "
                  f"({seconds:.0f} s, {seconds / took:.1f}x real time): "
                  + "  ".join(f"{k} {v:.1f}" for k, v in errors.items())
                  + f"  peak {peak:.1f} dB", flush=True)
            folder = OUT / "stems" / config / path.parent.name
            folder.mkdir(parents=True, exist_ok=True)
            for stem, audio in zip(STEMS, out.numpy()):
                sf.write(folder / f"{stem}.wav", audio.T, MODEL_SAMPLE_RATE, subtype="FLOAT")
    sys.exit(failed)


if __name__ == "__main__":
    main()
