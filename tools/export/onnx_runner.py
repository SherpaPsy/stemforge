"""Run the exported network through ONNX Runtime with a named configuration."""
from pathlib import Path

import onnxruntime as ort
import torch

from htdemucs_core import post_process, pre_process

ONNX_PATH = Path(__file__).parent / "out" / "htdemucs_core.onnx"

# Configuration name -> Core ML EP options (None = CPU EP only).
CONFIGS = {"cpu": None}
for fmt in ("MLProgram", "NeuralNetwork"):
    for units in ("ALL", "CPUAndGPU", "CPUAndNeuralEngine"):
        CONFIGS[f"{fmt}-{units}"] = {
            "ModelFormat": fmt, "MLComputeUnits": units,
            "RequireStaticInputShapes": "1"}


def make_session(config: str, options: ort.SessionOptions | None = None,
                 cache_dir: str | None = None):
    """cache_dir keeps Core ML's compiled model, so later loads are faster."""
    providers = ["CPUExecutionProvider"]
    if CONFIGS[config] is not None:
        coreml = dict(CONFIGS[config])
        if cache_dir:
            coreml["ModelCacheDirectory"] = cache_dir
        providers.insert(0, ("CoreMLExecutionProvider", coreml))
    session = ort.InferenceSession(str(ONNX_PATH), options, providers=providers)
    if CONFIGS[config] is not None:
        # ONNX Runtime can silently drop a provider that fails to load.
        assert "CoreMLExecutionProvider" in session.get_providers()
    return session


def run_core(session, mix: torch.Tensor, spec: torch.Tensor):
    out = session.run(["freq_out", "time_out"],
                      {"mix": mix.contiguous().numpy(), "spec": spec.contiguous().numpy()})
    return tuple(map(torch.from_numpy, out))


def separate_segment(model, session, mix: torch.Tensor) -> torch.Tensor:
    """STFT -> ONNX -> iSTFT for one segment [1, 2, SEGMENT_SAMPLES]."""
    return post_process(model, *run_core(session, mix, pre_process(model, mix)))
