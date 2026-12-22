"""Step 3: export the HTDemucs network (no STFT/iSTFT) to ONNX.

Usage: python export_htdemucs.py
Needs out/reference/synthetic from save_reference.py. Writes out/htdemucs_core.onnx.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from htdemucs_core import (BINS, FRAMES, SEGMENT_SAMPLES, HTDemucsCore,
                           error_db, load_model, post_process)

HERE = Path(__file__).parent
ONNX_PATH = HERE / "out" / "htdemucs_core.onnx"
REFERENCE = HERE / "out" / "reference" / "synthetic" / "reference.npz"
OPSET = 18


@torch.no_grad()
def main() -> None:
    # The fused attention fast path has no ONNX equivalent.
    torch.backends.mha.set_fastpath_enabled(False)
    ref = np.load(REFERENCE)
    mix, spec, expected = (torch.from_numpy(ref[k]) for k in
                           ("segment_mix", "segment_spec", "segment_stems"))
    assert mix.shape == (1, 2, SEGMENT_SAMPLES)
    assert spec.shape == (1, 4, BINS, FRAMES)

    core = HTDemucsCore(load_model()).eval()
    split = post_process(core.model, *core(mix, spec))
    print("split PyTorch vs original:", fmt(error_db(split, expected, mix)))

    # Fixed shapes throughout: the Core ML EP handles static shapes best.
    torch.onnx.export(core, (mix, spec), str(ONNX_PATH), dynamo=True,
                      opset_version=OPSET, external_data=False,
                      input_names=["mix", "spec"],
                      output_names=["freq_out", "time_out"])

    onnx.checker.check_model(str(ONNX_PATH), full_check=True)
    graph = onnx.load(str(ONNX_PATH)).graph
    for kind, values in (("in ", graph.input), ("out", graph.output)):
        for v in values:
            print(kind, v.name, [d.dim_value or d.dim_param
                                 for d in v.type.tensor_type.shape.dim])
    print("size: %.0f MB, nodes: %d" % (ONNX_PATH.stat().st_size / 1e6, len(graph.node)))
    print("ops:", dict(Counter(n.op_type for n in graph.node).most_common()))

    session = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    outputs = session.run(["freq_out", "time_out"],
                          {"mix": mix.numpy(), "spec": spec.numpy()})
    result = post_process(core.model, *map(torch.from_numpy, outputs))
    print("ONNX CPU vs original:     ", fmt(error_db(result, expected, mix)))


def fmt(errors) -> str:
    return "  ".join(f"{k} {v:.1f} dB" for k, v in errors.items())


if __name__ == "__main__":
    main()
