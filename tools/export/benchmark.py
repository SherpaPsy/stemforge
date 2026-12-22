"""Step 5: benchmark ONNX Runtime configurations on one 7.8 s segment.

Usage: python benchmark.py [config ...]     (default: all; see onnx_runner.py)
Each configuration runs in its own process, one at a time, so that timings do
not disturb each other and a crash or hang only loses one row.
Appends rows to out/benchmark.jsonl.
"""
import json
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
RUNS = 8
TIMEOUT = 150


def worker(config: str, cache_dir: str) -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from htdemucs_core import SEGMENT_SAMPLES, error_db, load_model, post_process
    from onnx_runner import make_session, run_core

    ref = np.load(HERE / "out" / "reference" / "synthetic" / "reference.npz")
    mix, spec, stems = (torch.from_numpy(ref[k]) for k in
                        ("segment_mix", "segment_spec", "segment_stems"))
    clock = time.perf_counter
    start = clock()
    session = make_session(config, cache_dir=cache_dir)
    load = clock() - start
    start = clock()
    run_core(session, mix, spec)
    first = clock() - start
    times = []
    for _ in range(RUNS):
        start = clock()
        out = run_core(session, mix, spec)
        times.append(clock() - start)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    del session

    # Separate profiled session, so profiling does not affect the timings. It
    # reuses the compile cache, so its load time is the "warm" load.
    with tempfile.TemporaryDirectory() as tmp:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(tmp) / "p")
        start = clock()
        session = make_session(config, options, cache_dir)
        warm_load = clock() - start
        run_core(session, mix, spec)
        events = json.loads(Path(session.end_profiling()).read_text())
    nodes, cpu_ops = Counter(), Counter()
    for e in events:
        if e.get("cat") == "Node" and e["name"].endswith("_kernel_time"):
            provider = e["args"].get("provider", "?").replace("ExecutionProvider", "")
            nodes[provider] += 1
            if provider == "CPU":
                cpu_ops[e["args"]["op_name"]] += 1

    with torch.no_grad():
        errors = error_db(post_process(load_model(), *out), stems, mix)
    median = statistics.median(times)
    print("RESULT " + json.dumps({
        "config": config, "cold_load_s": round(load, 2),
        "warm_load_s": round(warm_load, 2), "first_s": round(first, 2),
        "median_s": round(median, 3), "min_s": round(min(times), 3),
        "max_s": round(max(times), 3),
        "x_realtime": round(SEGMENT_SAMPLES / 44100 / median, 1),
        "peak_mb": round(peak_mb), "worst_error_db": round(max(errors.values()), 1),
        "executed_nodes": dict(nodes), "cpu_ops": dict(cpu_ops.most_common(8))}))


def main() -> None:
    from onnx_runner import CONFIGS
    for config in sys.argv[1:] or CONFIGS:
        try:
            done = subprocess.run([sys.executable, __file__, "--worker", config],
                                  capture_output=True, text=True, timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            print(f"{config}: no result within {TIMEOUT} s", flush=True)
            continue
        rows = [l[7:] for l in done.stdout.splitlines() if l.startswith("RESULT ")]
        if not rows:
            print(f"{config}: failed ({done.returncode})\n{done.stderr[-1500:]}", flush=True)
            continue
        print(rows[0], flush=True)
        with open(HERE / "out" / "benchmark.jsonl", "a") as f:
            f.write(rows[0] + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        with tempfile.TemporaryDirectory() as cache:
            worker(sys.argv[2], cache)
    else:
        main()
