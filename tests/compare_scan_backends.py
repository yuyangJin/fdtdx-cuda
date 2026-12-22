"""Compare compact fdtdx scan traces from CPU, GPU, and CUDA backends.

The trace payload stores 18 float32 values per step in the order emitted by
``generate_fdtdx_original_scan_trace.py``.  This tool reports the first
divergent step and component as well as the usual bitwise statistics.  It is a
diagnostic only and never participates in the production CUDA runtime.
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np


def read_trace(path: Path) -> tuple[tuple[int, ...], np.ndarray]:
    raw = path.read_bytes()
    if len(raw) < 28:
        raise ValueError(f"trace is shorter than its header: {path}")
    meta = struct.unpack_from("7i", raw)
    count = meta[3] * 18
    values = np.frombuffer(raw, dtype=np.float32, count=count, offset=28).copy()
    if values.size != count or len(raw) != 28 + count * 4:
        raise ValueError(f"trace payload size does not match metadata: {path}")
    return meta, values.reshape(meta[3], 18)


def compare(label_a: str, a: np.ndarray, label_b: str, b: np.ndarray) -> None:
    if a.shape != b.shape:
        raise ValueError(f"{label_a}/{label_b} shape mismatch {a.shape} != {b.shape}")
    different = a != b
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if np.any(different):
        step, component = np.argwhere(different)[0]
        first = (
            f"first_trace_index={step} first_update={step + 1} "
            f"first_component={component}"
        )
    else:
        first = "first_trace_index=none first_update=none first_component=none"
    print(
        f"{label_a}_vs_{label_b} array_equal={not np.any(different)} "
        f"max_abs={delta.max():.9g} nonzero={np.count_nonzero(different)} {first}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--gpu", type=Path)
    args = parser.parse_args()

    traces: dict[str, np.ndarray] = {}
    metadata = None
    for label, path in (("cuda", args.cuda), ("cpu", args.cpu), ("gpu", args.gpu)):
        if path is None:
            continue
        current_metadata, values = read_trace(path)
        if metadata is None:
            metadata = current_metadata
        elif current_metadata != metadata:
            raise ValueError(f"metadata mismatch for {label}: {current_metadata} != {metadata}")
        traces[label] = values
    if "cuda" not in traces or len(traces) < 2:
        raise SystemExit("provide --cuda and at least one of --cpu/--gpu")

    for label in ("cpu", "gpu"):
        if label in traces:
            compare(label, traces[label], "cuda", traces["cuda"])
    if "cpu" in traces and "gpu" in traces:
        compare("cpu", traces["cpu"], "gpu", traces["gpu"])


if __name__ == "__main__":
    main()
