"""Input/output helpers for the C3.5 inference harness.

Handles the ``manifest.json`` + ``.npy`` contract described in the spec:
reads the input tensor bundle and writes outputs in the identical layout.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import numpy as np

_NUMPY_DTYPE_NAMES = {
    np.dtype(np.float32): "float32",
    np.dtype(np.float64): "float64",
    np.dtype(np.float16): "float16",
    np.dtype(np.int64): "int64",
    np.dtype(np.int32): "int32",
    np.dtype(np.int16): "int16",
    np.dtype(np.int8): "int8",
    np.dtype(np.uint8): "uint8",
    np.dtype(np.bool_): "bool",
}


def load_input_bundle(
    input_dir: str,
    mmap_mode: "str | None" = None,
) -> Dict[str, np.ndarray]:
    """Load every tensor described by ``<input_dir>/manifest.json``."""
    manifest_path = os.path.join(input_dir, "manifest.json")
    with open(manifest_path, "r") as fh:
        manifest = json.load(fh)

    tensors: Dict[str, np.ndarray] = {}
    for entry in manifest.get("tensors", []):
        name = entry["name"]
        file_name = entry["file"]
        arr = np.load(os.path.join(input_dir, file_name), mmap_mode=mmap_mode)
        dtype = entry.get("dtype")
        if dtype is not None:
            target = np.dtype(dtype)
            if arr.dtype != target:
                arr = arr.astype(target)
        tensors[name] = arr
    return tensors


def write_output_bundle(output_dir: str, outputs: Dict[str, np.ndarray]) -> None:
    """Write output tensors + a matching ``manifest.json``."""
    os.makedirs(output_dir, exist_ok=True)
    tensor_entries: List[dict] = []
    for name, arr in outputs.items():
        file_name = f"{name}.npy"
        np.save(os.path.join(output_dir, file_name), arr)
        tensor_entries.append({
            "name": name,
            "file": file_name,
            "dtype": _NUMPY_DTYPE_NAMES.get(arr.dtype, str(arr.dtype)),
            "shape": [int(d) for d in arr.shape],
        })
    with open(os.path.join(output_dir, "manifest.json"), "w") as fh:
        json.dump({"tensors": tensor_entries}, fh, indent=2)
