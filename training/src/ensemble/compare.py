from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

# torch.save writes a random id per file; every other record of the archive must be identical.
SERIALIZATION_ID = ".data/serialization_id"


def compare_json(
    path: Path,
    reference: Path,
) -> dict[str, Any]:
    """Compare two JSON files by content.

    Args:
        path: New file.
        reference: Reference file.

    Returns:
        ``equal`` and, when they differ, the top-level keys that differ.
    """
    new, ref = json.loads(path.read_text()), json.loads(reference.read_text())
    out: dict[str, Any] = {"equal": new == ref, "text_identical": path.read_bytes() == reference.read_bytes()}
    if not out["equal"] and isinstance(new, dict) and isinstance(ref, dict):
        out["differing_keys"] = sorted(key for key in set(new) | set(ref) if new.get(key) != ref.get(key))
    return out


def zip_records(
    path: Path,
) -> dict[str, bytes]:
    """Records of a torch zip checkpoint, without the root folder name and the serialization id.

    Args:
        path: A file written by ``torch.save``.

    Returns:
        Record name (without the archive root) -> bytes.
    """
    with zipfile.ZipFile(path) as archive:
        records = {}
        for name in archive.namelist():
            relative = name.split("/", 1)[1] if "/" in name else name
            if relative != SERIALIZATION_ID:
                records[relative] = archive.read(name)
        return records


def compare_checkpoint(
    path: Path,
    reference: Path,
) -> dict[str, Any]:
    """Compare two slim U-Net checkpoints.

    Args:
        path: New ``unets/<name>.pt``.
        reference: Reference file.

    Returns:
        ``meta_equal``, ``keys_equal``, ``tensors_equal`` (bitwise), ``max_abs_diff`` over all tensors,
        ``same_size`` and ``archive_identical`` (every record equal except the random serialization id).
    """
    new = torch.load(path, map_location="cpu", weights_only=True)
    ref = torch.load(reference, map_location="cpu", weights_only=True)
    keys_equal = list(new["state_dict"]) == list(ref["state_dict"])
    tensors_equal, max_diff = keys_equal, 0.0
    if keys_equal:
        for key, value in new["state_dict"].items():
            other = ref["state_dict"][key]
            if value.shape != other.shape or value.dtype != other.dtype:
                tensors_equal, max_diff = False, float("inf")
                break
            if not torch.equal(value, other):
                tensors_equal = False
                if value.is_floating_point():
                    max_diff = max(max_diff, float((value.double() - other.double()).abs().max()))
    return {"meta_equal": new["meta"] == ref["meta"], "keys_equal": keys_equal, "tensors_equal": tensors_equal,
            "max_abs_diff": max_diff, "same_size": path.stat().st_size == reference.stat().st_size,
            "archive_identical": zip_records(path) == zip_records(reference)}


def compare_npz(
    path: Path,
    reference: Path,
    rtol: float = 1e-4,
    atol: float = 1e-6,
) -> dict[str, Any]:
    """Compare two npz files key by key (``meta`` as JSON, arrays with a tolerance).

    Args:
        path: New file.
        reference: Reference file.
        rtol: Relative tolerance of ``np.allclose``.
        atol: Absolute tolerance of ``np.allclose``.

    Returns:
        ``keys_equal``, ``meta_equal``, ``allclose`` (every array), ``bitwise`` (every array) and the worst arrays.
    """
    out: dict[str, Any] = {"same_size": path.stat().st_size == reference.stat().st_size}
    with np.load(path, allow_pickle=False) as new, np.load(reference, allow_pickle=False) as ref:
        out["keys_equal"] = sorted(new.files) == sorted(ref.files)
        out["missing_keys"] = sorted(set(ref.files) - set(new.files))
        out["extra_keys"] = sorted(set(new.files) - set(ref.files))
        allclose, bitwise, worst = True, True, {}
        for key in sorted(set(new.files) & set(ref.files)):
            a, b = new[key], ref[key]
            if key == "meta":
                out["meta_equal"] = json.loads(str(a)) == json.loads(str(b))
                continue
            if a.shape != b.shape or a.dtype != b.dtype:
                allclose = bitwise = False
                worst[key] = f"shape/dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}"
                continue
            if np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
                continue
            bitwise = False
            if a.dtype.kind in "fc":
                diff = float(np.nanmax(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                close = bool(np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True))
            else:
                diff, close = float("nan"), False
            allclose &= close
            worst[key] = {"max_abs_diff": diff, "allclose": close}
        out.update(allclose=allclose, bitwise=bitwise, differing_arrays=worst)
    return out


def compare_bundle(
    bundle: Path,
    reference: Path,
) -> dict[str, Any]:
    """Compare every file of a bundle with a reference bundle.

    Args:
        bundle: New bundle folder.
        reference: Reference bundle folder (e.g. ``app_modelo/artifacts``).

    Returns:
        Per file the comparison, the files present on one side only, and ``ok`` (everything equal or allclose).
    """
    new_files = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()}
    ref_files = {p.relative_to(reference).as_posix() for p in reference.rglob("*") if p.is_file()}
    report: dict[str, Any] = {"bundle": str(bundle), "reference": str(reference),
                              "only_in_bundle": sorted(new_files - ref_files),
                              "only_in_reference": sorted(ref_files - new_files), "files": {}}
    ok = not report["only_in_bundle"] and not report["only_in_reference"]
    for name in sorted(new_files & ref_files):
        path, ref = bundle / name, reference / name
        if name.endswith(".json"):
            result = compare_json(path, ref)
            passed = result["equal"]
        elif name.endswith(".pt"):
            result = compare_checkpoint(path, ref)
            passed = result["meta_equal"] and result["tensors_equal"]
        elif name.endswith(".npz"):
            result = compare_npz(path, ref)
            passed = result["keys_equal"] and result.get("meta_equal", True) and result["allclose"]
        else:
            result = {"bytes_identical": path.read_bytes() == ref.read_bytes()}
            passed = result["bytes_identical"]
        result["passed"] = bool(passed)
        ok &= bool(passed)
        report["files"][name] = result
        print(f"  {'OK  ' if passed else 'DIFF'} {name}", flush=True)
    report["ok"] = bool(ok)
    return report
