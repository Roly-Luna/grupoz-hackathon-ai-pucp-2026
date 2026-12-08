from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import ExperimentConfig
from src.models.jadnet import build_model, count_parameters

UNETS_DIR = "unets"
LINEAR_DIR = "linear"
MEMBERS_FILE = "members.json"
MANIFEST_FILE = "manifest.json"
FROST_FILE = "frost_sigma.json"
MEMBERS_DESCRIPTION = "U-Net share of the v10b blend: 0.6 x mean(16 standard) + 0.4 x mean(12 initial-condition)"

# Training options the API inference does not implement: every member must have these values (export_unets.py).
REQUIRED_MODEL: dict[str, Any] = {"architecture": "jadnet", "hourly_residual_prior": False, "hour_only_film_levels": [],
                                  "use_doy": True, "use_hod": True, "reinit_linear": True}
REQUIRED_DATA: dict[str, Any] = {"use_coarse_gfs": True, "coarse_window": None, "base": "bilinear", "base_file": None,
                                 "terrain_features": False, "solar_features": False, "use_static": True, "day_hours": []}
REQUIRED_INFERENCE: dict[str, Any] = {"clip_rh": True, "scale_factors": None}

# Manifest constants (write_manifest.py MODEL, DESCRIPTIONS, HOURS, LINEAR_FILES), copied verbatim.
MODEL: dict[str, Any] = {
    "name": "jadnet-v10b",
    "version": "2026.12.05",
    "description": (
        "Downscaling of hourly GFS forecasts (17 x 13, 0.25 deg) to WRF-like 2 m RH, 2 m T and 10 m wind maps "
        "(70 x 35, about 3 km) over the Cordillera Blanca, Peru. Ensemble of 28 U-Nets, 3 kernel ridges, 6 local "
        "MOS, a day-view MOS and a dedicated 00 UTC map, exactly as in the best Kaggle submission."
    ),
    "kaggle": {"submission": "final_blend_v10b_mix8_day_w13.csv", "public_score": 0.52618},
    "training": {"train_end": "2024-06-30", "note": "Linear models fitted on all training rows up to train_end; "
                                                    "their recency weights and hour means are frozen there."},
    "recipe": {"unet_share": 0.65, "ridge_share": 1 / 3, "day_mos_share": 1 / 3, "low_rh_threshold": 25.0,
               "low_rh_lift": 0.5},
    "input_requirements": {"context_hours_before": 12, "context_hours_after": 12, "needs_full_utc_day": True,
                           "target_hours_utc": list(range(0, 24, 3)),
                           "context_00_utc": {"context_hours_before": 12, "context_hours_after": 1,
                                              "needs_full_utc_day": False}},
}
# Manifest component -> bundle file; the training model folder (runs/linear/<model>) that provides it.
LINEAR_FILES: dict[str, str] = {"kernel_ridge": "linear/kernel_ridge.npz", "local_mos": "linear/mos.npz",
                                "day_mos": "linear/day_mos.npz", "utc00_map": "linear/utc00_mix8.npz"}
LINEAR_SOURCES: dict[str, str] = {"kernel_ridge": "kernel_ridge", "local_mos": "mos", "day_mos": "day_mos",
                                  "utc00_map": "utc00_mix8"}
DESCRIPTIONS: dict[str, str] = {
    "unet_standard": "16 JADNet U-Nets that correct the bilinear GFS from 5 context hours (fmo3 averages its three "
                     "overlapping output hours).",
    "unet_ic": "12 JADNet U-Nets that also read the GFS at 00 UTC of the day (initial condition of the WRF run); "
               "ficctx*/ficw12* use context hours up to 6 h / 12 h away.",
    "kernel_ridge": "Kernel ridge regressions on PCA scores of the GFS window at several context hours; RH clipped "
                    "per model before the mean.",
    "local_mos": "Per-pixel model output statistics on the 4 x 4 GFS cells around each pixel at offsets 0, +-1, "
                 "+-3, +-6 h; RH clipped per model.",
    "day_mos": "Per-pixel MOS driven by the GFS state and its daily mean and range (needs the whole UTC day).",
    "utc00_map": "Per-pixel ridges fitted on 00 UTC frames only (mix8: 8 RH, 3 T, 4 U, 4 V members); uses the "
                 "previous 12 hours and the next hour.",
}
HOURS: dict[str, str] = {"unet_standard": "03-21", "unet_ic": "03-21", "kernel_ridge": "03-21", "local_mos": "03-21",
                         "day_mos": "03-21", "utc00_map": "00"}


@dataclass(frozen=True)
class ExportMember:
    """One U-Net to export.

    Attributes:
        name: Member name.
        family: ``standard`` or ``ic``.
        weight: Weight in the U-Net mean.
        checkpoint: Final training checkpoint (EMA weights of the last epoch).
    """

    name: str
    family: str
    weight: float
    checkpoint: Path


def check_supported(
    config: dict[str, Any],
    name: str,
) -> None:
    """Fail if a member uses a training option that the API does not reproduce.

    Args:
        config: The resolved experiment configuration stored in the checkpoint (a dict).
        name: Member name (for the error message).

    Raises:
        ValueError: If any required option has another value.
    """
    for section, required in (("model", REQUIRED_MODEL), ("data", REQUIRED_DATA), ("inference", REQUIRED_INFERENCE)):
        for key, value in required.items():
            found = config[section].get(key, value)
            if found != value:
                raise ValueError(f"{name}: {section}.{key} = {found!r} is not supported (expected {value!r})")


def network_config(
    state: dict[str, Any],
) -> dict[str, Any]:
    """Architecture of a member in the API format (``NetworkConfig`` as JSON: tuples become lists).

    Args:
        state: The full training checkpoint.

    Returns:
        The ``network`` entry of the slim checkpoint's metadata, keys in the API order.
    """
    model = state["config"]["model"]
    towers = model["towers"]
    return {
        "in_channels": int(state["in_channels"]),
        "coarse_in_channels": int(state["coarse_channels"]),
        "out_channels": 4,
        "base_channels": model["base_channels"],
        "channel_mults": list(model["channel_mults"]),
        "num_res_blocks": model["num_res_blocks"],
        "attention_levels": list(model["attention_levels"]),
        "attention_heads": model["attention_heads"],
        "emb_dim": model["emb_dim"],
        "norm_groups": model["norm_groups"],
        "coarse_channels": model["coarse_channels"],
        "towers": None if towers is None else [list(group) for group in towers],
        "pos_channels": model.get("pos_channels", 0),
        "pixel_head": model.get("pixel_head", False),
        "out_offsets": list(model.get("out_offsets", [0])),
        "initial_map": model["reinit_linear"],
    }


def input_recipe(
    config: dict[str, Any],
) -> dict[str, Any]:
    """Input options of a member.

    Args:
        config: The resolved experiment configuration stored in the checkpoint.

    Returns:
        ``context_offsets``, ``initial_state`` and ``derived_fields``.
    """
    data = config["data"]
    return {"context_offsets": list(data["context_offsets"]), "initial_state": data.get("initial_state", False),
            "derived_fields": data.get("derived_fields", False)}


def check_channels(
    network: dict[str, Any],
    inputs: dict[str, Any],
    name: str,
) -> None:
    """Fail if the stored channel counts differ from those the input recipe builds.

    Args:
        network: Architecture of the member (API format).
        inputs: The member's input recipe.
        name: Member name (for the error message).

    Raises:
        ValueError: If the fine or coarse channel count does not match.
    """
    hours = len(inputs["context_offsets"]) + int(inputs["initial_state"])
    fine = 4 * hours + 3 + 5 * int(inputs["derived_fields"])
    if (network["in_channels"], network["coarse_in_channels"]) != (fine, 4 * hours):
        raise ValueError(f"{name}: channels {network['in_channels']}/{network['coarse_in_channels']}, "
                         f"recipe builds {fine}/{4 * hours}")


def build_training_network(
    state: dict[str, Any],
) -> torch.nn.Module:
    """Rebuild the training network of a checkpoint (on CPU).

    Args:
        state: The full training checkpoint.

    Returns:
        The network with freshly initialised weights.
    """
    config = ExperimentConfig.model_validate(state["config"])
    return build_model(int(state["in_channels"]), 4, config.model, int(state.get("coarse_channels", 0)))


def export_unet(
    member: ExportMember,
    out_dir: Path,
) -> dict[str, Any]:
    """Write the slim checkpoint of one member and check that it reloads strictly.

    Args:
        member: The member.
        out_dir: Output folder ``bundle/unets``.

    Returns:
        The member's entry of ``members.json``.

    Raises:
        ValueError: If a weight is not float32, the member uses an unsupported option or the reload differs.
    """
    state = torch.load(member.checkpoint, map_location="cpu", weights_only=True)
    check_supported(state["config"], member.name)
    network = network_config(state)
    inputs = input_recipe(state["config"])
    check_channels(network, inputs, member.name)
    weights = {key: value.detach().clone().contiguous() for key, value in state["model"].items()}
    if any(value.is_floating_point() and value.dtype != torch.float32 for value in weights.values()):
        raise ValueError(f"{member.name}: non-float32 weights")
    model = build_training_network(state)
    model.load_state_dict(weights, strict=True)
    meta = {"name": member.name, "run_name": state["run_name"], "epoch": int(state["epoch"]), "network": network,
            "inputs": inputs, "normalizer": state["normalizer"]}
    path = out_dir / f"{member.name}.pt"
    torch.save({"state_dict": weights, "meta": meta}, path)
    reloaded = torch.load(path, map_location="cpu", weights_only=True)
    if reloaded["meta"] != meta or list(reloaded["state_dict"]) != list(weights) or not all(
            torch.equal(reloaded["state_dict"][key], weights[key]) for key in weights):
        raise ValueError(f"{member.name}: the saved slim checkpoint does not reload identically")
    build_training_network(state).load_state_dict(reloaded["state_dict"], strict=True)
    output = "test_mo" if len(network["out_offsets"]) > 1 else "test"
    entry = {"name": member.name, "file": path.name, "folder": state["run_name"], "family": member.family,
             "weight": member.weight, "output": output, "epoch": meta["epoch"], "parameters": count_parameters(model)}
    print(f"{member.name:12s} epoch {entry['epoch']:2d}  {entry['parameters']:>10,d} parameters  "
          f"{path.stat().st_size / 2**20:6.1f} MiB  inputs {inputs}  output {output}", flush=True)
    return entry


def write_members(
    entries: list[dict[str, Any]],
    out_dir: Path,
) -> Path:
    """Write ``unets/members.json`` (same text as ``export_unets.py``: indent 2, no final newline).

    Args:
        entries: One entry per member, in blend order.
        out_dir: Output folder ``bundle/unets``.

    Returns:
        Path of the file.
    """
    path = out_dir / MEMBERS_FILE
    path.write_text(json.dumps({"description": MEMBERS_DESCRIPTION, "members": entries}, indent=2))
    return path


def npz_meta(
    path: Path,
) -> dict[str, Any]:
    """Read the JSON metadata stored in the 0-d ``meta`` key of a bundle npz.

    Args:
        path: The npz file.

    Returns:
        The decoded metadata.
    """
    with np.load(path, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


def linear_models(
    bundle: Path,
) -> dict[str, list[str]]:
    """Names of the models inside every linear component.

    Args:
        bundle: The bundle folder.

    Returns:
        Component name -> model names, read from the npz metadata.
    """
    utc00 = npz_meta(bundle / LINEAR_FILES["utc00_map"])
    return {
        "kernel_ridge": npz_meta(bundle / LINEAR_FILES["kernel_ridge"])["versions"],
        "local_mos": npz_meta(bundle / LINEAR_FILES["local_mos"])["members"],
        "day_mos": [f"day-view MOS (penalty x{npz_meta(bundle / LINEAR_FILES['day_mos'])['penalty_multiplier']:g})"],
        "utc00_map": [f"{member['target']}:{member['name']}" for member in utc00["members"]],
    }


def components(
    bundle: Path,
) -> dict[str, dict[str, Any]]:
    """Describe the six components of the blend.

    Args:
        bundle: The bundle folder.

    Returns:
        Component name -> models, UTC hours, description, file and, for the U-Nets, the member details.
    """
    unets = json.loads((bundle / UNETS_DIR / MEMBERS_FILE).read_text())["members"]
    out: dict[str, dict[str, Any]] = {}
    for family in ("standard", "ic"):
        members = [{key: member[key] for key in ("name", "file", "folder", "weight", "epoch", "parameters")}
                   for member in unets if member["family"] == family]
        out[f"unet_{family}"] = {"models": [member["name"] for member in members], "hours_utc": HOURS[f"unet_{family}"],
                                 "description": DESCRIPTIONS[f"unet_{family}"], "file": f"{UNETS_DIR}/{MEMBERS_FILE}",
                                 "members": members}
    for name, models in linear_models(bundle).items():
        out[name] = {"models": models, "hours_utc": HOURS[name], "description": DESCRIPTIONS[name],
                     "file": LINEAR_FILES[name]}
    return out


def file_inventory(
    bundle: Path,
) -> list[dict[str, Any]]:
    """List every bundle file with its size.

    Args:
        bundle: The bundle folder.

    Returns:
        One entry (path relative to the bundle, bytes) per file, sorted by path; the manifest itself is skipped.
    """
    files = sorted(p for p in bundle.rglob("*") if p.is_file() and p.name != MANIFEST_FILE)
    return [{"path": p.relative_to(bundle).as_posix(), "bytes": p.stat().st_size} for p in files]


def write_manifest(
    bundle: Path,
) -> Path:
    """Write ``<bundle>/manifest.json`` (``write_manifest.py``).

    Args:
        bundle: The bundle folder with static.npz, unets/ and linear/ already written.

    Returns:
        Path of the manifest.
    """
    manifest = {**MODEL, "components": components(bundle), "files": file_inventory(bundle)}
    path = bundle / MANIFEST_FILE
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return path


def copy_file(
    source: Path,
    target: Path,
) -> Path:
    """Copy one file into the bundle (creating folders), through a temporary name.

    Args:
        source: Source file.
        target: Destination.

    Returns:
        The destination.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    shutil.copyfile(source, tmp)
    tmp.replace(target)
    return target
