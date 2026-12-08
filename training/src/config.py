from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _StrictModel(BaseModel):
    """Base model that rejects unknown keys (a typo in a YAML fails loudly)."""

    model_config = ConfigDict(extra="forbid")


class DataConfig(_StrictModel):
    """Input data: files, GFS context hours and extra input channels."""

    train_file: str = "train.npz"
    test_file: str = "test.npz"
    static_file: str = "static.npz"
    sample_submission_file: str = "sample_submission.csv"
    # GFS hours used as input, relative to t. [0] = original JADNet; [-2, -1, 0] = t-2, t-1, t;
    # positive offsets are GFS forecast hours already issued at time t (valid operationally).
    context_offsets: list[int] = Field(default_factory=lambda: [0], min_length=1)
    # Also feed the full 17x13 GFS domain (coast + Amazon margin), not only the part that
    # bilinear interpolation keeps inside the WRF domain.
    use_coarse_gfs: bool = False
    # Chronological validation: last `val_days` days of train.npz (not used by full-data fits).
    val_days: int = Field(14, ge=1, le=60)
    # Hours dropped between train and validation to limit autocorrelation leakage (not used by full-data fits).
    embargo_hours: int = Field(24, ge=0, le=24 * 45)
    # Cross-fitting holdout [start, end] (not supported here).
    holdout: tuple[date, date] | None = None
    # Ignore every hour after this day (not supported here).
    train_end: date | None = None
    # Field the network corrects. Only "bilinear" (interpolated GFS, JADNet) is supported here.
    base: Literal["bilinear", "ridge"] = "bilinear"
    ridge_folds: int = Field(5, ge=2, le=20)
    # npz with a precomputed field to correct instead of the bilinear GFS (not supported here).
    base_file: str | None = None
    # Terrain-aware inputs (not supported here).
    terrain_features: bool = False
    # Sun-geometry inputs (not supported here).
    solar_features: bool = False
    # Pseudo-labels of a held-out period (not supported here).
    pseudo_labels_file: str | None = None
    # Extra context slot with the GFS at the first hour of the same day: WRF is re-initialized at 00 UTC, so every
    # hour of a day is the same run started from that GFS state (fine channels + full-domain encoder input).
    initial_state: bool = False
    # Extra context slots at fixed UTC hours of the same day (not supported here).
    day_hours: list[int] = Field(default_factory=list)
    # Extra input channels: dT/dx, dT/dy, divergence, wind speed and U|U| of the coarse GFS at the target hour (the
    # kernel ridge's derived blocks, whose contribution the U-Nets under-use for T and V), bilinear on the WRF grid.
    derived_fields: bool = False
    # Rows / columns [r0, r1, c0, c1] of the GFS grid given to the full-domain encoder (not supported here).
    coarse_window: list[int] | None = None
    # DEM + normalized lat/lon as static channels (JADNet uses elevation + land-sea mask).
    use_static: bool = True

    @model_validator(mode="after")
    def _check_offsets(self) -> DataConfig:
        """Validate the context offsets and day hours.

        Returns:
            The validated config.

        Raises:
            ValueError: If the offsets are unsorted, repeated, miss 0 or exceed 12 h, or the day hours are invalid.
        """
        offsets = self.context_offsets
        if 0 not in offsets or len(set(offsets)) != len(offsets) or offsets != sorted(offsets):
            raise ValueError("context_offsets must be sorted, unique and contain 0")
        if any(h < 0 or h > 24 for h in self.day_hours) or len(set(self.day_hours)) != len(self.day_hours):
            raise ValueError("day_hours must be unique hours in [0, 24]")
        if max(abs(o) for o in offsets) > 12:
            raise ValueError("context_offsets must lie within [-12, 12] hours")
        return self


class ModelConfig(_StrictModel):
    """Network architecture (JADNet residual U-Net)."""

    architecture: Literal["jadnet", "terrain_operator", "swin"] = "jadnet"
    # Swin options: parsed for compatibility only (architecture must be "jadnet" here).
    swin_depth: int = Field(12, ge=2)
    swin_group: int = Field(4, ge=1)
    swin_window: int = Field(7, ge=2)
    swin_drop_path: float = Field(0.1, ge=0.0, lt=1.0)
    hourly_residual_prior: bool = False
    # 00 UTC is the WRF initial condition (GFS analysis interpolated, no WRF physics yet): predict that hour with a
    # closed-form per-pixel linear map of the bilinear GFS instead of the network (fitted on training hours only).
    reinit_linear: bool = False
    reinit_tau_days: float = Field(45.0, gt=0)  # recency weights of that fit
    reinit_ridge: float = Field(1.0, ge=0)  # shrinkage on per-pixel standardized predictors
    base_channels: int = Field(64, ge=8)
    channel_mults: list[int] = Field(default_factory=lambda: [1, 2, 2, 4], min_length=1)
    num_res_blocks: int = Field(2, ge=1)
    # Encoder level indices (0 = full resolution) where self-attention is inserted.
    attention_levels: list[int] = Field(default_factory=lambda: [2, 3])
    attention_heads: int = Field(4, ge=1)
    emb_dim: int = Field(256, ge=8)
    dropout: float = Field(0.1, ge=0.0, lt=1.0)
    norm_groups: int = Field(32, ge=1)
    use_doy: bool = True
    use_hod: bool = True
    # Width of the CNN that encodes the full GFS domain into the FiLM conditioning vector.
    coarse_channels: int = Field(64, ge=8)
    # Variable groups (indices into RH, T, U, V) predicted by separate U-Net trunks inside the same model,
    # e.g. [[0, 1], [2, 3]] = one trunk for humidity/temperature and one for wind. None = one shared trunk.
    towers: list[list[int]] | None = None
    # U-Net levels whose FiLM layers only see the hour of day (not supported here).
    hour_only_film_levels: list[int] = Field(default_factory=list)
    # Learnable per-pixel embedding (C, 70, 35) concatenated to the input: the domain is fixed, so the network can
    # store static pixel properties that DEM / lat / lon do not describe (land use, WRF terrain, exposure).
    pos_channels: int = Field(0, ge=0)
    # Per-pixel linear readout of the last feature map (zero-initialized), added to the shared convolutional head.
    pixel_head: bool = False
    # Hours (relative to t) whose WRF field the network predicts. [0] = only t. With e.g. [-1, 0, 1] the extra
    # hours are auxiliary targets during training, and at inference every hour is the average of the overlapping
    # windows that contain it (predictions saved as `test_mo`).
    out_offsets: list[int] = Field(default_factory=lambda: [0], min_length=1)

    @model_validator(mode="after")
    def _check_shapes(self) -> ModelConfig:
        """Validate output slots, towers and channel divisibility.

        Returns:
            The validated config.

        Raises:
            ValueError: If an option combination is invalid.
        """
        if 0 not in self.out_offsets or self.out_offsets != sorted(set(self.out_offsets)):
            raise ValueError("out_offsets must be sorted, unique and contain 0")
        if len(self.out_offsets) > 1 and (
            self.towers is not None or self.architecture != "jadnet" or self.hourly_residual_prior
        ):
            raise ValueError("out_offsets needs the single-trunk jadnet architecture without hourly_residual_prior")
        if self.towers is not None and sorted(c for group in self.towers for c in group) != [0, 1, 2, 3]:
            raise ValueError("towers must split the variable indices 0..3 into groups")
        if self.towers is not None and (self.hourly_residual_prior or self.architecture != "jadnet"):
            raise ValueError("towers need architecture='jadnet' without hourly_residual_prior")
        if self.architecture == "swin" and (
            self.swin_depth % self.swin_group or self.base_channels % self.attention_heads
        ):
            raise ValueError(
                "swin needs swin_depth divisible by swin_group and base_channels divisible by attention_heads"
            )
        levels = len(self.channel_mults)
        bad_levels = [lvl for lvl in [*self.attention_levels, *self.hour_only_film_levels] if not 0 <= lvl < levels]
        if bad_levels:
            raise ValueError(f"attention_levels / hour_only_film_levels {bad_levels} outside [0, {levels - 1}]")
        for mult in self.channel_mults:
            channels = self.base_channels * mult
            if channels % self.norm_groups:
                raise ValueError(f"channels={channels} not divisible by norm_groups={self.norm_groups}")
            if channels % self.attention_heads:
                raise ValueError(f"channels={channels} not divisible by attention_heads={self.attention_heads}")
        return self


class TrainingConfig(_StrictModel):
    """Optimization loop: epochs, batch, AMP, seed, loss, EMA and mixup."""

    epochs: int = Field(80, ge=1)
    batch_size: int = Field(16, ge=1)
    grad_accum_steps: int = Field(1, ge=1)
    grad_clip_norm: float | None = Field(1.0, gt=0)
    amp: bool = True
    num_workers: int = Field(2, ge=0)
    seed: int = 42
    deterministic: bool = True
    # Per-variable weights of the normalized-residual MSE (loss "mse" only), order RH, T, U, V.
    variable_loss_weights: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    # "skill": batch surrogate of the Kaggle metric, mean_c RMSE_c / RMSE_clim_c in physical units.
    # "gskill": same metric with the RMSE taken over a running average of batches (global RMSE, as Kaggle computes
    # it) instead of per batch, so hard hours are not down-weighted. "mse" is not supported here.
    loss: Literal["mse", "skill", "gskill"] = "mse"
    # Per-pixel loss weights (not supported here).
    pixel_weight_cap: float | None = Field(None, gt=0)
    # Exponential moving average of the weights (used for checkpoints and inference).
    ema_decay: float | None = Field(None, gt=0, lt=1)
    # Fixed subset of training hours evaluated each epoch with the official metric.
    train_eval_samples: int = Field(312, ge=0)
    # Final fit: train on ALL of train.npz for exactly `epochs` epochs (no validation / early stopping).
    full_data: bool = False
    # Keep the last weights of a validated run (no effect in full-data fits).
    fixed_epochs: bool = False
    # Length of the LR schedule when it differs from `epochs` (full-data fit that stops at the validated epoch
    # of a longer, early-stopped schedule). None = `epochs`.
    schedule_epochs: int | None = Field(None, ge=1)
    # Recency-weighted sampling of training hours (not supported here).
    recency_tau_days: float | None = Field(None, gt=0)
    # Mixup for regression: each training sample is blended with another day at the SAME UTC hour,
    # lambda ~ Beta(alpha, alpha), inputs and targets alike. None disables it.
    mixup_alpha: float | None = Field(None, gt=0)
    # Stretch lambda from [0, 1] to [-e, 1 + e]: virtual samples beyond the observed pair (linear extrapolation).
    mixup_extrapolate: float = Field(0.0, ge=0, le=1)
    # Only blend days at most this far apart (None = any training day).
    mixup_max_days: int | None = Field(None, ge=1)
    # Mixup partners may also come from the neighbouring UTC hours (h - w .. h + w, never 00 UTC); the hour of day
    # is blended like the inputs. 0 = same hour only.
    mixup_hour_window: int = Field(0, ge=0, le=3)

    @model_validator(mode="after")
    def _check_weights(self) -> TrainingConfig:
        """Validate the per-variable loss weights.

        Returns:
            The validated config.

        Raises:
            ValueError: If there are not 4 non-negative weights or all are zero.
        """
        if len(self.variable_loss_weights) != 4 or min(self.variable_loss_weights) < 0:
            raise ValueError("variable_loss_weights must have 4 non-negative values (RH, T, U, V)")
        if sum(self.variable_loss_weights) == 0:
            raise ValueError("variable_loss_weights cannot all be zero")
        return self


class OptimizerConfig(_StrictModel):
    """AdamW / Adam hyper-parameters."""

    name: Literal["adamw", "adam"] = "adamw"
    lr: float = Field(2e-4, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    betas: tuple[float, float] = (0.9, 0.999)


class SchedulerConfig(_StrictModel):
    """Per-step learning-rate schedule: linear warm-up then cosine decay (or constant)."""

    name: Literal["cosine", "constant"] = "cosine"
    warmup_epochs: float = Field(1.0, ge=0)
    min_lr_ratio: float = Field(0.05, ge=0, le=1)


class EarlyStoppingConfig(_StrictModel):
    """Early stopping of validated runs (parsed for compatibility; full-data fits never stop early)."""

    patience: int = Field(5, ge=1)
    min_delta: float = Field(1e-4, ge=0)


class InferenceConfig(_StrictModel):
    """Test-time decoding."""

    make_submission: bool = True
    clip_rh: bool = True  # RH is physically bounded to [0, 100] %
    batch_size: int = Field(64, ge=1)
    # Spatial-band rescaling of the anomaly (not supported here).
    scale_factors: list[float] | None = Field(None, min_length=4, max_length=4)


class TrackingConfig(_StrictModel):
    """Logging options. MLflow is not used here; only the plot and step-log settings are read."""

    experiment_name: str = "jadnet-cordillera-blanca"
    log_checkpoints: bool = True
    num_plot_samples: int = Field(2, ge=0)
    log_model: bool = True
    registered_model_name: str | None = "jadnet-downscaler"
    log_system_metrics: bool = True
    # Per-optimizer-step training loss is logged every N steps (0 disables).
    step_log_interval: int = Field(10, ge=0)


class ExperimentConfig(_StrictModel):
    """Complete configuration of one U-Net member."""

    name: str = "jadnet"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)


def _set_by_path(
    tree: dict[str, Any],
    dotted_key: str,
    value: Any,
) -> None:
    """Set ``tree[a][b][c] = value`` for ``dotted_key = "a.b.c"``, creating sections as needed.

    Args:
        tree: Nested dict to modify in place.
        dotted_key: Dotted path of the key.
        value: Value to set.

    Raises:
        ValueError: If an intermediate key is not a section.
    """
    *parents, leaf = dotted_key.split(".")
    node = tree
    for key in parents:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"Override '{dotted_key}': '{key}' is not a section")
    node[leaf] = value


def apply_overrides(
    raw: dict[str, Any],
    overrides: list[str],
) -> dict[str, Any]:
    """Apply ``section.key=value`` overrides; values are parsed as YAML (e.g. ``[1,2]``, ``true``).

    Args:
        raw: Raw config dict (modified in place).
        overrides: Overrides as ``key=value`` strings.

    Returns:
        The modified dict.

    Raises:
        ValueError: If an override has no ``=``.
    """
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expected key=value")
        key, value = item.split("=", 1)
        _set_by_path(raw, key.strip(), yaml.safe_load(value))
    return raw


def parse_config(
    yaml_text: str,
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """Parse and validate a YAML config.

    Args:
        yaml_text: YAML document.
        overrides: Optional ``key=value`` overrides.

    Returns:
        The validated config.
    """
    raw = yaml.safe_load(yaml_text) or {}
    return ExperimentConfig.model_validate(apply_overrides(raw, overrides or []))


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
) -> ExperimentConfig:
    """Load and validate a YAML config file.

    Args:
        path: YAML file.
        overrides: Optional ``key=value`` overrides.

    Returns:
        The validated config.
    """
    return parse_config(Path(path).read_text(), overrides)


def dump_config(
    config: ExperimentConfig,
) -> str:
    """Serialize a config to YAML with every key explicit (same format as ``config_resolved.yaml``).

    Args:
        config: The config.

    Returns:
        YAML text.
    """
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)


def check_supported(
    config: ExperimentConfig,
) -> None:
    """Reject options whose code paths were not ported (none of the 28 v10b members uses them).

    Args:
        config: The config to check.

    Raises:
        ValueError: Listing every unsupported option and its value.
    """
    data, model, training, inference = config.data, config.model, config.training, config.inference
    problems = {
        "training.full_data must be true (only full-data fits are ported)": not training.full_data,
        "data.base must be 'bilinear'": data.base != "bilinear",
        "data.base_file must be null": data.base_file is not None,
        "data.terrain_features must be false": data.terrain_features,
        "data.solar_features must be false": data.solar_features,
        "data.pseudo_labels_file must be null": data.pseudo_labels_file is not None,
        "data.day_hours must be empty": bool(data.day_hours),
        "data.coarse_window must be null": data.coarse_window is not None,
        "data.train_end must be null": data.train_end is not None,
        "model.architecture must be 'jadnet'": model.architecture != "jadnet",
        "model.hourly_residual_prior must be false": model.hourly_residual_prior,
        "model.hour_only_film_levels must be empty": bool(model.hour_only_film_levels),
        "training.loss must be 'skill' or 'gskill'": training.loss not in ("skill", "gskill"),
        "training.pixel_weight_cap must be null": training.pixel_weight_cap is not None,
        "training.recency_tau_days must be null": training.recency_tau_days is not None,
        "inference.scale_factors must be null": inference.scale_factors is not None,
        "inference.make_submission must be true (it produces the test predictions)": not inference.make_submission,
    }
    failed = [message for message, bad in problems.items() if bad]
    if failed:
        raise ValueError(f"Config '{config.name}' uses options that are not ported: " + "; ".join(failed))
