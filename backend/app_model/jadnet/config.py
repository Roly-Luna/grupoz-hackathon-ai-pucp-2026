"""Experiment configuration (YAML + Pydantic) and runtime settings (env + BaseSettings).

This module must stay lightweight (no torch import) so Modal's local entrypoint can
validate a config before any GPU is requested.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_StrictModel):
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
    # Chronological validation: last `val_days` days of train.npz.
    val_days: int = Field(14, ge=1, le=60)
    # Hours dropped between train and validation to limit autocorrelation leakage.
    # A large gap (e.g. val_days=30, embargo_hours=408) gives a season-forward
    # "extrapolation" fold that mimics the train -> test (July) shift.
    embargo_hours: int = Field(24, ge=0, le=24 * 45)
    # Cross-fitting: validate on the days [start, end] (inclusive) and train on everything else,
    # with `embargo_hours` dropped on both sides. Overrides `val_days`.
    holdout: tuple[date, date] | None = None
    # Ignore every hour after this day (inclusive) for both training and validation.
    train_end: date | None = None
    # Field the network corrects. "bilinear": interpolated GFS (JADNet). "ridge": the per-hour ridge downscaler
    # (jadnet.ridge), cross-fitted on the training hours so the network sees realistic residuals; the ridge
    # prediction is also fed as 4 extra input channels.
    base: Literal["bilinear", "ridge"] = "bilinear"
    ridge_folds: int = Field(5, ge=2, le=20)
    # Terrain-aware inputs: DEM slope (d/dx, d/dy) as static channels and the upslope component of the
    # bilinear GFS wind (U dz/dx + V dz/dy) at the target hour as a dynamic channel.
    terrain_features: bool = False
    # DEM + normalized lat/lon as static channels (JADNet uses elevation + land-sea mask).
    use_static: bool = True

    @model_validator(mode="after")
    def _check_offsets(self) -> DataConfig:
        offsets = self.context_offsets
        if 0 not in offsets or len(set(offsets)) != len(offsets) or offsets != sorted(offsets):
            raise ValueError("context_offsets must be sorted, unique and contain 0")
        if max(abs(o) for o in offsets) > 12:
            raise ValueError("context_offsets must lie within [-12, 12] hours")
        return self


class ModelConfig(_StrictModel):
    architecture: Literal["jadnet", "terrain_operator"] = "jadnet"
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

    @model_validator(mode="after")
    def _check_shapes(self) -> ModelConfig:
        levels = len(self.channel_mults)
        bad_levels = [lvl for lvl in self.attention_levels if not 0 <= lvl < levels]
        if bad_levels:
            raise ValueError(f"attention_levels {bad_levels} outside [0, {levels - 1}]")
        for mult in self.channel_mults:
            channels = self.base_channels * mult
            if channels % self.norm_groups:
                raise ValueError(f"channels={channels} not divisible by norm_groups={self.norm_groups}")
            if channels % self.attention_heads:
                raise ValueError(f"channels={channels} not divisible by attention_heads={self.attention_heads}")
        return self


class TrainingConfig(_StrictModel):
    epochs: int = Field(80, ge=1)
    batch_size: int = Field(16, ge=1)
    grad_accum_steps: int = Field(1, ge=1)
    grad_clip_norm: float | None = Field(1.0, gt=0)
    amp: bool = True
    num_workers: int = Field(2, ge=0)
    seed: int = 42
    deterministic: bool = True
    # Per-variable weights of the normalized-residual MSE, order RH, T, U, V.
    variable_loss_weights: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 1.0])
    # "mse": paper loss on standardized residuals. "skill": batch surrogate of the Kaggle
    # metric, mean_c RMSE_c / RMSE_clim_c in physical units.
    loss: Literal["mse", "skill"] = "mse"
    # Exponential moving average of the weights (used for validation, checkpoints and inference).
    ema_decay: float | None = Field(None, gt=0, lt=1)
    # Fixed subset of training hours evaluated each epoch with the official metric (train vs val curves).
    train_eval_samples: int = Field(312, ge=0)
    # Final fit: train on ALL of train.npz for exactly `epochs` epochs (no validation / early stopping).
    full_data: bool = False
    # Run exactly `epochs` epochs and keep the LAST weights (validation is still reported every epoch).
    fixed_epochs: bool = False
    # Sample training hours with probability exp(-age_days / tau), age measured from the last training hour.
    recency_tau_days: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _check_weights(self) -> TrainingConfig:
        if len(self.variable_loss_weights) != 4 or min(self.variable_loss_weights) < 0:
            raise ValueError("variable_loss_weights must have 4 non-negative values (RH, T, U, V)")
        if sum(self.variable_loss_weights) == 0:
            raise ValueError("variable_loss_weights cannot all be zero")
        return self


class OptimizerConfig(_StrictModel):
    name: Literal["adamw", "adam"] = "adamw"
    lr: float = Field(2e-4, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    betas: tuple[float, float] = (0.9, 0.999)


class SchedulerConfig(_StrictModel):
    name: Literal["cosine", "constant"] = "cosine"
    warmup_epochs: float = Field(1.0, ge=0)
    min_lr_ratio: float = Field(0.05, ge=0, le=1)


class EarlyStoppingConfig(_StrictModel):
    # Monitored metric: validation skill score (official Kaggle formula), maximized.
    patience: int = Field(5, ge=1)
    min_delta: float = Field(1e-4, ge=0)


class InferenceConfig(_StrictModel):
    make_submission: bool = True
    clip_rh: bool = True  # RH is physically bounded to [0, 100] %
    batch_size: int = Field(64, ge=1)


class TrackingConfig(_StrictModel):
    experiment_name: str = "jadnet-cordillera-blanca"
    log_checkpoints: bool = True
    num_plot_samples: int = Field(2, ge=0)
    # Log the best model as an MLflow pyfunc (GFS -> WRF) and register it in the Model Registry.
    log_model: bool = True
    registered_model_name: str | None = "jadnet-downscaler"
    # CPU / RAM / GPU utilization charts (needs psutil and nvidia-ml-py).
    log_system_metrics: bool = True
    # Per-optimizer-step training loss is logged every N steps (0 disables).
    step_log_interval: int = Field(10, ge=0)


class ExperimentConfig(_StrictModel):
    name: str = "jadnet"
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    scheduler: SchedulerConfig = Field(default_factory=SchedulerConfig)
    early_stopping: EarlyStoppingConfig = Field(default_factory=EarlyStoppingConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)


class RuntimeSettings(BaseSettings):
    """Execution environment. Read from env vars (prefix JADNET_) and `.env`."""

    model_config = SettingsConfigDict(env_prefix="JADNET_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    mlflow_tracking_uri: str | None = None
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"

    # Modal credentials are consumed by the Modal CLI; declared here only to validate them.
    modal_token_id: SecretStr | None = Field(None, validation_alias="MODAL_TOKEN_ID")
    modal_token_secret: SecretStr | None = Field(None, validation_alias="MODAL_TOKEN_SECRET")
    modal_profile: str | None = Field(None, validation_alias="MODAL_PROFILE")

    @property
    def tracking_uri(self) -> str:
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        return f"sqlite:///{(self.artifacts_dir / 'mlflow.db').resolve()}"

    def require_data_files(self, data: DataConfig, include_train: bool = True) -> None:
        names = [data.test_file, data.static_file, data.sample_submission_file]
        if include_train:
            names.append(data.train_file)
        missing = [name for name in names if not (self.data_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing data files in {self.data_dir}: {missing}")


def _set_by_path(tree: dict[str, Any], dotted_key: str, value: Any) -> None:
    *parents, leaf = dotted_key.split(".")
    node = tree
    for key in parents:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"Override '{dotted_key}': '{key}' is not a section")
    node[leaf] = value


def apply_overrides(raw: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply `section.key=value` overrides; values are parsed as YAML (e.g. `[1,2]`, `true`)."""
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Invalid override '{item}', expected key=value")
        key, value = item.split("=", 1)
        _set_by_path(raw, key.strip(), yaml.safe_load(value))
    return raw


def parse_config(yaml_text: str, overrides: list[str] | None = None) -> ExperimentConfig:
    raw = yaml.safe_load(yaml_text) or {}
    return ExperimentConfig.model_validate(apply_overrides(raw, overrides or []))


def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig:
    return parse_config(Path(path).read_text(), overrides)


def dump_config(config: ExperimentConfig) -> str:
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
