"""MLflow pyfunc wrapper: raw GFS hours -> WRF 3 km fields, so the registered model is usable on its own.

    model = mlflow.pyfunc.load_model("models:/jadnet-downscaler/1")
    wrf = model.predict({"gfs": gfs, "time": time})   # gfs (B, k, 17, 13, 4), time (B, 2) -> (B, 70, 35, 4)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlflow.pyfunc
import numpy as np


class JADNetDownscaler(mlflow.pyfunc.PythonModel):
    """Input dict:
    - "gfs":  float32 (B, k, 17, 13, 4) raw GFS [RH, T, U, V] at the configured `data.context_offsets`
              (oldest first, same layout as X in train.npz)
    - "time": float32 (B, 2) [day_of_year, hour_utc] of the target hour t
    Output: float32 (B, 70, 35, 4) WRF-like [RH, T, U, V] (same layout as Y in train.npz).
    """

    def load_context(self, context: mlflow.pyfunc.PythonModelContext) -> None:
        import torch

        from jadnet import VARIABLES
        from jadnet.config import ExperimentConfig
        from jadnet.data.io import load_static
        from jadnet.data.preprocessing import Normalizer, static_channels
        from jadnet.evaluation.predict import ResidualDecoder
        from jadnet.models.jadnet import build_model
        from jadnet.reproducibility import resolve_device
        from jadnet.training.checkpoint import load_checkpoint

        self.device = resolve_device("auto")
        state = load_checkpoint(Path(context.artifacts["checkpoint"]), map_location=self.device)
        self.cfg = ExperimentConfig.model_validate(state["config"])
        static_path = Path(context.artifacts["static"])
        self.static = load_static(static_path.parent, self.cfg.data.model_copy(update={"static_file": static_path.name}))
        self.normalizer = Normalizer.from_dict(state["normalizer"])
        self.model = build_model(state["in_channels"], len(VARIABLES), self.cfg.model, state.get("coarse_channels", 0))
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.decoder = ResidualDecoder(self.normalizer, self.device, self.cfg.inference.clip_rh)
        static_ch = (
            static_channels(self.static.dem, self.static.wrf_lats, self.static.wrf_lons, self.normalizer.dem_mean, self.normalizer.dem_std)
            if self.cfg.data.use_static
            else np.zeros((0, *self.static.dem.shape), dtype=np.float32)
        )
        self.static_tensor = torch.from_numpy(static_ch).to(self.device)

    def predict(self, context: Any, model_input: dict[str, np.ndarray], params: dict[str, Any] | None = None) -> np.ndarray:
        import torch

        from jadnet.data.preprocessing import regrid_bilinear, to_channels_first

        gfs = np.asarray(model_input["gfs"], dtype=np.float32)
        time = np.asarray(model_input["time"], dtype=np.float32)
        offsets = self.cfg.data.context_offsets
        if gfs.ndim != 5 or gfs.shape[1] != len(offsets):
            raise ValueError(f"'gfs' must be (B, {len(offsets)}, 17, 13, 4) for context_offsets={offsets}")
        batch, k = gfs.shape[:2]
        flat = gfs.reshape(batch * k, *gfs.shape[2:])
        st = self.static
        base = regrid_bilinear(flat, st.gfs_lats, st.gfs_lons, st.wrf_lats, st.wrf_lons)  # (B*k, 4, H, W)
        height, width = base.shape[-2:]
        inputs = torch.from_numpy(self.normalizer.normalize_input(base).reshape(batch, k * 4, height, width)).to(self.device)
        x = torch.cat([inputs, self.static_tensor.expand(batch, -1, -1, -1)], dim=1)
        coarse = None
        if self.cfg.data.use_coarse_gfs:
            coarse_np = self.normalizer.normalize_coarse(to_channels_first(flat))
            coarse = torch.from_numpy(coarse_np.reshape(batch, k * 4, *coarse_np.shape[-2:])).to(self.device)
        base_t = torch.from_numpy(base.reshape(batch, k, 4, height, width)[:, offsets.index(0)]).to(self.device)
        with torch.no_grad():
            output = self.model(x, torch.from_numpy(time).to(self.device), coarse)
            prediction = self.decoder(output, base_t)
        return prediction.permute(0, 2, 3, 1).cpu().numpy()
