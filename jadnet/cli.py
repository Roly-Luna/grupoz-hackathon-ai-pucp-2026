"""Command line interface.

    uv run python -m jadnet.cli validate --config configs/jadnet.yaml --set training.epochs=1
    uv run python -m jadnet.cli train    --config configs/jadnet.yaml --set training.epochs=1
    uv run python -m jadnet.cli predict  --checkpoint artifacts/runs/<run>/checkpoints/best.pt
    uv run python -m jadnet.cli ensemble --runs artifacts/runs/<run_a> artifacts/runs/<run_b> --output ens.csv
    uv run python -m jadnet.cli eofmlp   [--full-data]
    uv run python -m jadnet.cli export   --tracking-uri sqlite:////tmp/jadnet-artifacts/mlflow.db --runs v2_ --output reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

from jadnet.config import RuntimeSettings, dump_config, load_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="jadnet")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "train"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--config", type=Path, default=Path("configs/jadnet.yaml"))
        cmd.add_argument("--set", dest="overrides", nargs="*", default=[], help="section.key=value overrides")
    predict = sub.add_parser("predict")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--output", type=Path, default=None)
    ensemble = sub.add_parser("ensemble", help="average the predictions.npz of several run directories")
    ensemble.add_argument("--runs", type=Path, nargs="+", required=True)
    ensemble.add_argument("--output", type=Path, default=None)
    export = sub.add_parser("export", help="export MLflow runs (metrics, plots, artifacts, submission) to a folder")
    export.add_argument("--tracking-uri", default=None)
    export.add_argument("--experiment", default="jadnet-cordillera-blanca")
    export.add_argument("--runs", nargs="*", default=[], help="run-name prefixes (default: all runs)")
    export.add_argument("--output", type=Path, default=Path("reports"))
    eofmlp = sub.add_parser("eofmlp", help="train the CPU EOF-MLP model (blends well with JADNet via `ensemble`)")
    eofmlp.add_argument("--full-data", action="store_true", help="train on all of train.npz (no validation)")
    eofmlp.add_argument("--val-days", type=int, default=14)
    eofmlp.add_argument("--embargo-hours", type=int, default=24)
    args = parser.parse_args()

    settings = RuntimeSettings()
    if args.command == "eofmlp":
        from jadnet.eofmlp import EofMlpConfig, run_eof_mlp

        run_eof_mlp(EofMlpConfig(full_data=args.full_data, val_days=args.val_days, embargo_hours=args.embargo_hours), settings)
        return
    if args.command == "export":
        from jadnet.export import export_runs

        export_runs(args.tracking_uri or settings.tracking_uri, args.experiment, args.runs, args.output)
        return
    if args.command == "ensemble":
        from jadnet.pipeline import run_ensemble

        run_ensemble(args.runs, settings, args.output)
        return
    if args.command == "predict":
        from jadnet.pipeline import run_inference

        run_inference(args.checkpoint, settings, args.output)
        return

    cfg = load_config(args.config, args.overrides)
    if args.command == "validate":
        settings.require_data_files(cfg.data)
        print(dump_config(cfg))
        print(f"OK · data_dir={settings.data_dir} · tracking_uri={settings.tracking_uri}")
        return

    from jadnet.pipeline import run_training

    run_training(cfg, settings, config_source=str(args.config))


if __name__ == "__main__":
    main()
