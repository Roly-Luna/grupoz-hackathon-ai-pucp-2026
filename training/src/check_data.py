from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

import numpy as np

from src.console import CLIError, configure_logging, run_cli
from src.data.preprocessing import parse_times
from src.data.store import describe_file, reference_data_problems, sha256_file, time_summary, validate_raw_layout
from src.paths import ENV_DATA_DIR, OPTIONAL_RAW_FILES, RAW_FILES, REPO_DATA_DIR, WorkPaths, work_paths

LOG = logging.getLogger("check_data")


def candidate_dirs(
    data_dir: str | None,
    paths: WorkPaths,
) -> list[Path]:
    """Folders searched for the raw files, in priority order.

    Args:
        data_dir: ``--data-dir`` argument (may be None).
        paths: Work-directory layout.

    Returns:
        Existing candidate folders (duplicates removed).
    """
    raw = [data_dir, os.environ.get(ENV_DATA_DIR), REPO_DATA_DIR, paths.data]
    out: list[Path] = []
    for item in raw:
        if not item:
            continue
        folder = Path(item).expanduser().resolve()
        if folder.is_dir() and folder not in out:
            out.append(folder)
    return out


def find_source(
    data_dir: str | None,
    paths: WorkPaths,
) -> Path:
    """First folder that holds every required raw file.

    Args:
        data_dir: ``--data-dir`` argument (may be None).
        paths: Work-directory layout.

    Returns:
        The folder.

    Raises:
        CLIError: If no folder has all the files.
    """
    searched = candidate_dirs(data_dir, paths)
    for folder in searched:
        if all((folder / name).is_file() for name in RAW_FILES):
            return folder
    listing = "\n".join(f"  - {folder}" for folder in searched) or "  (none of the candidate folders exists)"
    raise CLIError(
        f"Could not find {', '.join(RAW_FILES)} together. Searched:\n{listing}\n"
        f"Download them from the Kaggle competition and put them in {paths.data} (Drive) or {REPO_DATA_DIR}, "
        "or pass --data-dir. See training/data/README.md."
    )


def copy_if_needed(
    source: Path,
    target: Path,
) -> str:
    """Copy a file unless an identical copy (same size and SHA-256) already exists.

    Args:
        source: Source file.
        target: Destination file.

    Returns:
        ``same file``, ``already copied`` or ``copied``.
    """
    if source.resolve() == target.resolve():
        return "same file"
    if (
        target.is_file()
        and target.stat().st_size == source.stat().st_size
        and sha256_file(target) == sha256_file(source)
    ):
        return "already copied"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    shutil.copyfile(source, tmp)
    tmp.replace(target)
    return "copied"


def check_times(
    path: Path,
) -> dict[str, object]:
    """Load only the ``times`` array of a series and summarize it.

    Args:
        path: ``train.npz`` or ``test.npz``.

    Returns:
        The time summary.

    Raises:
        CLIError: If the times are not increasing or repeat.
    """
    with np.load(path) as arr:
        times = arr["times"].astype(str)
    parse_times(times)  # raises on a malformed stamp
    summary = time_summary(times)
    if not summary["monotonic"] or summary["duplicates"]:
        raise CLIError(f"{path}: times are not strictly increasing ({summary['duplicates']} duplicates)")
    return summary


def main(
    argv: list[str] | None = None,
) -> int:
    """CLI entry point.

    Args:
        argv: Arguments (None = ``sys.argv[1:]``).

    Returns:
        Exit code.

    Raises:
        CLIError: If the data cannot be found or is malformed.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src.check_data", description="Find and check the raw competition files (train.npz, test.npz, static.npz)."
    )
    parser.add_argument("--data-dir", help="Folder with train.npz, test.npz, static.npz (default: search $ANDES_DATA_DIR, training/data and <work>/data)")
    parser.add_argument("--work", help="Work directory (default: $ANDES_WORK_DIR or /content/drive/MyDrive/andes3km)")
    parser.add_argument(
        "--allow-other-data",
        "--allow-other-sizes",
        dest="allow_other_data",
        action="store_true",
        help="Accept files that differ from the competition files (other checksums or numbers of hours)",
    )
    args = parser.parse_args(argv)
    configure_logging()
    paths = work_paths(args.work)
    source = find_source(args.data_dir, paths)
    LOG.info("Raw data found in %s", source)

    problems: list[str] = []
    entries = {}
    for name in RAW_FILES:
        entry = entries[name] = describe_file(source / name, source)
        problems += validate_raw_layout(name, entry["arrays"], strict_rows=not args.allow_other_data)
        shapes = ", ".join(f"{k} {tuple(v['shape'])} {v['dtype']}" for k, v in entry["arrays"].items())
        LOG.info("%-12s %8.1f MB | %s", name, entry["size_bytes"] / 1e6, shapes)
    if problems:
        raise CLIError("The raw files do not have the competition format:\n  " + "\n  ".join(problems))
    for name in ("train.npz", "test.npz"):
        summary = check_times(source / name)
        LOG.info(
            "%-12s %s -> %s | %d hours, %d days, %d missing hours in %d gaps",
            name,
            summary["first"],
            summary["last"],
            summary["n_rows"],
            summary["n_days"],
            summary["missing_hours"],
            len(summary["gaps"]),
        )

    for name in OPTIONAL_RAW_FILES:
        if (source / name).is_file():
            entries[name] = {"sha256": sha256_file(source / name)}
    mismatches = reference_data_problems(entries)
    if mismatches and not args.allow_other_data:
        raise CLIError(
            "These files are not the competition files the models are trained on:\n  "
            + "\n  ".join(mismatches)
            + "\nDownload them again from Kaggle (see training/data/README.md), or pass --allow-other-data."
        )
    if mismatches:
        LOG.warning("Other data (--allow-other-data): %s", "; ".join(mismatches))
    else:
        LOG.info("Checksums: %s equal the competition files", ", ".join(entries))
    for name in (*RAW_FILES, *OPTIONAL_RAW_FILES):
        if not (source / name).is_file():
            LOG.warning(
                "%-24s not found: put it next to train.npz (src.blend needs it to check the submission ids)", name
            )
            continue
        status = copy_if_needed(source / name, paths.raw(name))
        LOG.info("%-24s %s -> %s", name, status, paths.raw(name))
    LOG.info("OK: raw data validated in %s. Next: python -m src.process --work %s", paths.data, paths.root)
    return 0


if __name__ == "__main__":
    run_cli(main)
