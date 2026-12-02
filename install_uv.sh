#!/usr/bin/env bash
set -Eeuo pipefail

# Install/sync this uv project on macOS or Windows (Git Bash).
# Run from any directory: bash install_uv.sh

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

case "$(uname -s)" in
    Darwin*) PLATFORM="macos" ;;
    MINGW*|MSYS*|CYGWIN*) PLATFORM="windows" ;;
    *)
        echo "Error: this installer supports macOS and Windows via Git Bash only."
        exit 1
        ;;
esac

for file in pyproject.toml uv.lock; do
    if [[ ! -f "$SCRIPT_DIR/$file" ]]; then
        echo "Error: $file not found in $SCRIPT_DIR"
        exit 1
    fi
done

if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl is required. Install it and run this script again."
    exit 1
fi

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v uv >/dev/null 2>&1; then
    echo "==> Installing uv"
    if [[ "$PLATFORM" == "macos" ]]; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    else
        if ! command -v powershell.exe >/dev/null 2>&1; then
            echo "Error: powershell.exe was not found. Run this script from Git Bash on Windows."
            exit 1
        fi
        powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    fi
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    hash -r
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv was installed but is not available in PATH. Restart Git Bash/Terminal and retry."
    exit 1
fi

echo "==> uv: $(uv --version)"

# Create the project directories used by local development and remote training.
# The Modal code lives in modal_app/ to avoid shadowing the installed `modal` SDK.
echo "==> Preparing project directories"
mkdir -p notebooks modal_app docker checkpoints tests

# Modal is needed for remote GPU execution; ipykernel is needed by the notebook.
missing_dependencies=()
for package in modal ipykernel; do
    if ! grep -Eq "^[[:space:]]*\"${package}([<=>!~\[]|\"[[:space:]]*,?)" pyproject.toml; then
        missing_dependencies+=("$package")
    fi
done

if (( ${#missing_dependencies[@]} > 0 )); then
    echo "==> Adding project dependencies: ${missing_dependencies[*]}"
    uv add "${missing_dependencies[@]}"
fi

# Respect requires-python and the repository's .python-version; do not hardcode
# a Python version or rewrite an existing lockfile during sync.
echo "==> Syncing .venv from pyproject.toml and uv.lock"
uv sync --locked

# Merge the interpreter and import paths into existing VS Code settings,
# preserving unrelated settings. Paths are generated for the current OS.
echo "==> Configuring VS Code"
uv run --no-sync python - <<'PY'
import json
from pathlib import Path
import sys

root = Path.cwd().resolve()
venv_python = Path(sys.prefix) / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
settings_dir = root / ".vscode"
settings_file = settings_dir / "settings.json"
settings_dir.mkdir(exist_ok=True)

if settings_file.exists():
    try:
        settings = json.loads(settings_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Error: {settings_file} is not valid JSON: {exc}")
else:
    settings = {}

settings["python.defaultInterpreterPath"] = str(venv_python)
settings["python.terminal.activateEnvironment"] = True
analysis = settings.setdefault("python.analysis", {})
if not isinstance(analysis, dict):
    raise SystemExit('Error: "python.analysis" in .vscode/settings.json must be an object.')

extra_paths = [root, root / "app", root / "frontend", root / "modal_app"]
settings["jupyter.notebookFileRoot"] = "${workspaceFolder}"
analysis["extraPaths"] = [str(path) for path in extra_paths if path.is_dir()]
settings_file.write_text(json.dumps(settings, indent=4) + "\n", encoding="utf-8")
print(f"Python interpreter: {venv_python}")
print(f"VS Code settings:   {settings_file}")
PY

echo "==> Verifying Modal installation"
uv run --locked python -c "import modal; print('Modal SDK import: OK')"
uv run --locked modal --help >/dev/null

echo
echo "Installation complete."
echo "Activate the environment:"
if [[ "$PLATFORM" == "windows" ]]; then
    echo "  source .venv/Scripts/activate"
else
    echo "  source .venv/bin/activate"
fi
echo
echo "Authenticate with Modal (one-time interactive setup):"
echo "  uv run modal setup"
echo
echo "You can also run project commands without activating .venv, e.g.:"
echo "  uv run python main.py"
echo "  uv run modal --help"
echo "  uv run jupyter lab notebooks/"
