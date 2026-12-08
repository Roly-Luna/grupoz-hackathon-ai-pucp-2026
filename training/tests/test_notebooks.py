from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

import pytest

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = ("eda.ipynb", "processing.ipynb")


def load_cells(
    name: str,
) -> list[dict]:
    """Cells of one notebook, read as plain JSON (nbformat v4).

    Args:
        name: Notebook file name.

    Returns:
        The list of cells.
    """
    notebook = json.loads((NOTEBOOKS_DIR / name).read_text())
    assert notebook["nbformat"] == 4
    return notebook["cells"]


def source(
    cell: dict,
) -> str:
    """Source text of a cell.

    Args:
        cell: A notebook cell.

    Returns:
        The source as one string.
    """
    text = cell["source"]
    return text if isinstance(text, str) else "".join(text)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_parameters_and_setup(
    name: str,
) -> None:
    """The first code cell is the papermill parameters cell; setup and src.check_data follow.

    Args:
        name: Notebook file name.
    """
    code = [c for c in load_cells(name) if c["cell_type"] == "code"]
    assert "parameters" in code[0].get("metadata", {}).get("tags", [])
    assert 'REPO_URL = "https://github.com/<user>/<repo>.git"' in source(code[0])
    assert "drive.mount" in source(code[1]) and "sparse-checkout set training" in source(code[1])
    assert "pip install -q -r requirements.txt" in source(code[1])
    assert "python -m src.check_data" in source(code[2])


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_code_parses_and_is_portable(
    name: str,
) -> None:
    """Every code cell is valid Python, without Modal, IPython magics or paths of a developer machine.

    Args:
        name: Notebook file name.
    """
    for cell in load_cells(name):
        if cell["cell_type"] != "code":
            continue
        text = source(cell)
        ast.parse(text)
        assert "modal" not in text.lower().replace("modality", "")
        assert "/Users/" not in text and "\\Users\\" not in text
        assert not any(line.lstrip().startswith(("!", "%")) for line in text.splitlines())


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_src_imports_exist(
    name: str,
) -> None:
    """Every ``from src... import name`` of the notebook resolves in the training package.

    Args:
        name: Notebook file name.
    """
    for cell in load_cells(name):
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse(source(cell))):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "src":
                module = importlib.import_module(node.module)
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{name}: {node.module}.{alias.name} does not exist"


def test_processing_writes_processed() -> None:
    """processing.ipynb runs the feature-store CLI and reads its outputs back."""
    text = "\n".join(source(c) for c in load_cells("processing.ipynb") if c["cell_type"] == "code")
    assert 'sh("python -m src.process")' in text
    for name in ("WORK.manifest", "WORK.standardization", "WORK.features", "WORK.splits", "WORK.time_index", "WORK.arrays"):
        assert name in text
