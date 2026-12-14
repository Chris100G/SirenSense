#!/usr/bin/env python3
"""Validate notebook JSON and Python syntax without installing ML dependencies."""
from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINING_FILES = [
    ROOT / "training" / "runtime.py",
    ROOT / "training" / "train.py",
    ROOT / "training" / "evaluate.py",
    ROOT / "training" / "export_tflite.py",
    ROOT / "training" / "export_tfjs_models.py",
]
NOTEBOOK_FILES = [
    ROOT / "notebooks" / "01_train_and_evaluate.ipynb",
    ROOT / "notebooks" / "02_quantization_benchmark.ipynb",
    ROOT / "notebooks" / "03_architecture_and_threshold_optimization.ipynb",
]

for path in TRAINING_FILES:
    ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

for path in NOTEBOOK_FILES:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    if notebook.get("nbformat") != 4 or not isinstance(notebook.get("cells"), list):
        raise ValueError(f"Invalid Jupyter notebook structure: {path}")
    cell_ids = [cell.get("id") for cell in notebook["cells"]]
    if any(not isinstance(cell_id, str) or not cell_id for cell_id in cell_ids):
        raise ValueError(f"Notebook cells need stable IDs: {path}")
    if len(set(cell_ids)) != len(cell_ids):
        raise ValueError(f"Notebook cell IDs must be unique: {path}")
    for cell_number, cell in enumerate(notebook["cells"], start=1):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            compile(source, f"{path.name}:cell-{cell_number}", "exec")

registry = json.loads((ROOT / "model" / "registry.json").read_text(encoding="utf-8"))
catalog = registry.get("catalog")
if not isinstance(catalog, list) or len(catalog) < 6:
    raise ValueError("Expected visible, explicitly unavailable model and quantization targets.")
if any(item.get("available") is not False for item in catalog):
    raise ValueError("Catalog targets must not be presented as available models.")

print(
    f"PASS training artifacts: {len(TRAINING_FILES)} Python files, "
    f"{len(NOTEBOOK_FILES)} notebooks, and {len(catalog)} unavailable targets validated"
)
