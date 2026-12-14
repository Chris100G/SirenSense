#!/usr/bin/env python3
"""Evaluate a trained Keras SirenSense model on held-out UrbanSound8K fold 10."""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

if __package__:
    from .runtime import configure_tensorflow_dll_search_path
else:
    from runtime import configure_tensorflow_dll_search_path

configure_tensorflow_dll_search_path()

import numpy as np
import tensorflow as tf

if __package__:
    from .train import SEED, binary_metrics, extract_examples, read_metadata, select_siren_threshold
else:
    from train import SEED, binary_metrics, extract_examples, read_metadata, select_siren_threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trained Keras .h5 model")
    parser.add_argument("--dataset", type=Path, required=True, help="Extracted UrbanSound8K root")
    parser.add_argument("--output", type=Path, default=Path("results/evaluation_fold10.json"))
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model does not exist: {args.model}")

    rows = read_metadata(args.dataset)
    val_x, val_y = extract_examples(args.dataset, rows, {9}, "validation")
    test_x, test_y = extract_examples(args.dataset, rows, {10}, "test")
    model = tf.keras.models.load_model(args.model, compile=False)
    val_probabilities = model.predict(val_x, verbose=0)
    threshold = select_siren_threshold(val_y, val_probabilities[:, 1])
    probabilities = model.predict(test_x, verbose=0)
    predictions = (probabilities[:, 1] >= threshold).astype(np.int32)
    report = binary_metrics(test_y, predictions)
    report["threshold_selected_on_validation_fold_9"] = threshold
    test_rows = [row for row in rows if int(row["fold"]) == 10]
    random.Random(SEED).shuffle(test_rows)
    report["false_positive_files"] = [
        test_rows[index]["slice_file_name"] for index in report["false_positive_indices"]
    ]
    report["false_negative_files"] = [
        test_rows[index]["slice_file_name"] for index in report["false_negative_indices"]
    ]
    warmup_count = min(3, len(test_x))
    model.predict(test_x[:warmup_count], verbose=0)
    sample_count = min(100, len(test_x))
    started = time.perf_counter()
    model.predict(test_x[:sample_count], verbose=0)
    report["latency_ms"] = float((time.perf_counter() - started) * 1000 / sample_count)
    report["latency_environment"] = "Keras inference on the evaluation host."
    report["evaluation_split"] = "UrbanSound8K fold 10 (held-out test)"
    report["model"] = str(args.model)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
