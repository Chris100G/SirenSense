#!/usr/bin/env python3
"""Convert trained Keras exports to validated TensorFlow.js browser models."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


ARCHITECTURES = {
    "baseline_cnn": "Baseline CNN (two convolution blocks)",
    "compact_cnn": "Compact CNN (4/8 channels)",
    "ds_cnn": "DS-CNN (depthwise-separable convolutions)",
}


def verify_tfjs_export(output: Path) -> int:
    model_json = output / "model.json"
    if not model_json.is_file():
        raise FileNotFoundError(f"TensorFlow.js converter did not create {model_json}")
    with model_json.open(encoding="utf-8") as file:
        specification = json.load(file)
    if not specification.get("modelTopology") or not specification.get("weightsManifest"):
        raise ValueError("Exported model.json is missing model topology or weight manifest.")
    total_size = model_json.stat().st_size
    for group in specification["weightsManifest"]:
        for shard in group.get("paths", []):
            shard_path = output / shard
            if not shard_path.is_file():
                raise FileNotFoundError(f"TensorFlow.js weight shard is missing: {shard_path}")
            total_size += shard_path.stat().st_size
    return total_size


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    exports = root / "model" / "exports"
    sources = []
    for architecture, architecture_name in ARCHITECTURES.items():
        output = exports / architecture
        keras_path = output / f"sirensense_{architecture}.h5"
        metrics_path = output / "metrics.json"
        if keras_path.is_file():
            if not metrics_path.is_file():
                raise FileNotFoundError(f"Fold-10 metrics are missing: {metrics_path}")
            sources.append((architecture, architecture_name, output, keras_path, metrics_path))
    if not sources:
        print("No trained Keras model sources found; browser models remain unavailable.")
        return

    converter = shutil.which("tensorflowjs_converter")
    if converter is None:
        raise RuntimeError("tensorflowjs_converter is required; install training/requirements-tfjs.txt.")

    registry_path = root / "model" / "registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(registry.get("models"), list):
        raise ValueError(f"Existing model registry is invalid: {registry_path}")
    records = []
    for architecture, architecture_name, output, keras_path, metrics_path in sources:
        command = [
            converter, "--input_format=keras", "--output_format=tfjs_layers_model",
            "--quantize_uint8", "--weight_shard_size_bytes=4194304",
            str(keras_path), str(output),
        ]
        print(f"Exporting {architecture}:", " ".join(command))
        subprocess.run(command, check=True, cwd=root)
        model_size_bytes = verify_tfjs_export(output)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        decision_threshold = metrics.get("threshold_selected_on_validation_fold_9")
        if (
            isinstance(decision_threshold, bool)
            or not isinstance(decision_threshold, (int, float))
            or not 0.0 <= decision_threshold <= 1.0
        ):
            raise ValueError(f"Validation-selected decision threshold is missing or invalid: {metrics_path}")
        records.append({
            "id": architecture.replace("_", "-") + "-tfjs",
            "name": architecture_name + " — TensorFlow.js",
            "architecture": architecture_name,
            "runtime": "tfjs_layers",
            "url": "./" + output.relative_to(root).as_posix() + "/model.json",
            "validated": True,
            "input_shape": [64, 64, 1],
            "sample_rate": 16_000,
            "window_duration_seconds": 1,
            "feature_format": "log_mel_64x64_per_window_standardized",
            "class_labels": ["not_siren", "siren"],
            "decision_threshold": float(decision_threshold),
            "quantization": "uint8 weight quantization; float32 browser activations",
            "model_size_bytes": model_size_bytes,
            "metrics": metrics,
            "memory_description": "Browser heap and peak activation memory not measured; see exported model size only.",
            "training_version": "UrbanSound8K fold 1-8 train, fold 9 validation, fold 10 held-out test",
        })

    registry["models"] = [
        item for item in registry["models"]
        if item.get("id") not in {record["id"] for record in records}
    ] + records
    registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
    print(f"Registered {len(records)} validated TensorFlow.js model(s) in {registry_path}.")


if __name__ == "__main__":
    main()
