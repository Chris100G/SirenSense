#!/usr/bin/env python3
"""Train and export a compact binary siren classifier for SirenSense.

Install training/requirements.txt, then provide an extracted UrbanSound8K
directory containing metadata/UrbanSound8K.csv and audio/foldN/*.wav.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__:
    from .runtime import configure_tensorflow_dll_search_path
else:
    from runtime import configure_tensorflow_dll_search_path

configure_tensorflow_dll_search_path()

import librosa
import numpy as np
import tensorflow as tf

SAMPLE_RATE = 16_000
WINDOW = SAMPLE_RATE
HOP = 250
FFT_SIZE = 512
MELS = 64
FRAMES = 64
SEED = 42


def hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_bins() -> list[int]:
    low, high = hz_to_mel(40.0), hz_to_mel(SAMPLE_RATE / 2)
    return [
        int((FFT_SIZE + 1) * mel_to_hz(low + (high - low) * i / (MELS + 1)) / SAMPLE_RATE)
        for i in range(MELS + 2)
    ]


MEL_FILTER_BINS = mel_bins()


def resample_linear(samples: np.ndarray, input_rate: int) -> np.ndarray:
    """Match the browser's linear-interpolation resampler."""
    samples = np.asarray(samples, dtype=np.float32)
    if input_rate == SAMPLE_RATE:
        return samples
    if input_rate < 1:
        raise ValueError(f"Invalid source sample rate: {input_rate}")
    if not len(samples):
        return samples
    ratio = input_rate / SAMPLE_RATE
    output_length = int(len(samples) / ratio)
    positions = np.arange(output_length, dtype=np.float64) * ratio
    left = positions.astype(np.int64)
    fraction = positions - left
    right = np.minimum(left + 1, len(samples) - 1)
    return (samples[left] * (1.0 - fraction) + samples[right] * fraction).astype(np.float32)


def log_mel(samples: np.ndarray) -> np.ndarray:
    """Keep windowing, FFT bins, log floor, and normalization in sync with app.js."""
    padded = np.zeros(WINDOW, dtype=np.float32)
    clipped = samples[-WINDOW:]
    padded[-len(clipped):] = clipped
    window = np.hanning(FFT_SIZE).astype(np.float32)
    features = np.empty((FRAMES, MELS), dtype=np.float32)
    for frame_index in range(FRAMES):
        start = frame_index * HOP
        frame = np.zeros(FFT_SIZE, dtype=np.float32)
        frame_end = min(start + FFT_SIZE, WINDOW)
        frame[:frame_end - start] = padded[start:frame_end]
        spectrum = np.fft.rfft(frame * window)
        power = (spectrum.real**2 + spectrum.imag**2) / FFT_SIZE
        for band in range(MELS):
            left, center, right = MEL_FILTER_BINS[band:band + 3]
            center = max(center, left + 1)
            right = max(right, center + 1)
            total = 0.0
            for index in range(left, min(center, len(power))):
                total += power[index] * (index - left) / (center - left)
            for index in range(center, min(right, len(power))):
                total += power[index] * (right - index) / (right - center)
            features[frame_index, band] = np.log(max(float(total), 1e-10))
    mean, std = float(features.mean()), float(features.std())
    return ((features - mean) / (std if std else 1.0))[..., np.newaxis]


def read_metadata(dataset: Path) -> list[dict[str, str]]:
    metadata = dataset / "metadata" / "UrbanSound8K.csv"
    if not metadata.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {metadata}")
    with metadata.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or not {"fold", "classID", "slice_file_name"}.issubset(rows[0]):
        raise ValueError(f"Unexpected UrbanSound8K metadata format: {metadata}")
    return rows


def extract_examples(dataset: Path, rows: list[dict[str, str]], folds: set[int], name: str):
    features, labels = [], []
    selected = [row for row in rows if int(row["fold"]) in folds]
    random.Random(SEED).shuffle(selected)
    for index, row in enumerate(selected, start=1):
        path = dataset / "audio" / f"fold{row['fold']}" / row["slice_file_name"]
        if not path.is_file():
            raise FileNotFoundError(f"Audio file listed in metadata is missing: {path}")
        audio, input_rate = librosa.load(path, sr=None, mono=True)
        audio = resample_linear(audio, input_rate)
        if len(audio) > WINDOW:
            if name == "train":
                # One deterministic random crop per recording keeps memory modest.
                randomizer = random.Random(f"{SEED}:{row['slice_file_name']}")
                start = randomizer.randrange(len(audio) - WINDOW + 1)
            else:
                start = (len(audio) - WINDOW) // 2
            audio = audio[start:start + WINDOW]
        if len(audio) < WINDOW:
            audio = np.pad(audio, (0, WINDOW - len(audio)))
        features.append(log_mel(audio))
        labels.append(1 if int(row["classID"]) == 8 else 0)
        if index % 500 == 0:
            print(f"{name}: processed {index}/{len(selected)} clips")
    if not features:
        raise ValueError(f"No recordings found for {name} folds {sorted(folds)}")
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int32)
    print(f"{name}: {len(y)} clips; siren={int(y.sum())}, other={int((y == 0).sum())}")
    return x, y


def build_model(architecture: str = "baseline_cnn") -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(FRAMES, MELS, 1), name="log_mel")
    if architecture == "baseline_cnn":
        x = tf.keras.layers.Conv2D(8, 3, padding="same", use_bias=False)(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        x = tf.keras.layers.Conv2D(16, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        dense_units = 16
        model_name = "sirensense_baseline_cnn"
    elif architecture == "compact_cnn":
        x = tf.keras.layers.Conv2D(4, 3, strides=2, padding="same", use_bias=False)(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv2D(8, 3, strides=2, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        dense_units = 8
        model_name = "sirensense_compact_cnn"
    elif architecture == "ds_cnn":
        x = tf.keras.layers.SeparableConv2D(8, 3, padding="same", use_bias=False)(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        x = tf.keras.layers.SeparableConv2D(12, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D(2)(x)
        dense_units = 12
        model_name = "sirensense_ds_cnn"
    else:
        raise ValueError(f"Unknown architecture: {architecture}")
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu")(x)
    outputs = tf.keras.layers.Dense(2, activation="softmax", name="probabilities")(x)
    return tf.keras.Model(inputs, outputs, name=model_name)


def siren_recall(y_true, y_pred):
    labels = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
    predictions = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    true_siren = tf.equal(labels, 1)
    predicted_siren = tf.equal(predictions, 1)
    true_positives = tf.reduce_sum(tf.cast(tf.logical_and(true_siren, predicted_siren), tf.float32))
    actual_positives = tf.reduce_sum(tf.cast(true_siren, tf.float32))
    return tf.math.divide_no_nan(true_positives, actual_positives)


def binary_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    tn = int(np.sum((labels == 0) & (predictions == 0)))
    fp = int(np.sum((labels == 0) & (predictions == 1)))
    fn = int(np.sum((labels == 1) & (predictions == 0)))
    tp = int(np.sum((labels == 1) & (predictions == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    negative_precision = tn / (tn + fn) if tn + fn else 0.0
    negative_recall = tn / (tn + fp) if tn + fp else 0.0
    negative_f1 = (
        2 * negative_precision * negative_recall / (negative_precision + negative_recall)
        if negative_precision + negative_recall else 0.0
    )
    return {
        "accuracy": float((tp + tn) / max(1, len(labels))),
        "siren_precision": float(precision),
        "siren_recall": float(recall),
        "siren_f1": float(f1),
        "macro_f1": float((f1 + negative_f1) / 2),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "classification_report": {
            "not_siren": {"precision": negative_precision, "recall": negative_recall, "f1": negative_f1, "support": tn + fp},
            "siren": {"precision": precision, "recall": recall, "f1": f1, "support": fn + tp},
        },
        "false_positive_indices": np.flatnonzero((labels == 0) & (predictions == 1)).astype(int).tolist(),
        "false_negative_indices": np.flatnonzero((labels == 1) & (predictions == 0)).astype(int).tolist(),
    }


def select_siren_threshold(labels: np.ndarray, siren_scores: np.ndarray) -> float:
    if len(labels) != len(siren_scores) or not len(labels):
        raise ValueError("Threshold selection requires matching, non-empty validation labels and scores.")
    if not np.any(labels == 0) or not np.any(labels == 1):
        raise ValueError("Validation folds must contain both siren and non-siren examples.")
    best_threshold = 0.5
    best_f1 = -1.0
    for threshold in np.linspace(0.05, 0.95, 91):
        predictions = (siren_scores >= threshold).astype(np.int32)
        candidate_f1 = binary_metrics(labels, predictions)["siren_f1"]
        if candidate_f1 > best_f1:
            best_f1 = candidate_f1
            best_threshold = float(threshold)
    return best_threshold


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Extracted UrbanSound8K root")
    parser.add_argument(
        "--architecture", choices=("baseline_cnn", "compact_cnn", "ds_cnn", "all"),
        default="baseline_cnn", help="CNN architecture to train",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="TensorFlow.js output folder (defaults to model/exports/<architecture>)",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--skip-tfjs", action="store_true",
        help="Save Keras models and metrics without TensorFlow.js conversion",
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    architectures = ("baseline_cnn", "compact_cnn", "ds_cnn") if args.architecture == "all" else (args.architecture,)
    if args.output is not None and len(architectures) > 1:
        parser.error("--output can only be used when training one architecture")

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    rows = read_metadata(args.dataset)
    train_x, train_y = extract_examples(args.dataset, rows, set(range(1, 9)), "train")
    val_x, val_y = extract_examples(args.dataset, rows, {9}, "validation")
    test_x, test_y = extract_examples(args.dataset, rows, {10}, "test")

    counts = np.bincount(train_y, minlength=2)
    if np.any(counts == 0):
        raise ValueError("Training folds must contain both siren and non-siren examples.")
    class_weight = {label: len(train_y) / (2.0 * int(count)) for label, count in enumerate(counts)}
    project_root = Path(__file__).resolve().parents[1]
    architecture_names = {
        "baseline_cnn": "Baseline CNN (two convolution blocks)",
        "compact_cnn": "Compact CNN (4/8 channels)",
        "ds_cnn": "DS-CNN (depthwise-separable convolutions)",
    }
    converter = shutil.which("tensorflowjs_converter")
    if converter is None and not args.skip_tfjs:
        raise RuntimeError(
            "tensorflowjs_converter was not found. Install training/requirements-tfjs.txt "
            "in a supported Linux or macOS environment, or use --skip-tfjs to save "
            "Keras models and metrics for later conversion."
        )

    for architecture in architectures:
        print(f"Training {architecture} with the shared fold features.")
        model = build_model(architecture)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                     tf.keras.metrics.MeanMetricWrapper(siren_recall, name="siren_recall")],
        )
        model.fit(
            train_x, train_y, validation_data=(val_x, val_y),
            epochs=args.epochs, batch_size=args.batch_size, class_weight=class_weight,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)],
            verbose=2,
        )
        print("Held-out fold 10 loss/accuracy at argmax:", model.evaluate(test_x, test_y, verbose=2))
        validation_probabilities = model.predict(val_x, batch_size=args.batch_size, verbose=0)
        decision_threshold = select_siren_threshold(val_y, validation_probabilities[:, 1])
        print(f"Decision threshold selected on validation fold 9: {decision_threshold:.2f}")
        test_probabilities = model.predict(test_x, batch_size=args.batch_size, verbose=0)
        test_predictions = (test_probabilities[:, 1] >= decision_threshold).astype(np.int32)
        test_metrics = binary_metrics(test_y, test_predictions)
        test_metrics["threshold_selected_on_validation_fold_9"] = decision_threshold
        test_rows = [row for row in rows if int(row["fold"]) == 10]
        random.Random(SEED).shuffle(test_rows)
        test_metrics["false_positive_files"] = [
            test_rows[index]["slice_file_name"] for index in test_metrics["false_positive_indices"]
        ]
        test_metrics["false_negative_files"] = [
            test_rows[index]["slice_file_name"] for index in test_metrics["false_negative_indices"]
        ]
        warmup_count = min(3, len(test_x))
        model.predict(test_x[:warmup_count], verbose=0)
        latency_count = min(100, len(test_x))
        started = time.perf_counter()
        model.predict(test_x[:latency_count], verbose=0)
        test_metrics["latency_ms"] = float((time.perf_counter() - started) * 1000 / latency_count)
        test_metrics["latency_environment"] = "Keras inference on the training host; browser latency varies by device."
        test_metrics["evaluation_split"] = "UrbanSound8K fold 10 (held-out test)"
        print("Held-out fold 10 report:", json.dumps(test_metrics, indent=2))

        output = (args.output or project_root / "model" / "exports" / architecture).resolve()
        try:
            model_url = "./" + output.relative_to(project_root).as_posix() + "/model.json"
        except ValueError as error:
            raise ValueError("Choose --output inside the SirenSense repository so model paths work on GitHub Pages.") from error
        output.mkdir(parents=True, exist_ok=True)
        keras_path = output / f"sirensense_{architecture}.h5"
        model.save(keras_path, include_optimizer=False)
        (output / "metrics.json").write_text(json.dumps(test_metrics, indent=2) + "\n", encoding="utf-8")
        if args.skip_tfjs:
            print(f"Saved trained Keras model and fold-10 metrics for later conversion: {output}")
        else:
            command = [
                converter, "--input_format=keras", "--output_format=tfjs_layers_model",
                "--quantize_uint8", "--weight_shard_size_bytes=4194304",
                str(keras_path), str(output),
            ]
            print("Exporting quantized TensorFlow.js model:", " ".join(command))
            subprocess.run(command, check=True)
            model_size_bytes = verify_tfjs_export(output)
            registry_id = architecture.replace("_", "-") + "-tfjs"
            registry = {
                "schema_version": 1,
                "models": [{
                    "id": registry_id,
                    "name": architecture_names[architecture] + " — TensorFlow.js",
                    "architecture": architecture_names[architecture],
                    "runtime": "tfjs_layers",
                    "url": model_url,
                    "validated": True,
                    "input_shape": [64, 64, 1],
                    "sample_rate": SAMPLE_RATE,
                    "window_duration_seconds": 1,
                    "feature_format": "log_mel_64x64_per_window_standardized",
                    "class_labels": ["not_siren", "siren"],
                    "decision_threshold": decision_threshold,
                    "decision_threshold": decision_threshold,
                    "quantization": "uint8 weight quantization; float32 browser activations",
                    "model_size_bytes": model_size_bytes,
                    "metrics": test_metrics,
                    "memory_description": "Browser heap and peak activation memory not measured; see exported model size only.",
                    "training_version": "UrbanSound8K fold 1-8 train, fold 9 validation, fold 10 held-out test"
                }]
            }
            registry_path = project_root / "model" / "registry.json"
            if registry_path.is_file():
                existing_registry = json.loads(registry_path.read_text(encoding="utf-8"))
                if not isinstance(existing_registry.get("models"), list):
                    raise ValueError(f"Existing model registry is invalid: {registry_path}")
                if isinstance(existing_registry.get("catalog"), list):
                    registry["catalog"] = existing_registry["catalog"]
                registry["models"] = [
                    item for item in existing_registry["models"] if item.get("id") != registry_id
                ] + registry["models"]
            registry_path.write_text(json.dumps(registry, indent=2) + "\n", encoding="utf-8")
            print(f"Model exported and artifact/shard structure validated: {output} ({model_size_bytes} bytes).")
        del model
        tf.keras.backend.clear_session()

    print("Check recall and false-positive rates under realistic noise before any safety-related use.")


if __name__ == "__main__":
    main()
