#!/usr/bin/env python3
"""Export and validate TFLite Float32, Float16, and full-INT8 variants."""
from __future__ import annotations

import argparse
import json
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
    from .train import extract_examples, read_metadata, select_siren_threshold
else:
    from train import extract_examples, read_metadata, select_siren_threshold


def load_feature(path: Path) -> np.ndarray:
    feature = np.load(path).astype(np.float32)
    if feature.shape == (64, 64, 1):
        feature = feature[np.newaxis, ...]
    if feature.shape != (1, 64, 64, 1):
        raise ValueError(f"{path} has shape {feature.shape}; expected 64x64x1 or 1x64x64x1.")
    return feature


def representative_dataset(directory: Path):
    files = sorted(directory.glob("*.npy"))
    if not files:
        raise ValueError(f"No .npy calibration tensors found in {directory}.")

    def generate():
        for path in files:
            yield [load_feature(path)]
    return generate, files


def prepare_input(detail: dict, feature: np.ndarray) -> np.ndarray:
    dtype = detail["dtype"]
    if np.issubdtype(dtype, np.integer):
        scale, zero_point = detail["quantization"]
        if not scale:
            raise ValueError("Integer input tensor is missing a non-zero quantization scale.")
        limits = np.iinfo(dtype)
        return np.clip(np.rint(feature / scale + zero_point), limits.min, limits.max).astype(dtype)
    return feature.astype(dtype)


def dequantize_output(detail: dict, output: np.ndarray) -> np.ndarray:
    if np.issubdtype(detail["dtype"], np.integer):
        scale, zero_point = detail["quantization"]
        if not scale:
            raise ValueError("Integer output tensor is missing a non-zero quantization scale.")
        return (output.astype(np.float32) - zero_point) * scale
    return output.astype(np.float32)


def run_one(path: Path, feature: np.ndarray) -> tuple[np.ndarray, float, dict]:
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    if list(input_detail["shape"]) != [1, 64, 64, 1]:
        raise ValueError(f"{path.name} input shape is {input_detail['shape']}, expected [1,64,64,1].")
    interpreter.set_tensor(input_detail["index"], prepare_input(input_detail, feature))
    started = time.perf_counter()
    interpreter.invoke()
    latency_ms = (time.perf_counter() - started) * 1000
    output = interpreter.get_tensor(output_detail["index"])
    details = {
        "input_dtype": np.dtype(input_detail["dtype"]).name,
        "output_dtype": np.dtype(output_detail["dtype"]).name,
        "input_scale": float(input_detail["quantization"][0]),
        "input_zero_point": int(input_detail["quantization"][1]),
        "output_scale": float(output_detail["quantization"][0]),
        "output_zero_point": int(output_detail["quantization"][1]),
        "tensor_arena_bytes": None,
    }
    return dequantize_output(output_detail, output).reshape(-1), latency_ms, details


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
        "accuracy": float((tn + tp) / max(1, len(labels))),
        "siren_precision": precision,
        "siren_recall": recall,
        "siren_f1": f1,
        "macro_f1": (negative_f1 + f1) / 2,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "classification_report": {
            "not_siren": {"precision": negative_precision, "recall": negative_recall, "f1": negative_f1, "support": tn + fp},
            "siren": {"precision": precision, "recall": recall, "f1": f1, "support": fn + tp},
        },
        "false_positive_indices": np.flatnonzero((labels == 0) & (predictions == 1)).astype(int).tolist(),
        "false_negative_indices": np.flatnonzero((labels == 1) & (predictions == 0)).astype(int).tolist(),
        "test_samples": int(len(labels)),
    }


def evaluate_file(
    path: Path,
    features: list[np.ndarray],
    labels: np.ndarray,
    decision_threshold: float | None = None,
    evaluation_source: str = "User-supplied held-out feature tensors",
) -> dict:
    predictions = []
    latencies = []
    for feature in features:
        probabilities, latency_ms, _ = run_one(path, feature)
        prediction = (
            int(probabilities[1] >= decision_threshold)
            if decision_threshold is not None
            else int(np.argmax(probabilities))
        )
        predictions.append(prediction)
        latencies.append(latency_ms)
    result = binary_metrics(labels, np.asarray(predictions, dtype=np.int32))
    result["mean_inference_latency_ms"] = float(np.mean(latencies))
    result["evaluation_source"] = evaluation_source
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Trained Keras .h5 model")
    parser.add_argument("--output", type=Path, default=Path("model/tflite"))
    parser.add_argument("--representative", type=Path, help="Directory of representative 64x64 .npy tensors")
    parser.add_argument("--dataset", type=Path, help="UrbanSound8K root; calibrates on folds 1-8 and evaluates on fold 10")
    parser.add_argument("--evaluation", type=Path, help="Directory of held-out feature .npy tensors")
    parser.add_argument("--labels", type=Path, help="Matching binary labels .npy; 0=not-siren, 1=siren")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"Model does not exist: {args.model}")
    if (args.evaluation is None) != (args.labels is None):
        parser.error("--evaluation and --labels must be supplied together")
    if args.dataset and (args.evaluation or args.labels):
        parser.error("Use --dataset or the --evaluation/--labels pair, not both.")

    args.output.mkdir(parents=True, exist_ok=True)
    model = tf.keras.models.load_model(args.model)
    variants = {}

    float_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_path = args.output / "float32.tflite"
    float_path.write_bytes(float_converter.convert())
    variants["float32"] = float_path

    float16_converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float16_converter.optimizations = [tf.lite.Optimize.DEFAULT]
    float16_converter.target_spec.supported_types = [tf.float16]
    float16_path = args.output / "float16.tflite"
    float16_path.write_bytes(float16_converter.convert())
    variants["float16"] = float16_path

    calibration_files = []
    calibration_samples = []
    evaluation_features = []
    evaluation_labels = None
    decision_threshold = None
    generator = None
    if args.representative:
        generator, calibration_files = representative_dataset(args.representative)
        calibration_samples = [load_feature(path) for path in calibration_files]
    if args.dataset:
        rows = read_metadata(args.dataset)
        if not calibration_samples:
            train_x, _ = extract_examples(args.dataset, rows, set(range(1, 9)), "train")
            calibration_samples = [sample[np.newaxis, ...] for sample in train_x[:min(128, len(train_x))]]
        if not calibration_samples:
            parser.error("No representative training samples were extracted.")
        if generator is None:
            def dataset_generator():
                for sample in calibration_samples:
                    yield [sample]
            generator = dataset_generator
        test_x, evaluation_labels = extract_examples(args.dataset, rows, {10}, "test")
        evaluation_features = [sample[np.newaxis, ...] for sample in test_x]
        evaluation_source = "UrbanSound8K fold 10 (held-out test)"
        validation_x, validation_labels = extract_examples(args.dataset, rows, {9}, "validation")
        validation_probabilities = model.predict(validation_x, verbose=0)
        decision_threshold = select_siren_threshold(validation_labels, validation_probabilities[:, 1])
    elif args.evaluation:
        feature_paths = sorted(args.evaluation.glob("*.npy"))
        if not feature_paths:
            parser.error(f"No held-out .npy features found in {args.evaluation}")
        evaluation_features = [load_feature(path) for path in feature_paths]
        evaluation_source = "User-supplied held-out feature tensors"
        evaluation_labels = np.load(args.labels).astype(np.int32).reshape(-1)
        if len(evaluation_features) != len(evaluation_labels):
            parser.error("Held-out feature count must equal label count.")
        if np.any((evaluation_labels < 0) | (evaluation_labels > 1)):
            parser.error("Evaluation labels must be binary: 0=not-siren, 1=siren.")

    if generator:
        int8_converter = tf.lite.TFLiteConverter.from_keras_model(model)
        int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]
        int8_converter.representative_dataset = generator
        int8_converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        int8_converter.inference_input_type = tf.int8
        int8_converter.inference_output_type = tf.int8
        int8_path = args.output / "int8_full.tflite"
        int8_path.write_bytes(int8_converter.convert())
        variants["int8_full"] = int8_path

    records = {}
    for name, path in variants.items():
        feature = calibration_samples[0] if calibration_samples else np.zeros((1, 64, 64, 1), dtype=np.float32)
        probabilities, latency_ms, tensor_details = run_one(path, feature)
        keras_probabilities = model.predict(feature, verbose=0).reshape(-1)
        tensor_details["model_size_bytes"] = path.stat().st_size
        tensor_details["smoke_sample_argmax_matches_keras"] = bool(
            np.argmax(probabilities) == np.argmax(keras_probabilities)
        )
        tensor_details["smoke_sample_max_abs_probability_error"] = float(
            np.max(np.abs(probabilities - keras_probabilities))
        )
        tensor_details["smoke_sample_source"] = (
            "first representative tensor" if calibration_samples else "synthetic zero tensor; not a benchmark"
        )
        tensor_details["single_inference_latency_ms"] = latency_ms
        if name == "int8_full":
            if tensor_details["input_dtype"] != "int8" or tensor_details["output_dtype"] != "int8":
                raise ValueError("Full-INT8 conversion must use int8 input and output tensors.")
            if not tensor_details["input_scale"] or not tensor_details["output_scale"]:
                raise ValueError("Full-INT8 model is missing input/output scale metadata.")
        if evaluation_features:
            tensor_details["held_out_metrics"] = evaluate_file(
                path, evaluation_features, evaluation_labels, decision_threshold, evaluation_source
            )
        records[name] = tensor_details

    report = {
        "model_source": str(args.model),
        "calibration_sample_count": len(calibration_samples),
        "decision_threshold": decision_threshold,
        "threshold_source": (
            "F1 selected on UrbanSound8K validation fold 9"
            if decision_threshold is not None
            else "argmax; no validation split supplied"
        ),
        "variants": records,
        "note": "Accuracy/precision/recall/F1 are reported only for held-out tensors or the requested UrbanSound8K fold 10."
    }
    report_path = args.output / "validation.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
