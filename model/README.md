# SirenSense model artifacts

The checked-in `registry.json` intentionally contains no model records. No trained weights are included, so the TinyML Model Lab reports that no browser model is available instead of showing placeholders.

Train the baseline CNN from UrbanSound8K at the repository root:

```powershell
python training/train.py --dataset C:\datasets\UrbanSound8K --output model
```

After training and TensorFlow.js conversion succeed, the script writes `model/model.json`, referenced weight shards, held-out `metrics.json`, and an entry in `registry.json`. The runtime validates required metadata, model input/output dimensions, and weight-shard availability before offering an entry.

The TensorFlow.js contract is 16 kHz mono, one-second windows, standardized 64 x 64 log-Mel features and output order `[not_siren, siren]`. The converter quantizes weights to uint8; browser activations remain float32. This is not full-INT8 inference.

TFLite Float32, Float16 and representative-calibrated full-INT8 exports are separate embedded artifacts under `model/tflite/`. They are not selectable in the browser lab because this project does not ship a TFLite Web runtime. See the root README for export and evaluation commands.

Without trained model files, the Detector may use its explicitly experimental signal-processing fallback. Its pattern score is not a probability or ML output and is not suitable for driving decisions.
