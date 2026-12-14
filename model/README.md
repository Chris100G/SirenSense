# SirenSense model artifacts

The checked-in `registry.json` has no trained model records. Its `catalog` lists disabled target architectures/formats so the Model Lab and simulator can show what is not yet available without presenting placeholders as real models.

Install the notebook and training dependencies, download/extract UrbanSound8K locally, then train one of the supported architectures:

```powershell
python -m pip install -r notebooks/requirements.txt
python training/train.py --dataset C:\datasets\UrbanSound8K --architecture baseline_cnn
```

Supported architectures are `baseline_cnn`, `compact_cnn`, and `ds_cnn`. Outputs default to `model/exports/<architecture>/`; each run writes the Keras model, TensorFlow.js JSON/shards, fold-10 metrics, and a validated registry entry. The runtime validates metadata, model input/output dimensions, and weight-shard availability before offering an entry.

The TensorFlow.js contract is 16 kHz mono, one-second windows, standardized 64 x 64 log-Mel features and output order `[not_siren, siren]`. The converter quantizes weights to uint8; browser activations remain float32. This is not full-INT8 inference.

The notebooks in `notebooks/` cover held-out training/evaluation, Float32/Float16/full-INT8 TFLite conversion and comparison, plus threshold tuning on fold 9 followed by final fold-10 evaluation. TFLite artifacts are separate embedded outputs under `model/tflite/`; they are not loadable in the browser because this project does not ship a TFLite Web runtime.

Without trained model files, the Detector may use its explicitly experimental signal-processing fallback. Its pattern score is not a probability or ML output and is not suitable for driving decisions.
