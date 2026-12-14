# SirenSense

SirenSense is a mobile-first, installable PWA demonstrating how TinyML could turn nearby siren sounds into visual and haptic awareness for deaf and hard-of-hearing drivers. Audio feature extraction and inference are designed to stay in the browser; this static app has no audio-upload service.

**Live demo:** [chris100g.github.io/SirenSense](https://chris100g.github.io/SirenSense/)  
**Source repository:** [github.com/Chris100G/SirenSense](https://github.com/Chris100G/SirenSense)

> **Safety notice:** This is an educational prototype, not a certified driver-assistance or emergency-warning system. It may miss sirens or produce false alerts. Never rely on it instead of mirrors, safe driving practices, or local road rules. Do not interact with a phone while driving.

## Run locally

Microphone access requires HTTPS or localhost. From the project root, start any static server, for example:

```bash
python -m http.server 8000
```

Open `http://localhost:8000` and allow microphone permission. Listening and local audio-file analysis work immediately using an experimental tone-sweep signal-processing fallback. This fallback is not a trained classifier and is not reliable for driving. To use the intended TensorFlow.js ML pipeline, train and install model weights as described below. The PWA service worker is available on localhost and HTTPS. A static HTTPS host is required for installation and microphone access on deployed sites.

## Sample audio

The Detector page provides two downloadable WAV fixtures for trying its audio upload:

- [Synthetic siren-like sweep](samples/synthetic-siren-like-sweep.wav)
- [Synthetic ambient noise](samples/synthetic-ambient-noise.wav)

Both are four-second, 16 kHz mono synthetic examples, not real emergency recordings or evaluation data. Choose a clip on the Detector page and select it for local analysis. If the deployment has no validated trained model, it uses the experimental tone-sweep fallback; its score is not a probability or ML prediction.

## Train and install a model

1. Download and extract the public [UrbanSound8K dataset](https://urbansounddataset.weebly.com/urbansound8k.html). Preserve its `audio/fold1` … `audio/fold10` folders and `metadata/UrbanSound8K.csv`. Review the dataset license/terms before redistribution.
2. Use Python 3.10 or 3.11, then install the core training requirements:

   ```bash
   python -m pip install -r notebooks/requirements.txt
   ```

   For direct TensorFlow.js conversion on Linux or macOS, also install `training/requirements-tfjs.txt`. The TensorFlow.js converter's TensorFlow Decision Forests dependency does not support native Windows.

3. Download and extract UrbanSound8K locally. Set `SIRENSENSE_DATASET` to its root, then start Jupyter from this repository:

   ```powershell
   $env:SIRENSENSE_DATASET = "C:\datasets\UrbanSound8K"
   jupyter lab
   ```

4. Run [notebook 01](notebooks/01_train_and_evaluate.ipynb). Its default `all` mode extracts features once and trains the baseline, compact, and DS-CNN models using folds 1–8 / 9 / 10 for train / validation / final test. On Linux or macOS, with the converter installed, it exports validated TensorFlow.js weights under `model/exports/<architecture>/`. On Windows, it saves each trained `.h5` model and measured `metrics.json` without pretending browser exports succeeded:

   ```bash
   python training/train.py --dataset /path/to/UrbanSound8K --architecture all --skip-tfjs
   ```

   Upload the generated `model/exports/<architecture>/sirensense_<architecture>.h5` and `metrics.json` files to the repository. The Pages workflow converts and validates those Keras models on Linux, builds the deployment registry, and publishes the browser-ready model files. The dataset itself must stay local and must not be uploaded.

   Valid architecture names: `baseline_cnn`, `compact_cnn`, `ds_cnn`, and `all`. For a single model, set `--output` to choose another export folder. Each model records measured fold-10 metrics and is registered only after `model.json` and every weight shard validate.

5. Run [notebook 02](notebooks/02_quantization_benchmark.ipynb) for Float32, Float16, and representative-calibrated Full INT8 TFLite exports and held-out comparisons. Run [notebook 03](notebooks/03_architecture_and_threshold_optimization.ipynb) for validation-fold threshold selection and architecture-size/latency/recall comparisons. Fold 10 is reserved for final evaluation and must not be used to select architectures or thresholds.

Training uses one deterministic one-second crop per clip. Labels are binary: UrbanSound8K `classID == 8` is siren; all other classes are not-siren. A decision threshold is selected by F1 on fold 9 and then fixed for fold-10 reporting; the Detector uses this per-model threshold unless the user explicitly changes the threshold control. The browser and training script share the same 16 kHz mono, one-second, 64 × 64 log-mel feature contract. Trained Keras weights and measured results may be published; the dataset is never included in the repository.

The current trained model results are from the same held-out fold 10 (837 clips; 83 sirens). They illustrate the sensitivity/false-alert trade-off and are not safety claims:

| Model | Fold-9 threshold | Accuracy | Siren precision | Siren recall | F1 | Confusion matrix (TN, FP / FN, TP) |
|---|---:|---:|---:|---:|---:|---|
| Baseline CNN | 0.53 | 92.8% | 76.7% | 39.8% | 52.4% | 744, 10 / 50, 33 |
| Compact CNN | 0.20 | 86.0% | 38.7% | 69.9% | 49.8% | 662, 92 / 25, 58 |
| DS-CNN | 0.40 | 72.2% | 20.5% | 62.7% | 30.9% | 552, 202 / 31, 52 |

The converter quantizes model weights; browser features and activations remain floating point. The target model size is below 2–5 MB but depends on converter output; inspect generated artifacts. Quantization alone is not evidence that the model is accurate or safe. Review precision, recall, false alarms, class balance, and performance on siren recordings not represented by this dataset before drawing conclusions. Training on UrbanSound8K does not establish real-world driving performance.

To re-evaluate a saved Keras model independently:

```powershell
python training/evaluate.py --model model/exports/baseline_cnn/sirensense_baseline_cnn.h5 --dataset C:\datasets\UrbanSound8K
```

For TFLite exports, representative samples are taken from training folds 1–8, a decision threshold is selected on fold 9, and held-out metrics are calculated on fold 10. The report also includes input/output tensor types, quantization scale and zero point, model size, prediction comparison and inference timing. Full INT8 is only produced when calibration data is supplied:

```powershell
python training/export_tflite.py --model model/exports/baseline_cnn/sirensense_baseline_cnn.h5 --dataset C:\datasets\UrbanSound8K --output model/tflite/baseline_cnn
```

This exports Float32 and Float16 and attempts full-INT8 with integer input/output and representative calibration. Unsupported operators or conversion failures stop the command rather than reporting a successful Full-INT8 artifact. A completed run writes `model/tflite/<architecture>/validation.json` with model bytes, tensor types/scales, fold-10 metrics and measured inference timing; tensor-arena bytes remain unavailable unless measured by an embedded runtime. TFLite models are embedded-runtime artifacts; the browser Model Lab currently loads only validated TensorFlow.js models because this site does not include a TFLite Web runtime.

Measured baseline-CNN quantization results on fold 10 (threshold 0.53; latency measured on this Windows host and not representative of mobile/ESP32):

| TFLite format | File size | Input / output | Accuracy | Siren precision | Siren recall | F1 | Mean inference |
|---|---:|---|---:|---:|---:|---:|---:|
| Float32 | 9,976 bytes | float32 / float32 | 92.8% | 76.7% | 39.8% | 52.4% | 0.203 ms |
| Float16 | 8,140 bytes | float32 / float32 | 92.8% | 76.7% | 39.8% | 52.4% | 0.204 ms |
| Full INT8 | 6,568 bytes | int8 / int8 | 93.0% | 77.3% | 41.0% | 53.5% | 0.226 ms |

Without a trained `model.json`, the app runs an experimental tone-sweep signal-processing fallback so the microphone and audio-demo flows can be exercised without model setup. It is not a trained siren classifier, may miss sirens or trigger on other tonal sounds, and its displayed pattern score is not a probability. It must not be used for driving decisions. The UI clearly identifies this fallback; an installed trained model takes precedence and uses TensorFlow.js, loaded only when needed.

## PWA and deployment

Deploy the project folder as static files on GitHub Pages, Netlify, or another HTTPS static host. Preserve relative paths, including `model/` and `assets/`. There is no build step. The service worker caches the app shell; trained model files are cached as requested. The no-model signal-analysis fallback works offline after the shell has been cached. Trained-model inference also requires TensorFlow.js and its weights to have been cached successfully.

This repository is configured to publish through [`.github/workflows/deploy-pages.yml`](.github/workflows/deploy-pages.yml) on every push to `main`. For a new repository, set its Pages source to **GitHub Actions**. The first deployment may take a few minutes. For Netlify, publish the project root with no build command. Verify microphone permission, install prompt, offline behavior, and model download on the deployed HTTPS origin.

## Added V2 pages and tools

- `lab.html`: TinyML Model Lab loads only registry entries with matching 16 kHz/64×64 preprocessing and available weight shards. It really loads and switches TensorFlow.js models, tests local audio and compares two models on identical windows. The chosen model is used by the Detector page on its next load.
- `simulator.html`: interactive projected 3D ESP32-style digital twin, with drag rotation, zoom controls, selectable components, guided steps, automatic play/pause/restart, actual audio waveform/features when a local clip is analyzed, and actual browser prediction when a registered model is available. Board hardware, data-flow animation and ESP32 RAM/tensor-arena telemetry are simulated or explicitly unavailable; no physical board is required.
- `training/evaluate.py`: held-out fold-10 Keras evaluation with confusion matrix, per-class report, false-positive/negative clip names and host latency.
- `training/export_tflite.py`: Float32, Float16 and calibrated full-INT8 TFLite export; writes validation metadata and held-out metrics when a dataset is supplied.
- `esp32/README.md`: embedded deployment requirements and hardware compatibility caveats.
- `documentation/`: upgrade plan, model card, test report, and deployment instructions.

The Model Lab and simulator list only validated TensorFlow.js exports as loadable browser models. The baseline Float32, Float16, and fully calibrated INT8 TFLite artifacts are also published for embedded-runtime experiments, but are marked unavailable in-browser because this site does not include a TFLite Web runtime. The Pages workflow converts the trained Keras sources on Linux, validates every TensorFlow.js shard, and builds the deployment registry. No benchmark values or ESP32 measurements are fabricated. Three.js is not required: the 3D page uses a small Canvas-based 3D projection with touch-friendly controls and works without WebGL.

## Browser implementation

- `app.js`: microphone lifecycle, Web Audio capture, resampling, aligned log-mel features, TensorFlow.js inference, thresholding, visual and vibration alerts, demo-file decoding, theme/settings persistence.
- `service-worker.js` and `manifest.json`: installable app shell and offline cache.
- `about.html`: TinyML concepts, project workflow, accessibility context, engineering details, and limitations.
- `training/train.py`: dataset loading, shared feature extraction, baseline/compact/DS-CNN training, and held-out evaluation.
- `training/export_tfjs_models.py`: validates and converts saved Keras models during the Linux Pages build, then generates the deployment registry from measured metrics.
- `notebooks/`: real-data training, TFLite quantization, and validation-guided architecture/threshold optimization notebooks.

The inference loop analyzes one-second windows every 500 ms. Two consecutive above-threshold predictions trigger the alert; browser and device performance affect latency. Vibration requires browser/device support and may be unavailable in some iOS browser contexts. This project uses the Web Audio `ScriptProcessorNode` for broad browser compatibility; a production implementation should test current platform support and consider an AudioWorklet.
