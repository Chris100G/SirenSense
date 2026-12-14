# SirenSense Test Report

## Executed automated test

| Test | Expected | Actual | Pass/Fail | Notes |
|---|---|---|---|---|
| Static application contract | Pages, runtime, registry, training tools, and deployment paths exist | PowerShell validation completed and reported pass | PASS | 2026-12-14 |
| Simulator browser smoke test | Canvas renders; step, zoom, reset-view, automatic progress and pause respond | Canvas rendered non-empty pixels; stage advanced from Audio Input to Preprocessing and automatic playback advanced again; no page errors | PASS | Opened local `file://` page; model registry fetch is not supported on `file://` |
| Browser preprocessing | 48 kHz mono samples resample to 16 kHz and produce finite 64 × 64 log-Mel features | 48,000 samples became 16,000; all 4,096 feature values were finite | PASS | Playwright browser check; synthetic tone, not a model evaluation |
| Sample audio upload | Both downloadable WAV fixtures decode and process locally | Synthetic siren-like sweep completed with a 90% fallback pattern score and demo alert; ambient noise completed with 66% and no alert on a fresh page | PASS | Playwright file upload; scores are fallback pattern scores, not probabilities or model metrics |
| Model Lab switching | Selecting and loading a compatible model updates the saved active model and comparison choices | Mock TensorFlow.js registry loaded the selected test model; active ID persisted and comparison was enabled; no page errors | PASS | Mock fixtures only; does not verify real model artifacts or predictions |
| Responsive mobile viewport | 390 px-wide viewport has no horizontal overflow and keeps the simulator canvas usable | Document width was 375 px; canvas width was about 302 px; stage controls worked | PASS | Playwright viewport emulation; physical-device/touch validation remains pending |
| Shared model runtime test | Filter incompatible/unavailable registry entries, load matching shapes, infer, and dispose tensors | Focused Node test added; not executed locally | NOT RUN | Node is unavailable in this environment; GitHub Actions runs this test on a push |
| GitHub Actions validation and deployment | Static and runtime tests pass; Pages artifact deploys | Both Node test scripts passed and the deploy job completed successfully | PASS | Run 16, commit `9bd1aa4` |
| Live Pages smoke test | Detector, Model Lab, simulator, and sample clips load from the published site | All pages rendered; both WAVs returned HTTP 200 and processed locally; registry returned HTTP 200 with zero models; 390 px viewport had no horizontal overflow | PASS | No JS page errors. Missing `model/model.json` returns 404 by design because no trained weights are installed; the detector falls back to experimental signal processing |

These checks do not claim a trained model, microphone capture, TFLite, or ESP32 performance.

## Not executed or blocked

- Genuine training: UrbanSound8K is not present in this workspace.
- Siren/ horn evaluation: no validated dataset/model run is available.
- Full-INT8 TFLite conversion: no trained model or representative calibration tensors are present.
- TensorFlow.js inference: no `model/model.json` and weight shards are present.
- Live microphone inference: browser/peripheral permission testing requires an interactive browser.
- Audio-file upload: requires browser testing with actual WAV/MP3 recordings.
- Offline PWA: requires a real HTTPS origin and browser DevTools.
- Model training and real inference: UrbanSound8K and trained weights are not present.
- TFLite conversion and held-out quantization comparison: no trained model or dataset is available.
- Microphone and uploaded-audio model inference: no compatible trained browser model is registered.
- Offline PWA through a served HTTPS/localhost origin: not verified.
- Physical-device mobile layout and touch behavior: not verified; only a 390 px Playwright viewport was checked.
- GitHub Pages live deployment: GitHub credentials/remote tooling are unavailable in this execution environment.

## Manual acceptance checklist

1. Start `python -m http.server 8000`.
2. Open `http://localhost:8000`.
3. Verify the existing fallback is labeled as experimental.
4. Confirm no model registry entry appears until a real export is added.
5. Open the laboratory and simulator through desktop and mobile layouts.
6. Test microphone denial, granted permission, file upload, alert clear, offline shell, and cache update.
7. Add genuine metrics to the registry only after an export and evaluation produce them.
