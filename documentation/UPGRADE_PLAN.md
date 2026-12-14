# SirenSense V2 Upgrade Plan

## Existing architecture

- Static, mobile-first PWA hosted by GitHub Pages.
- Browser microphone and audio-file capture through the Web Audio API.
- Mono resampling to 16 kHz and 1-second overlapping analysis windows.
- 64 x 64 log-Mel features standardized per window.
- Optional TensorFlow.js binary CNN for `[not_siren, siren]`.
- Experimental tone-sweep fallback, explicitly not a trained classifier.
- Service worker, manifest, visual/vibration alerting, and GitHub Pages workflow.

## Identified limitations

- No trained model artifact is included.
- The existing training script is binary-only and does not export complete evaluation artifacts or TFLite.
- Training/inference can be consistent but no independent test report is present.
- No model registry or model-selection interface exists.
- The UI does not yet expose a dedicated laboratory, simulator, performance analytics, or ESP32 preparation.
- UrbanSound8K siren labels do not prove ambulance versus other siren types and require leakage-aware evaluation.
- TensorFlow.js weight quantization is not full integer inference.
- A real ESP32 firmware build is blocked without a hardware target and an exported, operator-supported model.

## Proposed architecture

Add a static Model Laboratory, an educational digital twin, performance documentation, and model/quantization tooling around the existing detector. Real browser inference remains TensorFlow.js. A genuine multiclass model can be trained when UrbanSound8K and optional licensed supplements are available. TFLite exports are prepared separately and never displayed as browser-ready unless converter output exists.

## Implementation stages

1. Repository audit and implementation plan.
2. Modular preprocessing, model, dataset, evaluation, and export scripts.
3. Model registry and browser model-selection metadata.
4. Laboratory and performance UI backed only by real registry entries.
5. Hardware-independent TinyML simulator with a 2D fallback.
6. ESP32 firmware and build instructions.
7. Automated structural tests and honest test report.
8. Local/PWA verification and GitHub Pages deployment validation.

## Testing requirements

- Validate HTML/JavaScript structure and deployment relative paths.
- Validate preprocessing dimensions and finite features with generated test audio.
- Validate registry/model metadata before exposing model choices.
- Validate full-INT8 input/output tensor types only when a TFLite artifact is exported.
- Perform held-out and real-audio/manual microphone checks only in an environment with the dataset and browser.
- Record pass/fail evidence and explicitly record unexecuted external checks.

## Deployment requirements

- No backend or cloud API.
- Relative model, asset, manifest, and service-worker paths.
- Versioned cache entries and `model.json` cache invalidation.
- User-selected model cache only when requested.
- GitHub Actions Pages deployment to the repository root.
