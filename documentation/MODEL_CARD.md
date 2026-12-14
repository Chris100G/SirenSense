# SirenSense Model Card

## Current status

No trained model artifact is registered or shipped in this repository. The browser currently has an explicitly labeled experimental signal-processing fallback.

## Intended task

Binary baseline: not-siren versus siren.
Potential future multiclass labels: siren, car horn, engine idling, air conditioner, street music, drilling, jackhammer, dog bark, children playing, and other environmental sound.

## Feature contract

- 16 kHz mono
- 1-second window
- 64 log-Mel bands
- 64 frames
- Per-window standardization

## Known limitations

UrbanSound8K does not establish a genuine ambulance-siren classifier. Recordings may represent many sound sources or styles. Fold splitting avoids clip-fold overlap only as practical; source-level grouping and independent real-world testing are still required. The signal fallback is not a probability or machine-learning prediction.
