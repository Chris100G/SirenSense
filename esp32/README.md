# ESP32 Deployment Preparation

## Hardware

- Primary target: ESP32-WROOM-32 DevKit, subject to a model's actual RAM and operator compatibility.
- Optional target: ESP32-S3 for larger RAM or when TFLite Micro operator requirements exceed ESP32-WROOM-32 capacity.
- This repository does not claim that the browser model has been tested on physical hardware.

## Firmware

The firmware directory is reserved for PlatformIO work after a real TFLite model is exported and operator support is checked. It must include:

- `platformio.ini`
- `src/main.cpp`
- `include/model_data.h`
- TensorFlow Lite Micro initialization
- quantized input handling and output dequantization
- compatible log-Mel preprocessing
- tensor arena and memory reporting
- serial timing and prediction output

Do not add a generated model binary until export and interpreter validation have succeeded.
