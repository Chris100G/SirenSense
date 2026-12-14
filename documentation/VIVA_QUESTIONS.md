# Viva Preparation

## CO1 — Problem and requirements

- Why is an on-device accessibility prototype appropriate?
- What is SDG 11 and how does SirenSense relate to safer, more inclusive communities?
- What are the false-negative and false-positive safety risks?

## CO2 — Design

- How does the 16 kHz one-second window become 64 x 64 log-Mel features?
- Why must preprocessing match training and browser inference?
- Why is the experimental tone-sweep fallback not machine learning?

## CO3 — Implementation

- How are TensorFlow.js weights loaded and disposed?
- How does temporal confirmation reduce isolated false alerts?
- Why are 8-bit weight conversions different from full-INT8 inference?

## CO4 — Evaluation

- What is the difference between validation and held-out test metrics?
- Why is siren recall important?
- How would fold leakage affect UrbanSound8K results?

## CO5 — Deployment and responsibility

- Why is GitHub Pages suitable for this static PWA?
- What are ESP32-WROOM-32 and ESP32-S3 constraints?
- Why must the application be presented as a prototype rather than a certified driver system?
