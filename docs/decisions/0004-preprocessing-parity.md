# ADR-0004: One preprocessing function for training and serving

Status: accepted

## Context
Train/serve skew in resize or normalisation silently degrades accuracy.

## Decision
`imaging.preprocess` (cv2 INTER_AREA to 64x64, mean 0.5 / std 0.25, CHW float32) is imported by both `train.py` and the serving pipeline. `models/golden.npz` stores training-time inputs and torch logits; `tests/test_model.py` asserts the ONNX session reproduces them and that train and serve use the identical function object. A live torch-vs-ORT check runs when torch is installed.

## Consequences
Golden file must be regenerated whenever the model or preprocessing changes (train.py does this). Parity is checked on 16 images, not exhaustively.
