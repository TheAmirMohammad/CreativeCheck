# ADR-0002: Synthetic proxy dataset, not real moderation data

Status: accepted

## Context
Real explicit/unsafe imagery must not be generated, downloaded or committed, and public moderation datasets carry licences and consent issues that cannot be verified offline. The brief also forbids real ad/game assets.

## Decision
All images are generated from seeds by `creativecheck/synth.py` (gradients, shapes, texture, Pillow default font). The "flagged" class is a PROXY: hazard-stripe / high-frequency-noise overlays at random strength. Train/val/test use disjoint seed ranges (0.., 100000.., 200000..). Licence: the generated images and code are MIT, owned by the repo; no third-party data.

## Consequences
Metrics describe a toy task and say nothing about real unsafe-content accuracy. This is a demo of the serving, policy and review machinery, not certified moderation. Swapping in a real model means replacing the ONNX file (same 64x64 input contract or a new `Classifier`) and re-running calibration on a licensed, consented dataset.
