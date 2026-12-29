# EdgeVision AI — Pharmacy Monitoring

A local CCTV-review and pharmacy analytics application. This repository is the December 2026 revision of the original pharmacy monitoring project.

## Features

- YOLOv8n person detection with ONNX Runtime, bounding boxes, visible-person counts and geometric queue/zone rules.
- Single-player video review with independent person scanning and background VideoMAE inference, timestamped eight-class predictions and review alerts.
- Local SQLite incident history, settings, analytics and storage estimates.
- Experimental CPU optimization with calibration against original inference. Failed calibration profiles remain review-only.

## Run on Windows

Use 64-bit Python 3.12. Clone this repository, open its folder and double-click Start.bat. The first run installs pinned dependencies and opens a local Streamlit page. The public checkout supports person detection even without activity weights. For subsequent runs, Run-EdgeVision-Updated.cmd launches http://127.0.0.1:8502.

## Activity model files (local only)

To reproduce the owner's tuned incident model, obtain the authorized V1 model.safetensors and head.safetensors from the project owner and place them in models/VideoMAE. The JSON configurations are included. See [model restoration](models/VideoMAE/README.md). No generic public checkpoint is interchangeable with this exact eight-class model.

The original 1.22 GB checkpoint and the tuned head are kept outside Git. Local CCTV recordings, generated predictions, private evidence, credentials and virtual environments are not published. Add authorized recordings to Demo Videos or upload them in AI Incident Detection.

## Verified observations and limitations

A prior local real-model smoke test returned Fighting confidence 0.9988 for one two-second window. A later laptop run returned 99.9% and 99.7% confidence for two windows of a fighting excerpt, taking 14.2 and 15.6 seconds respectively. Person scanning completed. These are individual predictions, not dataset accuracy. Full real-time robbery detection and the independent pharmacy classifier were not validated in the running version. The CPU speed profile did not match the reference classes in the available calibration. Do not use model results as proof of wrongdoing or as the sole basis for safety decisions.

See [architecture](docs/Project_Explanation.md), [installation](docs/Installation_Guide.md) and [historical evaluation](docs/Model_Performance.md). Tests requiring private weights or local CCTV need those files restored; core software tests run independently.

## Credits

Person detector and sample bus photograph are existing Ultralytics YOLO assets from the original project; their upstream terms apply. Video recognition uses the VideoMAE architecture and UCF-Crime-related training. The Hugging Face reference model OPear/videomae-large-finetuned-UCF-Crime is licensed CC BY-NC 4.0. The owner's private checkpoint is distinct; no rights to redistribute it are granted here. Use authorized footage only and review predictions manually.
