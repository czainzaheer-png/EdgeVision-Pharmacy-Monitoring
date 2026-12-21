# EdgeVision · Pharmacy Monitoring

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B?logo=streamlit&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-video-5C3EE8?logo=opencv)
![YOLOv8n](https://img.shields.io/badge/YOLOv8n-ONNX_Runtime-007969)
![Plotly](https://img.shields.io/badge/Plotly-analytics-12354B)

EdgeVision explores how a pharmacy could estimate foot traffic, monitor queues and flag movement into a medicine room using a local CPU. The **Video analysis** workspace runs person detection on a sample photograph or an uploaded recording. The other workspaces use simulated data so you can explore operations without customer footage.

[Read the final assignment](docs/Edge_Vision_Final_Report.pdf) · [View the camera plan](assets/floor.png) · [Run locally](#run-locally)

![Dashboard with simulated traffic, camera health and proposed floor plan](docs/screenshots/dashboard.png)

## Features

- Track people across sampled frames using short-lived IDs and estimated foot positions.
- Count entries and exits across an adjustable line. A small buffer reduces repeated counts near the boundary.
- Estimate bench and queue occupancy and distinguish initial room presence from a later crossing.
- Inspect an annotated preview, event timestamps and hourly counts during a video session.
- Explore simulated camera outages, review example alerts and compare storage policies.

| Local inference | Uploaded sample |
| --- | --- |
| ![Person detections on the public street image](docs/screenshots/detection.png) | ![Video analysis using repeated sample frames](docs/screenshots/upload.png) |
| **Traffic and storage** | **Room alerts** |
| ![Interactive storage model](docs/screenshots/graphs.png) | ![Simulated alert review](docs/screenshots/alerts.png) |

## System architecture

```mermaid
flowchart TD
  A[Photo or local video] --> B[OpenCV decode and NumPy preprocessing]
  B --> C[YOLOv8n on ONNX Runtime CPU]
  C --> D[Filter boxes and estimate foot positions]
  D --> E[Match tracks across frames]
  E --> F[Line crossings and zone occupancy]
  F --> G[Streamlit video preview and event table]
  H[Simulated traffic and camera status] --> I[Overview and Plotly charts]
  J[Synthetic tracks] --> K[Room rules and alert review]
  L[Bitrate, days and clip count] --> M[Storage calculator]
```

The dashboard lives in [app.py](app.py). [src/vision.py](src/vision.py) contains inference, tracking, event rules and storage calculations. Uploads use a temporary directory. Results stay in the video workspace and can disappear when controls change.

## Run locally

From the repository root on Windows with Python 3.12 installed, run these PowerShell commands.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8527 --browser.gatherUsageStats false
```

Open [localhost:8527](http://127.0.0.1:8527) and select **Video analysis** to try the bundled image. For motion, choose **Upload video** and supply a short authorized MP4, AVI, MOV or MKV. Codec support depends on OpenCV.

Align the yellow line with the doorway. Downward crossings count as entries. The left 35% of the frame represents seating, the middle represents the queue and the adjustable right strip represents restricted space. Set confidence and boundaries before selecting **Analyze video**.

## Storage comparison

Assume three cameras at 2 Mbps each for 12 hours a day. The event scenario uses 300 ten-second clips per day across the whole site, each from a single camera.

| Recording policy | Daily | 30 days |
| --- | ---: | ---: |
| Continuous | 32.4 GB | 972 GB |
| Event clips | 0.75 GB | 22.5 GB |
| Estimated reduction | 31.65 GB | 949.5 GB |

The projected **97.69% reduction** excludes metadata and encoding overhead. The calculator models capacity in decimal GB. The prototype does not archive clips.

## Testing

**11 of 11 checks passed** on Windows with Python 3.12.16. Six checks cover tracking and event rules, four cover storage arithmetic and one runs the bundled model. It detected four people in the sample photograph.

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

To refresh the screenshots, leave the server running on port 8527. With Google Chrome installed, run the following in a second terminal. The script generates a local ten-frame AVI from the photograph and exercises all four workspaces.

```powershell
.venv\Scripts\python.exe -m pip install playwright
.venv\Scripts\python.exe tests/capture.py
```

## Limitations and next steps

The three-camera plan is conceptual. Analysis handles one view at a time. Occlusion and perspective can cause missed detections or swapped IDs. Zone occupancy cannot establish posture, identity or access permission. The repeated-frame sample checks decoding only.

Next steps include calibrating polygonal zones per camera, measuring counting error on consented annotated recordings and testing sustained throughput on target hardware. The proposed 5% counting error target still needs field validation.

## Asset credits

The bundled [YOLOv8n ONNX export](https://github.com/Hyuto/yolov8-onnxruntime-web/blob/master/public/model/yolov8n.onnx) and [Ultralytics street photograph](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg) retain their upstream terms. The screenshots use simulated data and this public example image.
