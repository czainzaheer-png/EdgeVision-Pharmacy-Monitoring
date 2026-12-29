## EdgeVision – AI-Based Intelligent Pharmacy Monitoring and Incident Detection System

### Abstract and problem
A pharmacy operator needs a practical way to spot congestion, review medicine-room access and triage possible incidents without continuously watching the screen. EdgeVision processes one authorized source locally. It counts observations and highlights moments for human inspection. It does not recognize identities, distinguish employees from visitors or determine guilt.

### Objectives and architecture
1. Decode files in memory with PyAV or read a local camera or RTSP feed with OpenCV. A two-frame live queue favors recent observations. Uploaded images use only the detector.
2. Resize long edges above 960 pixels. YOLOv8n runs on a padded 640-pixel square using ONNX Runtime CPU. Suppress overlapping boxes at IoU 0.45. Associate bottom centers by nearest available distance below 0.18 of normalized view coordinates. Tracks expire after one second.
3. Count downward crossings as entries and upward crossings as exits. A 2% dead band reduces jitter. The left 35% approximates bench occupancy. The queue extends from that boundary to the room. First sight inside the room is presence, distinct from crossing into it.
4. Preserve clean BGR samples before drawing boxes. Convert to RGB, process once with the saved VideoMAE processor and classify a 1 × 16 × 3 × 224 × 224 batch. The large transformer has 24 layers, 16 attention heads and width 1024. Each tubelet covers two frames and 16 × 16 pixels. A linear head returns eight scores.
5. Average up to three probability vectors. Require agreement with the latest winner and both confidence thresholds. Otherwise display Uncertain. Consecutive qualifying windows can trigger a review request. Suppress repeats by activity and source time within a run. Queue, crowd and room alerts are separate geometric rules.
6. Store incident metadata and reviews locally in SQLite. Optional snapshots and silent MJPEG clips use pre-alert samples. Disable both to avoid saving imagery. Control access to runtime and exported CSV files. Stop monitoring before closing the tab.

### Dataset and fine-tuning evidence
The owner reports Colab fine-tuning. The V1 configuration specifies single-label classification with these IDs in order from zero: Normal, Fighting, Robbery, Assault, Shoplifting, Stealing, Burglary and Vandalism. Neither the training split nor optimizer, augmentation, epoch count or class balance was established from the configuration. The historical 207-video test set is separate from the sample fixtures. No training was performed here.

### Limitations and next steps
The floor plan proposes three views. This implementation runs one per session. Calibrate each view before interpreting counts. Similar clothing, crossing paths, partial occlusion and fast motion can split or swap tracks. Crowded scenes may hide people. Empty frames do not establish safety. A still or blurred scene can cause a quality warning even when a camera is healthy. Short events can fall between samples or be suppressed by confirmation. File timestamps approximate elapsed time using average FPS. Live sampling under load can span longer than requested. Repeated frames in short clips provide little temporal evidence. The dashboard retains the most recent 7,200 observations and 2,000 predictions. Review local performance and false alarms before any operational deployment. Future work should evaluate pharmacy-specific footage with consent, calibrate thresholds and compare tracking methods.
