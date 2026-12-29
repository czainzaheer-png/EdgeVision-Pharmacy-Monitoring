# Windows installation

1. Extract or clone to a writable local directory and install 64-bit Python 3.12.
2. Run Start.bat. It creates .venv, installs requirements, checks the bundled person detector and generates a silent sample video from the bundled bus photograph.
3. Open Video Analysis and select Pharmacy operations for the person-counting demo. For real footage, select AI Incident Detection and upload an authorized MP4/WebM.
4. For the tuned eight-class incident classifier, restore both verified files in models/VideoMAE; see its README. Restart the app.
5. Run-EdgeVision-Updated.cmd starts an existing environment on 127.0.0.1:8502. Optimize-CPU.cmd benchmarks compatible inference profiles if the model and required local test clips are installed.

The static sample only checks the software pipeline. Original VideoMAE inference is slower than real-time on the tested laptop. The experimental profile is not a validated substitute. Keep the terminal open, and press Ctrl+C to stop. Use a local camera or RTSP feed only with permission. Do not publish runtime evidence or recordings.
