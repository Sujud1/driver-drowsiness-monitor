# driver-drowsiness-monitor

Real-time driver drowsiness and distraction monitoring that runs on a laptop CPU
with a webcam or a video file.

> Work in progress — see the commit history for the build steps.

## Install (development)

Use a fresh virtual environment: `opencv-contrib-python-headless` must be the only
OpenCV package installed (it conflicts with `opencv-python` / `opencv-python-headless`).

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements-dev.txt
pip install -e .
pytest
```
