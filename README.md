# driver-drowsiness-monitor

[![tests](https://github.com/Sujud1/driver-drowsiness-monitor/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Sujud1/driver-drowsiness-monitor/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Sujud1/driver-drowsiness-monitor/badges/coverage.json)](https://github.com/Sujud1/driver-drowsiness-monitor/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Real-time driver drowsiness and distraction monitoring that runs on a laptop CPU
with a webcam or a video file.

> Work in progress — see the commit history for the build steps.

## Install (development)

Use a fresh virtual environment: `opencv-contrib-python` must be the only
OpenCV package installed (it conflicts with `opencv-python` / `opencv-python-headless`).

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows; use `source .venv/bin/activate` on Linux/macOS
pip install -r requirements-dev.txt
pip install -e .
pytest
```
