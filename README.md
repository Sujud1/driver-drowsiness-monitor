# driver-drowsiness-monitor

[![tests](https://github.com/Sujud1/driver-drowsiness-monitor/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Sujud1/driver-drowsiness-monitor/actions/workflows/tests.yml)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/Sujud1/driver-drowsiness-monitor/badges/coverage.json)](https://github.com/Sujud1/driver-drowsiness-monitor/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![license: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Real-time driver monitoring on a laptop CPU, from a webcam or a video file. It tracks eye closure,
blinks, PERCLOS, yawns and head pose. It combines them into **ALERT / DROWSY / DISTRACTED**, shows
an on-screen overlay and plays a plain warning beep. Offline, it turns a video into a CSV timeline and
an HTML report.

![demo: blinks are counted, a long eye closure triggers DROWSY, a head turn triggers DISTRACTED](docs/demo.gif)

<sub>The demo uses openly licensed clips: Clément Bucco-Lechat, CC BY-SA 3.0, and FC SEOUL, CC BY 3.0
(see [SOURCES.md](SOURCES.md)). The GIF is CC BY-SA 3.0. To make the short events in these clips
visible, the demo lowers two alarm durations: eyes closed for 1.0 s instead of 1.5 s, and looking
away for 0.5 s instead of 2.0 s. Built with
[`scripts/make_demo_gif.py`](scripts/make_demo_gif.py).</sub>

- **Runs on a CPU only:** 27–50 FPS with the default MediaPipe landmarks and 50–75 FPS with
  OpenCV LBF, on a 13th-gen Core i5 U-series laptop (details in [Results](#results)).
- **Measured on labelled clips:** blink F1 90%, eye-closure F1 89%, and 2 of 2 look-aways found
  with no false look-aways, on 9 openly licensed clips. The labelled set is small; see the limitations.
- **No camera recording:** live mode only displays frames, and a test checks that it writes no files.

## Quick start

Use a fresh virtual environment. `opencv-contrib-python` must be the only OpenCV package
installed, because `opencv-python` and `opencv-python-headless` install the same `cv2` module and
break each other.

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows; on Linux/macOS: source .venv/bin/activate
pip install -e .                  # or: pip install -r requirements-dev.txt && pip install -e .
```

The models (YuNet, MediaPipe Face Landmarker and, if you use it, LBF) download on first use into
`~/.cache/driver-drowsiness-monitor/`. You can change this folder with the `DDM_CACHE` environment
variable. Each file is checked against a pinned SHA-256.

```bash
ddm live                          # webcam 0, overlay + beep; q or Esc quits. --mirror, --no-beep, --camera 1
ddm run drive.mp4 -o out/drive    # frames.csv + events.csv + report.html (add --annotated for a video)
ddm report out/drive              # rebuild the report from the CSVs
ddm config > my.toml              # all thresholds, commented; use with --config my.toml
ddm eval --landmarks both         # precision / recall on the labelled clips (fetch them first, below)
ddm bench clip.webm --width 1280 --width 640   # CPU timings per stage
```

Live mode needs about 3 s of the driver looking at the road at the start. During that time it learns
the neutral head pose, so a camera mounted off to the side is not mistaken for looking away.

## How it works

```
frame ─► YuNet face detector ─► largest face ─► landmarks (MediaPipe 478 → 68 iBUG points, or LBF 68)
                                                     │
          ┌──────────────────────────────────────────┼─────────────────────────────┐
          ▼                                          ▼                             ▼
   EAR ─► blinks, eyes closed, PERCLOS        MAR ─► yawns             head pose ─► looking away
          └──────────────────────────────────────────┼─────────────────────────────┘
                                                     ▼
                              state machine ─► ALERT / DROWSY / DISTRACTED ─► overlay, beep, CSV
```

**Face detection.** [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
(OpenCV's `FaceDetectorYN`) runs on the frame scaled down to at most 640 px. The largest face is
kept, and its box is smoothed over time.

**Landmarks.** YuNet's 5 keypoints are not enough to measure eye opening, so a dense landmark model
runs on a crop around the face:

- **MediaPipe Face Landmarker (default).** It gives 478 points, and a fixed table maps them to the
  68-point iBUG layout so the rest of the code doesn't depend on the model. It also returns the head's
  rotation matrix, which is used for head pose.
- **OpenCV Facemark LBF (`--landmarks lbf`)** gives 68 points. It is faster but much less accurate on
  closed eyes (see [Why two backends](#why-two-landmark-backends)).

**Eye aspect ratio (EAR).** From T. Soukupová and J. Čech, *Real-Time Eye Blink Detection using
Facial Landmarks*, CVWW 2016. For each eye, with p1…p6 the six eye-contour points (p1 and p4 are the corners):

```math
\mathrm{EAR} = \frac{\lVert p_2 - p_6 \rVert + \lVert p_3 - p_5 \rVert}{2\,\lVert p_1 - p_4 \rVert}
```

EAR is about 0.25–0.35 for an open eye and close to 0 for a closed one. It barely changes with face
size or distance. The pipeline takes the **larger** of the two eyes' EAR, so a closure only counts
when both eyes close; a wink or one-eye squint doesn't. Then it applies a 3-frame median filter.

**Adaptive thresholds.** Open-eye EAR varies from person to person. The open-eye baseline is the
80th percentile of the last 30 s of EAR. Eyes are *closed* below 0.75 × baseline and *open* again
above 0.85 × baseline; the gap between the two thresholds stops the reading from flickering.

- **blink:** a closure of 0.04–0.5 s
- **eyes_closed:** anything longer than a blink

**PERCLOS.** This is the share of time in the last 60 s that the eyes were closed, the measure
established by Wierwille et al. and the US FHWA. It is computed from time, not frame counts, so a
changing frame rate doesn't skew it. Like the standard P80 definition, it counts only eyes that are
mostly shut (EAR below 0.3 × baseline), not eyes narrowed by talking or squinting.

**Mouth aspect ratio (MAR)** on the inner lips (points 60–67):

```math
\mathrm{MAR} = \frac{\lVert p_{61} - p_{67} \rVert + \lVert p_{62} - p_{66} \rVert + \lVert p_{63} - p_{65} \rVert}{3\,\lVert p_{60} - p_{64} \rVert}
```

A **yawn** is MAR above 0.5 for at least 1.5 s. Talking opens the mouth only briefly, so it doesn't count.

**Head pose.** With MediaPipe, yaw and pitch come from the rotation matrix the model estimates. With
LBF, they come from `cv2.solvePnP`, which fits 6 landmarks to a generic 3D face. The neutral pose
learned in the first 3 s is subtracted.

- **Looking away:** |yaw| > 30°, or pitch below −20° (looking down) or above +25° (looking up).
- A face lost for up to 0.5 s in the middle of a head turn doesn't end the look-away.

**State machine.**

| state | triggered by (any of) |
|---|---|
| **DROWSY** | eyes closed for ≥ 1.5 s · PERCLOS ≥ 15% (after 20 s of data) · ≥ 3 yawns in 2 min |
| **DISTRACTED** | looking away for ≥ 2 s · no face for ≥ 2 s |
| **ALERT** | none of the above |

- DROWSY takes priority over DISTRACTED.
- A move to a more severe state happens at once.
- A move back to a calmer state waits until the condition has been gone for 1.5 s, so the state
  doesn't flicker.
- In the alarm states, an **880 Hz beep** (300 ms) plays at most every 2 s. It uses `winsound.Beep`
  on Windows and the terminal bell elsewhere.

### Why two landmark backends?

The plan was to use OpenCV's Facemark LBF, because it ships with `opencv-contrib-python` and works on
Python 3.13 / Windows. On closed eyes, though, LBF tends to draw an *open* eye contour above the
lid. It was trained mostly on open eyes. The result is that EAR barely drops during a blink (in a spot
check, median 0.40 with eyes closed against 0.25 open). MediaPipe's eyelid points follow the lid (about
0.02 closed against 0.23 open), so it became the default. LBF stays available as a faster option and
for comparison:

| landmarks | blink F1 | eye-closure F1 | look-away F1 | FPS (1280×720) |
|---|---:|---:|---:|---:|
| **MediaPipe** (default) | **90%** | **89%** | **100%** | 27–47 |
| LBF | 49% | 54% | 29% | 49–75 |

## Configuration

Every threshold lives in [`src/ddm/default.toml`](src/ddm/default.toml), with comments. To change
them, run `ddm config > my.toml`, edit the copy and pass `--config my.toml`. Keys you leave out keep
their defaults. Unknown keys or wrong types fail with the key's name. These are the settings you're
most likely to change:

| key | default | meaning |
|---|---|---|
| `landmarks.backend` | `"mediapipe"` | `"mediapipe"` or `"lbf"` |
| `eyes.close_ratio` / `open_ratio` | 0.75 / 0.85 | closed / open again, relative to the open-eye EAR |
| `perclos.threshold` | 0.15 | DROWSY when PERCLOS ≥ this |
| `perclos.closed_ratio` | 0.3 | what counts as "closed" for PERCLOS |
| `mouth.open_threshold`, `min_yawn` | 0.5, 1.5 s | yawn |
| `headpose.yaw_limit`, `pitch_down_limit` | 30°, 20° | looking away |
| `state.eyes_closed_seconds` | 1.5 s | DROWSY on a continuous closure |
| `state.look_away_seconds`, `no_face_seconds` | 2.0 s | DISTRACTED |
| `state.recover_seconds` | 1.5 s | time before going back to a calmer state |
| `alert.frequency`, `duration_ms`, `cooldown` | 880 Hz, 300 ms, 2 s | the beep |

## Offline mode and report

`ddm run video.mp4 -o out/` writes:

- `frames.csv`: one row per frame with t, face, EAR, MAR, yaw, pitch, roll, PERCLOS, blink and yawn
  counts, state and reasons
- `events.csv`: blinks, eyes closed, yawns, look-aways, no-face stretches and DROWSY / DISTRACTED
  episodes, each with start, end, duration and peak value
- `report.html`: one self-contained file with summary numbers, an event table and the charts

![report timeline: EAR, MAR, head pose and PERCLOS over time with the state bands](docs/report_timeline.png)

<sub>Report timeline for the interview_baek evaluation clip (FC SEOUL, CC BY 3.0). The deep EAR dips
are blinks. The head turn at 33 s shows as yaw −50°; the face is briefly lost during the turn. The
DROWSY band at 38.5 s is a false alarm: the player looks down with lowered lids for 1.9 s.</sub>

## Results

The full numbers, failure analysis and method are in [eval/results.md](eval/results.md).

There are **9 openly licensed clips** from Wikimedia Commons, 3.6 minutes in total:

- 7 short expression clips (blinking, rolling eyes, smiling, surprise, frowning, moving towards and
  away from the camera)
- 2 post-match interviews (talking, with one head turn and one bow)

I labelled the events by hand. A detected event matches a labelled one if they overlap, with a
tolerance of ±0.3 s. To reproduce:

```bash
python scripts/fetch_eval_clips.py     # downloads the clips (not stored in the repo), checks SHA-256
ddm eval --landmarks both
```

| event (MediaPipe, default) | labelled | detected | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|
| blink | 22 | 20 | 95% | 86% | 90% |
| eye closure (blink or eyes closed) | 23 | 24 | 88% | 91% | 89% |
| look-away | 2 | 2 | 100% | 100% | 100% |
| yawn | 0 | 0 | – | – | – |

- **Yawns:** no false yawns in 3.6 minutes of talking, smiling and surprised faces. There is no
  recall figure, because I couldn't find an openly licensed yawn video.
- **Alarms:** one false DROWSY alarm (1.9 s) on people who are all awake.

**Speed** on a Windows 11 laptop (Intel Core i5-1335U, CPU only, Python 3.13), as the range over
several runs:

| landmarks | input | ms / frame | FPS |
|---|---|---:|---:|
| MediaPipe | 1280×720 | 21–38 | 27–47 |
| MediaPipe | 640×360 | 20–29 | 35–50 |
| LBF | 1280×720 | 13–20 | 49–75 |
| LBF | 640×360 | 13–18 | 55–75 |

A MediaPipe frame takes about 9–13 ms in YuNet, 11–15 ms in the landmarker, and under 1 ms in the
signal and state logic. Both backends keep up with a 30 FPS webcam.

## Limitations

- **The evaluation is small and not of drivers.** It covers 9 clips, 23 eye closures and 2
  look-aways, filmed indoors or at a stadium, not in cars. I labelled them myself, and I tuned the
  thresholds on the same clips (there is no held-out set). Treat the numbers as a sanity check, not
  as benchmark results.
- **Yawn detection is not validated on real yawns.** I couldn't find any openly licensed yawn
  footage (see [SOURCES.md](SOURCES.md)). Yawns are covered only by unit tests on synthetic
  landmarks and by the absence of false yawns on talking faces.
- **Narrowed eyes look like closed eyes.** EAR can't tell drowsy eyes from a frown squint or a
  downward glance with lowered lids. These cause all 3 false eye-closure events and the one false
  DROWSY alarm. A real system would add gaze direction and an infrared camera.
- **The camera matters.** The system is tested on frontal, well-lit faces only. At night, behind
  sunglasses or with heavy glare, the landmarks degrade, because an ordinary webcam has no IR
  illumination.
- **Head pose is relative to the first 3 seconds.** If the driver isn't looking at the road during
  that time, the "neutral" pose is wrong. Restart, or set `headpose.calibrate_seconds = 0` for
  absolute angles.
- **The LBF model is research-only.** `lbfmodel.yaml` has no license upstream, and it was trained on
  300-W / iBUG data, whose terms restrict use to research. The default MediaPipe model is
  Apache-2.0.
- **This is not a safety device.** It is a portfolio and research project. Don't rely on it to keep
  anyone awake at the wheel.

## Privacy

- Live mode only shows frames on screen. It has no recording option, and a test checks that it writes
  no files.
- `.gitignore` blocks video files and the `recordings/`, `out/` and `eval/clips/` folders, so a
  recording can't be committed by accident.
- Every face in this repository comes from openly licensed third-party footage, listed with its
  author and license in [SOURCES.md](SOURCES.md).

## Development

```bash
pip install -r requirements-dev.txt && pip install -e .
pytest                                  # 144 tests; model tests skip if the models aren't cached
DDM_DOWNLOAD_MODELS=1 pytest --cov=ddm  # also downloads the models and runs end-to-end tests
```

The tests feed **synthetic landmarks** (eyes and mouths with a known EAR / MAR, faces projected at a
known yaw and pitch) into the real pipeline, so they need no camera and no video. A fake camera
covers `ddm live`. CI ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs:

- the unit tests on Ubuntu and Windows with Python 3.11–3.13
- a job that downloads the models (cached between runs) and runs the full suite, including
  end-to-end runs on a generated video; its coverage feeds the badge

```
src/ddm/
  detect.py      YuNet face detector
  landmarks.py   MediaPipe / LBF landmarkers, 478→68 mapping
  eyes.py        EAR, adaptive baseline, blink detector, PERCLOS
  mouth.py       MAR, yawn detector
  headpose.py    MediaPipe matrix / solvePnP head pose, neutral-pose calibration
  state.py       ALERT / DROWSY / DISTRACTED state machine
  pipeline.py    FrameAnalyzer: frame → FrameResult (vision and logic kept separate for testing)
  overlay.py     on-screen overlay       alert.py    beep with cooldown
  offline.py     video → CSVs            report.py   HTML report with charts
  evaluate.py    event matching, P/R/F1, benchmark
  config.py      TOML → dataclasses (default.toml)   models.py   download + SHA-256 cache
  cli.py         ddm live | run | report | eval | bench | config
eval/            clips.json (URLs + hashes), labels/, results.md
scripts/         fetch_eval_clips.py, make_demo_gif.py
```

## License

The code is MIT ([LICENSE](LICENSE)). Third-party models, clips and the demo GIF keep their own
licenses, listed in [SOURCES.md](SOURCES.md).
