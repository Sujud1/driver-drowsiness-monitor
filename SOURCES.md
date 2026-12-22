# Sources and licenses

This repository contains **no recordings of the author** and no webcam footage.
Everything below is third-party material: pretrained models are downloaded on
first use into `~/.cache/driver-drowsiness-monitor/` (verified by SHA-256), and
evaluation clips are downloaded on demand by `scripts/fetch_eval_clips.py` into
`eval/clips/` (ignored by git). Only the two files in `docs/` are derived works
stored in the repo; their licenses are stated below.

## Models

| Model | Used for | Source | License / terms |
|---|---|---|---|
| YuNet `face_detection_yunet_2023mar.onnx` | face detection | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| MediaPipe Face Landmarker `face_landmarker.task` (float16, v1) | 478 face landmarks (default backend) | [Google MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Apache-2.0 (per the MediaPipe models page) |
| Facemark LBF `lbfmodel.yaml` | 68 face landmarks (`lbf` backend) | [kurnianggoro/GSOC2017](https://github.com/kurnianggoro/GSOC2017) (OpenCV GSoC 2017) | No license file in the upstream repository. Trained on the 300-W / iBUG data, whose terms restrict use to research. Treat this backend as research-only. |

## Evaluation clips (downloaded on demand, not committed)

All from Wikimedia Commons. Hashes and download URLs are pinned in
[`eval/clips.json`](eval/clips.json). Labels in [`eval/labels/`](eval/labels/)
are my own annotations of these clips. The two FC SEOUL clips are post-match
player interviews (frontal, talking) used as hard negatives for yawns and look-aways,
each with one labelled head movement.

| Clip id | Commons file | Author | License |
|---|---|---|---|
| blinking | [20140529 - Blinking.webm](https://commons.wikimedia.org/wiki/File:20140529_-_Blinking.webm) | Clément Bucco-Lechat (User:Pleclown) | CC BY-SA 3.0 |
| rolling_eyes | [20140529 - Rolling eyes.webm](https://commons.wikimedia.org/wiki/File:20140529_-_Rolling_eyes.webm) | Clément Bucco-Lechat (User:Pleclown) | CC BY-SA 3.0 |
| va_et_vient | [20140529 - Va et vient.webm](https://commons.wikimedia.org/wiki/File:20140529_-_Va_et_vient.webm) | Clément Bucco-Lechat (User:Pleclown) | CC BY-SA 3.0 |
| smiling | [20140529 - Smiling.webm](https://commons.wikimedia.org/wiki/File:20140529_-_Smiling.webm) | Clément Bucco-Lechat (User:Pleclown) | CC BY-SA 3.0 |
| surprised | [20140529 - Surprised.webm](https://commons.wikimedia.org/wiki/File:20140529_-_Surprised.webm) | Clément Bucco-Lechat (User:Pleclown) | CC BY-SA 3.0 |
| badly_surprised | [20140529 - Badly surprised.webm](https://commons.wikimedia.org/wiki/File:20140529_-_Badly_surprised.webm) | Clément Bucco-Lechat (User:Pleclown) | CC BY-SA 3.0 |
| frowning | [20140529 - Frowning.webm](https://commons.wikimedia.org/wiki/File:20140529_-_Frowning.webm) | Clément Bucco-Lechat (User:Pleclown) | CC BY-SA 3.0 |
| interview_baek | [(피치캠) 만점 활약 백상훈의 승리 소감! 서울 1-0 포항 (2021.7.24).webm](https://commons.wikimedia.org/wiki/File:%28%ED%94%BC%EC%B9%98%EC%BA%A0%29_%EB%A7%8C%EC%A0%90_%ED%99%9C%EC%95%BD_%EB%B0%B1%EC%83%81%ED%9B%88%EC%9D%98_%EC%8A%B9%EB%A6%AC_%EC%86%8C%EA%B0%90!_%EC%84%9C%EC%9A%B8_1-0_%ED%8F%AC%ED%95%AD_%282021.7.24%29.webm) | FC SEOUL (published on their YouTube channel under CC BY; uploaded to Commons by User:Explicit) | CC BY 3.0 |
| interview_lee | [(피치캠) 무실점 활약 이한범의 경기 소감 서울 0-0 울산 (2021.7.31).webm](https://commons.wikimedia.org/wiki/File:%28%ED%94%BC%EC%B9%98%EC%BA%A0%29_%EB%AC%B4%EC%8B%A4%EC%A0%90_%ED%99%9C%EC%95%BD_%EC%9D%B4%ED%95%9C%EB%B2%94%EC%9D%98_%EA%B2%BD%EA%B8%B0_%EC%86%8C%EA%B0%90_%EC%84%9C%EC%9A%B8_0-0_%EC%9A%B8%EC%82%B0_%282021.7.31%29.webm) | FC SEOUL (published on their YouTube channel under CC BY; uploaded to Commons by User:Explicit) | CC BY 3.0 |

## Derived files in this repository

| File | Made from | License |
|---|---|---|
| `docs/demo.gif` | Frames of the blinking, rolling_eyes (Clément Bucco-Lechat, CC BY-SA 3.0) and interview_baek (FC SEOUL, CC BY 3.0) clips above. The clips were downscaled to 640 px wide and cut (blinking 0.8-3.8 s, rolling_eyes 5.6 s to end, interview_baek 32.0-35.6 s), then the analysis overlay and a credit line were drawn on them. Built by `scripts/make_demo_gif.py`. | CC BY-SA 3.0 (follows the share-alike source) |
| `docs/report_timeline.png` | A chart of the measurements (EAR, MAR, head pose, PERCLOS) computed from the interview_baek clip. It contains no frames from the video. | CC BY 3.0, attribution FC SEOUL |

## Searched but not found

No openly licensed (public-domain / CC) video of an adult **yawning** to camera
could be found on Wikimedia Commons or with verifiable licensing elsewhere
(Internet Archive license fields are set by uploaders and were often wrong, so
they were not used). Yawn detection is therefore covered by unit tests on
synthetic landmarks and by false-positive checks on talking/expressive clips,
but not by real yawn recordings. See the README's limitations.
