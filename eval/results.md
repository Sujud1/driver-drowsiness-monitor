# Evaluation results

Reproduce with:

```bash
python scripts/fetch_eval_clips.py          # downloads the 9 clips listed in eval/clips.json (SHA-256 checked)
ddm eval --landmarks both                    # accuracy tables below
ddm bench eval/clips/va_et_vient.webm --landmarks both --width 1280 --width 640
```

## Data

There are 9 openly licensed clips from Wikimedia Commons, 3.6 minutes in total (sources and licenses in
[../SOURCES.md](../SOURCES.md)):

- **7 expression clips** (one person, frontal, studio lighting): blinking, rolling eyes, moving
  towards and away from the camera, smiling, surprised, badly surprised, frowning. They have
  22 labelled blinks and 1 long eye closure, and serve as hard negatives for squints, eye rolls
  and frowns.
- **2 post-match interviews** (talking, frontal, outdoor light). Each has one labelled head
  movement (a turn and a bow). They serve as hard negatives for yawns and look-aways. Blinks are
  not labelled or scored on these two clips.

I labelled the events myself from face crops (every 0.5 s, and every 0.1 s around eye and head
movements). The crops were placed with YuNet boxes, so the labels don't depend on either landmark
model under test. Stretches where the right answer is unclear (for example the eyes rolled up
until only white shows) are marked `ignore`, and predictions inside them are not counted.

**Matching:** a prediction counts as a true positive if it overlaps an unmatched labelled event of
the same type, with a tolerance of ±0.3 s (one-to-one, greedy). `eye_closure` merges `blink` and
`eyes_closed`, so a long blink that is read as a short closure (or the reverse) still counts.

## Accuracy (default config)

### landmarks = mediapipe (default)

| event | labelled | detected | TP | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| blink | 22 | 20 | 19 | 95% | 86% | 90% |
| eyes_closed | 1 | 4 | 1 | 25% | 100% | 40% |
| eye_closure | 23 | 24 | 21 | 88% | 91% | 89% |
| yawn | 0 | 0 | 0 | n/a | n/a | n/a |
| look_away | 2 | 2 | 2 | 100% | 100% | 100% |

### landmarks = lbf

| event | labelled | detected | TP | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| blink | 22 | 15 | 9 | 60% | 41% | 49% |
| eyes_closed | 1 | 3 | 0 | 0% | 0% | n/a |
| eye_closure | 23 | 18 | 11 | 61% | 48% | 54% |
| yawn | 0 | 0 | 0 | n/a | n/a | n/a |
| look_away | 2 | 5 | 1 | 20% | 50% | 29% |

**Yawn: no false positives on 3.6 minutes of talking, smiling and surprised faces.** There is no
recall figure, because no openly licensed yawn video could be found (see SOURCES.md). Recall on
yawns is only covered by unit tests on synthetic landmarks.

### What goes wrong

- **The 3 false `eyes_closed` events (MediaPipe):**
  - **A frown squint** (frowning, 0.33–1.57 s).
  - **A downward glance with lowered lids** while moving towards the camera (va_et_vient, 4.57–5.40 s).
    In both of these the eyes really are narrow, and EAR can't tell "nearly shut because of an
    expression" apart from "shut because of drowsiness".
  - **Two blinks back to back at the start of the blinking clip** (0.00–0.70 s). The eye reopens for
    a single frame between them, the smoothed EAR never gets back above the open threshold, and the
    two blinks merge into one 0.7 s closure.
- **LBF on closed eyes:** the LBF model was trained mostly on open eyes. On a closed eye it often
  places an open-eye contour above the lid, so the measured EAR barely drops (median about 0.40 closed
  vs 0.25 open in a spot check). This is why MediaPipe is the default backend.
- **LBF look-aways:** head pose with LBF uses solvePnP on 6 landmarks. On frontal faces the solution
  sometimes flips between about ±28° yaw, which creates false look-aways. The MediaPipe backend uses
  the head transform it estimates itself, and that stays near 0° on frontal faces.

### Alarms on alert people

Nobody in these clips is drowsy, so every DROWSY alarm here is a false alarm. With the default
config, the 3.6 minutes of footage produce:

- **One DROWSY alarm** (1.9 s, interview_baek at 38.5 s). The player looks down with lowered lids
  for about 1.9 s, which reads as eyes closed for longer than `eyes_closed_seconds = 1.5`.
- **DISTRACTED** only during the outros where no face is visible (by design: no face for 2 s or more).

An earlier version counted every frame under the blink threshold towards PERCLOS. In that version
the same talking, squinting interviewee reached PERCLOS 17–23% and stayed DROWSY for the last 25 s.
PERCLOS now uses a stricter, P80-style closure (`perclos.closed_ratio = 0.3`: EAR below 30% of the
open-eye value). That gives 6.6% for this interviewee, while the blinking and eye-rolling clips stay
at 35% and 17%.

### Tuning disclosure

The thresholds were tuned on these same clips (there is no held-out set). In particular, the
following were all chosen while looking at these results:

- `eyes.combine = "max"`: both eyes must close, so one-eye squints are not counted.
- `eyes.baseline_warmup = 1.0`.
- `headpose.max_gap = 0.5`: the face is lost for 0.33 s mid-bow in interview_lee.
- `perclos.closed_ratio = 0.3`.

Expect lower numbers on new footage.

## Speed (CPU only)

Windows 11 laptop, 13th Gen Intel Core i5-1335U (12 logical CPUs), Python 3.13.3,
OpenCV 5.1, MediaPipe 1.5. The clip is `va_et_vient` (1280×720), 300 frames after 10 warm-up frames.
"Resolution" is the frame size given to the pipeline; YuNet itself always runs at ≤ 640 px.

This U-series CPU boosts and throttles, so timings vary by about ±30% between runs. The table gives
the range over 4 runs per backend. One more LBF run was dropped because another job was still
using the CPU (70 ms per frame).

| landmarks | resolution | total ms / frame | FPS |
|---|---|---:|---:|
| mediapipe | 1280×720 | 21–38 | 27–47 |
| mediapipe | 640×360 | 20–29 | 35–50 |
| lbf | 1280×720 | 13–20 | 49–75 |
| lbf | 640×360 | 13–18 | 55–75 |

A typical MediaPipe frame takes about 9–13 ms for detection (YuNet), 11–15 ms for landmarks (MediaPipe)
and less than 1 ms for signals and the state machine. Both backends run faster than a 30 FPS webcam on
this laptop.
