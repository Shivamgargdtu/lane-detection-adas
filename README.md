# ADAS Lane Detection Pipeline — SiL Validation

A real-time lane detection pipeline built in Python and OpenCV, validated
through a **Software-in-the-Loop (SiL)** style test automation framework
across 5 adversarial driving scenarios.

Designed as a learning project demonstrating core ADAS SW development and
test concepts: sensor data processing, edge detection, Hough transform,
structured test automation, and pass/fail reporting.

---

## Project Structure

```
lane-detection-adas/
├── src/
│   ├── lane_detector.py      # Core detection pipeline (Canny + Hough)
│   ├── test_runner.py        # SiL-style test automation + CSV reporting
│   └── carla_bridge.py       # Optional: CARLA simulator integration
├── tests/
│   └── generate_test_frames.py   # Synthetic frame generator (5 scenarios)
├── results/                  # Auto-created: CSV reports + annotated frames
├── main.py                   # Entry point
└── requirements.txt
```

---

## Detection Pipeline

Each frame passes through 6 stages:

```
BGR Frame
    │
    ▼
[1] Grayscale + Gaussian Blur       ← noise suppression
    │
    ▼
[2] Canny Edge Detection            ← gradient-based edge map
    │
    ▼
[3] ROI Masking (trapezoid)         ← isolate road region
    │
    ▼
[4] Hough Line Transform            ← extract line segments
    │
    ▼
[5] Lane Averaging (slope split)    ← separate left/right, fit single line
    │
    ▼
[6] Annotated Frame + DetectionResult
```

---

## Test Automation (SiL Workflow)

The `test_runner.py` module simulates a SiL validation loop:

| Scenario     | Condition                          | Min Detection Rate | Min Confidence |
|--------------|------------------------------------|--------------------|----------------|
| normal       | Clear daylight, straight road      | 90%                | 0.8            |
| night        | Dark, headlight illumination       | 60%                | 0.4            |
| fog          | Heavy noise, reduced contrast      | 50%                | 0.3            |
| sharp_curve  | Left-curving road                  | 60%                | 0.4            |
| rain         | Vertical streak artifacts          | 60%                | 0.4            |

Each frame receives a **PASS/FAIL** verdict. Scenario-level result is
computed against the criteria above. A CSV report is saved to `results/`.

**Why does fog fail?**
Canny edge detection degrades severely when contrast collapses (as in fog).
This is a known limitation of gradient-based methods — real ADAS systems
supplement optical cameras with radar/lidar precisely because of this.
Discussing this in an interview demonstrates system-level thinking.

---

## Setup & Usage

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the full test suite (SiL validation)

```bash
python main.py
# or
python main.py test
```

Outputs:
- `results/test_report_<timestamp>.csv` — per-frame log + scenario summary
- `results/annotated/` — annotated PNG frame for every test frame

### Interactive demo (OpenCV window)

```bash
python main.py demo
# Press any key to advance scenarios, 'q' to quit
```

### Run on your own dashcam/road video

```bash
python main.py video path/to/road_footage.mp4
# Saves annotated video to results/
```

---

## CARLA Integration (Optional)

`src/carla_bridge.py` integrates with the
[CARLA autonomous driving simulator](https://carla.org/) (v0.9.15).

When CARLA is running, it:
1. Spawns a Tesla Model 3 on Town04 (highway map)
2. Attaches a front-facing 800×600 RGB camera
3. Streams frames into the LaneDetector in sync with the simulation tick
4. Saves annotated frames + detection log CSV to `results/carla/`

**Setup CARLA (one-time):**
```bash
# 1. Download from https://carla.org/  (Linux recommended)
# 2. Launch server:
./CarlaUE4.sh

# 3. Install Python client:
pip install carla==0.9.15

# 4. Run bridge:
python src/carla_bridge.py
```

The rest of the project works fully without CARLA installed.

---

## Key Design Decisions

**Why Hough transform over a CNN?**
Hough is deterministic, interpretable, and runs on CPU with no training data.
It directly maps to classical ADAS prototype pipelines before deep learning
integration. A neural approach (e.g. LaneNet, UFLD) would be the next step.

**Why SiL instead of HiL?**
HiL (Hardware-in-the-Loop) requires physical ECU hardware connected via CAN.
SiL runs the SW under test against simulated sensor input — faster iteration,
no hardware dependency, suitable for early-stage validation.

**Confidence scoring heuristic:**
```
both lanes detected  → 1.0
one lane detected    → 0.5
no lanes detected    → 0.0
```
In production, confidence would be derived from line fit residuals,
lane width plausibility, and temporal consistency across frames.

---

## Technologies

| Tool / Library  | Role                                      |
|-----------------|-------------------------------------------|
| Python 3.10+    | Core language                             |
| OpenCV 4.8      | Image processing, Canny, Hough, rendering |
| NumPy           | Array ops, polynomial fitting             |
| CARLA 0.9.15    | Autonomous driving simulator (optional)   |
| Git             | Version control                           |

---

## Author

Shivam Garg — Delhi Technological University  
B.Tech Engineering Physics, Minor CS  
[GitHub](https://github.com/shivamgargdtu) · [LinkedIn](https://linkedin.com/in/shivam-garg-sg)
