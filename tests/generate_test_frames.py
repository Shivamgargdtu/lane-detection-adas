"""
generate_test_frames.py
-----------------------
Generates synthetic road frames for 5 ADAS test scenarios WITHOUT needing
a real camera or CARLA running. Each scenario simulates a realistic condition
that a front-facing automotive camera might capture.

Scenarios
---------
1. normal       — Clear day, straight road, white lane markings
2. night        — Dark frame with low-visibility lanes
3. fog          — Heavy Gaussian noise + reduced contrast
4. sharp_curve  — Steeply angled lane lines (tight bend)
5. rain         — Vertical streak artifacts + darkened lanes

Usage
-----
    from tests.generate_test_frames import generate_all_scenarios
    frames = generate_all_scenarios()   # returns dict[scenario_name, list[np.ndarray]]
"""

import cv2
import numpy as np
from typing import Dict, List


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _blank_road(width: int = 640, height: int = 480, sky_color=(100, 160, 200),
                road_color=(60, 60, 60)) -> np.ndarray:
    """Create a base road frame: sky on top half, asphalt on bottom half."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    # Sky
    frame[:height // 2] = sky_color
    # Road
    frame[height // 2:] = road_color
    return frame


def _draw_lane_lines(frame: np.ndarray,
                     left_slope: float = -0.7,
                     right_slope: float = 0.7,
                     color=(255, 255, 255),
                     thickness: int = 4,
                     dashed: bool = False) -> np.ndarray:
    """
    Draw two lane lines converging toward a vanishing point.

    Parameters
    ----------
    left_slope / right_slope : controls how steep the lane lines are
    dashed                   : if True draws dashed centre markings
    """
    h, w = frame.shape[:2]
    out = frame.copy()

    vanish_x = w // 2
    vanish_y = int(h * 0.55)       # horizon / vanishing point

    # Left lane: from bottom-left up to vanishing point
    left_bottom_x = int(w * 0.15)
    # Right lane: from bottom-right up to vanishing point
    right_bottom_x = int(w * 0.85)

    cv2.line(out, (left_bottom_x, h), (vanish_x, vanish_y), color, thickness)
    cv2.line(out, (right_bottom_x, h), (vanish_x, vanish_y), color, thickness)

    if dashed:
        # Draw dashed centre line
        seg_len, gap = 30, 20
        x1, y1 = vanish_x, vanish_y
        x2, y2 = vanish_x, h
        total = h - vanish_y
        n_segs = total // (seg_len + gap)
        for i in range(n_segs):
            sy = vanish_y + i * (seg_len + gap)
            ey = sy + seg_len
            cv2.line(out, (vanish_x, sy), (vanish_x, ey), (255, 255, 0), 2)

    return out


def _add_horizon_line(frame: np.ndarray) -> np.ndarray:
    """Draw a faint horizon line for realism."""
    h, w = frame.shape[:2]
    cv2.line(frame, (0, int(h * 0.55)), (w, int(h * 0.55)), (80, 80, 80), 1)
    return frame


# ---------------------------------------------------------------------------
# Scenario generators  (each returns a list of N frames)
# ---------------------------------------------------------------------------

def _scenario_normal(n_frames: int = 10) -> List[np.ndarray]:
    """Clear daylight — optimal detection conditions."""
    frames = []
    for i in range(n_frames):
        f = _blank_road(sky_color=(120, 180, 220), road_color=(70, 70, 70))
        f = _draw_lane_lines(f, color=(230, 230, 230), thickness=5, dashed=True)
        f = _add_horizon_line(f)
        # Slight brightness variation per frame
        delta = np.random.randint(-5, 5)
        f = np.clip(f.astype(int) + delta, 0, 255).astype(np.uint8)
        frames.append(f)
    return frames


def _scenario_night(n_frames: int = 10) -> List[np.ndarray]:
    """Night driving — dark road, faint lane markings visible under headlights."""
    frames = []
    for i in range(n_frames):
        # Very dark base
        f = _blank_road(sky_color=(5, 5, 15), road_color=(20, 20, 20))
        # Faint lanes — reduced intensity
        f = _draw_lane_lines(f, color=(130, 130, 130), thickness=4)
        # Simulate headlight cone: brighten centre-bottom region
        h, w = f.shape[:2]
        headlight = np.zeros_like(f)
        cv2.ellipse(headlight, (w // 2, h), (w // 3, h // 2), 0, 0, 360, (40, 40, 30), -1)
        f = cv2.add(f, headlight)
        frames.append(f)
    return frames


def _scenario_fog(n_frames: int = 10) -> List[np.ndarray]:
    """Foggy conditions — heavy noise and reduced contrast."""
    frames = []
    for i in range(n_frames):
        f = _blank_road(sky_color=(200, 200, 200), road_color=(150, 150, 150))
        f = _draw_lane_lines(f, color=(180, 180, 180), thickness=3)
        # Add strong Gaussian noise to simulate fog scattering
        noise = np.random.normal(0, 35, f.shape).astype(np.int16)
        f = np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        # Flatten contrast (fog reduces dynamic range)
        f = cv2.addWeighted(f, 0.6, np.full_like(f, 200), 0.4, 0)
        frames.append(f)
    return frames


def _scenario_sharp_curve(n_frames: int = 10) -> List[np.ndarray]:
    """Sharp road bend — lanes diverge from standard perspective geometry."""
    frames = []
    h, w = 480, 640
    for i in range(n_frames):
        f = _blank_road(sky_color=(100, 160, 200), road_color=(65, 65, 65))
        # Override lane drawing for a left-curving road
        # Vanishing point is shifted left to simulate a left bend
        shift = 80 + i * 3   # animate slight curve progression
        vanish_x = w // 2 - shift
        vanish_y = int(h * 0.58)

        left_bottom_x = int(w * 0.05)
        right_bottom_x = int(w * 0.75)

        cv2.line(f, (left_bottom_x, h), (vanish_x, vanish_y), (230, 230, 230), 5)
        cv2.line(f, (right_bottom_x, h), (vanish_x, vanish_y), (230, 230, 230), 5)
        f = _add_horizon_line(f)
        frames.append(f)
    return frames


def _scenario_rain(n_frames: int = 10) -> List[np.ndarray]:
    """Rain — vertical streak artifacts and darkened/obscured lane markings."""
    frames = []
    for i in range(n_frames):
        f = _blank_road(sky_color=(50, 60, 70), road_color=(40, 40, 45))
        f = _draw_lane_lines(f, color=(160, 160, 160), thickness=3)
        h, w = f.shape[:2]
        # Draw random rain streaks
        n_drops = 120
        for _ in range(n_drops):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h - 15)
            length = np.random.randint(8, 20)
            alpha = np.random.randint(80, 180)
            cv2.line(f, (x, y), (x, y + length), (alpha, alpha, alpha + 20), 1)
        # Slight global darkening
        f = np.clip(f.astype(int) - 10, 0, 255).astype(np.uint8)
        frames.append(f)
    return frames


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

SCENARIO_GENERATORS = {
    "normal": _scenario_normal,
    "night": _scenario_night,
    "fog": _scenario_fog,
    "sharp_curve": _scenario_sharp_curve,
    "rain": _scenario_rain,
}


def generate_all_scenarios(n_frames_each: int = 10) -> Dict[str, List[np.ndarray]]:
    """
    Generate synthetic frames for all 5 scenarios.

    Returns
    -------
    dict mapping scenario name → list of BGR frames (numpy arrays)
    """
    return {
        name: gen_fn(n_frames_each)
        for name, gen_fn in SCENARIO_GENERATORS.items()
    }


def save_sample_frames(output_dir: str = "sample_frames", one_per_scenario: bool = True):
    """Save one or all frames per scenario to disk as PNG files."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    data = generate_all_scenarios()
    for scenario, frames in data.items():
        to_save = [frames[0]] if one_per_scenario else frames
        for i, frame in enumerate(to_save):
            path = os.path.join(output_dir, f"{scenario}_{i:03d}.png")
            cv2.imwrite(path, frame)
            print(f"  Saved: {path}")
