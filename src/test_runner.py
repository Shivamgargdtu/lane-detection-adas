"""
test_runner.py
--------------
SiL-style test automation script for the lane detection pipeline.

Simulates a Software-in-the-Loop (SiL) validation workflow:
  - Defines pass/fail criteria per scenario
  - Runs the LaneDetector over each synthetic scenario
  - Logs per-frame pass/fail results
  - Generates a structured CSV test report
  - Prints a human-readable summary table to stdout

This mirrors how ADAS features are validated in automotive development:
test cases are defined upfront, the SW under test is exercised across
scenarios, and results are logged for traceability (ASPICE / ISO 26262).

Usage
-----
    python src/test_runner.py
    # → writes results/test_report_<timestamp>.csv
    # → saves annotated frames to results/annotated/
"""

import csv
import os
import sys
import time
from datetime import datetime
from typing import Dict, List

import cv2
import numpy as np

# Allow running from project root or src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.lane_detector import LaneDetector, DetectionResult
from tests.generate_test_frames import generate_all_scenarios


# ---------------------------------------------------------------------------
# Test Case Definitions
# ---------------------------------------------------------------------------
# Each entry defines the MINIMUM pass criteria for that scenario.
# confidence_threshold: minimum acceptable confidence score (0.0–1.0)
# min_detection_rate  : what fraction of frames must have lanes_detected=True

TEST_CASES: Dict[str, Dict] = {
    "normal": {
        "description": "Clear daylight, straight road",
        "confidence_threshold": 0.8,
        "min_detection_rate": 0.90,   # expect near-perfect detection
    },
    "night": {
        "description": "Night driving with headlights",
        "confidence_threshold": 0.4,
        "min_detection_rate": 0.60,   # harder; relaxed threshold
    },
    "fog": {
        "description": "Heavy fog, reduced contrast",
        "confidence_threshold": 0.3,
        "min_detection_rate": 0.50,
    },
    "sharp_curve": {
        "description": "Sharp left curve",
        "confidence_threshold": 0.4,
        "min_detection_rate": 0.60,
    },
    "rain": {
        "description": "Rain with streak artifacts",
        "confidence_threshold": 0.4,
        "min_detection_rate": 0.60,
    },
}


# ---------------------------------------------------------------------------
# TestRunner
# ---------------------------------------------------------------------------

class TestRunner:
    """
    Orchestrates the SiL test loop:
      1. Generate synthetic frames for each scenario
      2. Run LaneDetector on every frame
      3. Evaluate pass/fail per frame and per scenario
      4. Write CSV report and save annotated frames
    """

    def __init__(self, output_dir: str = "results", n_frames: int = 10):
        self.output_dir = output_dir
        self.n_frames = n_frames
        self.detector = LaneDetector()
        self.annotated_dir = os.path.join(output_dir, "annotated")
        os.makedirs(self.annotated_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Core test loop
    # ------------------------------------------------------------------

    def run_all(self) -> List[Dict]:
        """
        Run all scenarios and return a flat list of per-frame result dicts.
        """
        print("\n" + "=" * 65)
        print("  ADAS LANE DETECTION — SiL TEST RUNNER")
        print("=" * 65)

        all_frames = generate_all_scenarios(n_frames_each=self.n_frames)
        all_records: List[Dict] = []

        for scenario_name, frames in all_frames.items():
            tc = TEST_CASES.get(scenario_name, {})
            conf_thresh = tc.get("confidence_threshold", 0.5)
            print(f"\n[SCENARIO] {scenario_name.upper():15s} | {tc.get('description', '')}")
            print(f"           Criteria → confidence ≥ {conf_thresh:.1f}, "
                  f"detection rate ≥ {tc.get('min_detection_rate', 0.5) * 100:.0f}%")
            print("  " + "-" * 55)

            for frame_id, frame in enumerate(frames):
                result: DetectionResult = self.detector.process_frame(
                    frame, frame_id=frame_id, scenario=scenario_name
                )

                # Per-frame pass/fail
                frame_pass = (
                    result.confidence_score >= conf_thresh and result.lanes_detected
                )

                record = {
                    "scenario": scenario_name,
                    "frame_id": frame_id,
                    "lanes_detected": result.lanes_detected,
                    "left_lane": result.left_lane_found,
                    "right_lane": result.right_lane_found,
                    "confidence": round(result.confidence_score, 2),
                    "pass_fail": "PASS" if frame_pass else "FAIL",
                }
                all_records.append(record)

                status_icon = "✓" if frame_pass else "✗"
                print(f"  Frame {frame_id:03d} | conf={result.confidence_score:.1f} | "
                      f"L={'Y' if result.left_lane_found else 'N'} "
                      f"R={'Y' if result.right_lane_found else 'N'} | "
                      f"{status_icon} {record['pass_fail']}")

                # Save annotated frame
                out_path = os.path.join(
                    self.annotated_dir, f"{scenario_name}_frame_{frame_id:03d}.png"
                )
                if result.annotated_frame is not None:
                    cv2.imwrite(out_path, result.annotated_frame)

        return all_records

    # ------------------------------------------------------------------
    # Evaluation + reporting
    # ------------------------------------------------------------------

    def evaluate_and_report(self, records: List[Dict]) -> str:
        """
        Aggregate per-frame records into per-scenario summaries,
        evaluate against TEST_CASES criteria, write CSV, print table.

        Returns path to the CSV report.
        """
        # Group by scenario
        from collections import defaultdict
        by_scenario: Dict[str, List[Dict]] = defaultdict(list)
        for r in records:
            by_scenario[r["scenario"]].append(r)

        print("\n" + "=" * 65)
        print("  TEST SUMMARY")
        print("=" * 65)
        header = f"{'Scenario':<16} {'Frames':>6} {'Detected':>8} {'Det.Rate':>9} {'AvgConf':>8} {'Result':<8}"
        print(header)
        print("-" * 65)

        scenario_summaries = []
        all_pass = True

        for scenario_name, recs in by_scenario.items():
            total = len(recs)
            detected = sum(1 for r in recs if r["lanes_detected"])
            det_rate = detected / total if total else 0.0
            avg_conf = sum(r["confidence"] for r in recs) / total if total else 0.0

            tc = TEST_CASES.get(scenario_name, {})
            min_rate = tc.get("min_detection_rate", 0.5)
            min_conf = tc.get("confidence_threshold", 0.5)

            scenario_pass = det_rate >= min_rate and avg_conf >= min_conf
            if not scenario_pass:
                all_pass = False

            result_str = "PASS ✓" if scenario_pass else "FAIL ✗"
            print(f"{scenario_name:<16} {total:>6} {detected:>8} {det_rate:>8.1%} "
                  f"{avg_conf:>8.2f} {result_str:<8}")

            scenario_summaries.append({
                "scenario": scenario_name,
                "total_frames": total,
                "detected_frames": detected,
                "detection_rate": round(det_rate, 4),
                "avg_confidence": round(avg_conf, 4),
                "min_det_rate_required": min_rate,
                "min_conf_required": min_conf,
                "scenario_result": "PASS" if scenario_pass else "FAIL",
            })

        print("-" * 65)
        overall = "ALL SCENARIOS PASSED ✓" if all_pass else "SOME SCENARIOS FAILED ✗"
        print(f"\nOverall: {overall}\n")

        # Write CSV
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = os.path.join(self.output_dir, f"test_report_{timestamp}.csv")

        with open(csv_path, "w", newline="") as f:
            # Section 1: per-frame log
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            f.write("# PER-FRAME LOG\n")
            writer.writeheader()
            writer.writerows(records)

            # Section 2: scenario summary
            f.write("\n# SCENARIO SUMMARY\n")
            sum_writer = csv.DictWriter(f, fieldnames=list(scenario_summaries[0].keys()))
            sum_writer.writeheader()
            sum_writer.writerows(scenario_summaries)

        print(f"  Report saved → {csv_path}")
        print(f"  Annotated frames → {self.annotated_dir}/\n")
        return csv_path

    def run(self) -> str:
        """Full end-to-end: run tests + write report. Returns CSV path."""
        start = time.time()
        records = self.run_all()
        csv_path = self.evaluate_and_report(records)
        elapsed = time.time() - start
        print(f"  Total runtime: {elapsed:.2f}s")
        return csv_path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    runner = TestRunner(output_dir="results", n_frames=10)
    runner.run()
