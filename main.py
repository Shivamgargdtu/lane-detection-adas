"""
main.py
-------
Main entry point for the ADAS Lane Detection Pipeline.

Modes
-----
1. test   (default) — Run SiL-style test automation across 5 synthetic scenarios
2. demo             — Show live annotated output in an OpenCV window
3. video <path>     — Run detection on a custom MP4/AVI file

Usage
-----
    python main.py              # runs the full test suite
    python main.py demo         # interactive demo window
    python main.py video road.mp4
"""

import sys
import os


def run_tests():
    """Run the SiL test suite across all 5 synthetic scenarios."""
    from src.test_runner import TestRunner
    runner = TestRunner(output_dir="results", n_frames=10)
    runner.run()


def run_demo():
    """
    Interactive demo: generates one frame per scenario and shows them
    in an OpenCV window with annotations. Press any key to advance.
    """
    import cv2
    from src.lane_detector import LaneDetector
    from tests.generate_test_frames import generate_all_scenarios

    detector = LaneDetector()
    frames_by_scenario = generate_all_scenarios(n_frames_each=1)

    print("\n[DEMO] Showing annotated frames — press any key to advance, 'q' to quit.\n")

    for scenario_name, frames in frames_by_scenario.items():
        frame = frames[0]
        result = detector.process_frame(frame, frame_id=0, scenario=scenario_name)
        annotated = result.annotated_frame

        window_title = f"ADAS Lane Detection | Scenario: {scenario_name}"
        cv2.imshow(window_title, annotated)
        print(f"  Showing: {scenario_name} | conf={result.confidence_score:.1f} | "
              f"{'DETECTED' if result.lanes_detected else 'NOT DETECTED'}")

        key = cv2.waitKey(0)
        cv2.destroyWindow(window_title)
        if key == ord("q"):
            break

    cv2.destroyAllWindows()
    print("\nDemo complete.\n")


def run_video(video_path: str):
    """Run lane detection on a real video file and save annotated output."""
    import cv2
    from src.lane_detector import LaneDetector

    if not os.path.exists(video_path):
        print(f"  ERROR: File not found: {video_path}")
        sys.exit(1)

    os.makedirs("results", exist_ok=True)
    base = os.path.splitext(os.path.basename(video_path))[0]
    output_path = os.path.join("results", f"{base}_annotated.mp4")

    detector = LaneDetector()
    print(f"\n[VIDEO] Processing: {video_path}")
    results = detector.process_video(video_path, output_path=output_path, scenario="custom_video")

    detected = sum(1 for r in results if r.lanes_detected)
    total = len(results)
    print(f"  Processed {total} frames | Detection rate: {detected}/{total} = {detected/total:.1%}")
    print(f"  Annotated video saved → {output_path}\n")


# ---------------------------------------------------------------------------
# CLI dispatch
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"

    if mode == "test":
        run_tests()
    elif mode == "demo":
        run_demo()
    elif mode == "video":
        if len(sys.argv) < 3:
            print("Usage: python main.py video <path_to_video.mp4>")
            sys.exit(1)
        run_video(sys.argv[2])
    else:
        print(f"Unknown mode: {mode}")
        print("Usage: python main.py [test|demo|video <path>]")
        sys.exit(1)
