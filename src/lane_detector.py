"""
lane_detector.py
----------------
Core lane detection pipeline using OpenCV.
Implements: Grayscale → Gaussian Blur → Canny Edge Detection → ROI Masking → Hough Transform → Lane Overlay

Author : Shivam Garg
Project: ADAS Lane Detection Pipeline (SiL-style validation)
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class DetectionResult:
    """Holds per-frame detection output and metadata."""
    frame_id: int
    scenario: str
    lanes_detected: bool
    left_lane_found: bool
    right_lane_found: bool
    confidence_score: float          # 0.0 – 1.0 heuristic
    annotated_frame: Optional[np.ndarray] = None


class LaneDetector:
    """
    Real-time lane detection pipeline.

    Parameters
    ----------
    canny_low  : lower threshold for Canny edge detector
    canny_high : upper threshold for Canny edge detector
    hough_threshold : minimum votes for a Hough line
    min_line_length : minimum pixel length of a detected line segment
    max_line_gap    : maximum gap (px) to bridge two collinear segments
    """

    def __init__(
        self,
        canny_low: int = 50,
        canny_high: int = 150,
        hough_threshold: int = 20,
        min_line_length: int = 40,
        max_line_gap: int = 20,
    ):
        self.canny_low = canny_low
        self.canny_high = canny_high
        self.hough_threshold = hough_threshold
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap

    # ------------------------------------------------------------------
    # STEP 1 — Pre-processing
    # ------------------------------------------------------------------
    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """Convert to grayscale and apply Gaussian blur to suppress noise."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        return blurred

    # ------------------------------------------------------------------
    # STEP 2 — Edge Detection (Canny)
    # ------------------------------------------------------------------
    def _detect_edges(self, preprocessed: np.ndarray) -> np.ndarray:
        """Apply Canny edge detection."""
        edges = cv2.Canny(preprocessed, self.canny_low, self.canny_high)
        return edges

    # ------------------------------------------------------------------
    # STEP 3 — Region of Interest Masking
    # ------------------------------------------------------------------
    def _apply_roi(self, edges: np.ndarray) -> np.ndarray:
        """
        Mask out everything outside the trapezoidal road region.
        The ROI is defined as a trapezoid anchored to the bottom of the frame,
        narrowing toward the horizon — standard for front-facing camera setups.
        """
        h, w = edges.shape
        # Trapezoid vertices: bottom-left, top-left, top-right, bottom-right
        roi_vertices = np.array([[
            (int(w * 0.05), h),
            (int(w * 0.40), int(h * 0.58)),
            (int(w * 0.60), int(h * 0.58)),
            (int(w * 0.95), h),
        ]], dtype=np.int32)

        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, roi_vertices, 255)
        masked = cv2.bitwise_and(edges, mask)
        return masked

    # ------------------------------------------------------------------
    # STEP 4 — Hough Line Transform
    # ------------------------------------------------------------------
    def _hough_lines(self, masked_edges: np.ndarray) -> Optional[np.ndarray]:
        """Run probabilistic Hough transform to extract line segments."""
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1,
            theta=np.pi / 180,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap,
        )
        return lines  # shape: (N, 1, 4) or None

    # ------------------------------------------------------------------
    # STEP 5 — Lane Line Averaging (separate left / right by slope)
    # ------------------------------------------------------------------
    def _average_lane_lines(
        self, frame: np.ndarray, lines: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Separate raw Hough segments into left/right lanes by slope sign,
        then fit a single averaged line per side.

        Returns
        -------
        left_line  : (x1, y1, x2, y2) or None
        right_line : (x1, y1, x2, y2) or None
        """
        h, w = frame.shape[:2]
        left_pts, right_pts = [], []

        if lines is None:
            return None, None

        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 == x1:
                continue  # skip perfectly vertical lines (undefined slope)
            slope = (y2 - y1) / (x2 - x1)

            # Ignore nearly-horizontal lines (road markings are slanted)
            if abs(slope) < 0.3:
                continue

            if slope < 0:          # negative slope → left lane (image coords)
                left_pts.extend([(x1, y1), (x2, y2)])
            else:                   # positive slope → right lane
                right_pts.extend([(x1, y1), (x2, y2)])

        def fit_line(pts, y_bottom, y_top):
            if len(pts) < 2:
                return None
            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            try:
                poly = np.polyfit(ys, xs, 1)   # x as function of y
            except np.RankWarning:
                return None
            x_bottom = int(np.polyval(poly, y_bottom))
            x_top = int(np.polyval(poly, y_top))
            return np.array([x_bottom, y_bottom, x_top, y_top])

        y_bottom = h
        y_top = int(h * 0.58)

        left_line = fit_line(left_pts, y_bottom, y_top)
        right_line = fit_line(right_pts, y_bottom, y_top)
        return left_line, right_line

    # ------------------------------------------------------------------
    # STEP 6 — Draw Overlay
    # ------------------------------------------------------------------
    def _draw_lanes(
        self,
        frame: np.ndarray,
        left_line: Optional[np.ndarray],
        right_line: Optional[np.ndarray],
    ) -> np.ndarray:
        """Draw detected lane lines and a semi-transparent fill between them."""
        overlay = np.zeros_like(frame)
        annotated = frame.copy()

        if left_line is not None:
            x1, y1, x2, y2 = left_line
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 6)

        if right_line is not None:
            x1, y1, x2, y2 = right_line
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 6)

        # Fill lane polygon if both lines detected
        if left_line is not None and right_line is not None:
            lx1, ly1, lx2, ly2 = left_line
            rx1, ry1, rx2, ry2 = right_line
            pts = np.array([[lx1, ly1], [lx2, ly2], [rx2, ry2], [rx1, ry1]])
            cv2.fillPoly(overlay, [pts], (0, 200, 100))

        # Blend overlay with original frame (30% opacity for fill)
        annotated = cv2.addWeighted(annotated, 1.0, overlay, 0.3, 0)
        return annotated

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------
    def process_frame(
        self, frame: np.ndarray, frame_id: int = 0, scenario: str = "default"
    ) -> DetectionResult:
        """
        Run the full pipeline on a single BGR frame.

        Returns a DetectionResult with metadata and annotated frame.
        """
        preprocessed = self._preprocess(frame)
        edges = self._detect_edges(preprocessed)
        masked = self._apply_roi(edges)
        lines = self._hough_lines(masked)

        left_line, right_line = self._average_lane_lines(frame, lines)

        left_found = left_line is not None
        right_found = right_line is not None
        lanes_detected = left_found or right_found

        # Confidence heuristic: both lanes = 1.0, one lane = 0.5, none = 0.0
        confidence = 1.0 if (left_found and right_found) else (0.5 if lanes_detected else 0.0)

        annotated = self._draw_lanes(frame.copy(), left_line, right_line)

        # Overlay text metadata on frame
        color = (0, 255, 0) if lanes_detected else (0, 0, 255)
        status = f"Lanes: {'DETECTED' if lanes_detected else 'NOT DETECTED'}"
        cv2.putText(annotated, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(annotated, f"Scenario: {scenario}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(annotated, f"Confidence: {confidence:.1f}", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(annotated, f"Frame: {frame_id}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return DetectionResult(
            frame_id=frame_id,
            scenario=scenario,
            lanes_detected=lanes_detected,
            left_lane_found=left_found,
            right_lane_found=right_found,
            confidence_score=confidence,
            annotated_frame=annotated,
        )

    def process_video(self, video_path: str, output_path: Optional[str] = None, scenario: str = "video"):
        """
        Process every frame of a video file.

        Parameters
        ----------
        video_path  : path to input MP4/AVI
        output_path : if given, saves annotated video here
        scenario    : label to embed in results
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {video_path}")

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        results = []
        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = self.process_frame(frame, frame_id=frame_id, scenario=scenario)
            results.append(result)
            if writer and result.annotated_frame is not None:
                writer.write(result.annotated_frame)
            frame_id += 1

        cap.release()
        if writer:
            writer.release()

        return results
