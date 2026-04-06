"""
carla_bridge.py
---------------
Optional CARLA Simulator integration for the lane detection pipeline.

CARLA is an open-source autonomous driving simulator. This module:
  1. Connects to a running CARLA server (localhost:2000 by default)
  2. Spawns a vehicle on a map
  3. Attaches a front-facing RGB camera sensor
  4. Streams camera frames into the LaneDetector in real time
  5. Saves annotated output frames and a detection log

HOW TO SET UP CARLA (one-time):
  1. Download CARLA from https://carla.org/  (v0.9.15 recommended)
  2. Extract and run:  ./CarlaUE4.sh   (Linux)  or  CarlaUE4.exe  (Windows)
  3. Install Python client:  pip install carla==0.9.15
  4. Then run this script:   python src/carla_bridge.py

This file is structured so that import does NOT fail if CARLA is not
installed — it degrades gracefully with a clear error message.

NOTE: CARLA requires a GPU and ~8 GB RAM. If you cannot run it locally,
the core pipeline (lane_detector.py + test_runner.py) is fully independent.
"""

import os
import sys
import time
import logging

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger(__name__)

# Graceful import guard for CARLA
try:
    import carla
    CARLA_AVAILABLE = True
except ImportError:
    CARLA_AVAILABLE = False
    log.warning(
        "CARLA Python package not found.\n"
        "  Install with:  pip install carla==0.9.15\n"
        "  Then start the CARLA server before running this script."
    )


class CarlaBridge:
    """
    Bridges CARLA simulator frames into the LaneDetector pipeline.

    Workflow
    --------
    connect()      → establish TCP connection to CARLA server
    setup_scene()  → spawn ego vehicle + RGB camera sensor
    run()          → main loop: capture frame → detect lanes → log result
    cleanup()      → destroy all actors before exit
    """

    # Camera intrinsics (matches a typical automotive front camera)
    CAMERA_WIDTH = 800
    CAMERA_HEIGHT = 600
    CAMERA_FOV = 90          # degrees
    CAMERA_POSITION = carla.Location(x=2.0, z=1.4) if CARLA_AVAILABLE else None

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        town: str = "Town04",          # Town04 has long straight highways — good for lanes
        output_dir: str = "results/carla",
        max_frames: int = 200,
    ):
        self.host = host
        self.port = port
        self.town = town
        self.output_dir = output_dir
        self.max_frames = max_frames

        self.client = None
        self.world = None
        self.vehicle = None
        self.camera = None
        self._frame_buffer = []        # stores raw numpy frames from CARLA callback

        os.makedirs(output_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self):
        """Connect to the CARLA server and load the chosen map."""
        if not CARLA_AVAILABLE:
            raise RuntimeError("CARLA not installed. See module docstring.")

        log.info(f"Connecting to CARLA at {self.host}:{self.port} ...")
        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(10.0)

        log.info(f"Loading map: {self.town}")
        self.world = self.client.load_world(self.town)

        # Set synchronous mode for deterministic frame capture
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / 30.0    # 30 FPS
        self.world.apply_settings(settings)

        log.info("CARLA connected. Synchronous mode: ON (30 FPS)")

    # ------------------------------------------------------------------
    # Scene setup
    # ------------------------------------------------------------------

    def setup_scene(self):
        """Spawn a vehicle and attach a front-facing RGB camera."""
        blueprint_lib = self.world.get_blueprint_library()

        # --- Vehicle ---
        vehicle_bp = blueprint_lib.filter("vehicle.tesla.model3")[0]
        spawn_points = self.world.get_map().get_spawn_points()
        spawn_tf = spawn_points[0]

        self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_tf)
        log.info(f"Spawned vehicle: {self.vehicle.type_id} at {spawn_tf.location}")

        # Set autopilot so the car drives itself through the map
        self.vehicle.set_autopilot(True)

        # --- Camera Sensor ---
        camera_bp = blueprint_lib.find("sensor.camera.rgb")
        camera_bp.set_attribute("image_size_x", str(self.CAMERA_WIDTH))
        camera_bp.set_attribute("image_size_y", str(self.CAMERA_HEIGHT))
        camera_bp.set_attribute("fov", str(self.CAMERA_FOV))

        camera_transform = carla.Transform(self.CAMERA_POSITION)
        self.camera = self.world.spawn_actor(
            camera_bp, camera_transform, attach_to=self.vehicle
        )
        log.info("RGB camera sensor attached to vehicle.")

        # Register the callback — CARLA calls this every frame
        self.camera.listen(self._on_camera_frame)

    # ------------------------------------------------------------------
    # Camera callback
    # ------------------------------------------------------------------

    def _on_camera_frame(self, image):
        """
        CARLA camera callback. Converts raw CARLA image to a BGR numpy array
        and appends to the frame buffer.

        CARLA image format: BGRA, shape (H, W, 4)
        """
        # Convert CARLA raw data → numpy BGRA → BGR
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))
        bgr = array[:, :, :3].copy()    # drop alpha channel
        self._frame_buffer.append(bgr)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        """
        Step the simulation tick-by-tick, run lane detection on each frame,
        and save annotated output.
        """
        # Import here to avoid circular dependency
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
        from src.lane_detector import LaneDetector
        detector = LaneDetector()

        import cv2
        import csv

        log.info(f"Starting main loop — capturing {self.max_frames} frames ...")
        records = []
        frame_id = 0

        while frame_id < self.max_frames:
            # Advance simulation by one tick
            self.world.tick()

            if not self._frame_buffer:
                continue

            # Consume latest frame
            frame = self._frame_buffer.pop(0)
            result = detector.process_frame(frame, frame_id=frame_id, scenario="carla_autopilot")

            records.append({
                "frame_id": frame_id,
                "lanes_detected": result.lanes_detected,
                "left_lane": result.left_lane_found,
                "right_lane": result.right_lane_found,
                "confidence": result.confidence_score,
            })

            # Save every 10th annotated frame to disk
            if frame_id % 10 == 0 and result.annotated_frame is not None:
                out_path = os.path.join(self.output_dir, f"frame_{frame_id:04d}.png")
                cv2.imwrite(out_path, result.annotated_frame)
                log.info(f"  Frame {frame_id:04d} | conf={result.confidence_score:.1f} | "
                         f"saved → {out_path}")

            frame_id += 1

        # Write CSV log
        csv_path = os.path.join(self.output_dir, "carla_detection_log.csv")
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)

        detected = sum(1 for r in records if r["lanes_detected"])
        log.info(f"\nDone. Processed {frame_id} frames.")
        log.info(f"Detection rate: {detected}/{frame_id} = {detected/frame_id:.1%}")
        log.info(f"Log saved → {csv_path}")
        log.info(f"Annotated frames → {self.output_dir}/")

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Destroy all spawned actors and restore async mode."""
        log.info("Cleaning up CARLA actors ...")
        if self.camera:
            self.camera.stop()
            self.camera.destroy()
        if self.vehicle:
            self.vehicle.destroy()
        if self.world:
            settings = self.world.get_settings()
            settings.synchronous_mode = False
            self.world.apply_settings(settings)
        log.info("Cleanup complete.")

    # ------------------------------------------------------------------
    # Context manager support  (with CarlaBridge(...) as bridge:)
    # ------------------------------------------------------------------

    def __enter__(self):
        self.connect()
        self.setup_scene()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.cleanup()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if not CARLA_AVAILABLE:
        print("\n  CARLA not installed. Cannot run CARLA bridge.")
        print("  The core pipeline works without CARLA — run main.py instead.\n")
        sys.exit(1)

    with CarlaBridge(
        host="127.0.0.1",
        port=2000,
        town="Town04",
        output_dir="results/carla",
        max_frames=200,
    ) as bridge:
        bridge.run()
