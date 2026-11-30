import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ppe_detection.classes import ClassMap  # noqa: E402
from ppe_detection.detector import RawDetections  # noqa: E402

VOX_NAMES = {0: "Hardhat", 1: "Mask", 2: "NO-Hardhat", 3: "NO-Mask", 4: "NO-Safety Vest",
             5: "Person", 6: "Safety Cone", 7: "Safety Vest", 8: "machinery", 9: "vehicle"}


class FakeDetector:
    """Stands in for the YOLO model: returns scripted boxes, so tests need no weights."""

    name = "fake.pt"
    device = "cpu"
    imgsz = 640

    def __init__(self, script=None):
        self.class_map = ClassMap.from_names(VOX_NAMES)
        # Default: one worker at x 100-200, wearing a vest but no helmet.
        self.script = script or (lambda frame: [
            ([100, 50, 200, 350], 0.9, 5),   # Person
            ([120, 130, 180, 250], 0.8, 7),  # Safety Vest
            ([125, 50, 175, 90], 0.7, 2),    # NO-Hardhat
        ])

    def detect(self, frame):
        rows = self.script(frame)
        if not rows:
            return RawDetections.empty()
        return RawDetections(
            xyxy=np.array([r[0] for r in rows], float),
            conf=np.array([r[1] for r in rows], float),
            class_id=np.array([r[2] for r in rows], int),
        )


@pytest.fixture
def fake_detector():
    return FakeDetector()


def make_video(path: Path, seconds: float = 4.0, fps: int = 10, size=(320, 400)) -> Path:
    import cv2

    w, h = size
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(int(seconds * fps)):
        img = np.full((h, w, 3), 120, np.uint8)
        cv2.rectangle(img, (100, 50), (200, 350), (60, 60, 60), -1)
        vw.write(img)
    vw.release()
    return path
