"""Write annotated video as H.264 MP4 (plays in any browser), with an OpenCV fallback."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


class VideoWriter:
    def __init__(self, path: str | Path, fps: float, width: int, height: int):
        self.path = Path(path)
        # yuv420p needs even dimensions.
        self.w, self.h = width - width % 2, height - height % 2
        self._av = self._cv = None
        try:
            import av

            self._av = av.open(str(self.path), "w")
            self._stream = self._av.add_stream("h264", rate=max(1, int(round(fps))))
            self._stream.width, self._stream.height = self.w, self.h
            self._stream.pix_fmt = "yuv420p"
            self._stream.options = {"crf": "26", "preset": "veryfast"}
            self._vf = av.VideoFrame
        except Exception as e:  # noqa: BLE001 - PyAV missing or no H.264 encoder
            log.info("H.264 writer unavailable (%s); using OpenCV mp4v, which browsers may not play", e)
            if self._av is not None:
                self._av.close()
            self._av = None
            self._cv = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (self.w, self.h))

    def write(self, frame: np.ndarray) -> None:
        frame = frame[: self.h, : self.w]
        if self._av is not None:
            for packet in self._stream.encode(self._vf.from_ndarray(np.ascontiguousarray(frame), format="bgr24")):
                self._av.mux(packet)
        else:
            self._cv.write(frame)

    def close(self) -> None:
        if self._av is not None:
            for packet in self._stream.encode():
                self._av.mux(packet)
            self._av.close()
        elif self._cv is not None:
            self._cv.release()
