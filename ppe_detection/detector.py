"""The model behind one small interface, so another detector can be swapped in later."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .classes import ClassMap
from .config import ModelConfig
from .weights import resolve

log = logging.getLogger(__name__)


@dataclass
class RawDetections:
    xyxy: np.ndarray  # (N, 4) float
    conf: np.ndarray  # (N,) float
    class_id: np.ndarray  # (N,) int

    @classmethod
    def empty(cls) -> "RawDetections":
        return cls(np.zeros((0, 4), float), np.zeros(0, float), np.zeros(0, int))


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001 - torch missing or broken: fall back to CPU
        pass
    return "cpu"


class Detector:
    """Ultralytics YOLO model (.pt, .onnx or an OpenVINO folder)."""

    def __init__(self, cfg: ModelConfig, allow_download: bool = True):
        from ultralytics import YOLO

        path, default_imgsz = resolve(cfg.weights, allow_download=allow_download)
        self.path = path
        self.imgsz = int(cfg.imgsz or default_imgsz or 640)
        self.device = pick_device(cfg.device)
        self.conf = cfg.conf
        self.iou = cfg.iou
        self.model = YOLO(str(path), task="detect")
        self.half = self.device.startswith("cuda") and path.suffix == ".pt"
        names = self.model.names or {}
        self.class_map = ClassMap.from_names(dict(names))
        self.name = path.name
        log.info("Loaded %s on %s (imgsz %d, %d classes)", path.name, self.device, self.imgsz, len(names))

    def detect(self, frame: np.ndarray) -> RawDetections:
        kw = {"half": True} if self.half else {}
        res = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=self.device, verbose=False, **kw
        )[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return RawDetections.empty()
        return RawDetections(
            xyxy=b.xyxy.cpu().numpy().astype(float),
            conf=b.conf.cpu().numpy().astype(float),
            class_id=b.cls.cpu().numpy().astype(int),
        )
