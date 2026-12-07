"""The model behind one small interface, so another detector can be swapped in later."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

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


def _has_openvino() -> bool:
    try:
        import openvino  # noqa: F401
    except ImportError:
        return False
    return True


def openvino_copy(path: Path) -> Path:
    return path.with_name(path.stem + "_openvino_model")


class Detector:
    """Ultralytics YOLO model (.pt, .onnx or an OpenVINO folder).

    ``.pt`` files are loaded with the restricted loader in safe_load.py, never plain unpickling.
    With ``model.format: auto`` an OpenVINO export next to the .pt (made by
    ``python -m ppe_detection weights export``) is used instead when running on a CPU or Intel GPU.
    """

    def __init__(self, cfg: ModelConfig, allow_download: bool = True):
        from ultralytics import YOLO

        from .safe_load import load_yolo

        path, default_imgsz = resolve(cfg.weights, allow_download=allow_download)
        self.imgsz = int(cfg.imgsz or default_imgsz or 640)
        self.device = pick_device(cfg.device)
        on_cuda = self.device.startswith(("cuda", "mps"))
        fmt = (cfg.format or "auto").lower()
        if path.suffix == ".pt" and not on_cuda and fmt in ("auto", "openvino"):
            ov = openvino_copy(path)
            if not ov.exists() and fmt == "openvino":
                from .weights import export

                log.info("Exporting %s to OpenVINO (one-off, about a minute)", path.name)
                ov = export(str(path), "openvino", self.imgsz)
            if ov.exists() and (fmt == "openvino" or _has_openvino()):
                path = ov
        self.path = path
        self.conf = cfg.conf
        self.iou = cfg.iou
        if path.suffix == ".pt":
            self.model = load_yolo(path)
        else:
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
