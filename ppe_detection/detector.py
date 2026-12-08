"""The model behind one small interface, so another detector can be swapped in later."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .classes import ClassMap
from .config import ModelConfig
from .weights import models_dir as models_dir_path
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


def intel_gpu_available() -> bool:
    """True when OpenVINO can see an Intel graphics chip (e.g. Iris Xe, UHD)."""
    if not _has_openvino():
        return False
    try:
        import openvino as ov

        return any(d.startswith("GPU") for d in ov.Core().available_devices)
    except Exception:  # noqa: BLE001 - no driver, old runtime: just use the CPU
        return False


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
        # On a laptop the Intel graphics chip runs an OpenVINO model several times faster than
        # the CPU (Iris Xe: ~35 ms vs ~230 ms on an i5-1335U), so "auto" uses it when present.
        if cfg.device == "auto" and self.device == "cpu" and path.is_dir() and intel_gpu_available():
            self.device = "intel:gpu"
        self.half = self.device.startswith("cuda") and path.suffix == ".pt"
        names = self.model.names or {}
        self.class_map = ClassMap.from_names(dict(names))
        self.name = path.name
        if self.device == "intel:gpu":
            try:  # compile now, so a broken graphics driver falls back to the CPU instead of failing later
                self._detect_one(np.zeros((self.imgsz, self.imgsz, 3), np.uint8))
            except Exception as e:  # noqa: BLE001
                log.warning("Intel GPU not usable (%s); using the CPU", e)
                self.device = "cpu"
                self.model = YOLO(str(path), task="detect")
        log.info("Loaded %s on %s (imgsz %d, %d classes)", path.name, self.device, self.imgsz, len(names))
        self.helper: Detector | None = None
        self._helper_keep: dict[int, int] = {}
        self._load_helper(cfg, allow_download)

    # -- helper model ---------------------------------------------------------------------------
    HELPER_OFFSET = 1000
    HELPER_AUTO = "voxdroid-yolo26s"

    def _load_helper(self, cfg: ModelConfig, allow_download: bool) -> None:
        """Add a second model's boxes for a few items. On Construction-PPE (1,000 site photos),
        SH17 + voxdroid raised the share of correct helmet alerts from 46% to 61% and vest from
        38% to 51%: SH17 has no "no helmet"/"no vest" class and misses many helmets and vests,
        voxdroid often sees them, and its explicit "NO-Hardhat" boxes are right ~94% of the time."""
        spec = (cfg.helper_weights or "").strip()
        items = set(cfg.helper_items or [])
        if spec.lower() in ("", "none", "off", "false") or not items:
            return
        if spec == "auto":
            if items <= self.class_map.items_with_negative():
                return  # the main model already says "no helmet" itself
            from .weights import KNOWN

            if not (models_dir_path() / KNOWN[self.HELPER_AUTO].filename).exists():
                log.info("No helper model (run `weights download %s` for better helmet/vest accuracy)",
                         self.HELPER_AUTO)
                return
            spec = self.HELPER_AUTO
        try:
            hcfg = ModelConfig(weights=spec, imgsz=None, device=cfg.device,
                               format=cfg.format, conf=cfg.conf, iou=cfg.iou, helper_weights="none")
            helper = Detector(hcfg, allow_download=allow_download)
        except Exception as e:  # noqa: BLE001 - run on the main model alone rather than not at all
            log.warning("Helper model %s not loaded (%s)", spec, e)
            return
        if helper.path == self.path:
            return
        from .classes import PERSON

        keep = {cid: self.HELPER_OFFSET + cid for cid, r in helper.class_map.roles.items()
                if r.role != PERSON and r.item in items}  # people come from the main model only
        if not keep:
            log.warning("Helper model %s detects none of %s; not used", helper.name, sorted(items))
            return
        self.helper, self._helper_keep = helper, keep
        names = dict(self.class_map.names)
        names.update({new: helper.class_map.names[old] for old, new in keep.items()})
        self.class_map = ClassMap.from_names(names)
        self.name = f"{self.name} + {helper.name}"
        log.info("Helper model %s adds %s", helper.name, ", ".join(sorted(items)))

    def detect(self, frame: np.ndarray) -> RawDetections:
        main = self._detect_one(frame)
        if self.helper is None:
            return main
        h = self.helper._detect_one(frame)
        sel = np.array([int(c) in self._helper_keep for c in h.class_id], bool)
        if not sel.any():
            return main
        return RawDetections(
            xyxy=np.concatenate([main.xyxy, h.xyxy[sel]]),
            conf=np.concatenate([main.conf, h.conf[sel]]),
            class_id=np.concatenate([main.class_id, [self._helper_keep[int(c)] for c in h.class_id[sel]]]).astype(int),
        )

    def _detect_one(self, frame: np.ndarray) -> RawDetections:
        kw = {"half": True} if self.half else {}
        # Ultralytics names the Intel GPU "xpu" for OpenVINO models; "intel:gpu" still works but
        # logs a deprecation warning on every frame, burying the useful log lines.
        device = "xpu" if self.device == "intel:gpu" else self.device
        res = self.model.predict(
            frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou, device=device, verbose=False, **kw
        )[0]
        b = res.boxes
        if b is None or len(b) == 0:
            return RawDetections.empty()
        return RawDetections(
            xyxy=b.xyxy.cpu().numpy().astype(float),
            conf=b.conf.cpu().numpy().astype(float),
            class_id=b.cls.cpu().numpy().astype(int),
        )
