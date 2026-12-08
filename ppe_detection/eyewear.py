"""Tell safety goggles / safety glasses apart from ordinary glasses and sunglasses.

The free PPE detectors can't: SH17's "glasses" class fires on 74% of ordinary glasses in our test
(README "Accuracy"). So every eyewear box gets a second look from CLIP, a pretrained image/text
model, with no fine-tuning: the crop around the eyes is compared with a few text descriptions
("a person wearing safety goggles" vs "a person wearing prescription glasses" ...). If it looks
more like ordinary eyewear, the person counts as *not* wearing goggles, and the label says why.

CLIP costs 20-180 ms per crop depending on hardware (it runs on OpenVINO, on the Intel GPU
when there is one), so results are cached: a box that overlaps one
checked in the last ``recheck_s`` seconds reuses that answer.

The text side is computed once and shipped in data/eyewear_text.npz (see
scripts/make_eyewear_prompts.py), so no tokenizer is needed at run time.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import EyewearConfig

log = logging.getLogger(__name__)

PROMPTS_FILE = Path(__file__).with_name("data") / "eyewear_text.npz"

SAFETY_PROMPTS = [
    "a photo of a person wearing safety goggles",
    "a photo of a person wearing clear protective safety glasses",
    "a photo of a worker wearing protective eyewear",
]
ORDINARY_PROMPTS = [
    "a photo of a person wearing eyeglasses",
    "a photo of a person wearing sunglasses",
    "a photo of a person wearing prescription glasses",
    "a photo of a person wearing reading glasses",
]


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class _Cached:
    box: np.ndarray
    score: float
    at: float


@dataclass
class EyewearChecker:
    cfg: EyewearConfig
    model: object = None
    text: np.ndarray | None = None  # (n_prompts, dim), L2-normalised
    n_safety: int = len(SAFETY_PROMPTS)
    encoder: object = None  # OpenVINO image encoder (Intel GPU or CPU); None = use the torch model
    _cache: list[_Cached] = field(default_factory=list)
    calls: int = 0
    crops_scored: int = 0

    @classmethod
    def load(cls, cfg: EyewearConfig) -> "EyewearChecker":
        import torch

        from .weights import CLIP, download, models_dir

        path = Path(cfg.weights)
        if not path.exists():
            path = models_dir() / CLIP.filename
            if not path.exists():
                path = download(CLIP.alias)
        # TorchScript, not a pickle: it can only run the network it was traced from.
        model = torch.jit._serialization.load(str(path), map_location="cpu").float().eval()
        data = np.load(PROMPTS_FILE)
        if int(data["n_safety"]) != len(SAFETY_PROMPTS):
            raise RuntimeError("eyewear_text.npz is out of date; run scripts/make_eyewear_prompts.py")
        return cls(cfg=cfg, model=model, text=data["text"].astype(np.float32), n_safety=int(data["n_safety"]),
                   encoder=_openvino_encoder(path, model))

    def fresh(self) -> "EyewearChecker":
        """Same model, empty answer cache (one per video or camera)."""
        return EyewearChecker(cfg=self.cfg, model=self.model, text=self.text, n_safety=self.n_safety,
                              encoder=self.encoder)

    def _crop(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        """A square from just above the eyewear downwards: eyes, nose and mouth, never the forehead.

        A square centred on the eyewear reached up to the hat, and CLIP read a hard hat as "worker
        in protective gear": with a helmet on, ordinary glasses passed as goggles 29% of the time
        instead of 9%. Starting the square at the brow keeps the helmet out (3% either way), and
        real safety goggles still pass (713 of 713 on Construction-PPE)."""
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = (float(v) for v in box)
        w, h = x2 - x1, y2 - y1
        s = max(w, h) * (1 + self.cfg.crop_padding)
        cx, top = (x1 + x2) / 2, y1 - 0.15 * h
        a, b = int(max(0, cx - s / 2)), int(max(0, top))
        c, d = int(min(W, cx + s / 2)), int(min(H, top + s))
        if c - a < 4 or d - b < 4:
            return np.zeros((224, 224, 3), np.uint8)
        crop = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2RGB)
        ch, cw = crop.shape[:2]
        if ch != cw:  # cut off at the frame edge: pad to a square rather than stretch the face
            side = max(ch, cw)
            sq = np.full((side, side, 3), 127, np.uint8)
            sq[(side - ch) // 2:(side - ch) // 2 + ch, (side - cw) // 2:(side - cw) // 2 + cw] = crop
            crop = sq
        return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)

    def score_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        """Share of the vote that goes to safety eyewear, 0..1, for each 224x224 RGB crop."""
        import torch

        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        if self.encoder is not None:
            img = np.concatenate([self.encoder(x[i : i + 1].numpy()) for i in range(len(crops))]).astype(np.float32)
        else:
            with torch.no_grad():
                img = self.model.encode_image(x).float().numpy()
        img /= np.linalg.norm(img, axis=1, keepdims=True) + 1e-9
        logits = 100.0 * img @ self.text.T
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=1, keepdims=True)
        return p[:, : self.n_safety].sum(axis=1)

    def __call__(self, frame: np.ndarray, boxes: list[np.ndarray], now: float | None = None) -> list[float]:
        """Score each eyewear box; overlapping boxes checked recently reuse their score."""
        now = time.monotonic() if now is None else now
        self.calls += 1
        self._cache = [c for c in self._cache if now - c.at <= self.cfg.recheck_s]
        out: list[float | None] = []
        todo = []
        for i, b in enumerate(boxes):
            hit = max(self._cache, key=lambda c: _iou(c.box, b), default=None)
            if hit is not None and _iou(hit.box, b) >= 0.3:
                out.append(hit.score)
            else:
                out.append(None)
                todo.append(i)
        if todo:
            scores = self.score_crops([self._crop(frame, boxes[i]) for i in todo])
            self.crops_scored += len(todo)
            for i, sc in zip(todo, scores):
                out[i] = float(sc)
                self._cache.append(_Cached(np.asarray(boxes[i], float), float(sc), now))
        return [float(s) for s in out]

    def is_safety(self, score: float) -> bool:
        return score >= self.cfg.threshold


class _OpenVinoEncoder:
    """CLIP's image encoder compiled with OpenVINO: ~20 ms on an Iris Xe and ~90 ms on a laptop
    CPU, against ~180 ms for the TorchScript model. One request at a time (it's not re-entrant)."""

    def __init__(self, compiled, device: str):
        self.compiled = compiled
        self.device = device
        self._lock = threading.Lock()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with self._lock:
            return np.asarray(self.compiled(x)[0])


def _openvino_encoder(path: Path, model) -> _OpenVinoEncoder | None:
    """Convert the encoder once (cached next to the weights), then compile it for the Intel GPU
    if there is one, else the CPU. Any problem: None, and the torch model is used as before."""
    try:
        import openvino as ov
        import torch
    except ImportError:
        return None
    try:
        core = ov.Core()
        xml = path.with_name(path.stem + "_openvino") / "image_encoder.xml"
        if xml.exists() and xml.stat().st_mtime >= path.stat().st_mtime:
            ov_model = core.read_model(str(xml))
        else:
            class _Enc(torch.nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m

                def forward(self, x):
                    return self.m.encode_image(x)

            log.info("Converting the eyewear model to OpenVINO (one-off, a few seconds)")
            with torch.no_grad():
                ov_model = ov.convert_model(_Enc(model), example_input=torch.zeros(1, 3, 224, 224))
            xml.parent.mkdir(parents=True, exist_ok=True)
            ov.save_model(ov_model, str(xml))
        devices = (["GPU"] if any(d.startswith("GPU") for d in core.available_devices) else []) + ["CPU"]
        for dev in devices:
            try:
                compiled = core.compile_model(ov_model, dev, {"PERFORMANCE_HINT": "LATENCY"})
                compiled(np.zeros((1, 3, 224, 224), np.float32))  # fail here, not mid-stream
                log.info("Eyewear check runs on OpenVINO %s", dev)
                return _OpenVinoEncoder(compiled, dev)
            except Exception as e:  # noqa: BLE001
                log.warning("Eyewear check can't use OpenVINO %s (%s)", dev, e)
    except Exception as e:  # noqa: BLE001
        log.warning("Eyewear check stays on PyTorch (%s)", e)
    return None
