"""Tell safety goggles / safety glasses apart from ordinary glasses and sunglasses.

The free PPE detectors can't: SH17's "glasses" class fires on 74% of ordinary glasses in our test
(README "Accuracy"). So every eyewear box gets a second look from CLIP, a pretrained image/text
model, with no fine-tuning: the crop around the eyes is compared with a few text descriptions
("a person wearing safety goggles" vs "a person wearing prescription glasses" ...). If it looks
more like ordinary eyewear, the person counts as *not* wearing goggles, and the label says why.

CLIP costs about 45 ms per crop on a 4-core CPU, so results are cached: a box that overlaps one
checked in the last ``recheck_s`` seconds reuses that answer.

The text side is computed once and shipped in data/eyewear_text.npz (see
scripts/make_eyewear_prompts.py), so no tokenizer is needed at run time.
"""

from __future__ import annotations

import logging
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
        return cls(cfg=cfg, model=model, text=data["text"].astype(np.float32), n_safety=int(data["n_safety"]))

    def fresh(self) -> "EyewearChecker":
        """Same model, empty answer cache (one per video or camera)."""
        return EyewearChecker(cfg=self.cfg, model=self.model, text=self.text, n_safety=self.n_safety)

    def _crop(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray:
        H, W = frame.shape[:2]
        x1, y1, x2, y2 = box
        s = max(x2 - x1, y2 - y1) * (1 + self.cfg.crop_padding)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        a, b = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
        c, d = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
        if c - a < 4 or d - b < 4:
            return np.zeros((224, 224, 3), np.uint8)
        crop = cv2.cvtColor(frame[b:d, a:c], cv2.COLOR_BGR2RGB)
        return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)

    def score_crops(self, crops: list[np.ndarray]) -> np.ndarray:
        """Share of the vote that goes to safety eyewear, 0..1, for each 224x224 RGB crop."""
        import torch

        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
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
