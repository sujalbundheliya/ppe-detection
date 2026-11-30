"""Known pretrained PPE weights: where to download them and how to find them on disk.

Nothing here is committed to git; weights are downloaded into ``models/`` on first use.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WeightsInfo:
    alias: str
    filename: str
    url: str
    imgsz: int
    description: str
    sha256: str | None = None


KNOWN: dict[str, WeightsInfo] = {
    w.alias: w
    for w in (
        WeightsInfo(
            "safetyvision-v2",
            "safetyvision-v2.pt",
            "https://huggingface.co/ayushgupta7777/safetyvision-yolov8/resolve/main/v2/best.pt",
            896,
            "YOLOv8s, 13 classes (helmet, vest, gloves, goggles, mask, harness, person ...), AGPL-3.0",
        ),
        WeightsInfo(
            "voxdroid-yolov8s",
            "voxdroid-yolov8s.pt",
            "https://github.com/VoxDroid/ppe-guard/releases/download/v2.0.0/ppe-yolov8s.pt",
            640,
            "YOLOv8s, 10 classes (helmet, vest, mask, person ...), AGPL-3.0 (Ultralytics-trained)",
            "470cc1d2f39774ade966488719d20635da56431123a8b189ec87fec041f0bc47",
        ),
        WeightsInfo(
            "voxdroid-yolo26s",
            "voxdroid-yolo26s.pt",
            "https://github.com/VoxDroid/ppe-guard/releases/download/v2.0.0/ppe-yolo26s.pt",
            640,
            "YOLO26s, 10 classes (helmet, vest, mask, person ...), AGPL-3.0 (Ultralytics-trained)",
            "4884398b9ebf213e374cbde78c6291beeaac56d4d4e245c6754d2534713c954c",
        ),
    )
}
# Default first: best violation accuracy on our free test set and the lightest on CPU (see README).
DEFAULT = "voxdroid-yolo26s"
AUTO_ORDER = [DEFAULT, "voxdroid-yolov8s", "safetyvision-v2"]


def models_dir() -> Path:
    return Path(os.environ.get("PPE_MODELS_DIR", "models")).resolve()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(alias: str, dest_dir: Path | None = None, force: bool = False) -> Path:
    info = KNOWN[alias]
    dest_dir = dest_dir or models_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / info.filename
    if dest.exists() and not force:
        return dest
    tmp = dest.with_suffix(".part")
    print(f"Downloading {alias} from {info.url}", file=sys.stderr)
    req = urllib.request.Request(info.url, headers={"User-Agent": "ppe-detection"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    if info.sha256 and _sha256(tmp) != info.sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"checksum mismatch for {alias}; the upstream file changed")
    tmp.replace(dest)
    return dest


def resolve(spec: str = "auto", allow_download: bool = True) -> tuple[Path, int | None]:
    """Turn a weights setting (path, alias or "auto") into (local path, default image size)."""
    if spec in ("", "auto", None):
        for alias in AUTO_ORDER:
            p = models_dir() / KNOWN[alias].filename
            if p.exists():
                return p, KNOWN[alias].imgsz
        if not allow_download:
            raise FileNotFoundError(
                "no weights found in models/; run `python -m ppe_detection weights download`"
            )
        last: Exception | None = None
        for alias in AUTO_ORDER:
            try:
                return download(alias), KNOWN[alias].imgsz
            except Exception as e:  # noqa: BLE001 - try the next source
                print(f"could not download {alias}: {e}", file=sys.stderr)
                last = e
        raise RuntimeError(f"no weights could be downloaded: {last}")
    if spec in KNOWN:
        p = models_dir() / KNOWN[spec].filename
        if not p.exists():
            if not allow_download:
                raise FileNotFoundError(f"{p} not found; run `python -m ppe_detection weights download {spec}`")
            p = download(spec)
        return p, KNOWN[spec].imgsz
    p = Path(spec).expanduser()
    if p.exists():
        # Exported copies (model.onnx, model_openvino_model/) keep the alias in their name.
        for info in KNOWN.values():
            if p.name.startswith(Path(info.filename).stem):
                return p.resolve(), info.imgsz
        return p.resolve(), None
    raise FileNotFoundError(f"weights '{spec}' not found. Use a file path or one of: {', '.join(KNOWN)}")
