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
            "sh17-yolov8s",
            "sh17-yolov8s.pt",
            "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8s.pt",
            640,
            "YOLOv8s, 17 classes (person, helmet, safety vest, gloves, glasses, bare hands, face ...). "
            "Weights AGPL-3.0; trained on SH17 data (CC BY-NC-SA 4.0, non-commercial)",
            "dfaf451bdda3f92fe4012327e337225929ad7af22146b00e0d6989c2f4e40a4b",
        ),
        WeightsInfo(
            "sh17-yolov8n",
            "sh17-yolov8n.pt",
            "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8n.pt",
            640,
            "YOLOv8n, same 17 classes as sh17-yolov8s, about 2x faster and less accurate",
            "5449f62bd7cf30c01c7fd138db2729a38abcb4d5120449773fba475d54f30b62",
        ),
        WeightsInfo(
            "sh17-yolov8m",
            "sh17-yolov8m.pt",
            "https://github.com/ahmadmughees/SH17dataset/releases/download/v1/yolo8m.pt",
            640,
            "YOLOv8m, same 17 classes as sh17-yolov8s, about 2x slower and a little more accurate",
            "085631758e8e1993159c356b01b5d8b5628cd21e577450b4d3c399d519be4dda",
        ),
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
# The only free weights found that detect gloves and eyewear well enough (see README "Accuracy").
DEFAULT = "sh17-yolov8s"
AUTO_ORDER = [DEFAULT, "voxdroid-yolo26s", "voxdroid-yolov8s", "safetyvision-v2"]

# Zero-shot image/text model that tells safety goggles from ordinary glasses (see eyewear.py).
CLIP = WeightsInfo(
    "clip-b32",
    "clip_b32_datacomp.ts",
    "https://github.com/ultralytics/assets/releases/download/v8.4.0/clip_b32_datacomp.ts",
    224,
    "CLIP ViT-B/32 (DataComp), TorchScript export published by Ultralytics; used only to check eyewear",
    "ffd6ea9ca4cd53831eae55a60168eb5cf97ddbb8d53bed17d8bf063d42c1d8b1",
)


def models_dir() -> Path:
    return Path(os.environ.get("PPE_MODELS_DIR", "models")).resolve()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(alias: str, dest_dir: Path | None = None, force: bool = False) -> Path:
    info = CLIP if alias == CLIP.alias else KNOWN[alias]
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
        # Exported copies (sh17-yolov8s.onnx, sh17-yolov8s_openvino_model/) keep the alias in their name.
        for info in KNOWN.values():
            if p.name.startswith(Path(info.filename).stem):
                return p.resolve(), info.imgsz
        return p.resolve(), None
    raise FileNotFoundError(f"weights '{spec}' not found. Use a file path or one of: {', '.join(KNOWN)}")


def export(spec: str, fmt: str = "openvino", imgsz: int | None = None) -> Path:
    """Export downloaded weights to OpenVINO (fast on Intel CPUs and iGPUs) or ONNX, next to the
    .pt in models/. Pass the result as model.weights."""
    from .safe_load import load_yolo

    path, default_imgsz = resolve(spec)
    size = int(imgsz or default_imgsz or 640)
    out = Path(load_yolo(path).export(format=fmt, imgsz=size, half=False, dynamic=False))
    return out
