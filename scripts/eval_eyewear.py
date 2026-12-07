"""Does ordinary eyewear get mistaken for safety goggles? Measured on public photos.

    python scripts/eval_eyewear.py --cppe datasets/construction-ppe --out eyewear_eval.json

* Ordinary glasses: a fixed random sample of Open Images V7 validation/test photos with
  "Glasses" or "Sunglasses" boxes and no "Goggles" box (annotations CC BY 4.0, photos CC BY 2.0;
  downloaded from Google's and the CVDF's public buckets on first run).
* Safety goggles: every "goggles" box in the Ultralytics Construction-PPE dataset (CC BY 4.0).

For each labelled eyewear box it reports how often the detector puts an eyewear box on it
(centre inside), and how often that box survives the CLIP eyewear check, i.e. counts as goggles.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OI = "https://storage.googleapis.com/openimages/v5/{}-annotations-bbox.csv"
OI_IMG = "https://open-images-dataset.s3.amazonaws.com/{}/{}.jpg"
GLASSES, SUNGLASSES, GOGGLES = "/m/0jyfg", "/m/017ftj", "/m/02_n6y"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ppe-detection"}), timeout=120) as r:
        return r.read()


def openimages_glasses(cache: Path, n: int, seed: int = 7) -> list[tuple[Path, list[tuple[float, float, float, float]]]]:
    cache.mkdir(parents=True, exist_ok=True)
    boxes: dict[tuple[str, str], list[dict]] = {}
    for split in ("validation", "test"):
        f = cache / f"{split}-bbox.csv"
        if not f.exists():
            f.write_bytes(_get(OI.format(split)))
        for r in csv.DictReader(io.StringIO(f.read_text())):
            if r["LabelName"] in (GLASSES, SUNGLASSES, GOGGLES) and r["IsDepiction"] == "0":
                boxes.setdefault((split, r["ImageID"]), []).append(r)

    def big(r):
        return (float(r["XMax"]) - float(r["XMin"])) * (float(r["YMax"]) - float(r["YMin"])) >= 0.002

    keys = [k for k, v in boxes.items()
            if any(r["LabelName"] != GOGGLES and big(r) for r in v) and not any(r["LabelName"] == GOGGLES for r in v)]
    random.Random(seed).shuffle(keys)
    keys = keys[:n]

    def fetch(k):
        p = cache / "img" / f"{k[1]}.jpg"
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            p.write_bytes(_get(OI_IMG.format(*k)))
        return p

    with cf.ThreadPoolExecutor(8) as ex:
        paths = list(ex.map(fetch, keys))
    out = []
    for k, p in zip(keys, paths):
        rel = [(float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"])) for r in boxes[k]
               if r["LabelName"] != GOGGLES and big(r)]
        out.append((p, rel))
    return out


def cppe_goggles(root: Path) -> list[tuple[Path, list[tuple[float, float, float, float]]]]:
    out = []
    for lbl in sorted(root.glob("labels/*/*.txt")):
        rows = [l.split() for l in lbl.read_text().splitlines() if l.startswith("4 ")]
        img = root / "images" / lbl.parent.name / (lbl.stem + ".jpg")
        if rows and img.exists():
            out.append((img, [(float(r[1]) - float(r[3]) / 2, float(r[2]) - float(r[4]) / 2,
                               float(r[1]) + float(r[3]) / 2, float(r[2]) + float(r[4]) / 2) for r in rows]))
    return out


def run(detector, checker, items, conf: float) -> dict:
    gog_ids = {cid for cid, r in detector.class_map.roles.items() if r.item == "goggles" and r.role == "positive"}
    n = found = kept = 0
    for i, (path, rel) in enumerate(items):
        img = cv2.imread(str(path))
        if img is None:
            continue
        H, W = img.shape[:2]
        raw = detector.detect(img)
        sel = [k for k, c in enumerate(raw.class_id) if int(c) in gog_ids and raw.conf[k] >= conf]
        boxes = [raw.xyxy[k] for k in sel]
        scores = checker(img, boxes, now=1e6 * i) if (checker is not None and boxes) else [1.0] * len(boxes)
        for x1, y1, x2, y2 in rel:
            gx1, gy1, gx2, gy2 = x1 * W, y1 * H, x2 * W, y2 * H
            if gx2 - gx1 < 12:
                continue
            n += 1
            inside = [s for b, s in zip(boxes, scores)
                      if gx1 <= (b[0] + b[2]) / 2 <= gx2 and gy1 <= (b[1] + b[3]) / 2 <= gy2]
            found += bool(inside)
            kept += any(checker is None or checker.is_safety(s) for s in inside)
    return {"eyewear_boxes": n, "detected_as_eyewear": found, "counted_as_goggles": kept,
            "detected_rate": found / max(n, 1), "counted_rate": kept / max(n, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cppe", required=True, help="Construction-PPE dataset folder")
    ap.add_argument("--weights", default="sh17-yolov8s")
    ap.add_argument("--cache", default="datasets/openimages-eyewear")
    ap.add_argument("--n", type=int, default=250, help="Open Images photos to use")
    ap.add_argument("--out")
    a = ap.parse_args()

    from ppe_detection.config import Config
    from ppe_detection.detector import Detector
    from ppe_detection.pipeline import eyewear_checker

    cfg = Config()
    cfg.model.weights = a.weights
    det = Detector(cfg.model)
    checker = eyewear_checker(cfg)
    th = cfg.ppe.thresholds.positive
    res = {"model": det.name, "threshold": cfg.ppe.eyewear_check.threshold}
    for name, items in (("ordinary_glasses_openimages", openimages_glasses(Path(a.cache), a.n)),
                        ("safety_goggles_construction_ppe", cppe_goggles(Path(a.cppe)))):
        res[name] = run(det, checker, items, th)
        res[name + "_without_check"] = run(det, None, items, th)
        print(name, json.dumps(res[name]), "| without check:", json.dumps(res[name + "_without_check"]), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
