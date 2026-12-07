"""Accuracy on a labelled PPE dataset (YOLO format), for any model, whatever its class names.

Two kinds of numbers:

* Detection: AP50, precision and recall per role (person, helmet, no-helmet, vest, no-vest ...),
  after mapping both the dataset's and the model's class names onto common roles.
* Violations: per worker, does the full pipeline (detector + person-to-PPE matching + rules)
  flag the same missing items as the ground-truth labels? This is the number that matters on site.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from .association import MISSING, OK, associate
from .classes import PART, PERSON, POSITIVE, ClassMap
from .config import Config

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def role_key(role) -> str:
    if role.role == PERSON:
        return "person"
    if role.role == PART:
        return f"part_{role.item}"
    return role.item if role.role == POSITIVE else f"no_{role.item}"


@dataclass
class Sample:
    image: Path
    xyxy: np.ndarray
    cls: np.ndarray


def load_dataset(root: Path, split: str) -> tuple[list[Sample], ClassMap]:
    root = Path(root)
    meta = yaml.safe_load((root / "data.yaml").read_text())
    names = meta["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    cmap = ClassMap.from_names(names)
    img_dir = root / "images" / split
    samples = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
        lbl = root / "labels" / split / (img.stem + ".txt")
        h, w = cv2.imread(str(img)).shape[:2]
        rows = [l.split() for l in lbl.read_text().splitlines() if l.strip()] if lbl.exists() else []
        boxes, cls = [], []
        for r in rows:
            c, cx, cy, bw, bh = int(r[0]), *map(float, r[1:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
            cls.append(c)
        samples.append(Sample(img, np.array(boxes, float).reshape(-1, 4), np.array(cls, int)))
    return samples, cmap


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def average_precision(scores: list[float], hits: list[bool], n_gt: int) -> float:
    """All-points interpolated AP (VOC 2010+/COCO style at one IoU)."""
    if n_gt == 0:
        return float("nan")
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores))
    tp = np.asarray(hits, float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _greedy_match(iou: np.ndarray, order: np.ndarray, thr: float) -> dict[int, int]:
    """Match predictions (in score order) to ground truth; returns pred -> gt."""
    used, out = set(), {}
    for p in order:
        if iou.shape[1] == 0:
            break
        g = int(np.argmax(np.where([j in used for j in range(iou.shape[1])], -1, iou[p])))
        if iou[p, g] >= thr and g not in used:
            used.add(g)
            out[int(p)] = g
    return out


def _role_thresholds(cfg: Config) -> dict[str, float]:
    t = cfg.ppe.thresholds
    return {"person": t.person, "positive": t.positive, "negative": t.negative}


def evaluate(detector, samples: list[Sample], ds_map: ClassMap, cfg: Config, iou_thr: float = 0.5,
             eyewear=None) -> dict:
    mmap = detector.class_map
    th = _role_thresholds(cfg)
    ds_roles = {cid: role_key(r) for cid, r in ds_map.roles.items()}
    m_roles = {cid: role_key(r) for cid, r in mmap.roles.items()}
    common = sorted(set(ds_roles.values()) & set(m_roles.values()))
    det = {k: {"scores": [], "hits": [], "n_gt": 0, "tp": 0, "fp": 0} for k in common}

    # Items the dataset labels both ways (worn / not worn) and the model can detect.
    items = sorted(i for i in ds_map.items_with_negative() & mmap.detectable_items()
                   if i in ds_map.detectable_items())
    vio = {i: {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "status_ok": 0, "status_n": 0} for i in items}
    times = []

    for n_img, s in enumerate(samples):
        frame = cv2.imread(str(s.image))
        t0 = time.perf_counter()
        raw = detector.detect(frame)
        times.append(time.perf_counter() - t0)

        # -- detection, per role
        for key in common:
            g = s.xyxy[[ds_roles.get(int(c)) == key for c in s.cls]]
            sel = np.array([m_roles.get(int(c)) == key for c in raw.class_id], bool)
            p, sc = raw.xyxy[sel], raw.conf[sel]
            order = np.argsort(-sc)
            match = _greedy_match(iou_matrix(p, g), order, iou_thr)
            d = det[key]
            d["n_gt"] += len(g)
            d["scores"] += sc.tolist()
            d["hits"] += [i in match for i in range(len(p))]
            kind = "person" if key == "person" else ("negative" if key.startswith("no_") else "positive")
            keep = {i for i in range(len(p)) if sc[i] >= th[kind]}
            d["tp"] += sum(1 for i in keep if i in match)
            d["fp"] += sum(1 for i in keep if i not in match)

        if not items:
            continue
        # -- violations, per worker: ground truth from the labels through the same matching rules
        gt_people = associate(s.xyxy, np.ones(len(s.cls)), s.cls, ds_map, _gt_ppe_cfg(cfg), items, frame.shape[:2])
        gt_people = [p for p in gt_people if not p.synthetic]
        pred_people = associate(raw.xyxy, raw.conf, raw.class_id, mmap, cfg.ppe, items, frame.shape[:2],
                                frame=frame, eyewear=eyewear, t=1e6 * n_img)
        iou = iou_matrix(np.array([p.box for p in pred_people]).reshape(-1, 4),
                         np.array([p.box for p in gt_people]).reshape(-1, 4))
        order = np.argsort([-p.conf for p in pred_people])
        match = _greedy_match(iou, order, iou_thr)
        inv = {g: p for p, g in match.items()}
        absent = cfg.ppe.absent_counts_as_missing
        for item in items:
            v = vio[item]
            for gi, gp in enumerate(gt_people):
                gs = gp.items[item].status
                if gs not in (OK, MISSING):
                    continue  # the labels don't say: don't score this worker for this item
                truth = gs == MISSING
                pi = inv.get(gi)
                pred = pi is not None and item in pred_people[pi].missing(absent)
                if pi is not None and pred_people[pi].judged:
                    v["status_n"] += 1
                    v["status_ok"] += int(pred == truth)
                if truth and pred:
                    v["tp"] += 1
                elif truth:
                    v["fn"] += 1
                elif pred:
                    v["fp"] += 1
                else:
                    v["tn"] += 1
            # Flags raised on someone who isn't a labelled worker at all are false alarms too.
            for pi, pp in enumerate(pred_people):
                if pi not in match and pp.judged and item in pp.missing(absent):
                    v["fp"] += 1

    out_det = {}
    for k, d in det.items():
        prec = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else float("nan")
        rec = d["tp"] / d["n_gt"] if d["n_gt"] else float("nan")
        out_det[k] = {"ap50": average_precision(d["scores"], d["hits"], d["n_gt"]),
                      "precision": prec, "recall": rec, "n_gt": d["n_gt"]}
    out_vio = {}
    for i, v in vio.items():
        p = v["tp"] / (v["tp"] + v["fp"]) if v["tp"] + v["fp"] else float("nan")
        r = v["tp"] / (v["tp"] + v["fn"]) if v["tp"] + v["fn"] else float("nan")
        f1 = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
        out_vio[i] = {"precision": p, "recall": r, "f1": f1, **{k: v[k] for k in ("tp", "fp", "fn", "tn")},
                      "status_accuracy": v["status_ok"] / v["status_n"] if v["status_n"] else float("nan")}
    aps = [d["ap50"] for d in out_det.values() if d["ap50"] == d["ap50"]]
    return {
        "model": detector.name + (" + eyewear check" if eyewear is not None and "goggles" in items else ""),
        "imgsz": detector.imgsz, "device": detector.device,
        "images": len(samples),
        "ms_per_image": 1000 * float(np.mean(times[1:] or times)) if times else None,
        "map50": float(np.mean(aps)) if aps else float("nan"),
        "detection": out_det, "violations": out_vio,
    }


def _gt_ppe_cfg(cfg: Config):
    g = cfg.copy().ppe
    g.thresholds.person = g.thresholds.positive = g.thresholds.negative = 0.0
    g.min_person_height = 0
    g.orphan_negatives_as_people = False
    return g


def _f(x) -> str:
    return "n/a" if x is None or x != x else f"{x:.3f}"


def to_markdown(results: list[dict]) -> str:
    lines = ["| Model | imgsz | ms/img | mAP50 | " + " | ".join(
        f"{i} violation P / R" for i in sorted({k for r in results for k in r["violations"]})) + " |"]
    items = sorted({k for r in results for k in r["violations"]})
    lines.append("|" + " --- |" * (4 + len(items)))
    for r in results:
        cells = [r["model"], str(r["imgsz"]), f"{r['ms_per_image']:.0f}", _f(r["map50"])]
        for i in items:
            v = r["violations"].get(i)
            cells.append(f"{_f(v['precision'])} / {_f(v['recall'])}" if v else "n/a")
        lines.append("| " + " | ".join(cells) + " |")
    roles = sorted({k for r in results for k in r["detection"]})
    lines += ["", "| Model | imgsz | " + " | ".join(f"{k} AP50" for k in roles) + " |",
              "|" + " --- |" * (2 + len(roles))]
    for r in results:
        lines.append("| " + " | ".join([r["model"], str(r["imgsz"])] + [
            _f(r["detection"][k]["ap50"]) if k in r["detection"] else "n/a" for k in roles]) + " |")
    return "\n".join(lines)


def main(a) -> int:
    from .config import load_config
    from .detector import Detector

    cfg = load_config(a.config)
    if a.device:
        cfg.model.device = a.device
    samples, ds_map = load_dataset(Path(a.data), a.split)
    if a.limit:
        samples = samples[: a.limit]
    print(f"{len(samples)} images from {a.data} ({a.split})")
    results = []
    for w in a.weights:
        for sz in (a.imgsz or [None]):
            cfg.model.weights, cfg.model.imgsz = w, sz
            det = Detector(cfg.model)
            from .pipeline import eyewear_checker

            r = evaluate(det, samples, ds_map, cfg, eyewear=eyewear_checker(cfg))
            results.append(r)
            print(f"{r['model']} @ {r['imgsz']}: mAP50 {_f(r['map50'])}, {r['ms_per_image']:.0f} ms/img, "
                  + ", ".join(f"{i} P/R {_f(v['precision'])}/{_f(v['recall'])}" for i, v in r["violations"].items()))
    md = to_markdown(results)
    print("\n" + md)
    if a.json:
        Path(a.json).write_text(json.dumps(results, indent=2, default=float))
    if a.markdown:
        Path(a.markdown).write_text(md + "\n")
    return 0
