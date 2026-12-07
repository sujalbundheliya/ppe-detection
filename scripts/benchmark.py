"""How much CPU/RAM one live stream needs: time the full pipeline on a video file.

    python scripts/benchmark.py --video sample.mp4 --weights sh17-yolov8s sh17-yolov8n
    python scripts/benchmark.py --video sample.mp4 --weights sh17-yolov8s --format pt --no-eyewear

Each model runs in a fresh process so memory numbers don't mix. Reports milliseconds per
analysed frame, the most frames per second one stream could be analysed at, CPU use while
running (100% = one full core) and peak memory.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run_one(weights: str, imgsz: int | None, video: str, frames: int, device: str, q, fmt: str = "auto",
            eyewear: bool = True) -> None:
    import cv2
    import numpy as np

    from ppe_detection.config import Config
    from ppe_detection.detector import Detector
    from ppe_detection.pipeline import Pipeline

    cfg = Config()
    cfg.model.weights, cfg.model.imgsz, cfg.model.device = weights, imgsz, device
    cfg.model.format = fmt
    cfg.ppe.eyewear_check.enabled = eyewear
    det = Detector(cfg.model)
    cap = cv2.VideoCapture(video)
    imgs = []
    while len(imgs) < frames + 5:
        ok, f = cap.read()
        if not ok:
            if not imgs:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        imgs.append(f)
    pipe = Pipeline(cfg, det, 5.0, "bench", Path(os.environ.get("TMPDIR", "/tmp")) / "ppe-bench")
    for i in range(5):  # warm-up
        pipe.process(imgs[i], i / 5, i)
    times = []
    c0, w0 = time.process_time(), time.perf_counter()
    for i, f in enumerate(imgs[5:]):
        t = time.perf_counter()
        pipe.process(f, (i + 5) / 5, i + 5)
        times.append(time.perf_counter() - t)
    wall = time.perf_counter() - w0
    cpu = time.process_time() - c0
    ms = 1000 * float(np.mean(times))
    q.put({
        "model": det.name, "eyewear_check": pipe.eyewear is not None, "imgsz": det.imgsz, "device": det.device,
        "resolution": f"{imgs[0].shape[1]}x{imgs[0].shape[0]}",
        "ms_per_frame": round(ms, 1), "p95_ms": round(1000 * float(np.percentile(times, 95)), 1),
        "max_fps": round(1000 / ms, 1),
        "cpu_percent": round(100 * cpu / wall),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    })


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--video", required=True)
    p.add_argument("--weights", nargs="+", default=["voxdroid-yolo26s"])
    p.add_argument("--imgsz", type=int, nargs="+", default=[None])
    p.add_argument("--frames", type=int, default=100)
    p.add_argument("--device", default="auto")
    p.add_argument("--format", default="auto", help="auto, openvino or pt")
    p.add_argument("--no-eyewear", action="store_true", help="skip the ordinary-glasses check")
    p.add_argument("--json")
    a = p.parse_args()
    ctx = mp.get_context("spawn")
    rows = []
    for w in a.weights:
        for sz in a.imgsz:
            q = ctx.Queue()
            proc = ctx.Process(target=run_one, args=(w, sz, a.video, a.frames, a.device, q, a.format, not a.no_eyewear))
            proc.start()
            r = q.get()
            proc.join()
            r["cpu_cores"] = os.cpu_count()
            rows.append(r)
            print(f"{r['model']:30s} eye={'on' if r['eyewear_check'] else 'off'} {r['imgsz']:4d}px {r['device']:6s} {r['ms_per_frame']:7.1f} ms/frame "
                  f"(p95 {r['p95_ms']:.0f})  max {r['max_fps']:5.1f} fps  CPU {r['cpu_percent']}%  "
                  f"RAM {r['peak_rss_mb']} MB", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
