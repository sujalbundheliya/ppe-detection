"""Recorded-video mode: analyse a file and write a violation report with photo evidence."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import cv2

from .classes import ITEM_LABELS
from .config import Config
from .pipeline import Pipeline
from .videowriter import VideoWriter
from .violations import ViolationEvent

log = logging.getLogger(__name__)


@dataclass
class VideoResult:
    source: str
    out_dir: Path
    events: list[ViolationEvent]
    summary: dict = field(default_factory=dict)
    report_html: Path | None = None
    report_pdf: Path | None = None
    report_json: Path | None = None
    annotated_video: Path | None = None


def fmt_t(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def process_video(
    path: str | Path,
    cfg: Config,
    out_dir: str | Path,
    detector=None,
    start_time: datetime | None = None,
    progress: Callable[[float], None] | None = None,
    write_reports: bool = True,
    display_name: str | None = None,
) -> VideoResult:
    """Run the pipeline over every Nth frame of a video file and build the report."""
    path = Path(path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if detector is None:
        from .detector import Detector

        detector = Detector(cfg.model)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if src_fps <= 1 or src_fps > 240:
        src_fps = 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = max(1, int(round(src_fps / max(0.1, cfg.video.sample_fps))))
    fps = src_fps / stride
    name = display_name or path.name

    def wall(t: float) -> str | None:
        return (start_time + timedelta(seconds=t)).isoformat(timespec="seconds") if start_time else None

    pipe = Pipeline(cfg, detector, fps, name, out_dir / "evidence", wall_clock=wall)
    writer = None
    annotated_path = out_dir / "annotated.mp4" if cfg.video.save_annotated_video else None

    started = time.perf_counter()
    idx = analysed = 0
    t = 0.0
    width = height = 0
    write_all = annotated_path is not None
    while True:
        ok = cap.grab()
        if not ok:
            break
        analyse = idx % stride == 0
        if analyse or write_all:
            ok, frame = cap.retrieve()
            if not ok:
                break
            height, width = frame.shape[:2]
            t = idx / src_fps
            header = f"{name}  {fmt_t(t)}"
            if analyse:
                out_frame = pipe.process(frame, t, idx, header=header).annotated
                analysed += 1
                if progress and total:
                    progress(min(0.99, idx / total))
            else:
                out_frame = pipe.redraw(frame, header)
            if write_all:
                if writer is None:
                    writer = VideoWriter(annotated_path, src_fps, width, height)
                writer.write(out_frame)
        idx += 1
    cap.release()
    if writer is not None:
        writer.close()
    duration = idx / src_fps
    events = pipe.finish(duration)
    elapsed = time.perf_counter() - started

    tracked = pipe.people_tracked()
    violators = pipe.people_with_violation()
    by_item: dict[str, int] = {}
    for e in events:
        for i in e.items:
            by_item[ITEM_LABELS.get(i, i)] = by_item.get(ITEM_LABELS.get(i, i), 0) + 1
    people = max(tracked, violators)
    summary = {
        "source": name,
        "duration_s": round(duration, 1),
        "duration": fmt_t(duration),
        "resolution": f"{width}x{height}",
        "source_fps": round(src_fps, 2),
        "analysed_fps": round(fps, 2),
        "frames_total": idx,
        "frames_analysed": analysed,
        "processing_s": round(elapsed, 1),
        "processing_fps": round(analysed / elapsed, 2) if elapsed else None,
        "recording_start": start_time.isoformat(timespec="seconds") if start_time else None,
        "processed_at": datetime.now().isoformat(timespec="seconds"),
        "model": detector.name,
        "device": detector.device,
        "imgsz": detector.imgsz,
        "ppe_checked": [ITEM_LABELS.get(i, i) for i in pipe.required],
        "ppe_not_checkable": [ITEM_LABELS.get(i, i) for i in pipe.skipped],
        "people_tracked": people,
        "people_with_violation": violators,
        "violations_total": len(events),
        "violations_by_item": by_item,
        "compliance_rate": round((people - violators) / people, 3) if people else None,
        "settings": {
            "min_duration_s": cfg.violations.min_duration_s,
            "absent_counts_as_missing": cfg.ppe.absent_counts_as_missing,
            "sample_fps": cfg.video.sample_fps,
        },
    }
    summary["annotated_video"] = annotated_path.name if writer is not None else None
    result = VideoResult(name, out_dir, events, summary, annotated_video=annotated_path if writer else None)
    if write_reports:
        from .report import write_reports as _write

        _write(result)
    if progress:
        progress(1.0)
    log.info("%s: %d violations, %d people, %.1fs", name, len(events), people, elapsed)
    return result
