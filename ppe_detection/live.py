"""Live mode: watch a webcam, RTSP stream or video file and raise violation alerts with snapshots."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .pipeline import Pipeline
from .violations import ViolationEvent

log = logging.getLogger(__name__)


def mask_source(source: str) -> str:
    """Hide passwords in stream URLs before they reach logs or the web page."""
    return re.sub(r"(//)[^/@]+@", r"\1***@", str(source))


def open_capture(source: str) -> cv2.VideoCapture:
    src: int | str = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(src)
    if isinstance(src, str) and src.lower().startswith(("rtsp://", "rtsps://")):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def _is_file(source: str) -> bool:
    return not str(source).isdigit() and "://" not in str(source)


class LiveMonitor:
    """Reads frames on one thread and analyses the latest one on another, so a slow model
    never builds up a backlog: it just analyses fewer frames per second."""

    def __init__(self, cfg: Config, detector=None, max_events: int = 200):
        self.cfg = cfg
        self.detector = detector
        self.events: deque[dict] = deque(maxlen=max_events)
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_no = 0
        self._jpeg: bytes | None = None
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self.source = ""
        self.state = "stopped"
        self.error: str | None = None
        self.analysed = 0
        self.analysis_fps = 0.0
        self.run_dir: Path | None = None
        self.pipeline: Pipeline | None = None

    # -- control ----------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def start(self, source: str | None = None) -> None:
        if self.running:
            self.stop()
        self.source = str(source if source is not None else self.cfg.live.source)
        if self.detector is None:
            from .detector import Detector

            self.detector = Detector(self.cfg.model)
        self._stop.clear()
        self.error = None
        self.analysed = 0
        self._frame = self._jpeg = None
        self.started_at = datetime.now()
        self.run_dir = Path(self.cfg.output_dir) / "live" / self.started_at.strftime("%Y%m%d-%H%M%S")
        self.run_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        self._t0 = t0
        fps = max(0.5, float(self.cfg.live.sample_fps))
        self.pipeline = Pipeline(
            self.cfg, self.detector, fps, self.cfg.live.camera_name, self.run_dir,
            wall_clock=lambda t: (self.started_at + timedelta(seconds=t)).isoformat(timespec="seconds"),
            on_open=self._on_open, on_close=self._on_close,
        )
        self.state = "connecting"
        self._threads = [
            threading.Thread(target=self._read_loop, name="ppe-reader", daemon=True),
            threading.Thread(target=self._analyse_loop, name="ppe-analyser", daemon=True),
        ]
        for t in self._threads:
            t.start()
        log.info("Live monitor started on %s", mask_source(self.source))

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=5)
        self._threads = []
        if self.pipeline is not None:
            self.pipeline.finish(time.monotonic() - self._t0)
        self.state = "stopped"

    def status(self) -> dict:
        return {
            "state": self.state,
            "source": mask_source(self.source),
            "camera": self.cfg.live.camera_name,
            "error": self.error,
            "frames_analysed": self.analysed,
            "analysis_fps": round(self.analysis_fps, 2),
            "model": getattr(self.detector, "name", None),
            "device": getattr(self.detector, "device", None),
            "checking": [] if self.pipeline is None else self.pipeline.required,
            "violations": len(self.events),
        }

    def latest_jpeg(self) -> bytes | None:
        return self._jpeg

    def recent_events(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self.events)[-limit:][::-1]

    # -- threads ----------------------------------------------------------------------------
    def _read_loop(self) -> None:
        backoff = 1.0
        is_file = _is_file(self.source)
        while not self._stop.is_set():
            cap = open_capture(self.source)
            if not cap.isOpened():
                self.state, self.error = "reconnecting", f"cannot open {mask_source(self.source)}"
                log.warning("%s; retrying in %.0fs", self.error, backoff)
                if self._stop.wait(backoff):
                    break
                backoff = min(backoff * 2, 15.0)
                continue
            backoff, self.error = 1.0, None
            self.state = "running"
            delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25.0) if is_file else 0.0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    break
                with self._lock:
                    self._frame = frame
                    self._frame_no += 1
                if delay:
                    time.sleep(delay)  # play files at their real speed, like a camera
            cap.release()
            if is_file and not self.cfg.live.loop_file:
                self.state = "finished"
                break
            if not is_file and not self._stop.is_set():
                self.state, self.error = "reconnecting", "stream ended"
                log.warning("Stream ended; reconnecting")

    def _analyse_loop(self) -> None:
        period = 1.0 / max(0.5, float(self.cfg.live.sample_fps))
        last_no = -1
        q = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        while not self._stop.is_set():
            started = time.monotonic()
            with self._lock:
                frame, no = self._frame, self._frame_no
            if frame is None or no == last_no:
                if self.state == "finished":
                    break
                self._stop.wait(0.02)
                continue
            last_no = no
            t = started - self._t0
            try:
                res = self.pipeline.process(frame, t, no, header=f"{self.cfg.live.camera_name}  {datetime.now():%H:%M:%S}")
                ok, buf = cv2.imencode(".jpg", res.annotated, q)
                if ok:
                    self._jpeg = buf.tobytes()
                self.analysed += 1
            except Exception as e:  # noqa: BLE001 - keep the monitor alive, show the error
                log.exception("analysis failed")
                self.error = str(e)
            took = time.monotonic() - started
            self.analysis_fps = 0.8 * self.analysis_fps + 0.2 * (1.0 / max(took, period))
            self._stop.wait(max(0.0, period - took))

    # -- alerts -----------------------------------------------------------------------------
    def _record(self, ev: ViolationEvent) -> dict:
        d = ev.to_dict()
        for k in ("evidence_full", "evidence_crop"):
            if d[k]:
                d[k] = Path(d[k]).relative_to(Path(self.cfg.output_dir)).as_posix()
        d["camera"] = self.cfg.live.camera_name
        return d

    def _write_log(self, kind: str, rec: dict) -> None:
        with open(self.run_dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": kind, **rec}) + "\n")

    def _on_open(self, ev: ViolationEvent) -> None:
        rec = self._record(ev)
        with self._lock:
            self.events.append(rec)
        self._write_log("open", rec)
        log.warning("VIOLATION %s: worker T-%d %s", ev.id, ev.track_id, ", ".join(ev.items))
        url = self.cfg.live.webhook_url
        if url:
            threading.Thread(target=_post_json, args=(url, rec), daemon=True).start()

    def _on_close(self, ev: ViolationEvent) -> None:
        rec = self._record(ev)
        with self._lock:
            for i, old in enumerate(self.events):
                if old["id"] == ev.id:
                    self.events[i] = rec
        self._write_log("close", rec)


def _post_json(url: str, payload: dict) -> None:
    try:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=10).close()
    except Exception as e:  # noqa: BLE001
        log.warning("webhook failed: %s", e)


def run_window(cfg: Config, show: bool = True) -> int:
    """`python -m ppe_detection live`: show the annotated feed in a desktop window."""
    mon = LiveMonitor(cfg)
    mon.start()
    print(f"Watching {mask_source(mon.source)}. Snapshots go to {mon.run_dir}. "
          + ("Press q in the window to quit." if show else "Ctrl+C to quit."))
    try:
        while mon.running:
            if show:
                jpg = mon.latest_jpeg()
                if jpg:
                    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                    cv2.imshow("PPE detection", img)
                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        mon.stop()
        if show:
            cv2.destroyAllWindows()
    print(f"{len(mon.events)} violations. Log: {mon.run_dir / 'events.jsonl'}")
    return 0
