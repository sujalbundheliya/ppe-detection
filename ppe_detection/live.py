"""Live mode: watch a webcam, RTSP stream or video file and raise violation alerts with snapshots."""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
import time
import urllib.request
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .classes import ITEM_LABELS
from .config import Config
from .association import PersonObs
from .pipeline import Pipeline
from .violations import ViolationEvent
from .voice import PersonView, VoiceAlerts, appearance

log = logging.getLogger(__name__)

# A live camera may drop the odd frame; only treat it as gone after this many failed reads
# in a row (about 2-3 s), instead of tearing the connection down on the first hiccup.
MAX_READ_FAILURES = 50
STREAM_TIMEOUT_MS = 10_000
MAX_BACKOFF_S = 10.0


def mask_source(source: str) -> str:
    """Hide passwords in stream URLs before they reach logs or the web page."""
    return re.sub(r"(//)[^/@]+@", r"\1***@", str(source))


def source_label(source: str) -> str:
    """A name for a source that has none of its own: "Webcam 0", a file name, or the stream's host."""
    s = str(source)
    if s.isdigit():
        return f"Webcam {s}"
    if "://" in s:
        host = re.sub(r"^[a-z0-9+.-]+://([^/@]*@)?", "", s, flags=re.I).split("/")[0]
        return f"Camera {host}" if host else mask_source(s)
    return Path(s).name or s


def _is_file(source: str) -> bool:
    return not str(source).isdigit() and "://" not in str(source)


def _backends_for(source: str) -> list[int]:
    """Capture backends to try, best first. On Windows the default (Media Foundation) is slow to
    open webcams and drops reads; DirectShow is far more reliable, so try it first."""
    if str(source).isdigit():
        if sys.platform == "win32":
            return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        if sys.platform.startswith("linux"):
            return [cv2.CAP_V4L2, cv2.CAP_ANY]
        return [cv2.CAP_ANY]
    if "://" in str(source):
        return [cv2.CAP_FFMPEG, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def open_capture(source: str, backend: int = cv2.CAP_ANY, size: tuple[int, int] | None = None) -> cv2.VideoCapture:
    src: int | str = int(source) if str(source).isdigit() else str(source)
    if isinstance(src, str) and "://" in src:
        # Without timeouts a dead IP camera can block open()/read() for 30 s or more.
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, STREAM_TIMEOUT_MS]
        try:
            cap = cv2.VideoCapture(src, backend, params)
        except cv2.error:
            cap = cv2.VideoCapture(src, backend)
    else:
        cap = cv2.VideoCapture(src, backend)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low: we only want the newest frame
        if size and size[0] > 0 and size[1] > 0 and isinstance(src, int):
            # Webcams often open at 640x480 by default; 720p looks better on a big screen and
            # costs the model nothing (it resizes to its own input size anyway).
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    return cap


def connect(
    source: str, preferred: int | None = None, size: tuple[int, int] | None = None
) -> tuple[cv2.VideoCapture | None, int | None, str]:
    """Open the source and prove it works by reading one frame. Returns (cap, backend, error)."""
    backends = _backends_for(source)
    if preferred in backends:
        backends.remove(preferred)
        backends.insert(0, preferred)
    errors = []
    for be in backends:
        try:
            cap = open_capture(source, be, size)
        except cv2.error as e:  # noqa: PERF203
            errors.append(f"{be}: {e}")
            continue
        if not cap.isOpened():
            cap.release()
            continue
        ok = False
        for _ in range(10):  # some webcams return a few empty frames while warming up
            ok, frame = cap.read()
            if ok and frame is not None:
                break
            time.sleep(0.1)
        if ok:
            return cap, be, ""
        cap.release()
        errors.append(f"backend {be} opened but gave no frames")
    msg = f"cannot open {mask_source(source)}"
    if str(source).isdigit():
        msg += " (camera busy in another app or tab, or wrong index)"
    return None, None, msg


class LiveMonitor:
    """Reads frames on one thread and analyses the latest one on another, so a slow model
    never builds up a backlog: it just analyses fewer frames per second.

    Each run gets its own stop event, and start/stop are serialised by a lock, so a double
    click or a thread that was slow to exit can never leave a second reader holding the camera."""

    def __init__(self, cfg: Config, detector=None, max_events: int = 200):
        self.cfg = cfg
        self.detector = detector
        self.events: deque[dict] = deque(maxlen=max_events)
        self._lock = threading.Lock()
        self._log_lock = threading.Lock()  # the analysis and voice threads both write the run log
        self._ctl = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_no = 0
        self._frame_at = 0.0
        self._jpeg: bytes | None = None
        self._stop = threading.Event()
        self._stop.set()
        self._threads: list[threading.Thread] = []
        self.source = str(cfg.live.source)
        self.camera_name = cfg.live.camera_name
        self.state = "stopped"
        self.error: str | None = None
        self.analysed = 0
        self.analysis_fps = 0.0
        self.display_fps = 0.0
        self.reconnects = 0
        self.started_at: datetime | None = None
        self.run_dir: Path | None = None
        self.pipeline: Pipeline | None = None
        # What to check, as chosen on the live page; None = cfg.ppe.required.
        self.items: list[str] | None = None
        self._t0 = time.monotonic()
        self._focus: tuple[float, dict | None, int] = (0.0, None, 0)
        # Spoken warnings and the TV banner; off unless voice.enabled (or switched on from the page).
        self.voice = VoiceAlerts(cfg.voice, Path(cfg.output_dir) / "voice_cache")
        self.voice.on_said = self._on_said

    # -- control ----------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    @property
    def selected(self) -> list[str]:
        return list(self.cfg.ppe.required if self.items is None else self.items)

    def set_items(self, items: list[str]) -> list[str]:
        """Choose which PPE items to check. Applies to the running feed straight away."""
        clean = list(dict.fromkeys(str(i).strip().lower() for i in items))
        unknown = [i for i in clean if i not in ITEM_LABELS]
        if unknown:
            raise ValueError(f"unknown PPE item(s): {', '.join(unknown)}")
        self.items = clean
        pipe = self.pipeline
        if pipe is not None:
            pipe.set_required(clean)
        log.info("Live monitor now checking: %s", ", ".join(clean) or "nothing (people only)")
        return clean

    def start(self, source: str | None = None, items: list[str] | None = None) -> None:
        if items is not None:
            self.set_items(items)
        source = str(source if source else self.cfg.live.source)
        with self._ctl:
            if self.running and source == self.source and not self._stop.is_set():
                return  # already watching this source (a new item choice was applied above)
            self._stop_locked()
            self.source = source
            # The configured name belongs to the configured camera; another source (a webcam picked
            # on the page, say) is named after itself so its log isn't stamped with the wrong camera.
            self.camera_name = (self.cfg.live.camera_name if source == str(self.cfg.live.source)
                                else source_label(source))
            self.error = None
            self.state = "loading model"
            try:
                if self.detector is None:
                    from .detector import Detector

                    self.detector = Detector(self.cfg.model)
            except Exception as e:
                self.state, self.error = "error", f"model failed to load: {e}"
                raise
            stop = threading.Event()
            self._stop = stop
            self.analysed = 0
            self.analysis_fps = self.display_fps = 0.0
            self.reconnects = 0
            with self._lock:
                self._frame = None
                self._frame_no = 0
                self._jpeg = None
                self.events.clear()  # violation ids restart at V-0001 with each run
            self.started_at = datetime.now()
            started = self.started_at
            self.run_dir = Path(self.cfg.output_dir) / "live" / started.strftime("%Y%m%d-%H%M%S")
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._t0 = time.monotonic()
            self.voice.reset()
            fps = max(0.5, float(self.cfg.live.sample_fps))
            self.pipeline = Pipeline(
                self.cfg, self.detector, fps, self.camera_name, self.run_dir,
                wall_clock=lambda t: (started + timedelta(seconds=t)).isoformat(timespec="seconds"),
                on_open=self._on_open, on_close=self._on_close, required=self.selected,
                on_people=self._on_people, on_update=self._on_update,
            )
            self.state = "connecting"
            self._threads = [
                threading.Thread(target=self._read_loop, args=(stop,), name="ppe-reader", daemon=True),
                threading.Thread(target=self._analyse_loop, args=(stop, self.pipeline), name="ppe-analyser", daemon=True),
            ]
            if self.cfg.live.display_fps > 0:
                self._threads.append(threading.Thread(
                    target=self._display_loop, args=(stop, self.pipeline), name="ppe-display", daemon=True))
            for t in self._threads:
                t.start()
            log.info("Live monitor started on %s", mask_source(self.source))

    def stop(self) -> None:
        with self._ctl:
            self._stop_locked()

    def _stop_locked(self) -> None:
        was_running = bool(self._threads)
        self._stop.set()
        for t in self._threads:
            t.join(timeout=10)
            if t.is_alive():
                # It has its own (now set) stop event, so it exits as soon as the camera call returns.
                log.warning("%s still busy; it will exit on its own", t.name)
        self._threads = []
        if self.pipeline is not None:
            try:
                self.pipeline.finish(time.monotonic() - self._t0)
            except Exception:  # noqa: BLE001
                log.exception("closing violations failed")
            self.pipeline = None
        with self._lock:
            self._frame = None
            self._jpeg = None
        self.analysis_fps = self.display_fps = 0.0
        if self.state != "error":
            self.state = "stopped"
        if was_running:
            log.info("Live monitor stopped")

    def status(self) -> dict:
        age = time.monotonic() - self._frame_at if self._frame_at and self.state == "running" else None
        with self._lock:
            ongoing = sum(1 for e in self.events if not e.get("closed"))
            total = len(self.events)
        focus, in_view = self.focus()
        pipe = self.pipeline
        return {
            "focus": focus,
            "in_view": in_view,
            "people_checked": pipe.people_tracked(min_frames=8) if pipe else 0,  # seen ~1 s or more
            "people_flagged": pipe.people_with_violation() if pipe else 0,
            "state": self.state,
            "running": self.running,
            "source": mask_source(self.source),
            "camera": self.camera_name,
            "error": self.error,
            "frames_analysed": self.analysed,
            "analysis_fps": round(self.analysis_fps, 2),
            "display_fps": round(self.display_fps, 1),
            "frame_age_s": None if age is None else round(age, 1),
            "reconnects": self.reconnects,
            "started_at": self.started_at.isoformat(timespec="seconds") if self.started_at and self.running else None,
            "model": getattr(self.detector, "name", None),
            "device": getattr(self.detector, "device", None),
            "checking": [] if self.pipeline is None else self.pipeline.required,
            "selected": self.selected,
            "items": ITEM_LABELS,
            # Items the loaded model can see; None until the model has been loaded once.
            "detectable": None if self.detector is None else sorted(self.detector.class_map.detectable_items()),
            "violations": total,
            "ongoing": ongoing,
            "voice": self.voice.state(),
        }

    def set_voice(self, enabled: bool | None = None, muted: bool | None = None,
                  language: str | None = None) -> dict:
        """Switch spoken warnings on or off, mute them or pick a language. Applies straight away."""
        state = self.voice.update(enabled=enabled, muted=muted, language=language)
        log.info("Voice alerts: %s, %s, language %s", "on" if state["enabled"] else "off",
                 "muted" if state["muted"] else "sound on", state["language"])
        return state

    def latest_jpeg(self) -> bytes | None:
        return self._jpeg

    def recent_events(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self.events)[-limit:][::-1]

    # -- threads ----------------------------------------------------------------------------
    def _set(self, stop: threading.Event, state: str, error: str | None) -> None:
        if not stop.is_set():  # a thread from an old run must not overwrite the new run's state
            self.state, self.error = state, error

    def _read_loop(self, stop: threading.Event) -> None:
        backoff = 1.0
        is_file = _is_file(self.source)
        source = self.source
        backend: int | None = None
        while not stop.is_set():
            cap, be, err = connect(source, backend, (self.cfg.live.capture_width, self.cfg.live.capture_height))
            if stop.is_set():
                if cap is not None:
                    cap.release()
                break
            if cap is None:
                self._set(stop, "reconnecting", err)
                log.warning("%s; retrying in %.0fs", err, backoff)
                if stop.wait(backoff):
                    break
                backoff = min(backoff * 2, MAX_BACKOFF_S)
                self.reconnects += 1
                continue
            if backend != be:
                log.info("Opened %s with capture backend %s", mask_source(source), cap.getBackendName())
            backend, backoff = be, 1.0
            self._set(stop, "running", None)
            delay = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 25.0) if is_file else 0.0
            failures = 0
            try:
                while not stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if is_file:
                            break
                        failures += 1
                        if failures >= MAX_READ_FAILURES:
                            break
                        time.sleep(0.05)
                        continue
                    failures = 0
                    with self._lock:
                        if stop.is_set():
                            break
                        self._frame = frame
                        self._frame_no += 1
                        self._frame_at = time.monotonic()
                    if delay:
                        time.sleep(delay)  # play files at their real speed, like a camera
            finally:
                cap.release()
            if stop.is_set():
                break
            if is_file and not self.cfg.live.loop_file:
                self._set(stop, "finished", None)
                break
            if not is_file:
                self._set(stop, "reconnecting", "camera stopped sending frames; reconnecting")
                log.warning("Stream %s stopped sending frames; reconnecting", mask_source(source))
                self.reconnects += 1
                stop.wait(0.5)

    def _analyse_loop(self, stop: threading.Event, pipeline: Pipeline) -> None:
        period = 1.0 / max(0.5, float(self.cfg.live.sample_fps))
        last_no = -1
        q = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        while not stop.is_set():
            started = time.monotonic()
            with self._lock:
                frame, no = self._frame, self._frame_no
            if frame is None or no == last_no:
                if self.state == "finished":
                    break
                stop.wait(0.02)
                continue
            last_no = no
            t = started - self._t0
            try:
                res = pipeline.process(frame, t, no, header=self._header())
                if self.cfg.live.display_fps <= 0:
                    ok, buf = cv2.imencode(".jpg", res.annotated, q)
                    if ok and not stop.is_set():
                        self._jpeg = buf.tobytes()
                self.analysed += 1
            except Exception as e:  # noqa: BLE001 - keep the monitor alive, show the error
                log.exception("analysis failed")
                self._set(stop, self.state, f"analysis failed: {e}")
            took = time.monotonic() - started
            rate = 1.0 / max(took, period)
            self.analysis_fps = rate if self.analysis_fps == 0 else 0.7 * self.analysis_fps + 0.3 * rate
            stop.wait(max(0.0, period - took))

    def _header(self) -> str:
        return f"{self.camera_name}  {datetime.now():%H:%M:%S}"

    def _display_loop(self, stop: threading.Event, pipeline: Pipeline) -> None:
        """Redraw every new camera frame with the latest boxes, so the picture moves at camera
        speed (up to display_fps) even when the model only manages a few analyses per second."""
        period = 1.0 / max(1.0, float(self.cfg.live.display_fps))
        q = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        last_no = -1
        shown, since = 0, time.monotonic()
        while not stop.is_set():
            started = time.monotonic()
            with self._lock:
                frame, no = self._frame, self._frame_no
            if frame is not None and no != last_no and self.analysed > 0:
                last_no = no
                shown += 1
                if started - since >= 2.0:
                    self.display_fps = shown / (started - since)
                    shown, since = 0, started
                try:
                    ok, buf = cv2.imencode(".jpg", pipeline.redraw(frame, header=self._header()), q)
                    if ok and not stop.is_set():
                        self._jpeg = buf.tobytes()
                except Exception:  # noqa: BLE001 - drawing must never stop the monitor
                    log.exception("drawing failed")
            stop.wait(max(0.005, period - (time.monotonic() - started)))

    # -- alerts -----------------------------------------------------------------------------
    def _record(self, ev: ViolationEvent) -> dict:
        d = ev.to_dict()
        for k in ("evidence_full", "evidence_crop"):
            if d[k]:
                d[k] = Path(d[k]).relative_to(Path(self.cfg.output_dir)).as_posix()
        d["camera"] = self.camera_name
        return d

    def _write_log(self, kind: str, rec: dict) -> None:
        run_dir = self.run_dir
        if run_dir is None:
            return
        with self._log_lock, open(run_dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"event": kind, "logged_at": datetime.now().isoformat(timespec="seconds"),
                                **rec}, ensure_ascii=False) + "\n")

    def _on_people(self, t: float, people: list[tuple[PersonObs, int]], frame: np.ndarray | None = None) -> None:
        absent = self.cfg.ppe.absent_counts_as_missing
        speak = self.voice.enabled  # the colour fingerprint is only needed to recognise people for the voice
        views = []
        for p, tid in people:
            x1, y1, x2, y2 = (float(v) for v in p.box)
            look = appearance(frame, p.box) if speak and frame is not None and p.judged and tid >= 0 else None
            views.append(PersonView(track_id=tid, area=max(0.0, x2 - x1) * max(0.0, y2 - y1),
                                    statuses={k: v.status for k, v in p.items.items()}, judged=p.judged,
                                    missing=p.missing(absent), box=(x1, y1, x2, y2), look=look))
        # The person nearest the camera, item by item, for the checklist on the TV.
        judged = [(v, p) for v, (p, _) in zip(views, people) if v.judged and v.track_id >= 0]
        focus = None
        if judged:
            v, p = max(judged, key=lambda vp: vp[0].area)
            focus = {"track_id": v.track_id, "missing": v.missing_now(),
                     "items": {k: ("missing" if k in v.missing_now() else s) for k, s in v.statuses.items()},
                     "notes": {k: o.note for k, o in p.items.items() if o.note}}
        self._focus = (time.monotonic(), focus, len(judged))
        self.voice.observe(t, views)

    def focus(self) -> tuple[dict | None, int]:
        """(nearest person's item statuses, people in view), or (None, 0) if the analysis is stale."""
        at, focus, n = self._focus
        if self.state != "running" or time.monotonic() - at > 2.0:
            return None, 0
        return focus, n

    def _on_said(self, u, played: bool) -> None:
        """Every spoken warning / thank-you goes in the run log too, so the log says what was said."""
        self._write_log("voice", {**u.to_dict(), "played": played, "camera": self.camera_name})

    def _on_update(self, ev: ViolationEvent, added: list[str]) -> None:
        rec = self._record(ev)
        with self._lock:
            for i, old in enumerate(self.events):
                if old["id"] == ev.id:
                    self.events[i] = rec
        self._write_log("update", {**rec, "added": list(added)})
        log.warning("VIOLATION %s: worker T-%d also missing %s", ev.id, ev.track_id, ", ".join(added))
        try:
            self.voice.on_items_added(ev.track_id, list(added), dict(ev.notes), ev.end_t)
        except Exception:  # noqa: BLE001
            log.exception("voice alert failed")

    def _on_open(self, ev: ViolationEvent) -> None:
        rec = self._record(ev)
        with self._lock:
            self.events.append(rec)
        self._write_log("open", rec)
        log.warning("VIOLATION %s: worker T-%d %s", ev.id, ev.track_id, ", ".join(ev.items))
        try:
            self.voice.on_violation(ev.track_id, list(ev.items), dict(ev.notes), ev.end_t)
        except Exception:  # noqa: BLE001 - the alert is still recorded without a voice
            log.exception("voice alert failed")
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
                    cv2.imshow("Navi.AI - PPE Safety Monitor", img)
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
