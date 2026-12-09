"""Web app: upload a recorded video for a report, and watch the live camera with alerts."""

from __future__ import annotations

import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..config import Config

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".mpg", ".mpeg", ".wmv", ".webm", ".ts"}


class LiveStart(BaseModel):
    source: str | None = None
    items: list[str] | None = None  # PPE items to check; None = the config's ppe.required


class LiveItems(BaseModel):
    items: list[str]


class LiveVoice(BaseModel):
    enabled: bool | None = None
    muted: bool | None = None
    language: str | None = None  # rotate | gu | hi | en


def create_app(cfg: Config, detector=None) -> FastAPI:
    out_root = Path(cfg.output_dir)
    (out_root / "jobs").mkdir(parents=True, exist_ok=True)
    state: dict = {"detector": detector, "jobs": {}, "monitor": None}
    lock = threading.Lock()
    executor = ThreadPoolExecutor(max_workers=1)  # one video at a time keeps memory predictable

    def get_detector():
        with lock:
            if state["detector"] is None:
                from ..detector import Detector

                state["detector"] = Detector(cfg.model)
            return state["detector"]

    def get_monitor():
        with lock:
            if state["monitor"] is None:
                from ..live import LiveMonitor

                state["monitor"] = LiveMonitor(cfg)
            return state["monitor"]

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if cfg.live.autostart:
            # The live monitor loads its own model instance, separate from video jobs.
            threading.Thread(target=get_monitor().start, daemon=True).start()
        yield
        if state["monitor"] is not None:
            state["monitor"].stop()
        executor.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="VZON.AI PPE Safety Monitor", version="0.1.0", lifespan=lifespan)
    @app.middleware("http")
    async def no_stale_ui(request, call_next):
        # Pages and their CSS/JS change with the code: make browsers revalidate (a cheap 304)
        # instead of showing an old layout after an update.
        resp = await call_next(request)
        p = request.url.path
        if p.startswith("/static/") or resp.headers.get("content-type", "").startswith("text/html"):
            resp.headers["Cache-Control"] = "no-cache"
        return resp

    app.mount("/outputs", StaticFiles(directory=str(out_root)), name="outputs")
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    # -- pages ------------------------------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/live", response_class=HTMLResponse)
    def live_page() -> str:
        return (STATIC / "live.html").read_text(encoding="utf-8")

    @app.get("/healthz")
    def health() -> dict:
        return {"ok": True}

    # -- recorded video jobs ----------------------------------------------------------------
    def run_job(job_id: str, path: Path, start: datetime | None) -> None:
        from ..video import process_video

        job = state["jobs"][job_id]
        job["status"] = "running"
        try:
            def prog(p: float) -> None:
                job["progress"] = round(p, 3)

            r = process_video(
                path, cfg, path.parent, detector=get_detector(), start_time=start,
                progress=prog, display_name=job["filename"],
            )
            base = f"/outputs/jobs/{job_id}"
            job.update(
                status="done", progress=1.0, summary=r.summary,
                report_html=f"{base}/report.html", report_pdf=f"{base}/report.pdf",
                report_json=f"{base}/report.json",
                annotated_video=f"{base}/annotated.mp4" if r.annotated_video else None,
            )
        except Exception as e:  # noqa: BLE001
            log.exception("job %s failed", job_id)
            job.update(status="failed", error=str(e))
        finally:
            job["finished_at"] = datetime.now().isoformat(timespec="seconds")

    @app.post("/api/jobs")
    def create_job(file: UploadFile = File(...), start_time: str | None = Form(None)) -> dict:
        name = Path(file.filename or "video.mp4").name
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(400, f"unsupported file type '{ext}'")
        start = None
        if start_time:
            try:
                start = datetime.fromisoformat(start_time)
            except ValueError:
                raise HTTPException(400, "start_time must be ISO format, e.g. 2026-11-30T09:00:00")
        job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = out_root / "jobs" / job_id
        d.mkdir(parents=True)
        path = d / f"input{ext}"
        with open(path, "wb") as f:
            shutil.copyfileobj(file.file, f)
        state["jobs"][job_id] = {
            "id": job_id, "filename": name, "status": "queued", "progress": 0.0,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        executor.submit(run_job, job_id, path, start)
        return state["jobs"][job_id]

    @app.get("/api/jobs")
    def list_jobs() -> list[dict]:
        return sorted(state["jobs"].values(), key=lambda j: j["created_at"], reverse=True)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        job = state["jobs"].get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    # -- live -------------------------------------------------------------------------------
    @app.get("/api/live/status")
    def live_status() -> dict:
        m = state["monitor"]
        if m:
            return m.status()
        from ..live import mask_source

        from ..classes import ITEM_LABELS

        return {"state": "stopped", "running": False, "violations": 0, "ongoing": 0,
                "camera": cfg.live.camera_name, "source": mask_source(cfg.live.source),
                "selected": list(cfg.ppe.required), "items": ITEM_LABELS, "detectable": None}

    @app.post("/api/live/start")
    def live_start(body: LiveStart | None = None) -> dict:
        m = get_monitor()
        source = body.source.strip() if body and body.source and body.source.strip() else None
        try:
            m.start(source, body.items if body else None)
        except ValueError as e:
            raise HTTPException(400, str(e))
        except Exception as e:  # noqa: BLE001 - report it on the page instead of a bare 500
            log.exception("live start failed")
            m.error = m.error or str(e)
            m.state = "error"
        return m.status()

    @app.post("/api/live/items")
    def live_items(body: LiveItems) -> dict:
        """Pick which PPE items the live feed checks; a running feed switches immediately."""
        m = get_monitor()
        try:
            m.set_items(body.items)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return m.status()

    @app.get("/api/live/voice")
    def live_voice_get() -> dict:
        """Voice alert settings and the last sentence spoken (the TV banner shows it)."""
        return get_monitor().voice.state()

    @app.post("/api/live/voice")
    def live_voice(body: LiveVoice) -> dict:
        """Switch spoken warnings on or off, mute them, or choose the language."""
        try:
            return get_monitor().set_voice(enabled=body.enabled, muted=body.muted, language=body.language)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.post("/api/live/voice/test")
    def live_voice_test(body: LiveVoice | None = None) -> dict:
        """Play a sample warning now (even when muted) to check the speakers."""
        m = get_monitor()
        m.voice.test(body.language if body else None)
        return m.voice.state()

    @app.post("/api/live/stop")
    def live_stop() -> dict:
        m = state["monitor"]
        if m:
            m.stop()
            return m.status()
        return {"state": "stopped"}

    @app.get("/api/live/events")
    def live_events(limit: int = 50) -> list[dict]:
        m = state["monitor"]
        return m.recent_events(limit) if m else []

    @app.get("/api/live/frame.jpg")
    def live_frame():
        m = state["monitor"]
        jpg = m.latest_jpeg() if m else None
        if not jpg:
            raise HTTPException(404, "no frame yet")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/live/stream")
    def live_stream():
        m = state["monitor"]
        if m is None:
            raise HTTPException(409, "live monitor not started")

        def gen():
            last = None
            while m.running or m.latest_jpeg() is not None:
                jpg = m.latest_jpeg()
                if jpg is not None and jpg is not last:
                    last = jpg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.02)
                if not m.running:
                    break

        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    # -- browser webcam: the page sends frames, the server sends back annotated ones ---------
    cams: dict[str, dict] = {}
    cam_lock = threading.Lock()

    def get_cam_detector():
        with lock:
            if state.get("cam_detector") is None:
                from ..detector import Detector

                state["cam_detector"] = Detector(cfg.model)
            return state["cam_detector"]

    @app.get("/webcam", response_class=HTMLResponse)
    def webcam_page() -> str:
        return (STATIC / "webcam.html").read_text(encoding="utf-8")

    @app.post("/api/webcam/frame")
    async def webcam_frame(request: Request, sid: str) -> Response:
        import cv2
        import numpy as np

        if not sid.isalnum() or len(sid) > 32:
            raise HTTPException(400, "bad session id")
        body = await request.body()
        frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(400, "not an image")

        def run() -> bytes:
            det = get_cam_detector()
            now = time.monotonic()
            with cam_lock:
                for k in [k for k, v in cams.items() if now - v["seen"] > 120]:
                    old = cams.pop(k)
                    old["pipe"].finish(now - old["t0"])
                cam = cams.get(sid)
                if cam is None:
                    from ..pipeline import Pipeline

                    started = datetime.now()
                    cam = cams[sid] = {
                        "t0": now, "n": 0, "events": [], "seen": now,
                        "pipe": Pipeline(
                            cfg, det, cfg.live.sample_fps, "Webcam",
                            out_root / "webcam" / f"{started:%Y%m%d-%H%M%S}-{sid[:8]}",
                            wall_clock=lambda t, s=started: (s + timedelta(seconds=t)).isoformat(timespec="seconds"),
                            on_open=lambda ev: None,  # save the snapshot as soon as a violation starts
                        ),
                    }
                cam["seen"] = now
                cam["n"] += 1
                res = cam["pipe"].process(frame, now - cam["t0"], cam["n"],
                                          header=f"Webcam  {datetime.now():%H:%M:%S}")
            ok, buf = cv2.imencode(".jpg", res.annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            return buf.tobytes()

        jpg = await run_in_threadpool(run)
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/webcam/events")
    def webcam_events(sid: str) -> list[dict]:
        cam = cams.get(sid)
        if cam is None:
            return []
        out = []
        for e in reversed(cam["pipe"].violations.events):
            d = e.to_dict()
            for k in ("evidence_full", "evidence_crop"):
                if d[k]:
                    d[k] = Path(d[k]).relative_to(out_root).as_posix()
            out.append(d)
        return out

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        logo = STATIC / "logo.png"  # the Navisafe shield
        if logo.is_file():
            return FileResponse(logo, media_type="image/png")
        return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")

    return app
