import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from ppe_detection.config import Config
from ppe_detection.server.app import create_app

from .conftest import FakeDetector, make_video


def make_client(tmp_path):
    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    cfg.violations.min_duration_s = 0.5
    app = create_app(cfg, detector=FakeDetector())
    return TestClient(app), app


def test_pages(tmp_path):
    c, _ = make_client(tmp_path)
    for url in ["/", "/webcam", "/live", "/healthz", "/static/style.css"]:
        assert c.get(url).status_code == 200, url


def test_upload_job_runs_to_a_report(tmp_path):
    c, _ = make_client(tmp_path)
    video = make_video(tmp_path / "clip.mp4", seconds=3)
    with open(video, "rb") as f:
        r = c.post("/api/jobs", files={"file": ("site cam.mp4", f, "video/mp4")})
    assert r.status_code == 200
    job_id = r.json()["id"]
    for _ in range(100):
        job = c.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert job["status"] == "done", job
    assert job["summary"]["violations_total"] == 1
    assert c.get(job["report_html"]).status_code == 200
    assert c.get(job["report_pdf"]).content.startswith(b"%PDF")


def test_rejects_non_video_upload(tmp_path):
    c, _ = make_client(tmp_path)
    r = c.post("/api/jobs", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400


def test_webcam_frames_come_back_annotated(tmp_path, monkeypatch):
    c, app = make_client(tmp_path)
    import ppe_detection.detector as d

    monkeypatch.setattr(d, "Detector", lambda cfg: FakeDetector())
    img = np.full((400, 320, 3), 100, np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    for _ in range(3):
        r = c.post("/api/webcam/frame?sid=test1", content=buf.tobytes(), headers={"Content-Type": "image/jpeg"})
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
    assert c.post("/api/webcam/frame?sid=bad!id", content=buf.tobytes()).status_code == 400
    assert c.get("/api/webcam/events?sid=test1").status_code == 200


def test_live_item_selection(tmp_path):
    c, _ = make_client(tmp_path)
    assert "helmet" in c.get("/api/live/status").json()["items"]
    r = c.post("/api/live/items", json={"items": ["helmet", "mask"]})
    assert r.status_code == 200 and r.json()["selected"] == ["helmet", "mask"]
    assert c.post("/api/live/items", json={"items": ["cape"]}).status_code == 400
