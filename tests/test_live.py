import threading
import time

from ppe_detection.config import Config
from ppe_detection.live import LiveMonitor

from .conftest import FakeDetector, make_video


def make_monitor(tmp_path):
    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    cfg.violations.min_duration_s = 0.5
    cfg.live.source = str(make_video(tmp_path / "clip.mp4", seconds=3))
    return LiveMonitor(cfg, detector=FakeDetector())


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.05)
    return False


def test_concurrent_starts_leave_one_reader(tmp_path):
    m = make_monitor(tmp_path)
    ts = [threading.Thread(target=m.start) for _ in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert wait_for(lambda: m.state == "running")
    names = [t.name for t in threading.enumerate() if t.name.startswith("ppe-")]
    assert sorted(names) == ["ppe-analyser", "ppe-display", "ppe-reader"], names  # one of each
    assert len(list((tmp_path / "out" / "live").iterdir())) == 1
    m.stop()
    assert not m.running and m.state == "stopped"
    assert not [t for t in threading.enumerate() if t.name.startswith("ppe-")]


def test_stop_then_start_again_works(tmp_path):
    m = make_monitor(tmp_path)
    m.start()
    assert wait_for(lambda: m.latest_jpeg() is not None)
    assert wait_for(lambda: m.status()["violations"] >= 1)
    m.stop()
    assert m.latest_jpeg() is None
    assert all(e["closed"] for e in m.recent_events())
    time.sleep(1.1)  # new run folder
    m.start()
    assert m.recent_events() == []  # ids restart per run, so old ones are cleared
    assert wait_for(lambda: m.latest_jpeg() is not None)
    m.stop()


def test_bad_source_reports_error_and_stops_cleanly(tmp_path):
    m = make_monitor(tmp_path)
    m.start("rtsp://127.0.0.1:1/none")
    assert wait_for(lambda: m.state == "reconnecting", 30)
    assert "cannot open" in m.status()["error"]
    m.stop()
    assert m.state == "stopped" and not m.running


def test_item_selection_applies_to_running_feed(tmp_path):
    m = make_monitor(tmp_path)
    m.start(items=["helmet"])
    assert m.pipeline.required == ["helmet"]
    assert wait_for(lambda: m.state == "running")
    m.set_items(["vest", "gloves"])  # FakeDetector (voxdroid classes) has no gloves
    assert m.pipeline.required == ["vest"]
    st = m.status()
    assert st["selected"] == ["vest", "gloves"] and st["checking"] == ["vest"]
    assert "gloves" not in st["detectable"]
    m.set_items([])
    assert m.pipeline.required == []
    m.stop()


def test_unknown_item_is_rejected(tmp_path):
    import pytest

    m = make_monitor(tmp_path)
    with pytest.raises(ValueError):
        m.set_items(["cape"])
    assert m.selected == m.cfg.ppe.required
