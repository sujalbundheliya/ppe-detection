"""Fixes for wrong log entries seen at the booth: one person boxed twice, reflections in glass
judged as people, items found after a violation opened, and the wrong camera name in the log."""

import json

import numpy as np

from ppe_detection.violations import Observation, ViolationTracker
from ppe_detection.voice import PHRASES, PersonView

from .test_association import run
from .test_voice import announcer, person


# -- people -----------------------------------------------------------------------------------
def test_a_face_box_inside_a_body_box_is_one_person():
    people = run([([418, 273, 1130, 720], .8, "Person"), ([370, 465, 1057, 720], .7, "Person")])
    assert len(people) == 1
    assert list(people[0].box) == [370, 273, 1130, 720]  # the union of both boxes


def test_two_people_side_by_side_stay_two():
    assert len(run([([100, 50, 200, 350], .9, "Person"), ([180, 50, 280, 350], .9, "Person")])) == 2


def test_merging_can_be_switched_off():
    rows = [([418, 273, 1130, 720], .8, "Person"), ([370, 465, 1057, 720], .7, "Person")]
    assert len(run(rows, merge_person_overlap=0)) == 2


def test_faint_people_are_drawn_but_not_judged():
    (p,) = run([([100, 50, 200, 350], .45, "Person")])  # a reflection in a glass door
    assert not p.judged and p.skip_reason == "unsure"
    (p,) = run([([100, 50, 200, 350], .6, "Person")])
    assert p.judged


def test_people_in_an_ignored_area_are_not_judged():
    # Frame is 640x480; the right quarter (a glass cabinet) is ignored.
    zones = [[0.75, 0.0, 1.0, 1.0]]
    a, b = run([([100, 50, 200, 350], .9, "Person"), ([520, 50, 620, 350], .9, "Person")], ignore_zones=zones)
    assert a.judged
    assert not b.judged and b.skip_reason == "ignored area"


# -- eyewear crop -----------------------------------------------------------------------------
def test_eyewear_crop_leaves_out_the_helmet():
    """CLIP read a hard hat in the crop as "protective gear" and passed ordinary glasses as goggles."""
    from ppe_detection.config import EyewearConfig
    from ppe_detection.eyewear import EyewearChecker

    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:200] = (0, 0, 255)  # a red "helmet" over everything above y = 200
    box = np.array([260, 210, 380, 250], float)  # glasses just under it
    crop = EyewearChecker(cfg=EyewearConfig(crop_padding=0.2))._crop(frame, box)
    assert crop.shape == (224, 224, 3)
    assert not (crop[..., 0] > 200).any()  # (RGB) no red at all


# -- violations -------------------------------------------------------------------------------
def test_items_found_later_are_reported_as_an_update():
    updates = []
    vt = ViolationTracker(min_duration_s=1.0, gap_tolerance_s=0.5,
                          on_update=lambda ev, added: updates.append((ev.id, list(added))))
    box = np.array([0, 0, 100, 200], float)
    for i in range(10):
        vt.update(i / 5, i, [Observation(1, ["helmet", "vest"], box, .8)])
    for i in range(10, 20):
        vt.update(i / 5, i, [Observation(1, ["helmet", "vest", "goggles"], box, .8)])
    assert updates == [("V-0001", ["goggles"])]
    assert vt.events[0].items == ["helmet", "vest", "goggles"]


# -- voice ------------------------------------------------------------------------------------
def all_missing(tid=1, area=500, **over):
    st = {"helmet": "missing", "vest": "missing", "gloves": "missing", "goggles": "missing", **over}
    return PersonView(track_id=tid, area=area, statuses=st)


def test_all_four_missing_are_named_two_at_a_time():
    a, said = announcer(followup_s=6.0)
    a.observe(0.0, [all_missing()])
    u = a.on_violation(1, ["helmet", "vest", "gloves", "goggles"], {}, 0.0)
    assert u.items == ["helmet", "vest"]
    a.observe(3.0, [all_missing()])
    assert len(said) == 1  # not before followup_s
    a.observe(6.0, [all_missing()])
    assert said[-1].items == ["goggles", "gloves"] and said[-1].lang == u.lang
    a.observe(20.0, [all_missing()])
    assert len(said) == 2  # nothing left to name


def test_followup_skips_items_put_on_meanwhile():
    a, said = announcer(followup_s=6.0)
    a.observe(0.0, [all_missing()])
    a.on_violation(1, ["helmet", "vest", "gloves", "goggles"], {}, 0.0)
    a.observe(6.0, [all_missing(goggles="ok")])
    assert said[-1].items == ["gloves"]


def test_no_thank_you_while_other_items_are_still_missing():
    a, said = announcer(followup_s=100.0, thank_after_s=1.0)
    a.observe(0.0, [all_missing()])
    a.on_violation(1, ["helmet", "vest", "gloves", "goggles"], {}, 0.0)
    for t in (1.0, 2.0, 3.0, 4.0):  # helmet and vest on, gloves and goggles still missing
        a.observe(t, [all_missing(helmet="ok", vest="ok")])
    assert [u.kind for u in said] == ["warning"]
    for t in (5.0, 6.0, 7.0):
        a.observe(t, [all_missing(helmet="ok", vest="ok", gloves="ok", goggles="ok")])
    assert said[-1].kind == "clear"


def test_items_added_to_an_open_violation_are_spoken():
    a, said = announcer(followup_s=4.0)
    a.observe(0.0, [person(1, 500, helmet="missing", goggles="unknown")])
    a.on_violation(1, ["helmet"], {}, 0.0)
    a.on_items_added(1, ["goggles"], {"goggles": "ordinary glasses"}, 2.0)
    a.observe(4.0, [person(1, 500, helmet="missing", goggles="missing")])
    assert said[-1].clips == ["glasses", "goggles"]
    assert said[-1].text_en == f'{PHRASES["en"]["glasses"]} {PHRASES["en"]["goggles"]}'


def test_items_added_for_someone_not_warned_yet_warn_now():
    a, said = announcer()
    a.observe(0.0, [person(1, 500, goggles="missing")])
    u = a.on_items_added(1, ["goggles"], {}, 0.0)
    assert u is not None and u.items == ["goggles"]


# -- live log ---------------------------------------------------------------------------------
def test_source_label():
    from ppe_detection.live import source_label

    assert source_label("0") == "Webcam 0"
    assert source_label("rtsp://admin:pw@192.168.1.84:554/ch0_0.264") == "Camera 192.168.1.84:554"
    assert source_label("C:/videos/site.mp4") == "site.mp4"


def test_another_source_does_not_borrow_the_configured_camera_name(tmp_path):
    from ppe_detection.config import Config
    from ppe_detection.live import LiveMonitor

    from .conftest import FakeDetector, make_video

    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    cfg.live.source = "rtsp://cam/stream"
    cfg.live.camera_name = "VZON AI"
    m = LiveMonitor(cfg, detector=FakeDetector())
    video = make_video(tmp_path / "clip.mp4", seconds=1)
    m.start(source=str(video))
    try:
        assert m.status()["camera"] == "clip.mp4"
    finally:
        m.stop()


def test_voice_test_plays_even_when_muted(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from ppe_detection.config import Config
    from ppe_detection.server.app import create_app
    from ppe_detection.voice import Speaker

    from .conftest import FakeDetector

    said = []
    monkeypatch.setattr(Speaker, "say", lambda self, u, force=False: said.append((u, force, self.muted)))
    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    c = TestClient(create_app(cfg, detector=FakeDetector()))
    c.post("/api/live/voice", json={"muted": True})
    r = c.post("/api/live/voice/test", json={"language": "gu"})
    assert r.status_code == 200
    last = r.json()["last"]
    assert last["kind"] == "test" and last["lang"] == "gu" and last["text"] == PHRASES["gu"]["helmet"]
    (u, force, muted), = said
    assert force and muted and u.clips == ["helmet"]
    assert c.get("/favicon.ico").headers["content-type"] == "image/png"


def test_status_shows_the_nearest_person_item_by_item(tmp_path):
    from ppe_detection.config import Config
    from ppe_detection.live import LiveMonitor

    from .conftest import FakeDetector, make_video
    from .test_voice import wait_for

    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    cfg.live.source = str(make_video(tmp_path / "clip.mp4", seconds=3))
    m = LiveMonitor(cfg, detector=FakeDetector())
    m.start(items=["helmet", "vest"])
    try:
        assert wait_for(lambda: m.status()["focus"] is not None, 15)
        s = m.status()
        assert set(s["focus"]["items"]) == {"helmet", "vest"}
        assert s["in_view"] >= 1 and "people_checked" in s and "people_flagged" in s
    finally:
        m.stop()
    assert m.status()["focus"] is None


def test_live_log_records_voice_lines(tmp_path):
    from ppe_detection.config import Config
    from ppe_detection.live import LiveMonitor

    from .conftest import FakeDetector, make_video
    from .test_voice import make_clips, wait_for

    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    cfg.violations.min_duration_s = 0.5
    cfg.live.source = str(make_video(tmp_path / "clip.mp4", seconds=3))
    cfg.voice.enabled = True
    cfg.voice.clips_dir = str(make_clips(tmp_path / "clips"))
    m = LiveMonitor(cfg, detector=FakeDetector())
    m.voice.speaker.say = lambda u: None  # no playback thread left behind for other tests
    m.start(items=["helmet", "vest"])
    try:
        log = m.run_dir / "events.jsonl"
        assert wait_for(lambda: log.exists() and '"voice"' in log.read_text(encoding="utf-8"), 15)
    finally:
        m.stop()
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    kinds = [r["event"] for r in rows]
    assert "open" in kinds and "voice" in kinds
    voice = next(r for r in rows if r["event"] == "voice")
    assert voice["kind"] == "warning" and voice["played"] is True and voice["text"] == PHRASES["gu"]["helmet"]
    assert all("logged_at" in r for r in rows)
