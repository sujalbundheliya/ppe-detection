import threading
import time
import wave
from pathlib import Path

import pytest

from ppe_detection.config import Config, VoiceConfig, load_config
from ppe_detection.voice import (CLIPS, PHRASES, Announcer, PersonView, Speaker, Utterance, VoiceAlerts,
                                 join_wavs, missing_clips)

ROOT = Path(__file__).resolve().parents[1]


def write_wav(path: Path, seconds=0.2, rate=16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x01\x00" * int(seconds * rate))
    return path


def make_clips(base: Path, langs=("gu", "hi", "en")):
    for lang in langs:
        for c in CLIPS:
            write_wav(base / lang / f"{c}.wav")
    return base


def announcer(**kw):
    cfg = VoiceConfig(enabled=True, **kw)
    said: list[Utterance] = []
    return Announcer(cfg, said.append), said


def person(tid, area, **statuses):
    return PersonView(track_id=tid, area=area, statuses=statuses)


def test_warns_the_person_nearest_the_camera_only():
    a, said = announcer(language="en")
    a.observe(0.0, [person(1, 100, helmet="missing"), person(2, 900, helmet="missing")])
    assert a.on_violation(1, ["helmet"], {}, 0.0) is None  # small person in the back
    u = a.on_violation(2, ["helmet"], {}, 0.0)
    assert u.text == "Please wear your helmet." and u.track_id == 2 and said == [u]


def test_names_at_most_two_items_in_priority_order():
    a, _ = announcer(language="en")
    u = a.on_violation(1, ["gloves", "vest", "goggles", "helmet"], {}, 0.0)
    assert u.clips == ["helmet", "vest"]
    assert u.text == "Please wear your helmet. Please wear your safety jacket."


def test_ordinary_glasses_get_their_own_sentence():
    a, _ = announcer(language="en", max_items=1)
    u = a.on_violation(1, ["goggles"], {"goggles": "ordinary glasses"}, 0.0)
    assert u.clips == ["glasses", "goggles"]
    assert u.text.startswith("Ordinary glasses are not safety goggles.")


def test_cooldowns_stop_repeats():
    a, said = announcer(language="en", track_cooldown_s=20, message_cooldown_s=6)
    assert a.on_violation(1, ["helmet"], {}, 0.0)
    assert a.on_violation(2, ["helmet"], {}, 3.0) is None  # same sentence to anyone within 6 s
    assert a.on_violation(2, ["helmet"], {}, 7.0)
    assert a.on_violation(1, ["helmet"], {}, 15.0) is None  # same person within 20 s
    assert a.on_violation(1, ["vest"], {}, 15.0)  # a different warning is fine
    assert a.on_violation(1, ["helmet"], {}, 21.0)
    assert len(said) == 4


def test_languages_take_turns_and_can_be_fixed():
    a, _ = announcer(message_cooldown_s=0, track_cooldown_s=0)
    langs = [a.on_violation(1, ["helmet"], {}, float(t)).lang for t in range(4)]
    assert langs == ["gu", "hi", "en", "gu"]
    assert a.on_violation(1, ["vest"], {}, 9.0).text == PHRASES["hi"]["vest"]
    a.set_language("hi")
    u = a.on_violation(1, ["helmet"], {}, 10.0)
    assert u.lang == "hi" and u.text_en == "Please wear your helmet."
    with pytest.raises(ValueError):
        a.set_language("fr")


def test_thanks_once_the_person_puts_it_on():
    a, said = announcer(language="en", thank_after_s=1.0)
    a.observe(0.0, [person(1, 500, helmet="missing", vest="ok")])
    a.on_violation(1, ["helmet"], {}, 0.0)
    a.observe(1.0, [person(1, 500, helmet="ok", vest="ok")])
    a.observe(1.5, [person(1, 500, helmet="missing", vest="ok")])  # took it off again: start over
    a.observe(2.0, [person(1, 500, helmet="ok", vest="ok")])
    assert [u.kind for u in said] == ["warning"]
    a.observe(3.1, [person(1, 500, helmet="ok", vest="ok")])
    a.observe(5.0, [person(1, 500, helmet="ok", vest="ok")])
    assert [u.kind for u in said] == ["warning", "clear"]  # thanked once, in the warning's language
    assert said[-1].text == "Thank you, you are safe."


def test_join_wavs(tmp_path):
    a = write_wav(tmp_path / "a.wav", 0.5)
    b = write_wav(tmp_path / "b.wav", 0.25)
    out = tmp_path / "ab.wav"
    out.write_bytes(join_wavs([a, b], pause_s=0.25))
    with wave.open(str(out)) as w:
        assert w.getnframes() == int(16000 * 1.0)
    write_wav(tmp_path / "c.wav", 0.1, rate=8000)
    with pytest.raises(ValueError):
        join_wavs([a, tmp_path / "c.wav"])


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_speaker_plays_joined_clips_and_survives_missing_ones(tmp_path):
    cfg = VoiceConfig(enabled=True, clips_dir=str(make_clips(tmp_path / "clips", ["en"])), gap_s=0)
    played: list[Path] = []
    sp = Speaker(cfg, tmp_path / "cache", play=played.append, camera=lambda *a: None)
    u = Utterance("warning", "en", ["helmet", "vest"], ["helmet", "vest"], 1, "", "", "")
    sp.say(u)
    assert wait_for(lambda: len(played) == 1)
    assert played[0].parent == tmp_path / "cache" and played[0].is_file()
    sp.say(Utterance("warning", "gu", ["helmet"], ["helmet"], 1, "", "", ""))  # no Gujarati clips
    assert wait_for(lambda: sp.last_error is not None)
    assert len(played) == 1
    sp.muted = True
    sp.say(u)
    time.sleep(0.2)
    assert len(played) == 1


def test_camera_speaker_gets_the_same_file(tmp_path):
    cfg = VoiceConfig(enabled=True, clips_dir=str(make_clips(tmp_path / "clips", ["en"])), gap_s=0,
                      camera_speaker=True, go2rtc_url="http://127.0.0.1:1984", pc_speaker=False)
    sent = []
    done = threading.Event()
    sp = Speaker(cfg, tmp_path / "cache", play=lambda p: None,
                 camera=lambda url, stream, path: (sent.append((url, stream, path.name)), done.set()))
    sp.say(Utterance("warning", "en", ["helmet"], ["helmet"], 1, "", "", ""))
    assert done.wait(5)
    assert sent == [("http://127.0.0.1:1984", "camera", "helmet.wav")]


def test_state_reports_missing_clips(tmp_path):
    cfg = VoiceConfig(enabled=True, clips_dir=str(tmp_path / "none"))
    v = VoiceAlerts(cfg, tmp_path / "cache")
    st = v.state()
    assert st["missing_clips"] == 18 and "make_voice_clips" in st["error"]
    make_clips(tmp_path / "none")
    assert missing_clips(cfg) == [] and v.state()["error"] is None
    assert v.update(muted=True, language="en")["muted"] is True
    assert v.update(enabled=False)["enabled"] is False


def test_live_monitor_speaks_and_reports_the_sentence(tmp_path):
    from .conftest import FakeDetector, make_video
    from ppe_detection.live import LiveMonitor

    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    cfg.violations.min_duration_s = 0.5
    cfg.live.source = str(make_video(tmp_path / "clip.mp4", seconds=3))
    cfg.voice.enabled = True
    cfg.voice.clips_dir = str(make_clips(tmp_path / "clips"))
    m = LiveMonitor(cfg, detector=FakeDetector())
    played: list[Path] = []
    m.voice.speaker.play = played.append
    m.start(items=["helmet", "vest"])
    try:
        assert wait_for(lambda: played, 15)
        last = m.status()["voice"]["last"]
        assert last["kind"] == "warning" and last["items"] == ["helmet"]
        assert last["lang"] == "gu" and last["text"] == PHRASES["gu"]["helmet"]
        assert played[0] == tmp_path / "clips" / "gu" / "helmet.wav"
        m.set_voice(enabled=False)
        assert m.status()["voice"]["enabled"] is False
    finally:
        m.stop()


def test_voice_api(tmp_path):
    from fastapi.testclient import TestClient

    from ppe_detection.server.app import create_app

    from .conftest import FakeDetector

    cfg = Config()
    cfg.output_dir = str(tmp_path / "out")
    c = TestClient(create_app(cfg, detector=FakeDetector()))
    assert c.get("/api/live/voice").json()["enabled"] is False
    r = c.post("/api/live/voice", json={"enabled": True, "language": "hi", "muted": True})
    assert r.status_code == 200 and r.json()["language"] == "hi" and r.json()["muted"] is True
    assert c.get("/api/live/status").json()["voice"]["enabled"] is True
    assert c.post("/api/live/voice", json={"language": "fr"}).status_code == 400
    page = c.get("/live").text
    assert "swVoice" in page and "VZON<span>.AI" in page and "Powered by Navisafe" in page


def test_booth_config_and_cli_flags():
    cfg = load_config(ROOT / "configs" / "booth.yaml", env={})
    assert cfg.voice.enabled and cfg.violations.cooldown_s == 8.0
    assert load_config(ROOT / "configs" / "default.yaml", env={}).voice.enabled is False
    from ppe_detection.cli import _apply_voice, build_parser

    a = build_parser().parse_args(["serve", "--voice", "--voice-lang", "gu"])
    cfg = Config()
    _apply_voice(cfg, a)
    assert cfg.voice.enabled and cfg.voice.language == "gu"
