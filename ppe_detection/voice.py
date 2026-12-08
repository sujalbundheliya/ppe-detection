"""Spoken PPE warnings for the live camera: "Please wear your helmet", in Gujarati, Hindi or English.

Two parts:

* ``Announcer`` decides *whether* and *what* to say. It is pure logic with the time passed in,
  so it is easy to test: speak when a violation opens for the person at the checkpoint (the
  largest person in view), name at most ``max_items`` items, never repeat the same warning to the
  same person within ``track_cooldown_s`` or to anyone within ``message_cooldown_s``, and say
  "thank you" once a warned person is wearing what was missing.
* ``Speaker`` plays what the announcer chose, one sentence at a time, on a background thread:
  through the PC's sound output (the TV over HDMI, or a USB speaker), and optionally through the
  camera's own speaker via a go2rtc server, if the camera accepts audio that way.

Voice clips are WAV files in ``<clips_dir>/<language>/<clip>.wav``; see ``CLIPS`` for the names
and ``scripts/make_voice_clips.py`` to make them.
"""

from __future__ import annotations

import io
import logging
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from .config import VoiceConfig

log = logging.getLogger(__name__)

LANGUAGES = {"gu": "Gujarati", "hi": "Hindi", "en": "English"}

# Clip name -> sentence, per language. The clip files must say these sentences; the TV banner shows them.
PHRASES: dict[str, dict[str, str]] = {
    "en": {
        "helmet": "Please wear your helmet.",
        "vest": "Please wear your safety jacket.",
        "gloves": "Please wear your gloves.",
        "goggles": "Please wear your safety goggles.",
        "glasses": "Ordinary glasses are not safety goggles.",
        "clear": "Thank you, you are safe.",
    },
    "hi": {
        "helmet": "कृपया हेलमेट पहनें।",
        "vest": "कृपया सेफ्टी जैकेट पहनें।",
        "gloves": "कृपया दस्ताने पहनें।",
        "goggles": "कृपया सेफ्टी गॉगल्स पहनें।",
        "glasses": "साधारण चश्मा सेफ्टी गॉगल्स नहीं है।",
        "clear": "धन्यवाद, आप सुरक्षित हैं।",
    },
    "gu": {
        "helmet": "કૃપા કરીને હેલ્મેટ પહેરો.",
        "vest": "કૃપા કરીને સેફ્ટી જેકેટ પહેરો.",
        "gloves": "કૃપા કરીને હાથમોજાં પહેરો.",
        "goggles": "કૃપા કરીને સેફ્ટી ગોગલ્સ પહેરો.",
        "glasses": "સામાન્ય ચશ્મા સેફ્ટી ગોગલ્સ નથી.",
        "clear": "આભાર, તમે સુરક્ષિત છો.",
    },
}
CLIPS = list(PHRASES["en"])
ITEM_CLIPS = ["helmet", "vest", "gloves", "goggles"]  # items that have a clip of their own
ORDINARY_GLASSES = "ordinary glasses"  # the note association.py puts on goggles that are just glasses
OK = "ok"  # association.py's status for an item that is worn


@dataclass
class PersonView:
    """What the announcer needs to know about one tracked person in the current frame."""

    track_id: int
    area: float
    statuses: dict[str, str] = field(default_factory=dict)  # item -> "ok" / "missing" / ...
    judged: bool = True
    missing: list[str] | None = None  # items counted as missing (None: those with status "missing")

    def missing_now(self) -> list[str]:
        if self.missing is not None:
            return list(self.missing)
        return [i for i, s in self.statuses.items() if s == "missing"]


@dataclass
class Utterance:
    kind: str  # "warning" or "clear"
    lang: str
    clips: list[str]
    items: list[str]
    track_id: int
    text: str
    text_en: str
    at: str  # wall-clock time, ISO
    seq: int = 0

    def to_dict(self) -> dict:
        return {"kind": self.kind, "lang": self.lang, "clips": self.clips, "items": self.items,
                "track_id": self.track_id, "text": self.text, "text_en": self.text_en,
                "at": self.at, "seq": self.seq}


@dataclass
class _Warned:
    items: list[str]  # every item named to this person so far
    lang: str
    seen_t: float
    said_t: float = 0.0  # when the last sentence to this person was said
    pending: list[str] = field(default_factory=list)  # missing items not named yet (beyond max_items)
    notes: dict[str, str] = field(default_factory=dict)
    ok_since: float | None = None
    thanked: bool = False


class Announcer:
    def __init__(self, cfg: VoiceConfig, emit: Callable[[Utterance], None],
                 now: Callable[[], datetime] = datetime.now):
        self.cfg = cfg
        self.emit = emit
        self.now = now
        self.languages = [lang for lang in cfg.languages if lang in PHRASES] or ["en"]
        self.language = cfg.language if cfg.language in PHRASES or cfg.language == "rotate" else "rotate"
        self._turn = 0
        self._lock = threading.Lock()
        self.largest: int | None = None
        self.warned: dict[int, _Warned] = {}
        self.by_track: dict[tuple, float] = {}
        self.by_message: dict[tuple, float] = {}
        self.last: Utterance | None = None
        self._seq = 0

    def reset(self) -> None:
        """New run: forget people (track numbers restart) but keep the language settings."""
        with self._lock:
            self.largest = None
            self.warned.clear()
            self.by_track.clear()
            self.by_message.clear()
            self.last = None

    def set_language(self, language: str) -> None:
        if language != "rotate" and language not in PHRASES:
            raise ValueError(f"unknown language '{language}'; use rotate, {', '.join(PHRASES)}")
        self.language = language

    def _next_language(self) -> str:
        if self.language != "rotate":
            return self.language
        lang = self.languages[self._turn % len(self.languages)]
        self._turn += 1
        return lang

    def _say(self, kind: str, lang: str, clips: list[str], items: list[str], tid: int) -> Utterance:
        self._seq += 1
        u = Utterance(
            kind=kind, lang=lang, clips=clips, items=items, track_id=tid,
            text=" ".join(PHRASES[lang][c] for c in clips),
            text_en=" ".join(PHRASES["en"][c] for c in clips),
            at=self.now().isoformat(timespec="seconds"), seq=self._seq,
        )
        self.last = u
        self.emit(u)
        return u

    # -- inputs -----------------------------------------------------------------------------
    def observe(self, t: float, people: list[PersonView]) -> None:
        """Called with every analysed frame, before violations are updated."""
        with self._lock:
            judged = [p for p in people if p.track_id >= 0 and p.judged]
            self.largest = max(judged, key=lambda p: p.area).track_id if judged else None
            for p in judged:
                w = self.warned.get(p.track_id)
                if w is None or w.thanked:
                    continue
                w.seen_t = t
                missing = p.missing_now()
                # Items still to be named: drop the ones put on meanwhile, then name the next ones.
                w.pending = [i for i in w.pending if p.statuses.get(i) != OK]
                if (w.pending and p.track_id == self.largest and t - w.said_t >= self.cfg.followup_s):
                    batch = w.pending[: max(1, int(self.cfg.max_items))]
                    w.pending = w.pending[len(batch):]
                    w.items += batch
                    w.said_t = t
                    w.ok_since = None
                    clips = self._clips(batch, w.notes)
                    self.by_track[(p.track_id, tuple(clips))] = t
                    self._say("warning", w.lang, clips, batch, p.track_id)
                    continue
                # "Thank you, you are safe" only when every item named is on and nothing else is missing.
                if not w.pending and not missing and all(p.statuses.get(i) == OK for i in w.items):
                    if w.ok_since is None:
                        w.ok_since = t
                    if t - w.ok_since >= self.cfg.thank_after_s:
                        w.thanked = True
                        self._say("clear", w.lang, ["clear"], [], p.track_id)
                else:
                    w.ok_since = None
            for tid in [k for k, w in self.warned.items() if t - w.seen_t > 60]:
                del self.warned[tid]

    def on_violation(self, track_id: int, items: list[str], notes: dict[str, str], t: float) -> Utterance | None:
        """A violation just opened for ``track_id``. Returns what was said, or None."""
        with self._lock:
            if self.cfg.largest_person_only and self.largest is not None and track_id != self.largest:
                return None
            everything = self._ordered(items)
            ordered = everything[: max(1, int(self.cfg.max_items))]
            if not ordered:
                return None
            clips = self._clips(ordered, notes)
            key = tuple(clips)
            if t - self.by_track.get((track_id, key), -1e9) < self.cfg.track_cooldown_s:
                return None
            if t - self.by_message.get(key, -1e9) < self.cfg.message_cooldown_s:
                return None
            self.by_track[(track_id, key)] = t
            self.by_message[key] = t
            lang = self._next_language()
            self.warned[track_id] = _Warned(items=ordered, lang=lang, seen_t=t, said_t=t,
                                            pending=everything[len(ordered):], notes=dict(notes))
            return self._say("warning", lang, clips, ordered, track_id)

    def on_items_added(self, track_id: int, items: list[str], notes: dict[str, str], t: float) -> Utterance | None:
        """An open violation found more missing items. A warned person hears them in a follow-up
        sentence (see observe); someone not warned yet gets a first warning now."""
        with self._lock:
            w = self.warned.get(track_id)
            if w is not None and not w.thanked:
                new = [i for i in self._ordered(items) if i not in w.items and i not in w.pending]
                w.pending = self._ordered(w.pending + new)
                w.notes.update(notes)
                w.ok_since = None
                return None
        return self.on_violation(track_id, items, notes, t)

    def _ordered(self, items: list[str]) -> list[str]:
        ordered = [i for i in self.cfg.priority if i in items and i in ITEM_CLIPS]
        return ordered + [i for i in ITEM_CLIPS if i in items and i not in ordered]

    @staticmethod
    def _clips(items: list[str], notes: dict[str, str]) -> list[str]:
        clips: list[str] = []
        for i in items:
            if i == "goggles" and notes.get("goggles") == ORDINARY_GLASSES:
                clips.append("glasses")
            clips.append(i)
        return clips


# -- playback ---------------------------------------------------------------------------------
def clips_dir(cfg: VoiceConfig) -> Path:
    return Path(cfg.clips_dir).expanduser()


def missing_clips(cfg: VoiceConfig) -> list[str]:
    base = clips_dir(cfg)
    langs = [lang for lang in cfg.languages if lang in PHRASES] or ["en"]
    return [f"{lang}/{c}.wav" for lang in langs for c in CLIPS if not (base / lang / f"{c}.wav").is_file()]


def join_wavs(paths: list[Path], pause_s: float = 0.3) -> bytes:
    """Join WAV clips into one WAV (same format required), with a short pause between them."""
    out = io.BytesIO()
    params = None
    frames: list[bytes] = []
    for n, p in enumerate(paths):
        with wave.open(str(p), "rb") as w:
            pr = w.getparams()
            if params is None:
                params = pr
            elif (pr.nchannels, pr.sampwidth, pr.framerate) != (params.nchannels, params.sampwidth, params.framerate):
                raise ValueError(f"{p} has a different format from {paths[0]}; remake the clips together")
            if n:
                frames.append(b"\x00" * int(params.framerate * pause_s) * params.sampwidth * params.nchannels)
            frames.append(w.readframes(w.getnframes()))
    with wave.open(out, "wb") as w:
        w.setnchannels(params.nchannels)
        w.setsampwidth(params.sampwidth)
        w.setframerate(params.framerate)
        w.writeframes(b"".join(frames))
    return out.getvalue()


def play_local(path: Path) -> None:
    """Play a WAV file on this computer's default sound output and wait until it ends."""
    if sys.platform == "win32":
        import winsound

        winsound.PlaySound(str(path), winsound.SND_FILENAME | winsound.SND_NODEFAULT)
        return
    for cmd in (["afplay"], ["paplay"], ["aplay", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]):
        if shutil.which(cmd[0]):
            subprocess.run([*cmd, str(path)], check=False, timeout=30)
            return
    log.warning("No audio player found (afplay, paplay, aplay or ffplay); voice alert not played")


def send_to_camera(base_url: str, stream: str, path: Path) -> None:
    """Ask go2rtc to play a file through the camera's speaker (RTSP audio backchannel)."""
    src = f"ffmpeg:{path.resolve().as_posix()}#audio=pcma#input=file"
    url = f"{base_url.rstrip('/')}/api/streams?dst={urllib.parse.quote(stream, safe='')}&src={urllib.parse.quote(src, safe='')}"
    try:
        urllib.request.urlopen(urllib.request.Request(url, method="POST"), timeout=3).close()
    except Exception as e:  # noqa: BLE001 - the PC speaker still plays
        log.warning("camera speaker (go2rtc) failed: %s", e)


class Speaker:
    """Plays utterances one at a time on a background thread. At most one waits: a newer
    sentence replaces an older one that hasn't started, so the voice never falls behind."""

    def __init__(self, cfg: VoiceConfig, cache_dir: Path,
                 play: Callable[[Path], None] = play_local,
                 camera: Callable[[str, str, Path], None] = send_to_camera):
        self.cfg = cfg
        self.cache_dir = Path(cache_dir)
        self.play = play
        self.camera = camera
        self.muted = bool(cfg.muted)
        self.played = 0
        self.last_error: str | None = None
        self._q: queue.Queue[Utterance] = queue.Queue(maxsize=1)
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def say(self, u: Utterance, force: bool = False) -> None:
        if self.muted and not force:
            return
        with self._lock:
            try:
                self._q.get_nowait()  # drop the one still waiting
            except queue.Empty:
                pass
            self._q.put_nowait(u)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._loop, name="ppe-voice", daemon=True)
                self._thread.start()

    def file_for(self, u: Utterance) -> Path:
        base = clips_dir(self.cfg) / u.lang
        paths = [base / f"{c}.wav" for c in u.clips]
        missing = [p.name for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"voice clip {u.lang}/{', '.join(missing)} not found in {clips_dir(self.cfg)}")
        if len(paths) == 1:
            return paths[0]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        out = self.cache_dir / f"{u.lang}-{'-'.join(u.clips)}.wav"
        if not out.is_file() or out.stat().st_mtime < max(p.stat().st_mtime for p in paths):
            out.write_bytes(join_wavs(paths))  # remade when the clips are remade
        return out

    def _loop(self) -> None:
        while True:
            try:
                u = self._q.get(timeout=5)
            except queue.Empty:
                return
            if self.muted and u.kind != "test":
                continue
            try:
                path = self.file_for(u)
                if self.cfg.camera_speaker and self.cfg.go2rtc_url:
                    threading.Thread(target=self.camera, args=(self.cfg.go2rtc_url, self.cfg.go2rtc_stream, path),
                                     daemon=True).start()
                if self.cfg.pc_speaker:
                    self.play(path)
                self.played += 1
                self.last_error = None
            except Exception as e:  # noqa: BLE001 - a missing clip must never stop the monitor
                self.last_error = str(e)
                log.warning("voice alert failed: %s", e)
            time.sleep(max(0.0, float(self.cfg.gap_s)))


class VoiceAlerts:
    """The live monitor's voice: an Announcer feeding a Speaker, switchable at run time."""

    def __init__(self, cfg: VoiceConfig, cache_dir: Path, speaker: Speaker | None = None):
        self.cfg = cfg
        self.enabled = bool(cfg.enabled)
        self.speaker = speaker or Speaker(cfg, cache_dir)
        self.announcer = Announcer(cfg, self._emit)
        self.on_said: Callable[[Utterance, bool], None] | None = None  # (sentence, played aloud?)

    def _emit(self, u: Utterance) -> None:
        muted = self.speaker.muted
        log.info("Voice (%s)%s: %s", u.lang, " [muted]" if muted else "", u.text_en)
        self.speaker.say(u)
        if self.on_said is not None:
            try:
                self.on_said(u, not muted)
            except Exception:  # noqa: BLE001 - logging must never stop the voice
                log.exception("voice log failed")

    # live monitor hooks
    def observe(self, t: float, people: list[PersonView]) -> None:
        if self.enabled:
            self.announcer.observe(t, people)

    def on_violation(self, track_id: int, items: list[str], notes: dict[str, str], t: float) -> None:
        if self.enabled:
            self.announcer.on_violation(track_id, items, notes, t)

    def on_items_added(self, track_id: int, items: list[str], notes: dict[str, str], t: float) -> None:
        if self.enabled:
            self.announcer.on_items_added(track_id, items, notes, t)

    def reset(self) -> None:
        self.announcer.reset()

    def test(self, language: str | None = None) -> Utterance:
        """Say "Please wear your helmet" now, even when muted or switched off, to check the
        speakers before visitors arrive. Shows on the banner; not written to the violation log."""
        lang = language if language in PHRASES else (
            self.announcer.language if self.announcer.language in PHRASES else self.announcer.languages[0])
        with self.announcer._lock:
            self.announcer._seq += 1
            u = Utterance(kind="test", lang=lang, clips=["helmet"], items=[], track_id=-1,
                          text=PHRASES[lang]["helmet"], text_en=PHRASES["en"]["helmet"],
                          at=datetime.now().isoformat(timespec="seconds"), seq=self.announcer._seq)
            self.announcer.last = u
        log.info("Voice test (%s): %s", lang, u.text_en)
        self.speaker.say(u, force=True)
        return u

    # settings from the live page
    def update(self, enabled: bool | None = None, muted: bool | None = None, language: str | None = None) -> dict:
        if language is not None:
            self.announcer.set_language(language)
        if enabled is not None:
            self.enabled = bool(enabled)
        if muted is not None:
            self.speaker.muted = bool(muted)
        return self.state()

    def state(self) -> dict:
        last = self.announcer.last
        missing = missing_clips(self.cfg) if self.enabled else []
        return {
            "enabled": self.enabled,
            "muted": self.speaker.muted,
            "language": self.announcer.language,
            "languages": {k: LANGUAGES[k] for k in self.announcer.languages},
            "camera_speaker": bool(self.cfg.camera_speaker and self.cfg.go2rtc_url),
            "missing_clips": len(missing),
            "error": (f"{len(missing)} voice clips missing in {clips_dir(self.cfg)}; run scripts/make_voice_clips.py"
                      if missing else self.speaker.last_error),
            "last": last.to_dict() if last else None,
        }
