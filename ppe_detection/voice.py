"""Spoken PPE warnings for the live camera: "Please wear your helmet", in Gujarati, Hindi or English.

Two parts:

* ``Announcer`` decides *whether* and *what* to say. It is pure logic with the time passed in,
  so it is easy to test. Each person is warned once: when a violation opens for the person at the
  checkpoint (the largest person in view), it names at most ``max_items`` items (the rest in one
  follow-up sentence), and says "thank you" at most once, when they wear what was missing. It
  never warns the same person again while they stay in view, even if the tracker loses them and
  gives them a new number: a new track that looks like someone who just vanished (clothes colours,
  size) is taken to be them. A new person gets their own warning.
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

import numpy as np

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
    box: tuple[float, float, float, float] | None = None  # x1, y1, x2, y2 in pixels
    look: np.ndarray | None = None  # appearance() of the person, to recognise them under a new track

    @property
    def centre(self) -> tuple[float, float] | None:
        if self.box is None:
            return None
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)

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
    person: int = 0  # the announcer's number for the real person (stays the same across track numbers)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "lang": self.lang, "clips": self.clips, "items": self.items,
                "track_id": self.track_id, "person": self.person, "text": self.text, "text_en": self.text_en,
                "at": self.at, "seq": self.seq}


def appearance(frame: np.ndarray, box) -> np.ndarray | None:
    """A colour fingerprint of a person (hue/saturation histogram of the middle of their box), used
    to tell whether a new track is the same person the tracker just lost. None if the box is empty."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    # The middle 60% of the width and 10-75% of the height: head and body, little background.
    cx1, cx2 = int(max(0, x1 + 0.2 * bw)), int(min(w, x2 - 0.2 * bw))
    cy1, cy2 = int(max(0, y1 + 0.1 * bh)), int(min(h, y1 + 0.75 * bh))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[cy1:cy2, cx1:cx2]), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist.astype(np.float32)


def similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    """How alike two appearance() fingerprints are: 1 = same colours, 0 or less = unrelated."""
    if a is None or b is None:
        return None
    import cv2

    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


@dataclass
class _Person:
    """One real person, who may have had several track numbers."""

    pid: int
    seen_t: float
    tracks: set[int] = field(default_factory=set)
    box: tuple[float, float, float, float] | None = None
    area: float = 0.0
    look: np.ndarray | None = None
    # waiting for a first warning: items -> notes (a violation is open, but they weren't the
    # person at the checkpoint yet, or the same sentence was said to someone a moment ago)
    due: list[str] = field(default_factory=list)
    due_notes: dict[str, str] = field(default_factory=dict)
    # set once warned
    warned: bool = False
    items: list[str] = field(default_factory=list)  # every item named to this person so far
    lang: str = "en"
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
        self.largest: int | None = None  # person id (pid) of the person at the checkpoint
        self.people: dict[int, _Person] = {}
        self.track_pid: dict[int, int] = {}  # tracker number -> person id
        self.by_message: dict[tuple, float] = {}
        self.last: Utterance | None = None
        self._seq = 0
        self._next_pid = 1

    def reset(self) -> None:
        """New run: forget people (track numbers restart) but keep the language settings."""
        with self._lock:
            self.largest = None
            self.people.clear()
            self.track_pid.clear()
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
        pid = self.track_pid.get(tid, 0)
        u = Utterance(
            kind=kind, lang=lang, clips=clips, items=items, track_id=tid, person=pid,
            text=" ".join(PHRASES[lang][c] for c in clips),
            text_en=" ".join(PHRASES["en"][c] for c in clips),
            at=self.now().isoformat(timespec="seconds"), seq=self._seq,
        )
        self.last = u
        self.emit(u)
        return u

    # -- who is who -------------------------------------------------------------------------
    def _match(self, v: PersonView, t: float, in_view: set[int]) -> _Person | None:
        """The remembered person a new track most likely is, or None for a new person. Only people
        none of whose tracks are in view now are candidates, so two people never become one."""
        best, best_score = None, 0.0
        for p in self.people.values():
            if p.tracks & in_view or t - p.seen_t > self.cfg.remember_s:
                continue
            if p.area > 0 and v.area > 0 and not 0.4 <= v.area / p.area <= 2.5:
                continue  # much nearer or farther than a moment ago: someone else
            sim = similarity(v.look, p.look)
            if sim is not None:
                if sim >= self.cfg.same_person_similarity and sim > best_score:
                    best, best_score = p, sim
            elif p.box is not None and v.box is not None and t - p.seen_t <= 1.5:
                # No picture to compare: only a track that restarts right where the old one ended.
                score = _iou(p.box, v.box)
                if score >= 0.5 and score > best_score:
                    best, best_score = p, score
        return best

    def _person(self, v: PersonView, t: float, in_view: set[int]) -> _Person:
        pid = self.track_pid.get(v.track_id)
        p = self.people.get(pid) if pid is not None else None
        if p is None:
            p = self._match(v, t, in_view)
            if p is None:
                p = _Person(pid=self._next_pid, seen_t=t)
                self._next_pid += 1
                self.people[p.pid] = p
            elif p.warned:
                log.info("Track T-%d looks like person %d (was T-%s); not warning again",
                         v.track_id, p.pid, ",".join(map(str, sorted(p.tracks))))
            p.tracks.add(v.track_id)
            self.track_pid[v.track_id] = p.pid
        p.seen_t = t
        p.box, p.area = v.box, v.area
        if v.look is not None:  # follow slow changes (light, turning round), keep the first look mostly
            p.look = v.look if p.look is None else (0.8 * p.look + 0.2 * v.look).astype(np.float32)
        return p

    def _pid(self, track_id: int) -> _Person | None:
        pid = self.track_pid.get(track_id)
        return None if pid is None else self.people.get(pid)

    # -- inputs -----------------------------------------------------------------------------
    def observe(self, t: float, people: list[PersonView]) -> None:
        """Called with every analysed frame, before violations are updated."""
        with self._lock:
            judged = [v for v in people if v.track_id >= 0 and v.judged]
            in_view = {v.track_id for v in people if v.track_id >= 0}
            pairs = [(v, self._person(v, t, in_view)) for v in judged]
            self.largest = max(pairs, key=lambda vp: vp[0].area)[1].pid if pairs else None
            for v, p in pairs:
                if not p.warned:
                    self._maybe_first_warning(p, v.missing_now(), t, v.track_id)
                    continue
                if p.thanked:
                    continue
                missing = v.missing_now()
                # Items still to be named: drop the ones put on meanwhile, then name the next ones.
                p.pending = [i for i in p.pending if v.statuses.get(i) != OK]
                if p.pending and self._at_checkpoint(p) and t - p.said_t >= self.cfg.followup_s:
                    batch = p.pending[: max(1, int(self.cfg.max_items))]
                    p.pending = p.pending[len(batch):]
                    p.items += batch
                    p.said_t = t
                    p.ok_since = None
                    self._say("warning", p.lang, self._clips(batch, p.notes), batch, v.track_id)
                    continue
                # Optional reminder (off by default: each person is warned once).
                again = [i for i in p.items if i in missing]
                if (self.cfg.repeat_after_s > 0 and again and self._at_checkpoint(p)
                        and t - p.said_t >= self.cfg.repeat_after_s):
                    p.said_t = t
                    p.ok_since = None
                    self._say("warning", p.lang, self._clips(again[: max(1, int(self.cfg.max_items))], p.notes),
                              again[: max(1, int(self.cfg.max_items))], v.track_id)
                    continue
                # "Thank you, you are safe" only when every item named is on and nothing else is missing.
                if not p.pending and not missing and all(v.statuses.get(i) == OK for i in p.items):
                    if p.ok_since is None:
                        p.ok_since = t
                    if t - p.ok_since >= self.cfg.thank_after_s:
                        p.thanked = True
                        self._say("clear", p.lang, ["clear"], [], v.track_id)
                else:
                    p.ok_since = None
            # Forget people gone longer than remember_s: if they come back, they are new.
            for pid in [k for k, p in self.people.items() if t - p.seen_t > self.cfg.remember_s]:
                for tid in self.people.pop(pid).tracks:
                    self.track_pid.pop(tid, None)

    def _at_checkpoint(self, p: _Person) -> bool:
        return not self.cfg.largest_person_only or self.largest is None or p.pid == self.largest

    def _maybe_first_warning(self, p: _Person, missing_now: list[str] | None, t: float,
                             track_id: int) -> Utterance | None:
        """Warn ``p`` for the items of their open violation that are still missing, if they are the
        person at the checkpoint and the same sentence wasn't just said to someone else."""
        if not p.due:
            return None
        if missing_now is not None:
            p.due = [i for i in p.due if i in missing_now]  # put on while waiting: nothing to say
            if not p.due:
                return None
        if not self._at_checkpoint(p):
            return None
        everything = self._ordered(p.due)
        ordered = everything[: max(1, int(self.cfg.max_items))]
        if not ordered:
            return None
        clips = self._clips(ordered, p.due_notes)
        key = tuple(clips)
        if t - self.by_message.get(key, -1e9) < self.cfg.message_cooldown_s:
            return None  # said to someone a moment ago; this person hears it once that has passed
        self.by_message[key] = t
        p.warned, p.lang, p.said_t = True, self._next_language(), t
        p.items, p.pending, p.notes = ordered, everything[len(ordered):], dict(p.due_notes)
        p.due, p.due_notes = [], {}
        return self._say("warning", p.lang, clips, ordered, track_id)

    def on_violation(self, track_id: int, items: list[str], notes: dict[str, str], t: float) -> Utterance | None:
        """A violation opened for ``track_id``. Returns what was said, or None (not the person at
        the checkpoint yet, already warned, or waiting for a moment: see observe)."""
        with self._lock:
            p = self._pid(track_id)
            if p is None:  # observe() wasn't told about this track (tests, or a skipped frame)
                p = _Person(pid=self._next_pid, seen_t=t, tracks={track_id})
                self._next_pid += 1
                self.people[p.pid] = p
                self.track_pid[track_id] = p.pid
            if p.warned:
                # Already warned (maybe under another track number): only items never named yet are
                # added, for the follow-up sentence. Nothing is said twice.
                if not p.thanked:
                    new = [i for i in self._ordered(items) if i not in p.items and i not in p.pending]
                    p.pending = self._ordered(p.pending + new)
                    p.notes.update(notes)
                return None
            p.due = self._ordered(list(dict.fromkeys(p.due + list(items))))
            p.due_notes.update(notes)
            return self._maybe_first_warning(p, None, t, track_id)

    def on_items_added(self, track_id: int, items: list[str], notes: dict[str, str], t: float) -> Utterance | None:
        """An open violation found more missing items. A warned person hears them in a follow-up
        sentence (see observe); someone not warned yet gets a first warning now."""
        with self._lock:
            p = self._pid(track_id)
            if p is not None and p.warned:
                if not p.thanked:
                    new = [i for i in self._ordered(items) if i not in p.items and i not in p.pending]
                    p.pending = self._ordered(p.pending + new)
                    p.notes.update(notes)
                    p.ok_since = None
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


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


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
