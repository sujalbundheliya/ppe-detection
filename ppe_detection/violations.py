"""Turn per-frame "missing item" observations into one violation event per tracked person.

A person who walks past without a helmet for 20 seconds is one violation, not 100 frames
of alerts. An item has to be missing for ``min_duration_s`` before it counts, short detection
dropouts are tolerated, and the event closes once the person is compliant (or gone) for a while.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Evidence:
    score: float = -1.0
    t: float = 0.0
    frame_index: int = 0
    box: np.ndarray | None = None
    confidence: float = 0.0
    frame: np.ndarray | None = None  # raw frame copy
    annotated: np.ndarray | None = None  # annotated frame copy
    full_path: str | None = None
    crop_path: str | None = None


@dataclass
class ViolationEvent:
    id: str
    track_id: int
    items: list[str]
    start_t: float
    end_t: float
    start_frame: int
    source: str = ""
    wall_start: str | None = None  # ISO timestamp, when known
    closed: bool = False
    max_confidence: float = 0.0
    evidence: Evidence = field(default_factory=Evidence)
    notes: dict[str, str] = field(default_factory=dict)  # item -> why, e.g. "ordinary glasses"

    @property
    def duration(self) -> float:
        return max(0.0, self.end_t - self.start_t)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "track_id": self.track_id,
            "items": list(self.items),
            "notes": dict(self.notes),
            "start_t": round(self.start_t, 2),
            "end_t": round(self.end_t, 2),
            "duration_s": round(self.duration, 2),
            "start_frame": self.start_frame,
            "source": self.source,
            "wall_start": self.wall_start,
            "confidence": round(self.max_confidence, 3),
            "evidence_frame": self.evidence.frame_index,
            "evidence_t": round(self.evidence.t, 2),
            "evidence_full": self.evidence.full_path,
            "evidence_crop": self.evidence.crop_path,
            "closed": self.closed,
        }


@dataclass
class _ItemState:
    since: float | None = None
    last_missing: float = -1e9
    confirmed: bool = False


@dataclass
class _TrackState:
    last_seen: float
    items: dict[str, _ItemState] = field(default_factory=dict)
    event: ViolationEvent | None = None
    last_violation_t: float = -1e9
    cooldown_until: float = -1e9


@dataclass
class Observation:
    track_id: int
    missing: list[str]  # items currently missing for this person
    box: np.ndarray
    confidence: float  # strongest evidence for the missing items (or person confidence)
    notes: dict[str, str] = field(default_factory=dict)  # item -> why, e.g. "ordinary glasses"


class ViolationTracker:
    def __init__(
        self,
        min_duration_s: float = 2.0,
        gap_tolerance_s: float = 1.0,
        clear_after_s: float = 3.0,
        cooldown_s: float = 30.0,
        lost_after_s: float = 3.0,
        source: str = "",
        on_open: Callable[[ViolationEvent], None] | None = None,
        on_close: Callable[[ViolationEvent], None] | None = None,
        wall_clock: Callable[[float], str | None] | None = None,
        on_update: Callable[[ViolationEvent, list[str]], None] | None = None,
    ):
        self.min_duration_s = min_duration_s
        self.gap_tolerance_s = gap_tolerance_s
        self.clear_after_s = clear_after_s
        self.cooldown_s = cooldown_s
        self.lost_after_s = lost_after_s
        self.source = source
        self.on_open = on_open
        self.on_close = on_close
        self.on_update = on_update  # an open event gained items: (event, the new items)
        self.wall_clock = wall_clock or (lambda t: None)
        self.tracks: dict[int, _TrackState] = {}
        # Cooldowns of people who left the picture, so someone who steps out and back in (and is
        # recognised as the same person) doesn't raise a second violation straight away.
        self._cooldowns: dict[int, float] = {}
        self.events: list[ViolationEvent] = []
        self._next_id = 1

    @classmethod
    def from_config(cls, vcfg, **kw) -> "ViolationTracker":
        return cls(
            min_duration_s=vcfg.min_duration_s,
            gap_tolerance_s=vcfg.gap_tolerance_s,
            clear_after_s=vcfg.clear_after_s,
            cooldown_s=vcfg.cooldown_s,
            lost_after_s=vcfg.lost_after_s,
            **kw,
        )

    # -- per-frame update -------------------------------------------------------------------
    def update(
        self,
        t: float,
        frame_index: int,
        observations: list[Observation],
        frame: np.ndarray | None = None,
        annotate: Callable[[], np.ndarray] | None = None,
    ) -> None:
        """Feed one analysed frame. ``annotate`` lazily renders the annotated frame for evidence."""
        annotated_cache: list[np.ndarray] = []

        def annotated() -> np.ndarray | None:
            if annotate is None:
                return None
            if not annotated_cache:
                annotated_cache.append(annotate())
            return annotated_cache[0]

        for obs in observations:
            st = self.tracks.get(obs.track_id)
            if st is None:
                st = self.tracks[obs.track_id] = _TrackState(last_seen=t)
                st.cooldown_until = self._cooldowns.pop(obs.track_id, -1e9)
            st.last_seen = t
            missing = set(obs.missing)

            for item in missing:
                ist = st.items.setdefault(item, _ItemState())
                if ist.since is None or t - ist.last_missing > self.gap_tolerance_s:
                    ist.since = t
                    ist.confirmed = False
                ist.last_missing = t
                if t - ist.since >= self.min_duration_s:
                    ist.confirmed = True
            for item, ist in st.items.items():
                if item not in missing and t - ist.last_missing > self.gap_tolerance_s:
                    ist.since, ist.confirmed = None, False

            confirmed = sorted(i for i, s in st.items.items() if s.confirmed and i in missing)
            if confirmed:
                st.last_violation_t = t
                ev = st.event
                if ev is None and t >= st.cooldown_until:
                    start_t = min(st.items[i].since for i in confirmed)
                    ev = ViolationEvent(
                        id=f"V-{self._next_id:04d}",
                        track_id=obs.track_id,
                        items=confirmed,
                        start_t=start_t,
                        end_t=t,
                        start_frame=frame_index,
                        source=self.source,
                        wall_start=self.wall_clock(start_t),
                    )
                    ev.notes.update({i: n for i, n in obs.notes.items() if i in confirmed and n})
                    self._next_id += 1
                    st.event = ev
                    self.events.append(ev)
                    self._offer_evidence(ev, obs, t, frame_index, frame, annotated)
                    if self.on_open:
                        self.on_open(ev)
                elif ev is not None:
                    added = []
                    for i in confirmed:
                        if i not in ev.items:
                            ev.items.append(i)
                            added.append(i)
                        if obs.notes.get(i):
                            ev.notes[i] = obs.notes[i]
                    ev.end_t = t
                    self._offer_evidence(ev, obs, t, frame_index, frame, annotated)
                    if added and self.on_update:
                        self.on_update(ev, added)

        for tid, st in list(self.tracks.items()):
            if st.event is not None and t - st.last_violation_t >= self.clear_after_s:
                self._close(st, t)
            if t - st.last_seen >= self.lost_after_s:
                if st.event is not None:
                    self._close(st, t)
                if st.cooldown_until > t:
                    self._cooldowns[tid] = st.cooldown_until
                del self.tracks[tid]
        for tid in [tid for tid, until in self._cooldowns.items() if until <= t]:
            del self._cooldowns[tid]

    def _offer_evidence(self, ev, obs, t, frame_index, frame, annotated) -> None:
        ev.max_confidence = max(ev.max_confidence, obs.confidence)
        x1, y1, x2, y2 = obs.box
        area = max(1.0, (x2 - x1) * (y2 - y1))
        # Bigger, more confident views of the person make better evidence.
        score = float(np.sqrt(area) * (0.5 + obs.confidence))
        if score > ev.evidence.score:
            ev.evidence.score = score
            ev.evidence.t = t
            ev.evidence.frame_index = frame_index
            ev.evidence.box = np.asarray(obs.box, float).copy()
            ev.evidence.confidence = obs.confidence
            if frame is not None:
                ev.evidence.frame = frame.copy()
            a = annotated()
            if a is not None:
                ev.evidence.annotated = a.copy()

    def _close(self, st: _TrackState, t: float) -> None:
        ev = st.event
        if ev is None:
            return
        ev.closed = True
        st.event = None
        st.cooldown_until = t + self.cooldown_s
        if self.on_close:
            self.on_close(ev)

    def finish(self, t: float) -> None:
        """Close every open event (end of video or monitor stopped)."""
        for st in self.tracks.values():
            self._close(st, t)
        self.tracks.clear()

    def is_open(self, track_id: int) -> bool:
        st = self.tracks.get(track_id)
        return bool(st and st.event)
