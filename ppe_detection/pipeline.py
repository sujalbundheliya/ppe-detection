"""The shared per-frame pipeline used by both the recorded-video and the live modes:
detect -> group PPE by person -> track people -> violation events -> annotated frame."""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import supervision as sv

from . import annotate
from .association import PersonObs, associate
from .config import Config
from .detector import RawDetections
from .violations import Observation, ViolationEvent, ViolationTracker

log = logging.getLogger(__name__)


@dataclass
class FrameResult:
    annotated: np.ndarray
    people: list[tuple[PersonObs, int]]
    raw: RawDetections


def make_tracker(cfg: Config, fps: float):
    from trackers import ByteTrackTracker

    return ByteTrackTracker(
        frame_rate=fps,
        lost_track_buffer=max(1, int(round(cfg.tracking.lost_buffer_s * fps))),
        track_activation_threshold=cfg.tracking.activation_threshold,
        high_conf_det_threshold=cfg.tracking.high_conf_threshold,
        minimum_consecutive_frames=2,
    )


_EYEWEAR_CACHE: dict = {}


def eyewear_checker(cfg: Config):
    """The CLIP eyewear check, loaded once per process; None if switched off or unavailable."""
    ec = cfg.ppe.eyewear_check
    if not ec.enabled:
        return None
    key = (ec.weights, ec.threshold, ec.crop_padding, ec.recheck_s)
    if key not in _EYEWEAR_CACHE:
        from .eyewear import EyewearChecker

        try:
            _EYEWEAR_CACHE[key] = EyewearChecker.load(ec)
        except Exception as e:  # noqa: BLE001 - run without the check rather than not at all
            log.warning("Eyewear check unavailable (%s): any eyewear will count as safety goggles", e)
            _EYEWEAR_CACHE[key] = None
    base = _EYEWEAR_CACHE[key]
    return None if base is None else base.fresh()  # shared model, own answer cache per stream


class Pipeline:
    def __init__(
        self,
        cfg: Config,
        detector,
        fps: float,
        source_name: str,
        evidence_dir: Path,
        wall_clock: Callable[[float], str | None] | None = None,
        on_open: Callable[[ViolationEvent], None] | None = None,
        on_close: Callable[[ViolationEvent], None] | None = None,
        required: list[str] | None = None,
        on_people: Callable[[float, list[tuple[PersonObs, int]], np.ndarray], None] | None = None,
        on_update: Callable[[ViolationEvent, list[str]], None] | None = None,
    ):
        self.cfg = cfg
        self.detector = detector
        self.source_name = source_name
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        cm = detector.class_map
        if not cm.has_person:
            log.warning("Model %s has no person class; relying on 'NO-...' boxes only", detector.name)
        self.eyewear = None
        self.set_required(cfg.ppe.required if required is None else required)
        self.tracker = make_tracker(cfg, fps)
        self._user_open, self._user_close = on_open, on_close
        self.on_people = on_people  # sees every analysed frame's people, before violations update
        self.violations = ViolationTracker.from_config(
            cfg.violations,
            source=source_name,
            on_open=self._opened,
            on_close=self._closed,
            wall_clock=wall_clock,
            on_update=on_update,
        )
        self.track_frames: Counter[int] = Counter()
        self._last = None

    def set_required(self, items: list[str]) -> None:
        """Choose which PPE items are checked. Safe to call while frames are being processed:
        the next frame uses the new list. Items the model can't detect are skipped."""
        detectable = self.detector.class_map.detectable_items()
        wanted = list(dict.fromkeys(str(i).strip().lower() for i in items))
        self.skipped = [i for i in wanted if i not in detectable]
        if self.skipped:
            log.warning("Model %s can't detect %s; not checking them", self.detector.name, self.skipped)
        if "goggles" in wanted and "goggles" in detectable and self.eyewear is None:
            self.eyewear = eyewear_checker(self.cfg)
        self.required = [i for i in wanted if i in detectable]

    # -- evidence ---------------------------------------------------------------------------
    def save_evidence(self, ev: ViolationEvent) -> None:
        e = ev.evidence
        q = [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.evidence.jpeg_quality)]
        if e.annotated is not None and e.box is not None:
            p = self.evidence_dir / f"{ev.id}_full.jpg"
            cv2.imwrite(str(p), annotate.highlight(e.annotated, e.box), q)
            e.full_path = str(p)
        if e.frame is not None and e.box is not None:
            p = self.evidence_dir / f"{ev.id}_crop.jpg"
            cv2.imwrite(str(p), annotate.crop(e.frame, e.box, self.cfg.evidence.crop_padding), q)
            e.crop_path = str(p)

    def _opened(self, ev: ViolationEvent) -> None:
        if self._user_open:
            self.save_evidence(ev)  # live alerts need a picture straight away
            self._user_open(ev)

    def _closed(self, ev: ViolationEvent) -> None:
        self.save_evidence(ev)  # best view seen during the whole event
        ev.evidence.frame = ev.evidence.annotated = None  # free memory
        if self._user_close:
            self._user_close(ev)

    # -- per frame --------------------------------------------------------------------------
    def process(self, frame: np.ndarray, t: float, frame_index: int, header: str = "") -> FrameResult:
        raw = self.detector.detect(frame)
        persons = associate(
            raw.xyxy, raw.conf, raw.class_id, self.detector.class_map, self.cfg.ppe,
            self.required, frame.shape[:2], frame=frame, eyewear=self.eyewear, t=t,
        )
        ids = [-1] * len(persons)
        if persons:
            dets = sv.Detections(
                xyxy=np.array([p.box for p in persons], dtype=float),
                confidence=np.array([p.conf for p in persons], dtype=float),
                class_id=np.zeros(len(persons), dtype=int),
                data={"idx": np.arange(len(persons))},
            )
            tracked = self.tracker.update(dets)
            if tracked.tracker_id is not None:
                for idx, tid in zip(tracked.data["idx"], tracked.tracker_id):
                    ids[int(idx)] = int(tid) + 1 if int(tid) >= 0 else -1  # number workers from 1

        people = list(zip(persons, ids))
        absent = self.cfg.ppe.absent_counts_as_missing
        observations = []
        for p, tid in people:
            if tid < 0 or not p.judged:
                continue
            self.track_frames[tid] += 1
            missing = p.missing(absent)
            neg = [p.items[i].neg_conf for i in missing if p.items[i].neg_conf > 0]
            observations.append(
                Observation(track_id=tid, missing=missing, box=p.box, confidence=max(neg) if neg else p.conf,
                            notes={i: p.items[i].note for i in missing if p.items[i].note})
            )

        def render() -> np.ndarray:
            open_tracks = {tid for _, tid in people if self.violations.is_open(tid)}
            return annotate.draw(frame, raw, self.detector.class_map, people, open_tracks, absent, header)

        if self.on_people is not None:
            try:
                self.on_people(t, people, frame)
            except Exception:  # noqa: BLE001 - a listener must never stop the analysis
                log.exception("on_people listener failed")
        self.violations.update(t, frame_index, observations, frame=frame, annotate=render)
        open_tracks = {tid for _, tid in people if self.violations.is_open(tid)}
        self._last = (raw, people, open_tracks)
        return FrameResult(annotated=render(), people=people, raw=raw)

    def redraw(self, frame: np.ndarray, header: str = "") -> np.ndarray:
        """Draw the latest analysis on a frame that wasn't analysed (keeps output video smooth)."""
        if self._last is None:
            return frame
        raw, people, open_tracks = self._last
        return annotate.draw(frame, raw, self.detector.class_map, people, open_tracks,
                             self.cfg.ppe.absent_counts_as_missing, header)

    def finish(self, t: float) -> list[ViolationEvent]:
        self.violations.finish(t)
        return self.violations.events

    def people_tracked(self, min_frames: int = 3) -> int:
        # list(): the live page asks while the analysis thread is adding tracks
        return sum(1 for n in list(self.track_frames.values()) if n >= min_frames)

    def people_with_violation(self) -> int:
        return len({e.track_id for e in list(self.violations.events)})
