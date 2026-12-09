"""Steadier answers from a flickering detector, per real person.

Two problems seen at the booth camera, and what this module does about them:

* The tracker gives someone a new number when they turn round or someone walks past. Every new
  number used to start a new violation (one seated visitor got 30 in ten minutes). ``resolve``
  gives a new track the number of the person it most likely is: someone not in view now, seen
  within ``same_person_s``, about as big, and dressed in the same colours.
* The detector loses a worn vest, helmet or pair of gloves in many single frames, and "not seen"
  counts as "missing". Once an item has been seen worn, it is taken as still worn for
  ``worn_memory_s``: PPE doesn't come off in three seconds, but detections drop out all the time.
  Someone who never wore it is judged exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .association import MISSING, NOT_VISIBLE, OK, UNKNOWN, ItemObs, PersonObs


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


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _area(box) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


@dataclass
class _Known:
    pid: int
    seen_t: float
    box: np.ndarray
    look: np.ndarray | None = None
    worn_t: dict[str, float] = field(default_factory=dict)  # item -> last time seen worn


class PersonMemory:
    def __init__(self, same_person_s: float = 0.0, same_person_similarity: float = 0.75,
                 worn_memory_s: float = 0.0):
        self.same_person_s = float(same_person_s or 0.0)
        self.same_person_similarity = float(same_person_similarity)
        self.worn_memory_s = float(worn_memory_s or 0.0)
        self.track_pid: dict[int, int] = {}  # tracker number -> person number
        self.known: dict[int, _Known] = {}  # person number -> what we remember

    @classmethod
    def from_config(cls, cfg) -> "PersonMemory":
        return cls(same_person_s=getattr(cfg.tracking, "same_person_s", 0.0),
                   same_person_similarity=getattr(cfg.tracking, "same_person_similarity", 0.75),
                   worn_memory_s=getattr(cfg.ppe, "worn_memory_s", 0.0))

    # -- who is who -------------------------------------------------------------------------
    def _match(self, t: float, box, look, taken: set[int]) -> _Known | None:
        """The person a new track most likely is: not in view now, seen a moment ago, about as
        big, same colours. None means a new person."""
        best, best_score = None, 0.0
        for k in self.known.values():
            if k.pid in taken or t - k.seen_t > self.same_person_s:
                continue
            a, b = _area(box), _area(k.box)
            if a > 0 and b > 0 and not 0.4 <= a / b <= 2.5:
                continue  # much nearer or farther than a moment ago: someone else
            sim = similarity(look, k.look)
            if sim is not None:
                if sim >= self.same_person_similarity and sim > best_score:
                    best, best_score = k, sim
            elif t - k.seen_t <= 1.5:
                score = iou(box, k.box)  # no picture: only a track that restarts where one ended
                if score >= 0.5 and score > best_score:
                    best, best_score = k, score
        return best

    def resolve(self, t: float, frame: np.ndarray | None,
                people: list[tuple[PersonObs, int]]) -> list[tuple[PersonObs, int]]:
        """Swap tracker numbers for person numbers and fill in recently seen PPE. Untracked
        people (number -1) pass through unchanged."""
        out: list[tuple[PersonObs, int]] = []
        taken: set[int] = set()
        # Tracks already known keep their person first, so a new track can't take a person in view.
        order = sorted(range(len(people)), key=lambda i: people[i][1] not in self.track_pid)
        pids: dict[int, int] = {}
        for i in order:
            p, tid = people[i]
            if tid < 0:
                pids[i] = tid
                continue
            pid = self.track_pid.get(tid)
            if pid is None:
                if self.same_person_s > 0:
                    look = appearance(frame, p.box) if frame is not None else None
                    k = self._match(t, p.box, look, taken)
                    pid = k.pid if k is not None else None
                if pid is None:
                    used = set(self.track_pid.values()) | set(self.known)
                    pid = tid if tid not in used else max(used) + 1  # tracker numbers only go up
                self.track_pid[tid] = pid
            taken.add(pid)
            pids[i] = pid
        for i, (p, tid) in enumerate(people):
            pid = pids[i]
            if pid >= 0:
                self._remember(t, frame, p, pid)
            out.append((p, pid))
        self._forget(t)
        return out

    def _remember(self, t: float, frame, p: PersonObs, pid: int) -> None:
        k = self.known.get(pid)
        if k is None:
            k = self.known[pid] = _Known(pid=pid, seen_t=t, box=np.asarray(p.box, float))
        k.seen_t, k.box = t, np.asarray(p.box, float)
        if self.same_person_s > 0 and frame is not None and p.judged:
            look = appearance(frame, p.box)
            if look is not None:
                k.look = look
        if not p.judged:
            return
        for item, obs in p.items.items():
            if obs.status == OK:
                k.worn_t[item] = t
            elif (self.worn_memory_s > 0 and obs.status in (MISSING, UNKNOWN, NOT_VISIBLE)
                  and t - k.worn_t.get(item, -1e9) <= self.worn_memory_s):
                p.items[item] = ItemObs(status=OK, pos_conf=obs.pos_conf, neg_conf=obs.neg_conf,
                                        note="", eyewear_score=obs.eyewear_score)

    def _forget(self, t: float) -> None:
        keep_s = max(self.same_person_s, self.worn_memory_s, 1.0) + 5.0
        for pid in [pid for pid, k in self.known.items() if t - k.seen_t > keep_s]:
            del self.known[pid]
        live = set(self.known)
        for tid in [tid for tid, pid in self.track_pid.items() if pid not in live]:
            del self.track_pid[tid]

    def reset(self) -> None:
        self.track_pid.clear()
        self.known.clear()
