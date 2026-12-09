"""Match PPE boxes to person boxes and decide, per person, which required items are worn."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .classes import ITEM_REGIONS, NEGATIVE, PART, PERSON, POSITIVE, ClassMap
from .config import PPEConfig

OK = "ok"
MISSING = "missing"
UNKNOWN = "unknown"  # neither the item nor its "NO-" class was seen
NOT_VISIBLE = "not_visible"  # ...and not the body part it goes on either (require_visible items)
TOO_SMALL = "too_small"
ORDINARY_GLASSES = "ordinary glasses"


@dataclass
class ItemObs:
    status: str
    pos_conf: float = 0.0
    neg_conf: float = 0.0
    note: str = ""  # e.g. "ordinary glasses" when eyewear was seen but isn't safety eyewear
    eyewear_score: float | None = None


@dataclass
class PersonObs:
    box: np.ndarray  # xyxy
    conf: float
    synthetic: bool = False  # built around an orphan "NO-..." box
    items: dict[str, ItemObs] = field(default_factory=dict)
    judged: bool = True  # False if too small, too faint or in an ignored zone
    skip_reason: str = ""  # why not judged: "too far", "unsure", "ignored area"

    def missing(self, absent_counts: bool) -> list[str]:
        # A synthetic person's body is only guessed, so only an explicit "NO-..." box counts.
        bad = {MISSING, UNKNOWN} if absent_counts and not self.synthetic else {MISSING}
        return [k for k, v in self.items.items() if v.status in bad]

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


def _expand_to_person(box: np.ndarray, item: str, frame_shape: tuple[int, int]) -> np.ndarray:
    """Guess a person box around a lone PPE box (e.g. a "NO-Hardhat" head with no person found)."""
    x1, y1, x2, y2 = box.astype(float)
    w, h = x2 - x1, y2 - y1
    cx = (x1 + x2) / 2
    lo, hi = ITEM_REGIONS.get(item, (0.0, 1.0))
    centre = (lo + hi) / 2
    if item in ("helmet", "goggles", "mask", "ear_protection"):
        pw, ph = w * 2.0, h * 6.0
    elif item in ("vest", "harness"):
        pw, ph = w * 1.3, h * 2.0
    else:
        pw, ph = w * 2.0, h * 3.0
    cy = (y1 + y2) / 2
    top = cy - centre * ph
    H, W = frame_shape
    return np.array(
        [max(0, cx - pw / 2), max(0, top), min(W - 1, cx + pw / 2), min(H - 1, top + ph)],
        dtype=float,
    )


def _fits(person: np.ndarray, ppe: np.ndarray, item: str) -> float:
    """Score how well a PPE box sits on a person (0 = not at all)."""
    px1, py1, px2, py2 = person
    pw, ph = px2 - px1, py2 - py1
    if pw <= 0 or ph <= 0:
        return 0.0
    cx, cy = (ppe[0] + ppe[2]) / 2, (ppe[1] + ppe[3]) / 2
    margin = 0.15 * pw
    if not (px1 - margin <= cx <= px2 + margin):
        return 0.0
    rel_y = (cy - py1) / ph
    lo, hi = ITEM_REGIONS.get(item, (0.0, 1.0))
    if not (lo <= rel_y <= hi):
        return 0.0
    ix1, iy1 = max(px1, ppe[0]), max(py1, ppe[1])
    ix2, iy2 = min(px2, ppe[2]), min(py2, ppe[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (ppe[2] - ppe[0]) * (ppe[3] - ppe[1]))
    # Prefer the person the box overlaps most; break ties toward the tighter (smaller) person box.
    return inter / area + 1e-3 / (1.0 + pw * ph / 1e4)


# Items worn on the head: any of these (or a head/face part) on a person shows their head is in view.
HEAD_ITEMS = {"helmet", "goggles", "mask", "ear_protection"}


def _covered(a: np.ndarray, b: np.ndarray) -> float:
    """Share of box ``a`` that lies inside box ``b``."""
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1])
    return inter / area if area > 0 else 0.0


def colour_share(frame: np.ndarray, box, hsv_range) -> float:
    """Share of the pixels in ``box`` whose colour lies in ``hsv_range`` ([[h,s,v], [h,s,v]])."""
    import cv2

    h, w = frame.shape[:2]
    x1, y1 = int(max(0, box[0])), int(max(0, box[1]))
    x2, y2 = int(min(w, box[2])), int(min(h, box[3]))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return 0.0
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[y1:y2, x1:x2]), cv2.COLOR_BGR2HSV)
    lo, hi = (tuple(int(v) for v in r) for r in hsv_range)
    return float((cv2.inRange(hsv, lo, hi) > 0).mean())


def chest(box: np.ndarray) -> np.ndarray:
    """Where a vest is on a person box: the middle 70% of the width, 20-75% of the height."""
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    return np.array([x1 + 0.15 * w, y1 + 0.2 * h, x2 - 0.15 * w, y1 + 0.75 * h])


def merge_people(persons: list[PersonObs], overlap: float) -> list[PersonObs]:
    """Merge person boxes that are really one person: a box that lies mostly (``overlap`` of its
    area) inside another. The merged box is their union, with the higher confidence."""
    if overlap <= 0 or len(persons) < 2:
        return persons
    out: list[PersonObs] = []
    for p in sorted(persons, key=lambda q: -q.conf):
        for q in out:
            a, b = p.box, q.box
            inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
            small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
            if small > 0 and inter / small >= overlap:
                q.box = np.array([min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])], float)
                break
        else:
            out.append(p)
    return out


def in_zone(box: np.ndarray, zones: list, frame_shape: tuple[int, int]) -> bool:
    """True if the box centre lies in one of the zones ([x1, y1, x2, y2] as shares of the frame)."""
    if not zones:
        return False
    H, W = frame_shape
    cx, cy = (box[0] + box[2]) / 2 / W, (box[1] + box[3]) / 2 / H
    return any(len(z) == 4 and z[0] <= cx <= z[2] and z[1] <= cy <= z[3] for z in zones)


def associate(
    xyxy: np.ndarray,
    conf: np.ndarray,
    class_id: np.ndarray,
    class_map: ClassMap,
    cfg: PPEConfig,
    required: list[str],
    frame_shape: tuple[int, int],
    frame: np.ndarray | None = None,
    eyewear=None,
    t: float | None = None,
) -> list[PersonObs]:
    """Group raw detections into people and judge each required item for each person.

    ``eyewear`` (an eyewear.EyewearChecker) double-checks every goggles box on ``frame``; eyewear
    that looks like ordinary glasses or sunglasses counts as goggles *missing*.
    """
    th = cfg.thresholds
    persons: list[PersonObs] = []
    ppe: list[tuple[np.ndarray, float, str, str]] = []  # box, conf, role, item
    notes: dict[int, tuple[str, float]] = {}  # index in ppe -> (note, eyewear score)

    heads: list[np.ndarray] = []  # anything that shows a head is in view
    for box, c, cid in zip(xyxy, conf, class_id):
        role = class_map.roles.get(int(cid))
        if role is None:
            continue
        if role.item in HEAD_ITEMS and role.role != PERSON and c >= th.positive:
            heads.append(np.asarray(box, float))
        if role.role == PERSON:
            if c >= th.person:
                persons.append(PersonObs(box=np.asarray(box, float), conf=float(c)))
        elif role.role == POSITIVE and c >= th.positive:
            ppe.append((np.asarray(box, float), float(c), POSITIVE, role.item))
        elif role.role == NEGATIVE and c >= th.negative:
            ppe.append((np.asarray(box, float), float(c), NEGATIVE, role.item))
        elif role.role == PART and c >= th.positive and role.item in required:
            ppe.append((np.asarray(box, float), float(c), PART, role.item))

    persons = merge_people(persons, float(getattr(cfg, "merge_person_overlap", 0.0) or 0.0))

    # A bare-hand box on top of a gloves box is a gloved hand (SH17 often fires both).
    overlap = float(getattr(cfg, "gloved_hand_overlap", 0.0) or 0.0)
    if overlap > 0 and "gloves" in required:
        gloves = [b for b, _, k, it in ppe if k == POSITIVE and it == "gloves"]
        ppe = [e for e in ppe if not (e[2] == NEGATIVE and e[3] == "gloves"
                                      and any(_covered(e[0], g) >= overlap for g in gloves))]

    cc = getattr(cfg, "colour_check", None)
    use_colour = bool(cc is not None and cc.enabled and frame is not None)
    if use_colour and "gloves" in required:
        # A "bare hand" in the event's glove colour is a gloved hand.
        ppe = [(b, c, POSITIVE, it) if (k == NEGATIVE and it == "gloves"
                                        and colour_share(frame, b, cc.glove_hsv) >= cc.glove_min_share)
               else (b, c, k, it) for b, c, k, it in ppe]

    if eyewear is not None and frame is not None and "goggles" in required:
        idx = [i for i, (_, _, k, it) in enumerate(ppe) if k == POSITIVE and it == "goggles"]
        if idx:
            scores = eyewear(frame, [ppe[i][0] for i in idx], now=t)
            for i, sc in zip(idx, scores):
                box, c, _, item = ppe[i]
                if eyewear.is_safety(sc):
                    notes[i] = ("", sc)
                else:
                    ppe[i] = (box, c, NEGATIVE, item)
                    notes[i] = (ORDINARY_GLASSES, sc)

    # Assign each PPE box to the one person it fits best.
    assigned: list[list[tuple[float, str, str]]] = [[] for _ in persons]
    person_notes: list[dict[str, tuple[str, float]]] = [{} for _ in persons]
    orphans: list[tuple[np.ndarray, float, str, str]] = []
    for k, (box, c, kind, item) in enumerate(ppe):
        scores = [_fits(p.box, box, item) for p in persons]
        best = int(np.argmax(scores)) if scores else -1
        if best >= 0 and scores[best] > 0:
            assigned[best].append((c, kind, item))
            if k in notes:
                prev = person_notes[best].get(item)
                if prev is None or notes[k][1] > prev[1]:
                    person_notes[best][item] = notes[k]
        elif kind == NEGATIVE:
            orphans.append((box, c, kind, item))

    if cfg.orphan_negatives_as_people:
        for box, c, kind, item in orphans:
            # Several orphan boxes from one person (no helmet + no vest) share one synthetic person.
            for i, p in enumerate(persons):
                if p.synthetic and _fits(p.box, box, item) > 0:
                    assigned[i].append((c, kind, item))
                    break
            else:
                persons.append(
                    PersonObs(box=_expand_to_person(box, item, frame_shape), conf=c, synthetic=True)
                )
                assigned.append([(c, kind, item)])
                person_notes.append({})

    if use_colour and "vest" in required:
        # The event's vest colour across the chest means the vest is on, whatever the detector says.
        for p, hits in zip(persons, assigned):
            if p.synthetic or any(i == "vest" and k == POSITIVE for _, k, i in hits):
                continue
            if colour_share(frame, chest(p.box), cc.vest_hsv) >= cc.vest_min_share:
                hits.append((0.95, POSITIVE, "vest"))  # outweighs a "no vest" box

    need_visible = set(cfg.require_visible)
    for p, hits, pn in zip(persons, assigned, person_notes):
        if p.height < cfg.min_person_height:
            p.judged, p.skip_reason = False, "too far"
        elif not p.synthetic and p.conf < getattr(th, "person_judge", 0.0):
            p.judged, p.skip_reason = False, "unsure"
        elif in_zone(p.box, getattr(cfg, "ignore_zones", None) or [], frame_shape):
            p.judged, p.skip_reason = False, "ignored area"
        elif (getattr(cfg, "require_head", False)
              and not any(_fits(p.box, h, "helmet") > 0 for h in heads)):
            p.judged, p.skip_reason = False, "no head in view"
        for item in required:
            pos = max((c for c, k, i in hits if i == item and k == POSITIVE), default=0.0)
            neg = max((c for c, k, i in hits if i == item and k == NEGATIVE), default=0.0)
            part = any(i == item and k == PART for c, k, i in hits)
            if not p.judged:
                status = TOO_SMALL
            elif neg > 0 and neg >= pos:
                status = MISSING
            elif pos > 0:
                status = OK
            elif item in need_visible and not part:
                status = NOT_VISIBLE
            else:
                status = UNKNOWN
            note, score = pn.get(item, ("", None))
            if status != MISSING:
                note = ""
            p.items[item] = ItemObs(status=status, pos_conf=pos, neg_conf=neg, note=note, eyewear_score=score)
    return persons
