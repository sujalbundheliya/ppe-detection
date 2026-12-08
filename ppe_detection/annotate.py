"""Drawing boxes and labels on frames."""

from __future__ import annotations

import cv2
import numpy as np

from .association import PersonObs
from .classes import ITEM_LABELS, NEGATIVE, POSITIVE, ClassMap
from .detector import RawDetections

RED = (40, 40, 230)
ORANGE = (0, 150, 255)
GREEN = (60, 180, 60)
GREY = (160, 160, 160)
WHITE = (255, 255, 255)


def _label(img: np.ndarray, text: str, x: int, y: int, color: tuple, scale: float) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    th = max(1, int(round(scale * 2)))
    (w, h), base = cv2.getTextSize(text, font, scale, th)
    y = max(h + base + 2, y)
    cv2.rectangle(img, (x, y - h - base - 4), (x + w + 6, y), color, -1)
    cv2.putText(img, text, (x + 3, y - base - 2), font, scale, WHITE, th, cv2.LINE_AA)


def short_items(items: list[str], person: PersonObs | None = None) -> str:
    out = []
    for i in items:
        note = person.items[i].note if person is not None and i in person.items else ""
        out.append("no " + ITEM_LABELS.get(i, i).lower() + (f" ({note})" if note else ""))
    return ", ".join(out)


def draw(
    frame: np.ndarray,
    raw: RawDetections,
    class_map: ClassMap,
    people: list[tuple[PersonObs, int]],  # (person, track id or -1)
    open_tracks: set[int],
    absent_counts: bool,
    header: str = "",
) -> np.ndarray:
    img = frame.copy()
    H, W = img.shape[:2]
    scale = max(0.45, min(1.0, W / 1600))
    thick = max(2, int(W / 640))

    # Thin boxes for the PPE detections themselves.
    for box, cid in zip(raw.xyxy, raw.class_id):
        role = class_map.roles.get(int(cid))
        if role is None or role.role not in (POSITIVE, NEGATIVE):
            continue
        c = GREEN if role.role == POSITIVE else RED
        if role.item == "goggles" and role.role == POSITIVE and _is_ordinary(box, people):
            c = RED
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(img, (x1, y1), (x2, y2), c, 1)

    for p, tid in people:
        missing = p.missing(absent_counts)
        if not p.judged or tid < 0:
            color, text = GREY, ((p.skip_reason or "too far") if not p.judged else "person")
        elif tid in open_tracks:
            color, text = RED, f"T{tid} VIOLATION: {short_items(missing, p) or 'recent'}"
        elif missing:
            color, text = ORANGE, f"T{tid} {short_items(missing, p)}"
        else:
            color, text = GREEN, f"T{tid} OK"
        x1, y1, x2, y2 = map(int, p.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        _label(img, text, x1, y1, color, scale)

    if header:
        # Bottom-left: CCTV cameras print their own date and time in the top-left corner.
        _label(img, header, 0, H - 2, (50, 50, 50), scale)
    return img


def _is_ordinary(box: np.ndarray, people: list[tuple[PersonObs, int]]) -> bool:
    """An eyewear box sitting on a person whose eyewear was judged ordinary glasses."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    for p, _ in people:
        it = p.items.get("goggles")
        if it is not None and it.note and p.box[0] <= cx <= p.box[2] and p.box[1] <= cy <= p.box[3]:
            return True
    return False


def highlight(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    out = img.copy()
    x1, y1, x2, y2 = map(int, box)
    t = max(3, int(out.shape[1] / 320))
    cv2.rectangle(out, (x1 - t, y1 - t), (x2 + t, y2 + t), (0, 255, 255), t)
    return out


def crop(frame: np.ndarray, box: np.ndarray, padding: float) -> np.ndarray:
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = box
    pw, ph = (x2 - x1) * padding, (y2 - y1) * padding
    a, b = int(max(0, x1 - pw)), int(max(0, y1 - ph))
    c, d = int(min(W, x2 + pw)), int(min(H, y2 + ph))
    if c <= a or d <= b:
        return frame.copy()
    return frame[b:d, a:c].copy()

