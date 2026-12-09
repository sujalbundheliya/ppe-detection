"""One number per real person, PPE seen a moment ago still counts, the booth's kit recognised by colour."""

import numpy as np

from ppe_detection.association import MISSING, OK, UNKNOWN, ItemObs, PersonObs, associate
from ppe_detection.classes import ClassMap
from ppe_detection.config import Config
from ppe_detection.stability import PersonMemory
from ppe_detection.violations import Observation, ViolationTracker

from .test_gloves_goggles import CM as SH17_CM, INV as SH17_INV

BOX = np.array([100, 50, 300, 450], float)


def person(**items):
    p = PersonObs(box=BOX.copy(), conf=0.9)
    p.items = {k: ItemObs(status=v) for k, v in items.items()}
    return p


def frame(colour=(40, 40, 160)):
    f = np.zeros((480, 640, 3), np.uint8)
    f[:] = (200, 200, 200)
    f[60:440, 110:290] = colour  # the person's clothes
    return f


def test_a_new_tracker_number_on_the_same_person_keeps_their_number():
    m = PersonMemory(same_person_s=6)
    f = frame()
    ((_, a),) = m.resolve(0.0, f, [(person(helmet=MISSING), 1)])
    ((_, b),) = m.resolve(2.0, f, [(person(helmet=MISSING), 7)])  # tracker lost them, new number
    assert a == b == 1


def test_someone_else_or_someone_gone_long_ago_is_a_new_person():
    m = PersonMemory(same_person_s=6)
    m.resolve(0.0, frame(), [(person(), 1)])
    ((_, b),) = m.resolve(1.0, frame((30, 200, 30)), [(person(), 2)])  # different clothes
    assert b == 2
    ((_, c),) = m.resolve(20.0, frame(), [(person(), 3)])  # same clothes, but long gone
    assert c == 3


def test_two_people_in_view_are_never_merged():
    m = PersonMemory(same_person_s=6)
    f = frame()
    out = m.resolve(0.0, f, [(person(), 1), (person(), 2)])
    assert sorted(pid for _, pid in out) == [1, 2]


def test_matching_is_off_by_default():
    m = PersonMemory()
    f = frame()
    m.resolve(0.0, f, [(person(), 1)])
    ((_, b),) = m.resolve(0.5, f, [(person(), 2)])
    assert b == 2


def test_ppe_seen_a_moment_ago_still_counts_as_worn():
    m = PersonMemory(worn_memory_s=3)
    ((p, _),) = m.resolve(0.0, None, [(person(vest=OK), 1)])
    ((p, _),) = m.resolve(1.0, None, [(person(vest=UNKNOWN), 1)])  # detector lost the vest
    assert p.items["vest"].status == OK
    ((p, _),) = m.resolve(2.0, None, [(person(vest=MISSING), 1)])
    assert p.items["vest"].status == OK
    ((p, _),) = m.resolve(6.0, None, [(person(vest=MISSING), 1)])  # gone for good: missing again
    assert p.items["vest"].status == MISSING


def test_never_worn_is_still_missing():
    m = PersonMemory(worn_memory_s=3)
    for t in (0.0, 1.0, 2.0):
        ((p, _),) = m.resolve(t, None, [(person(helmet=MISSING), 1)])
    assert p.items["helmet"].status == MISSING


def test_a_person_who_comes_back_keeps_their_cooldown():
    vt = ViolationTracker(min_duration_s=1, gap_tolerance_s=1, clear_after_s=1, cooldown_s=60, lost_after_s=2)
    obs = lambda: [Observation(track_id=5, missing=["helmet"], box=BOX, confidence=0.9)]  # noqa: E731
    for i in range(20):
        vt.update(i * 0.1, i, obs())
    assert len(vt.events) == 1
    vt.update(5.0, 50, [])  # left the picture: closed and forgotten
    for i in range(30):
        vt.update(8.0 + i * 0.1, 80 + i, obs())  # back, still no helmet
    assert len(vt.events) == 1  # no second violation for the same person


# -- the booth's kit by colour (SH17 class names) ------------------------------------------------
ORANGE = (0, 140, 255)  # BGR, orange nitrile
LIME = (40, 255, 190)  # BGR, fluorescent lime
REQ = ["vest", "gloves"]


def run(rows, f, colour=True):
    cfg = Config()
    cfg.ppe.colour_check.enabled = colour
    xyxy = np.array([r[0] for r in rows], float).reshape(-1, 4)
    conf = np.array([r[1] for r in rows], float)
    cls = np.array([SH17_INV[r[2]] for r in rows], int)
    return associate(xyxy, conf, cls, SH17_CM, cfg.ppe, REQ, f.shape[:2], frame=f)


def test_a_bare_hand_in_glove_orange_is_gloved():
    f = frame()
    f[250:300, 120:170] = ORANGE
    rows = [(BOX, .9, "person"), ([120, 250, 170, 300], .8, "hands")]
    (p,) = run(rows, f)
    assert p.items["gloves"].status == OK
    (p,) = run(rows, f, colour=False)
    assert p.items["gloves"].status == MISSING


def test_a_skin_coloured_hand_stays_bare():
    f = frame()
    f[250:300, 120:170] = (120, 160, 210)  # skin
    (p,) = run([(BOX, .9, "person"), ([120, 250, 170, 300], .8, "hands")], f)
    assert p.items["gloves"].status == MISSING


def test_lime_across_the_chest_is_the_vest():
    f = frame()
    f[150:300, 140:260] = LIME
    (p,) = run([(BOX, .9, "person")], f)
    assert p.items["vest"].status == OK
    (p,) = run([(BOX, .9, "person")], frame())  # dark jacket, no vest
    assert p.items["vest"].status != OK
