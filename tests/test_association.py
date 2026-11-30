import numpy as np

from ppe_detection.association import MISSING, OK, TOO_SMALL, UNKNOWN, associate
from ppe_detection.config import Config

from .conftest import VOX_NAMES
from ppe_detection.classes import ClassMap

CM = ClassMap.from_names(VOX_NAMES)
INV = {v: k for k, v in VOX_NAMES.items()}


def run(rows, required=("helmet", "vest"), **ppe):
    cfg = Config()
    for k, v in ppe.items():
        setattr(cfg.ppe, k, v)
    xyxy = np.array([r[0] for r in rows], float).reshape(-1, 4)
    conf = np.array([r[1] for r in rows], float)
    cls = np.array([INV[r[2]] for r in rows], int)
    return associate(xyxy, conf, cls, CM, cfg.ppe, list(required), (480, 640))


def test_helmet_on_head_and_vest_on_body_are_ok():
    (p,) = run([([100, 50, 200, 350], .9, "Person"), ([125, 50, 175, 90], .8, "Hardhat"),
                ([120, 130, 180, 250], .8, "Safety Vest")])
    assert p.items["helmet"].status == OK and p.items["vest"].status == OK
    assert p.missing(True) == []


def test_negative_class_means_missing_and_absent_is_unknown():
    (p,) = run([([100, 50, 200, 350], .9, "Person"), ([125, 50, 175, 90], .8, "NO-Hardhat")])
    assert p.items["helmet"].status == MISSING
    assert p.items["vest"].status == UNKNOWN
    assert sorted(p.missing(True)) == ["helmet", "vest"]
    assert p.missing(False) == ["helmet"]


def test_helmet_box_at_the_feet_does_not_count():
    (p,) = run([([100, 50, 200, 350], .9, "Person"), ([125, 300, 175, 345], .8, "Hardhat")])
    assert p.items["helmet"].status == UNKNOWN


def test_each_ppe_box_goes_to_one_person():
    a, b = run([([100, 50, 200, 350], .9, "Person"), ([300, 50, 400, 350], .9, "Person"),
                ([325, 50, 375, 90], .8, "Hardhat")])
    assert a.items["helmet"].status == UNKNOWN
    assert b.items["helmet"].status == OK


def test_orphan_negative_creates_a_person_that_only_counts_explicit_misses():
    (p,) = run([([300, 100, 340, 150], .8, "NO-Hardhat")])
    assert p.synthetic
    assert p.missing(True) == ["helmet"]  # vest unknown is not held against a guessed body
    assert run([([300, 100, 340, 150], .8, "NO-Hardhat")], orphan_negatives_as_people=False) == []


def test_small_people_are_not_judged():
    (p,) = run([([100, 50, 110, 80], .9, "Person")])
    assert not p.judged and p.items["helmet"].status == TOO_SMALL


def test_low_confidence_boxes_are_dropped():
    (p,) = run([([100, 50, 200, 350], .9, "Person"), ([125, 50, 175, 90], .2, "NO-Hardhat")])
    assert p.items["helmet"].status == UNKNOWN
