"""Gloves, goggles and the ordinary-glasses check, with SH17-style class names and no weights."""

import os

import numpy as np
import pytest
import torch

from ppe_detection.association import MISSING, NOT_VISIBLE, OK, ORDINARY_GLASSES, UNKNOWN, associate
from ppe_detection.classes import NEGATIVE, PART, POSITIVE, ClassMap, role_for
from ppe_detection.config import Config
from ppe_detection.safe_load import UnsafeWeightsError, load_checkpoint

SH17 = {0: "person", 1: "ear", 2: "ear-mufs", 3: "face", 4: "face-guard", 5: "face-mask", 6: "foot",
        7: "tool", 8: "glasses", 9: "gloves", 10: "helmet", 11: "hands", 12: "head", 13: "medical-suit",
        14: "shoes", 15: "safety-suit", 16: "safety-vest"}
INV = {v: k for k, v in SH17.items()}
CM = ClassMap.from_names(SH17)
REQ = ["helmet", "vest", "gloves", "goggles"]


def test_sh17_class_names():
    assert (role_for("glasses").role, role_for("glasses").item) == (POSITIVE, "goggles")
    assert (role_for("hands").role, role_for("hands").item) == (NEGATIVE, "gloves")
    assert (role_for("face").role, role_for("face").item) == (PART, "goggles")
    assert (role_for("head").role, role_for("head").item) == (PART, "helmet")
    assert role_for("shoes") is None  # ordinary shoes are not safety boots
    assert CM.detectable_items() >= {"helmet", "vest", "gloves", "goggles"}


class FakeEyewear:
    """Scores each goggles box with a fixed number instead of running CLIP."""

    def __init__(self, score):
        self.score = score

    def __call__(self, frame, boxes, now=None):
        return [self.score] * len(boxes)

    def is_safety(self, s):
        return s >= 0.6


PERSON = ([100, 50, 200, 350], .9, "person")
FACE = ([130, 60, 170, 100], .8, "face")
EYES = ([132, 70, 168, 82], .8, "glasses")


def run(rows, eyewear=None, **ppe):
    cfg = Config()
    for k, v in ppe.items():
        setattr(cfg.ppe, k, v)
    xyxy = np.array([r[0] for r in rows], float).reshape(-1, 4)
    conf = np.array([r[1] for r in rows], float)
    cls = np.array([INV[r[2]] for r in rows], int)
    frame = np.zeros((480, 640, 3), np.uint8)
    return associate(xyxy, conf, cls, CM, cfg.ppe, REQ, frame.shape[:2], frame=frame, eyewear=eyewear, t=0.0)


def test_goggles_need_a_visible_face_before_they_are_judged():
    (p,) = run([PERSON])
    assert p.items["goggles"].status == NOT_VISIBLE
    assert p.items["gloves"].status == NOT_VISIBLE
    assert "goggles" not in p.missing(True)
    (p,) = run([PERSON, FACE])
    assert p.items["goggles"].status == UNKNOWN  # face seen, no eyewear on it


def test_bare_hands_mean_no_gloves():
    (p,) = run([PERSON, ([110, 200, 130, 230], .7, "hands")])
    assert p.items["gloves"].status == MISSING


HAND = ([110, 200, 130, 230], .7, "hands")


def test_a_bare_hand_box_inside_a_gloves_box_is_a_gloved_hand():
    (p,) = run([PERSON, HAND, ([108, 198, 134, 234], .7, "gloves")])
    assert p.items["gloves"].status == OK


def test_a_bare_hand_away_from_the_glove_still_counts_as_missing():
    (p,) = run([PERSON, HAND, ([170, 200, 190, 230], .7, "gloves")])
    assert p.items["gloves"].status == MISSING
    (p,) = run([PERSON, HAND, ([108, 198, 134, 234], .7, "gloves")], gloved_hand_overlap=0.0)
    assert p.items["gloves"].status == MISSING  # check turned off


def test_require_head_skips_people_with_no_head_in_view():
    (p,) = run([PERSON, HAND], require_head=True)
    assert not p.judged and p.skip_reason == "no head in view"
    assert p.missing(True) == []
    (p,) = run([PERSON, HAND])  # off by default
    assert p.judged and "gloves" in p.missing(True)


def test_require_head_judges_people_whose_head_or_helmet_is_seen():
    for head in (([130, 50, 170, 95], .8, "head"), ([128, 50, 172, 90], .8, "helmet"), FACE):
        (p,) = run([PERSON, HAND, head], require_head=True)
        assert p.judged, head[2]
        assert p.items["gloves"].status == MISSING


def test_eyewear_that_looks_like_safety_goggles_counts():
    (p,) = run([PERSON, FACE, EYES], eyewear=FakeEyewear(0.9))
    assert p.items["goggles"].status == OK


def test_ordinary_glasses_do_not_count_as_goggles():
    (p,) = run([PERSON, FACE, EYES], eyewear=FakeEyewear(0.1))
    g = p.items["goggles"]
    assert g.status == MISSING and g.note == ORDINARY_GLASSES
    assert g.eyewear_score == pytest.approx(0.1)
    assert "goggles" in p.missing(True)


def test_without_the_check_any_eyewear_counts():
    (p,) = run([PERSON, FACE, EYES])
    assert p.items["goggles"].status == OK


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_weights_that_import_unsafe_code_are_refused(tmp_path):
    bad = tmp_path / "bad.pt"
    torch.save({"model": _Evil()}, bad)
    with pytest.raises(UnsafeWeightsError):
        load_checkpoint(bad)


def test_plain_tensor_checkpoints_still_load(tmp_path):
    ok = tmp_path / "ok.pt"
    torch.save({"w": torch.zeros(2)}, ok)
    assert load_checkpoint(ok)["w"].shape == (2,)
