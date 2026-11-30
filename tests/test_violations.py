import numpy as np

from ppe_detection.violations import Observation, ViolationTracker

BOX = np.array([0, 0, 100, 200], float)


def feed(vt, seconds, missing, start=0.0, fps=5, tid=1):
    t = start
    for i in range(int(seconds * fps)):
        t = start + i / fps
        vt.update(t, int(t * 30), [Observation(tid, list(missing), BOX, 0.8)])
    return t


def test_one_event_per_person_not_per_frame():
    vt = ViolationTracker(min_duration_s=2, clear_after_s=3, cooldown_s=30)
    t = feed(vt, 10, ["helmet"])
    vt.finish(t)
    assert len(vt.events) == 1
    e = vt.events[0]
    assert e.items == ["helmet"] and e.closed
    assert e.start_t == 0.0 and e.duration >= 9


def test_short_blips_are_ignored():
    vt = ViolationTracker(min_duration_s=2)
    t = feed(vt, 1.0, ["helmet"])
    t = feed(vt, 5, [], start=t + 0.2)
    vt.finish(t)
    assert vt.events == []


def test_small_detection_gaps_do_not_reset_the_clock():
    vt = ViolationTracker(min_duration_s=2, gap_tolerance_s=1.0)
    t = feed(vt, 1.4, ["vest"])
    t = feed(vt, 1.4, ["vest"], start=t + 0.6)  # 0.6 s dropout
    assert len(vt.events) == 1


def test_items_join_the_open_event_and_cooldown_blocks_repeats():
    vt = ViolationTracker(min_duration_s=1, clear_after_s=1, cooldown_s=30)
    t = feed(vt, 2, ["helmet"])
    t = feed(vt, 2, ["helmet", "vest"], start=t + 0.2)
    t = feed(vt, 2, [], start=t + 0.2)  # compliant: event closes
    assert vt.events[0].closed and vt.events[0].items == ["helmet", "vest"]
    t = feed(vt, 3, ["helmet"], start=t + 0.2)  # within cooldown
    assert len(vt.events) == 1
    feed(vt, 3, ["helmet"], start=t + 40)  # after cooldown
    assert len(vt.events) == 2


def test_lost_person_closes_event_and_callbacks_fire():
    opened, closed = [], []
    vt = ViolationTracker(min_duration_s=1, lost_after_s=2, on_open=opened.append, on_close=closed.append)
    t = feed(vt, 2, ["helmet"])
    vt.update(t + 5, 0, [])  # nobody in view
    assert opened and closed and closed[0].closed
