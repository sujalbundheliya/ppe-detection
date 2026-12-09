"""One warning per person: never repeated while they stay in view, not even when the tracker gives
them a new number, and every new person gets their own."""

import numpy as np

from ppe_detection.voice import PersonView, appearance, similarity

from .test_voice import announcer

RED, BLUE = (40, 40, 200), (200, 80, 30)  # BGR shirts


def look(colour, seed=0):
    """The fingerprint of a person in a plain shirt, with a little camera noise."""
    rng = np.random.default_rng(seed)
    img = np.full((300, 120, 3), colour, np.uint8)
    img = np.clip(img.astype(int) + rng.integers(-12, 12, img.shape), 0, 255).astype(np.uint8)
    img[:60] = (90, 120, 160)  # a face
    return appearance(img, (0, 0, 120, 300))


def view(tid, colour=RED, seed=0, x=100, area=30000, **statuses):
    st = statuses or {"helmet": "missing"}
    return PersonView(track_id=tid, area=area, statuses=st, box=(x, 50, x + 100, 350), look=look(colour, seed))


def run(a, t0, t1, *views, step=0.5):
    t = t0
    while t <= t1 + 1e-9:
        a.observe(t, list(views))
        t += step
    return t1


def test_appearance_tells_shirts_apart():
    assert similarity(look(RED, 1), look(RED, 2)) > 0.9
    assert similarity(look(RED), look(BLUE)) < 0.5
    assert appearance(np.zeros((100, 100, 3), np.uint8), (10, 10, 12, 12)) is None  # too small


def test_same_person_is_warned_once_however_long_they_stay():
    a, said = announcer(language="en")
    a.observe(0.0, [view(1)])
    assert a.on_violation(1, ["helmet"], {}, 0.0)
    run(a, 0.5, 120.0, view(1))
    # The violation closes and opens again (site cooldown), still the same person.
    assert a.on_violation(1, ["helmet"], {}, 60.0) is None
    assert a.on_items_added(1, ["helmet"], {}, 70.0) is None
    assert len(said) == 1


def test_new_track_number_on_the_same_person_is_not_warned_again():
    a, said = announcer(language="en")
    run(a, 0.0, 4.0, view(1, seed=1))
    a.on_violation(1, ["helmet"], {}, 2.0)
    # The tracker loses T-1 and the same red shirt comes back as T-7 a little to the side.
    run(a, 4.5, 10.0, view(7, seed=2, x=130))
    assert a.on_violation(7, ["helmet"], {}, 6.5) is None
    assert len(said) == 1
    # ...and still gets the one "thank you" when the helmet goes on.
    run(a, 10.5, 13.0, view(7, seed=3, x=130, helmet="ok"))
    assert [u.kind for u in said] == ["warning", "clear"]


def test_next_visitor_gets_their_own_warning():
    a, said = announcer(language="en")
    run(a, 0.0, 4.0, view(1, RED))
    a.on_violation(1, ["helmet"], {}, 2.0)
    # Red shirt walks off; a blue shirt steps into the same spot a second later as T-2.
    run(a, 5.0, 8.0, view(2, BLUE))
    u = a.on_violation(2, ["helmet"], {}, 7.0)
    assert u is not None and u.track_id == 2 and len(said) == 2


def test_two_people_in_view_are_never_taken_for_one():
    a, said = announcer(language="en", largest_person_only=False, message_cooldown_s=0)
    run(a, 0.0, 2.0, view(1, RED, x=0), view(2, RED, seed=5, x=300))  # same shirts, side by side
    assert a.on_violation(1, ["helmet"], {}, 2.0)
    assert a.on_violation(2, ["helmet"], {}, 2.0)
    assert len(said) == 2


def test_someone_gone_longer_than_remember_s_is_new_again():
    a, said = announcer(language="en", remember_s=10.0)
    run(a, 0.0, 3.0, view(1))
    a.on_violation(1, ["helmet"], {}, 2.0)
    run(a, 20.0, 22.0, view(9, seed=4))  # same shirt, 17 s later
    assert a.on_violation(9, ["helmet"], {}, 21.0) is not None
    assert len(said) == 2


def test_a_person_who_steps_up_later_is_warned_then():
    a, said = announcer(language="en")
    run(a, 0.0, 2.0, view(1, RED, x=0, area=40000), view(2, BLUE, x=300, area=5000))
    assert a.on_violation(1, ["helmet"], {}, 1.0)
    assert a.on_violation(2, ["vest"], {}, 1.5) is None  # at the back: not yet
    # Red shirt leaves, blue shirt walks up to the camera, still without a vest.
    run(a, 2.5, 5.0, view(2, BLUE, x=300, area=40000, helmet="ok", vest="missing"))
    assert said[-1].track_id == 2 and said[-1].items == ["vest"]
    assert len(said) == 2


def test_waiting_visitor_who_put_it_on_meanwhile_is_not_warned():
    a, said = announcer(language="en")
    run(a, 0.0, 1.0, view(1, RED, x=0, area=40000), view(2, BLUE, x=300, area=5000))
    a.on_violation(1, ["helmet"], {}, 1.0)
    a.on_violation(2, ["helmet"], {}, 1.0)
    run(a, 1.5, 5.0, view(2, BLUE, x=300, area=40000, helmet="ok"))
    assert len(said) == 1


def test_same_sentence_to_the_next_person_waits_a_moment_but_is_not_lost():
    a, said = announcer(language="en", message_cooldown_s=3.0)
    run(a, 0.0, 1.0, view(1, RED))
    a.on_violation(1, ["helmet"], {}, 1.0)
    run(a, 1.5, 1.5, view(2, BLUE))
    assert a.on_violation(2, ["helmet"], {}, 1.5) is None  # "Please wear your helmet" 0.5 s ago
    run(a, 2.0, 5.0, view(2, BLUE))
    assert [u.track_id for u in said] == [1, 2]


def test_thank_you_at_most_once():
    a, said = announcer(language="en", thank_after_s=1.0)
    run(a, 0.0, 1.0, view(1))
    a.on_violation(1, ["helmet"], {}, 1.0)
    run(a, 1.5, 4.0, view(1, helmet="ok"))
    run(a, 4.5, 6.0, view(1, helmet="missing"))  # takes it off to show a friend
    a.on_violation(1, ["helmet"], {}, 6.0)
    run(a, 6.5, 10.0, view(1, helmet="ok"))
    assert [u.kind for u in said] == ["warning", "clear"]


def test_reminders_can_be_switched_on():
    a, said = announcer(language="en", repeat_after_s=10.0)
    run(a, 0.0, 1.0, view(1))
    a.on_violation(1, ["helmet"], {}, 1.0)
    run(a, 1.5, 12.0, view(1))
    assert [u.kind for u in said] == ["warning", "warning"]


def test_without_pictures_a_track_restarting_in_place_is_the_same_person():
    a, said = announcer(language="en")
    p1 = PersonView(track_id=1, area=30000, statuses={"helmet": "missing"}, box=(100, 50, 200, 350))
    p2 = PersonView(track_id=2, area=30000, statuses={"helmet": "missing"}, box=(105, 52, 205, 352))
    run(a, 0.0, 2.0, p1)
    a.on_violation(1, ["helmet"], {}, 2.0)
    run(a, 2.5, 3.0, p2)
    assert a.on_violation(2, ["helmet"], {}, 3.0) is None
    assert len(said) == 1
