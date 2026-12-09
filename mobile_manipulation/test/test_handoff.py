"""Offline unit tests for the handoff (person takes the plush) detection."""
try:
    from mobile_manipulation.handoff import HandoffMonitor
except ModuleNotFoundError:
    from handoff import HandoffMonitor  # standalone update bundle

HOLD, EMPTY = -0.899, -0.917
POSE = [0.0, -0.25, -1.3, -0.05, 0.0]


def monitor(tug=0.10):
    return HandoffMonitor(-0.909, 0.3, tug, 1.5, 0.0)


def run(m, t0, t1, q, arm, dt=0.1):
    t = t0
    while t <= t1 + 1e-9:
        if m.update(t, q, arm):
            return t
        t += dt
    return None


def test_holding_still_is_not_taken():
    m = monitor()
    assert run(m, 0.0, 30.0, HOLD, POSE) is None


def test_pulled_out_of_gripper():
    m = monitor()
    assert run(m, 0.0, 3.0, HOLD, POSE) is None
    t = run(m, 3.1, 5.0, EMPTY, POSE)
    assert t is not None and 3.35 <= t <= 3.5
    assert "gripper empty" in m.reason


def test_brief_empty_blip_ignored():
    m = monitor()
    run(m, 0.0, 3.0, HOLD, POSE)
    assert m.update(3.1, EMPTY, POSE) is False
    assert m.update(3.2, HOLD, POSE) is False
    assert run(m, 3.3, 6.0, HOLD, POSE) is None


def test_tug_on_arm():
    m = monitor()
    run(m, 0.0, 3.0, HOLD, POSE)
    tugged = list(POSE)
    tugged[1] += 0.15
    assert m.update(3.1, HOLD, tugged) is True
    assert "arm pulled" in m.reason


def test_baseline_is_where_arm_settled_not_the_command():
    m = monitor()
    sagged = [q + 0.08 for q in POSE]  # off the commanded pose, but steady
    assert run(m, 0.0, 10.0, HOLD, sagged) is None


def test_settling_motion_ignored():
    m = monitor()
    moving = [q + 0.5 for q in POSE]
    assert m.update(0.5, EMPTY, moving) is False
    assert m.update(1.4, EMPTY, moving) is False


def test_tug_detection_off():
    m = monitor(tug=0.0)
    run(m, 0.0, 3.0, HOLD, POSE)
    assert m.update(3.1, HOLD, [q + 1.0 for q in POSE]) is False


def test_missing_feedback_never_triggers():
    m = monitor()
    assert run(m, 0.0, 10.0, None, None) is None
