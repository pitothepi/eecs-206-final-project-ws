"""Offline unit tests for the grip-angle evidence logic."""
import math

try:
    from mobile_manipulation.grip_monitor import GripMonitor
except ModuleNotFoundError:
    from grip_monitor import GripMonitor  # standalone update bundle


def monitor():
    return GripMonitor(-0.85, 1.0, 0.5, 0.5, 5, 3, 0.0, 0)


def push(m, t, q, stamp=None):
    ns = round(t * 1e9)
    return m.update(t, ns, (q, ns if stamp is None else stamp, t))


def feed(m, q, start=0.1, n=12, dt=0.11):
    for k in range(n):
        push(m, start + k * dt, q)
    return m


def test_holding_needs_one_second():
    m = monitor()
    feed(m, -0.78, n=8)
    assert not m.holding_ready()
    push(m, 1.01, -0.78)
    push(m, 1.15, -0.78)
    assert m.holding_ready()


def test_threshold_equality_is_empty():
    assert feed(monitor(), -0.85, n=6).confirmed_empty()


def test_empty_confirmed_only_after_duration():
    m = monitor()
    feed(m, -0.92, n=5)
    assert m.fault is None
    push(m, 0.66, -0.92)
    assert m.confirmed_empty()


def test_drop_during_lift():
    m = feed(monitor(), -0.77)
    assert m.holding_ready()
    feed(m, -0.93, start=1.5, n=6)
    assert m.confirmed_empty() and not m.holding_ready()


def test_single_low_reading_does_not_declare_loss():
    m = feed(monitor(), -0.77)
    push(m, 1.4, -0.92)
    push(m, 1.5, -0.77)
    assert m.fault is None and not m.holding_ready()


def test_duplicate_stamp_never_counts_twice():
    m = monitor()
    push(m, 0.1, -0.78)
    for t in (0.2, 0.3, 0.4, 0.5):
        m.update(t, round(t * 1e9), (-0.78, 100000000, 0.1))
    assert m.count == 1 and not m.holding_ready()
    m.update(0.71, 710000000, (-0.78, 100000000, 0.1))
    assert m.fault == 'unknown'


def test_never_received_feedback_is_unknown():
    m = monitor()
    m.update(0.6, 600000000, None)
    assert m.fault == 'unknown'


def test_preclose_sample_rejected():
    m = GripMonitor(-0.85, 1.0, 0.5, 0.5, 5, 3, 1.0, 1000000000)
    m.update(1.1, 1100000000, (-0.7, 990000000, 1.1))
    assert m.count == 0


def test_nonfinite_sample_rejected():
    m = monitor()
    push(m, 0.1, math.nan)
    assert m.count == 0
    push(m, 0.6, math.inf)
    assert m.fault == 'unknown'


def test_future_timestamp_rejected():
    m = monitor()
    push(m, 0.1, -0.7, stamp=200000000)
    assert m.count == 0
    push(m, 0.6, -0.7, stamp=800000000)
    assert m.fault == 'unknown'


def test_large_gap_is_unknown_even_with_new_sample():
    m = monitor()
    push(m, 0.1, -0.7)
    push(m, 0.7, -0.7)
    assert m.fault == 'unknown'


def test_loss_followed_by_opening_is_uncertain():
    m = feed(monitor(), -0.92, n=6)
    assert m.confirmed_empty()
    push(m, 0.8, -0.78)
    assert m.fault == 'unknown' and not m.confirmed_empty()


def test_stale_empty_cannot_trigger_retry():
    m = feed(monitor(), -0.92, n=6)
    assert m.confirmed_empty()
    m.update(1.3, 1300000000, None)
    assert m.fault == 'unknown' and not m.confirmed_empty()


def test_lift_tuck_windows_need_new_evidence():
    m = feed(monitor(), -0.78)
    assert m.holding_ready()
    m.reset_holding_window()
    assert not m.holding_ready()
    feed(m, -0.78, start=1.5)
    assert m.holding_ready()
    m.reset_holding_window()
    assert not m.holding_ready()


def test_reset_does_not_erase_a_pending_empty_streak():
    m = feed(monitor(), -0.92, n=4)
    m.reset_holding_window()
    push(m, 0.55, -0.92)
    push(m, 0.67, -0.92)
    assert m.confirmed_empty()


def test_sparse_low_samples_not_enough():
    m = monitor()
    push(m, 0.1, -0.92)
    push(m, 0.5, -0.92)
    assert not m.confirmed_empty()
    push(m, 0.65, -0.92)
    assert m.confirmed_empty()
