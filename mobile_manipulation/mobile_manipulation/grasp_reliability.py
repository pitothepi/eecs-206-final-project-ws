"""Pure, testable checks for the experimental grasping controller."""
import math


def classify_grasp(samples, threshold):
    """Require agreement across all supplied fresh samples; mixed = unknown."""
    if not samples or not math.isfinite(threshold) or any(not math.isfinite(x) for x in samples):
        return "unknown"
    if all(x > threshold for x in samples):
        return "holding"
    if all(x <= threshold for x in samples):
        return "empty"
    return "unknown"


def validate_trajectory(start, positions, times, start_tol, max_step, max_duration):
    """Reject incomplete/invalid joint paths before execution (not a collision checker)."""
    if not start or any(not math.isfinite(v) for v in start):
        raise ValueError("invalid starting joints")
    if len(positions) != len(times) or len(positions) < 2:
        raise ValueError("missing trajectory points")
    if any(not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("invalid waypoint times")
    if any(b <= a for a, b in zip(times, times[1:])) or not 0 < times[-1] <= max_duration:
        raise ValueError("non-increasing timing or excessive duration")
    if any(len(p) != len(start) or any(not math.isfinite(x) for x in p) for p in positions):
        raise ValueError("invalid joint positions")
    if max(abs(a-b) for a,b in zip(start, positions[0])) > start_tol:
        raise ValueError("first waypoint differs from measured start")
    if any(max(abs(a-b) for a,b in zip(p,q)) > max_step for p,q in zip(positions, positions[1:])):
        raise ValueError("large adjacent joint change")
