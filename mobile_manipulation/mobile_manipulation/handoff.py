"""Pure Python handoff detection: has a person taken the held object? No ROS.

The arm holds the object up (present pose). It counts as taken when either
  * the jaws close past the empty threshold for empty_sec (the object was
    pulled out of the gripper), or
  * an arm joint is pushed more than tug_rad off where it settled (a person
    tugging on it; the servos are position-controlled and give a little).
The arm's resting pose is taken settle_sec after the monitor starts, so the
end of the move up and the servos sagging under the load don't count.
"""


class HandoffMonitor:
    def __init__(self, empty_threshold, empty_sec, tug_rad, settle_sec, start):
        self.empty_threshold = empty_threshold
        self.empty_sec, self.tug_rad, self.settle_sec = empty_sec, tug_rad, settle_sec
        self.start = start
        self.baseline = None
        self.empty_since = None
        self.reason = ""

    def update(self, now, gripper_q, arm_q):
        """gripper_q: angle or None; arm_q: list of arm joint angles or None.
        Returns True once the object counts as taken (reason in self.reason)."""
        if now - self.start < self.settle_sec:
            return False
        if self.baseline is None:
            if arm_q is not None:
                self.baseline = list(arm_q)
        elif arm_q is not None and self.tug_rad > 0:
            dev = max(abs(a - b) for a, b in zip(arm_q, self.baseline))
            if dev > self.tug_rad:
                self.reason = f"arm pulled {dev:.2f} rad off its pose"
                return True
        if gripper_q is not None and gripper_q < self.empty_threshold:
            if self.empty_since is None:
                self.empty_since = now
            if now - self.empty_since >= self.empty_sec:
                self.reason = f"gripper empty ({gripper_q:.3f} rad)"
                return True
        else:
            self.empty_since = None
        return False
