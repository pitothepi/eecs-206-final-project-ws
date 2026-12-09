"""Pure Python, timestamped gripper-angle evidence. No ROS dependencies."""
import math


class GripMonitor:
    """Track contiguous fresh feedback; latch a loss or uncertainty until reset.

    A sample is (angle_rad, ROS stamp in ns, monotonic receive time). A missing
    or duplicate sample never contributes to a decision. Time windows are
    measured between distinct samples, not by repeatedly polling one sample.
    """
    def __init__(self, threshold, hold_sec, loss_sec, max_age, hold_samples,
                 loss_samples, start_mono, start_ns):
        self.threshold = threshold
        self.hold_sec, self.loss_sec, self.max_age = hold_sec, loss_sec, max_age
        self.hold_samples, self.loss_samples = hold_samples, loss_samples
        self.start_mono, self.start_ns = start_mono, start_ns
        self.last_stamp = start_ns
        self.last_received = None
        self.last_q = None
        self.kind = None
        self.run_start = self.run_end = None
        self.count = 0
        self.fault = None
        self.reason = ""

    def _unknown(self, reason):
        self.fault, self.reason = "unknown", reason

    def update(self, now, ros_now_ns, sample):
        if self.fault == "unknown":
            return self.fault
        valid = False
        if sample is not None:
            q, stamp, received = sample
            valid = (math.isfinite(q) and stamp > self.last_stamp and
                     0 <= ros_now_ns - stamp <= self.max_age * 1e9 and
                     self.start_mono <= received <= now and
                     now - received <= self.max_age)
        previous = self.last_received if self.last_received is not None else self.start_mono
        if valid:
            if received < previous or received - previous > self.max_age:
                self._unknown("gap in gripper feedback")
                return self.fault
            self.last_stamp, self.last_received, self.last_q = stamp, received, q
            kind = "holding" if q > self.threshold else "empty"
            if self.fault == "empty" and kind == "holding":
                self._unknown("gripper reopened after apparent loss; inspect before retry")
                return self.fault
            if kind != self.kind or self.run_start is None:
                self.kind, self.run_start, self.count = kind, received, 0
            self.run_end = received
            self.count += 1
            if (kind == "empty" and self.count >= self.loss_samples and
                    self.run_end - self.run_start >= self.loss_sec):
                self.fault = "empty"
                self.reason = f"gripper at {q:.3f} rad for {self.run_end-self.run_start:.2f} s"
        elif (now - previous > self.max_age or
              (self.last_received is not None and
               not 0 <= ros_now_ns - self.last_stamp <= self.max_age * 1e9)):
            self._unknown("missing or stale gripper feedback")
        return self.fault

    def reset_holding_window(self):
        """Require a new holding streak after lift/tuck; keep loss evidence."""
        if self.kind == "holding":
            self.run_start = self.run_end = None
            self.count = 0

    def holding_ready(self):
        return (self.fault is None and self.kind == "holding" and
                self.run_start is not None and self.count >= self.hold_samples and
                self.run_end - self.run_start >= self.hold_sec)

    def confirmed_empty(self):
        return self.fault == "empty" and self.kind == "empty"
