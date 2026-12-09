"""Latch a stable block position from the TF published by block_perception.

block_pose_node broadcasts ``<camera optical frame> -> block`` only while the
block is in view, stamped with the image time. This helper samples that TF
(re-expressed in any target frame), discards stale or duplicate samples, and
returns the median if the samples agree.

All methods block and must be called from a worker thread, never from an
executor callback.
"""

import time
from typing import Optional

import numpy as np
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from tf2_ros import Buffer, TransformException

from mobile_manipulation.geometry import robust_center


class BlockLocator:
    def __init__(self, node: Node, tf_buffer: Buffer, block_frame: str = "block",
                 max_age_sec: float = 1.0):
        self._node = node
        self._tf = tf_buffer
        self.block_frame = block_frame
        self.max_age_sec = max_age_sec

    def _sample(self, target_frame: str):
        """Latest block position in target_frame, with its stamp (ns), or None."""
        try:
            tf = self._tf.lookup_transform(target_frame, self.block_frame, Time())
        except TransformException:
            return None
        stamp_ns = Time.from_msg(tf.header.stamp).nanoseconds
        age = (self._node.get_clock().now().nanoseconds - stamp_ns) / 1e9
        if not 0 <= age <= self.max_age_sec:
            return None  # block not currently visible
        t = tf.transform.translation
        return np.array([t.x, t.y, t.z]), stamp_ns

    def locate(self, target_frame: str, duration_sec: float = 1.5,
               min_samples: int = 4, max_spread: float = 0.02,
               timeout_sec: float = 4.0,
               not_before_ns: Optional[int] = None,
               min_inlier_frac: float = 1.0) -> Optional[np.ndarray]:
        """Collect samples for duration_sec (up to timeout_sec); return median xyz.

        Returns None if too few fresh samples arrived or they disagree by more
        than max_spread meters (e.g. a false detection mixed in, or motion);
        min_inlier_frac < 1 ignores that share of outlier samples.
        """
        samples, seen_stamps = [], set()
        t0 = time.monotonic()
        while True:
            elapsed = time.monotonic() - t0
            if elapsed > timeout_sec:
                break
            if elapsed > duration_sec and len(samples) >= min_samples:
                break
            s = self._sample(target_frame)
            if (s is not None and s[1] not in seen_stamps and
                    (not_before_ns is None or s[1] > not_before_ns) and
                    np.all(np.isfinite(s[0]))):
                seen_stamps.add(s[1])
                samples.append(s[0])
            time.sleep(0.05)

        if len(samples) < min_samples:
            self._node.get_logger().warn(
                f"BlockLocator: only {len(samples)} fresh samples in {target_frame}")
            return None
        center, spread = robust_center(samples, max_spread, min_inlier_frac)
        if center is None:
            self._node.get_logger().warn(
                f"BlockLocator: samples disagree (spread {spread * 100:.1f} cm)")
            return None
        self._node.get_logger().info(
            f"Block in {target_frame}: ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}) "
            f"from {len(samples)} samples, spread {spread * 100:.1f} cm")
        return center

    def frame_origin_in(self, target_frame: str, source_frame: str,
                        timeout_sec: float = 2.0) -> Optional[np.ndarray]:
        """Position of source_frame's origin in target_frame (e.g. floor height)."""
        try:
            tf = self._tf.lookup_transform(
                target_frame, source_frame, Time(), timeout=Duration(seconds=timeout_sec))
        except TransformException as e:
            self._node.get_logger().error(f"TF {target_frame} <- {source_frame}: {e}")
            return None
        t = tf.transform.translation
        return np.array([t.x, t.y, t.z])
