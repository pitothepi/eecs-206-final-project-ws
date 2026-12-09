"""Resample a LaserScan onto a fixed angular grid (for slam_toolbox).

The LDS-02 (LD08) publishes a slightly different number of beams every scan
(290-294) with a wobbling start angle. slam_toolbox/Karto fixes the beam count
from the first scan and drops every scan that differs, so no map is ever built.
This node bins each scan into `bins` fixed sectors over [0, 2*pi) (closest valid
return per bin; inf where none) and republishes it with a constant layout.

  /scan_filtered -> scan_resampler -> /scan_slam
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan


def resample(ranges, angle_min, angle_increment, bins, range_min, range_max):
    """Closest valid range per fixed bin over [0, 2*pi); bin i covers
    [i, i+1) * 2*pi/bins. Invalid (<= range_min, > range_max, non-finite) -> skipped."""
    r = np.asarray(ranges, dtype=float)
    a = angle_min + angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r > range_min) & (r <= range_max)
    idx = (np.floor(np.mod(a[ok], 2 * math.pi) / (2 * math.pi / bins)).astype(int)) % bins
    out = np.full(bins, np.inf)
    np.minimum.at(out, idx, r[ok])
    return out


class ScanResampler(Node):
    def __init__(self):
        super().__init__("scan_resampler")
        p = self.declare_parameter
        self.bins = int(p("bins", 360).value)
        self.range_min = float(p("range_min", 0.12).value)
        self.range_max = float(p("range_max", 8.0).value)
        self._pub = self.create_publisher(LaserScan, "scan_out", qos_profile_sensor_data)
        self.create_subscription(LaserScan, "scan_in", self._cb, qos_profile_sensor_data)

    def _cb(self, msg: LaserScan):
        out = LaserScan()
        out.header = msg.header
        inc = 2 * math.pi / self.bins
        out.angle_min = 0.0
        out.angle_max = inc * (self.bins - 1)
        out.angle_increment = inc
        out.scan_time = msg.scan_time
        out.time_increment = msg.scan_time / self.bins if msg.scan_time > 0 else 0.0
        out.range_min = self.range_min
        out.range_max = self.range_max
        out.ranges = resample(msg.ranges, msg.angle_min, msg.angle_increment, self.bins,
                              self.range_min, self.range_max).tolist()
        self._pub.publish(out)


def main():
    rclpy.init()
    node = ScanResampler()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
