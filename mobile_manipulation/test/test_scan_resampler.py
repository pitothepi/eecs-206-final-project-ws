import math

import numpy as np

from mobile_manipulation.scan_resampler import resample


def test_fixed_length_whatever_the_input():
    for n in (290, 293, 294):
        out = resample(np.full(n, 2.0), 0.02, 2 * math.pi / n, 360, 0.12, 8.0)
        assert len(out) == 360


def test_closest_return_per_bin_and_invalid_skipped():
    # two beams in bin 0 (0.1 and 0.5 deg), one invalid (0 m) in bin 1, one beyond range
    ranges = [3.0, 1.5, 0.0, 9.5]
    angles = np.radians([0.1, 0.5, 1.5, 2.5])
    out = np.full(360, np.inf)
    for r, a in zip(ranges, angles):
        out = np.minimum(out, resample([r], a, 0.0, 360, 0.12, 8.0))
    assert out[0] == 1.5
    assert math.isinf(out[1]) and math.isinf(out[2])


def test_angles_wrap():
    out = resample([1.0], 2 * math.pi + math.radians(10.5), 0.0, 360, 0.12, 8.0)
    assert out[10] == 1.0
