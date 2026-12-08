"""Offline tests for conservative grasp classification and Cartesian validation."""
import pytest
from mobile_manipulation.grasp_reliability import classify_grasp, validate_trajectory


@pytest.mark.parametrize("samples,expected", [
    ([-.75, -.74, -.75, -.76, -.75], "empty"),
    ([-.60]*5, "empty"),
    ([-.40, -.41, -.39, -.42, -.40], "holding"),
    ([-.75, -.40, -.75, -.40, -.40], "unknown"),
    ([], "unknown"),
    ([float("nan")], "unknown"),
])
def test_grasp_result(samples, expected):
    assert classify_grasp(samples, -.6) == expected


def check(pos, times):
    validate_trajectory([0., 0.], pos, times, .05, .35, 20.)


def test_good_path():
    check([[0.,0.], [.1,.1], [.2,.1]], [0.,1.,2.])


@pytest.mark.parametrize("pos,times", [
    ([[0.,0.]], [0.]),
    ([[0.,0.],[.1,.1]], [0.,0.]),
    ([[0.,0.],[.1,.1]], [0.,21.]),
    ([[.2,0.],[.3,.1]], [0.,1.]),
    ([[0.,0.],[.4,.1]], [0.,1.]),
    ([[0.,0.],[float("nan"),.1]], [0.,1.]),
    ([[0.,0.],[.1]], [0.,1.]),
])
def test_bad_paths(pos, times):
    with pytest.raises(ValueError):
        check(pos, times)
