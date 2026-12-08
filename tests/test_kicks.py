import numpy as np
import pandas as pd
import pytest

from analysis.kicks import measure_kicks
from test_lens_calibration import calibration, swimmer, W, H

FPS = 60


def swim(reverse=False, kicking=True):
    """Known motion in metres, projected through a real flat-port model and a moving camera."""
    t = np.arange(241) / FPS
    x = 7 + 1.1*t + 0.06*t*t
    if reverse:
        x = 19-x
    depth = 0.7 + 0.13*np.sin(3*t)
    wave = 0.14*np.cos(4*np.pi*t) if kicking else np.zeros_like(t)
    dx, dy = 14*np.sin(2*t), 12*np.cos(3*t)
    poses = pd.DataFrame({"frame": np.arange(len(t))+1})
    for side, vis in [("left", 0.97), ("right", 0.15)]:
        for joint, along, below in [("hip", x, depth), ("ankle", x-0.7, depth+wave)]:
            u, v = swimmer(along, below)
            poses[f"{side}_{joint}_x"] = (u+dx)/W
            poses[f"{side}_{joint}_y"] = (v+dy)/H
            poses[f"{side}_{joint}_visibility"] = vis
    boxes = pd.DataFrame(dict(frame=poses.frame, found=True, cam_dx=dx, cam_dy=dy,
                              conflict=False, merged=False))
    return poses, boxes, x


@pytest.mark.parametrize("reverse", [False, True])
def test_phase_durations_and_forward_distance_are_measured_independently(reverse):
    poses, boxes, x = swim(reverse)
    samples, phases, cycles, report = measure_kicks(
        poses, boxes, calibration(), FPS, {"already_swimming": True})
    assert set(phases.phase) == {"up", "down"}
    assert report["side"] == "left" and len(cycles) >= 5
    assert np.allclose(phases.duration_s, 0.25, atol=1/FPS)
    assert np.allclose(cycles.duration_s, 0.5, atol=1/FPS)
    a, b = phases.start_frame.to_numpy()-1, phases.end_frame.to_numpy()-1
    assert np.allclose(phases.hip_forward_m, abs(x[b]-x[a]), atol=0.003)
    assert np.allclose(phases.mean_hip_speed_m_s, abs(x[b]-x[a])/phases.duration_s, atol=0.004)
    assert np.allclose(phases.ankle_excursion_m, 0.28, atol=0.004)
    assert np.ptp(phases.mean_hip_speed_m_s) > 0.2  # same cadence, different forward speeds
    assert np.all(samples.hip_speed_m_s > 0)
    pairs = phases.dropna(subset="cycle_id").groupby("cycle_id")
    assert np.allclose(pairs.hip_forward_m.sum(), cycles.hip_forward_m)


def test_glide_camera_drift_and_whole_body_bobbing_do_not_make_kicks():
    poses, boxes, _ = swim(kicking=False)
    _, phases, cycles, _ = measure_kicks(poses, boxes, calibration(), FPS, {"already_swimming": True})
    assert phases.empty and cycles.empty


def test_wall_and_missing_observations_exclude_partial_phases():
    poses, boxes, _ = swim()
    poses.loc[poses.frame.between(118, 122), "left_ankle_visibility"] = 0.01
    boxes.loc[boxes.frame.between(147, 151), "merged"] = True
    samples, phases, cycles, report = measure_kicks(
        poses, boxes, calibration(), FPS, {"push_off_frame": 47}, guard_s=0.15)
    assert report["measurement_start_frame"] == 56
    assert samples.loc[samples.frame < 56, "hip_speed_m_s"].isna().all()
    assert len(phases) > 0 and phases.start_frame.min() > 56
    for event in [phases, cycles]:
        for gap_start, gap_end in [(118, 122), (147, 151)]:
            assert not ((event.start_frame <= gap_end) & (event.end_frame >= gap_start)).any()
    with pytest.raises(ValueError, match="wall"):
        measure_kicks(poses, boxes, calibration(), FPS, None)


def test_pose_rows_cannot_silently_shift_relative_to_camera_or_wall():
    poses, boxes, _ = swim()
    with pytest.raises(ValueError, match="one row per frame"):
        measure_kicks(poses.iloc[1:], boxes, calibration(), FPS, {"already_swimming": True})
