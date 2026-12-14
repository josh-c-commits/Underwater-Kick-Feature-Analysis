from functools import partial

import numpy as np
import pandas as pd
import pytest
from test_kicks import FPS, swim
from test_lens_calibration import H, W, calibration, swimmer

from analysis.kicks import measure_kicks, wave_lag
from analysis.validation import compare, lag_association, masking_trials, sweep_bridge


def measure(poses, boxes, **options):
    return measure_kicks(poses, boxes, calibration(), FPS, {"already_swimming": True}, **options)


@pytest.mark.parametrize("reverse", [False, True])
def test_metric_delta_is_not_between_cycle_delta(reverse):
    poses, boxes, _ = swim(reverse)
    samples, phases, cycles, report = measure(poses, boxes, height_m=1.8)
    assert np.allclose(samples.elapsed_s, (poses.frame - 1) / FPS)
    assert samples.speed_quality.iloc[0] == "edge"
    assert samples.speed_quality.iloc[12] == "centered"
    assert (samples.speed_window_start_frame.iloc[12], samples.speed_window_end_frame.iloc[12]) == (10, 16)
    assert report["speed_frames"] == len(samples)
    assert np.allclose(cycles.kick_size_m, 0.28, atol=0.001)
    assert np.allclose(cycles.kick_size_height_ratio, cycles.kick_size_m / 1.8)
    assert np.allclose(cycles.frequency_hz * cycles.duration_s, 1)
    assert np.allclose(cycles.deep_s, (cycles.deep_frame - 1) / FPS)
    assert (
        cycles.deep_frame.to_numpy() == phases.set_index("phase_id").loc[cycles.downkick_id, "end_frame"]
    ).all()
    for table in (phases, cycles):
        assert np.allclose(table.delta_v_m_s, table.exit_hip_speed_m_s - table.entry_hip_speed_m_s)
        assert np.allclose(table.delta_v_m_s, 0.12 * table.duration_s, atol=0.001)
        assert np.isnan(table.delta_mean_hip_speed_m_s.iloc[0])
        assert (table.entry_window_end_frame > table.start_frame).all()
    assert measure(poses, boxes)[2].kick_size_height_ratio.isna().all()
    with pytest.raises(ValueError, match="height"):
        measure(poses, boxes, height_m=-1)


def test_only_necessary_joints_and_distinct_counts():
    poses, boxes, _ = swim()
    poses.loc[0, "left_ankle_x"] = 1.01
    poses.loc[1, "left_ankle_visibility"] = 0.0
    boxes.loc[2, "merged"] = True
    boxes.loc[3, "conflict"] = True
    boxes.loc[4, "found"] = False
    samples, _, _, r = measure(poses, boxes, start_frame=2)
    assert r["interval_frames"] == r["pose_frames"] == 240
    assert r["joint_frames"]["left_ankle"] == r["observed_pair_frames"] == 239
    assert r["hip_and_ankle_frames"] == 236
    assert np.isnan(samples.hip_speed_m_s.iloc[1])
    assert samples.hip_observed.iloc[1] and not samples.pair_observed.iloc[1]
    hips = poses.filter(regex="^frame|left_hip")
    samples, phases, cycles, r = measure(hips, boxes)
    assert r["speed_frames"] and not r["observed_pair_frames"]
    assert phases.empty and cycles.empty and samples.ankle_depth_m.isna().all()


@pytest.mark.parametrize("both", [True, False])
def test_manual_peak_can_restore_timing_only(both):
    poses, boxes, _ = swim()
    ref = measure(poses, boxes)
    turn = int(ref[2].deep_frame.iloc[2])
    poses.loc[turn - 1, "left_ankle_visibility"] = 0
    if both:
        poses.loc[turn - 1, "left_hip_visibility"] = 0
    direct = measure(poses, boxes)
    mark = dict(frame=turn, kind="deep", side="left")
    samples, phases, cycles, r = measure(poses, boxes, marks=[mark])
    assert r["hip_and_ankle_frames"] == direct[3]["hip_and_ankle_frames"]
    assert not samples.pair_observed.iloc[turn - 1]
    pair = phases[(phases.start_frame == turn) | (phases.end_frame == turn)]
    assert len(pair) == 2 and pair.ankle_excursion_m.isna().all()
    assert pair.delta_v_m_s.isna().all() == both
    cycle = cycles[cycles.deep_frame == turn].iloc[0]
    assert cycle.frequency_hz == pytest.approx(2)
    assert np.isnan(cycle.kick_size_m) and np.isnan(cycle.hip_ankle_lag_s)
    assert cycle.deep_source == "manual" and np.isfinite(cycle.delta_v_m_s)
    assert pd.isna(cycle.previous_cycle_id)
    boxes.loc[turn - 1, "conflict"] = True
    assert turn not in measure(poses, boxes, marks=[mark])[2].deep_frame.values


def test_manual_correction_preserves_automatic_evidence_and_rejects_duplicates():
    poses, boxes, _ = swim()
    original = int(measure(poses, boxes)[2].deep_frame.iloc[1])
    mark = dict(frame=original + 1, kind="deep", side="left", replaces_frame=original)
    samples, _, cycles, _ = measure(poses, boxes, marks=[mark])
    assert samples.automatic_turn.iloc[original - 1] == "deep"
    assert pd.isna(samples.turn.iloc[original - 1]) and samples.turn_source.iloc[original] == "manual"
    assert original + 1 in cycles.deep_frame.values
    with pytest.raises(ValueError, match="duplicate"):
        measure(poses, boxes, marks=[mark, mark])
    with pytest.raises(ValueError, match="wrong-side"):
        measure(poses, boxes, marks=[dict(mark, side="right")])
    samples = measure(poses, boxes, start_frame=original + 3, marks=[mark])[0]
    assert samples.turn_source.ne("manual").all()


@pytest.mark.parametrize("delay", [-4, 0, 4])
def test_known_absolute_lag_with_drift_and_moving_camera(delay):
    poses, boxes, x = swim()
    t = np.arange(len(x)) / FPS
    for name, amplitude, shift in [("hip", 0.075, 0), ("ankle", 0.22, delay)]:
        y = 0.6 + 0.04 * t + amplitude * np.cos(4 * np.pi * (t - shift / FPS))
        u, v = swimmer(x - (0.7 if name == "ankle" else 0), y)
        poses["left_" + name + "_x"] = (u + boxes.cam_dx) / W
        poses["left_" + name + "_y"] = (v + boxes.cam_dy) / H
    cycles = measure(poses, boxes)[2]
    assert len(cycles) >= 5
    assert np.allclose(cycles.hip_ankle_lag_s, delay / FPS)
    assert np.allclose(cycles.hip_ankle_lag_fraction, delay / 30)
    assert (cycles.ankle_turn_frame - cycles.hip_turn_frame == delay).all()


def test_ambiguous_lag_is_never_assigned():
    t = np.linspace(0, 1, 61)
    assert (
        wave_lag(-np.cos(4 * np.pi * t), -np.cos(2 * np.pi * t), 0, 60, FPS, 0.04)["lag_status"]
        == "ambiguous"
    )


def test_bridge_only_on_supported_clean_sweeps_and_mask_experiment():
    poses, boxes, _ = swim()
    rule = partial(sweep_bridge, limit_s=0.05, min_visibility=0.8, slope_ratio=2)
    signal = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
    assert rule(signal, np.ones(5, bool), np.ones(5), FPS)[2] == 2
    for idx in [1, 2]:
        clean = np.ones(5, bool)
        clean[idx] = False
        assert np.isnan(rule(signal, clean, np.ones(5), FPS)[2])
    assert np.isnan(rule(signal, np.ones(5, bool), np.ones(5) * 0.6, FPS)[2])
    signal[-1] = 1
    assert np.isnan(rule(signal, np.ones(5, bool), np.ones(5), FPS)[2])
    short = partial(measure, start_frame=50, end_frame=109)
    ref = short(poses, boxes)
    trials = masking_trials(poses, boxes, short, ref, [1, 2, 7], rule)
    assert any(t["kind"] == "sweep" and t["bridged_frames"] > 0 for t in trials)
    assert all(t["bridged_frames"] == 0 for t in trials if t["kind"] != "sweep" or t["method"] == "overlap")
    assert compare(ref, ref)["phase"]["missed"] == 0


def test_lag_association_holds_out_every_swim():
    rng = np.random.default_rng(4)
    data = pd.DataFrame(
        rng.normal(size=(60, 5)),
        columns=[
            "entry_hip_speed_m_s",
            "entry_hip_depth_m",
            "frequency_hz",
            "kick_size_m",
            "hip_ankle_lag_fraction",
        ],
    )
    data["delta_v_m_s"] = 2 * data.hip_ankle_lag_fraction + data.entry_hip_speed_m_s
    data["clip"] = np.repeat(["a", "b", "c"], 20)
    result = lag_association([data])
    assert len(result["folds"]) == 3
    assert all(f["mae_reduction_m_s"] > 0.5 and f["augmented"]["mae"] < 1e-10 for f in result["folds"])


def test_suspect_swap_is_flagged_without_switching_the_swimmers_side():
    poses, boxes, _ = swim()
    poses["right_ankle_visibility"] = 0.95
    poses["right_hip_visibility"] = 0.95
    poses["right_ankle_y"] += 0.02
    poses.loc[60, ["left_ankle_y", "right_ankle_y"]] = poses.loc[60, ["right_ankle_y", "left_ankle_y"]].values
    samples, _, _, report = measure(poses, boxes, side="left")
    assert report["possible_side_swap_steps"] == 2
    assert samples.possible_side_swap.iloc[60] and samples.side.eq("left").all()


def test_same_sweep_correction_does_not_duplicate_peak():
    poses, boxes, _ = swim()
    original = int(measure(poses, boxes)[2].deep_frame.iloc[1])
    mark = dict(frame=original + 1, kind="deep", side="left")
    samples, _, cycles, _ = measure(poses, boxes, marks=[mark])
    assert samples.automatic_turn.iloc[original - 1] == "deep"
    assert pd.isna(samples.turn.iloc[original - 1])
    assert original + 1 in cycles.deep_frame.values


def test_masking_does_not_recover_unrelated_real_gaps():
    poses, boxes, _ = swim()
    poses.loc[38, "left_ankle_visibility"] = 0
    short = partial(measure, end_frame=99)
    bridge = partial(sweep_bridge, limit_s=0.05, min_visibility=0.5, slope_ratio=3)
    assert short(poses, boxes, bridge=bridge)[3]["bridged_frames"] == 1
    trials = masking_trials(poses, boxes, short, short(poses, boxes), [6], bridge)
    assert trials and all(t["bridged_frames"] == 0 for t in trials)
