from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from test_kicks import FPS, swim
from test_lens_calibration import H, W, calibration
from test_pose_extraction import moving_boxes

from analysis import pose_cache, pose_experiment
from analysis.cache import read_json
from analysis.cli import build_parser
from analysis.pose_cache import PredictionCache, project, threshold
from analysis.pose_experiment import BASE, START, best, loss, reference, score, search
from analysis.pose_extraction import crop_windows
from analysis.reconstruction import ESTIMATORS, Trajectories, bridge, compare, frequency, gaps, residuals
from analysis.search import propose_point


def test_distance_uses_pts_boundaries_and_raw_observed_pairs():
    times = [0, 0.4, 0.5, 0.55, 0.7, 1.5]
    result = gaps(times, [False, True, True, False, True, False])
    assert result["mean_distance_s"] == pytest.approx((0.4 + 0.05 + 0.8) / 6)
    assert result["max_spacing_s"] == pytest.approx(0.8)
    assert not result["half_second"] and not result["two_thirds"]
    assert gaps([0, 0.5, 0.6], [False, True, True])["two_thirds"]
    assert gaps([0, 0.5, 0.6], [False, True, True])["half_second"]
    assert not gaps([0, 0.51, 0.6], [True, True, True])["half_second"]
    assert gaps([0, 0.5, 0.6], [False] * 3)["mean_distance_s"] is None
    assert (
        gaps(range(8), [1, 0, 0, 0, 0, 1, 1, 1])["mean_distance_s"]
        > gaps(range(8), [1, 0] * 4)["mean_distance_s"]
    )
    with pytest.raises(ValueError):
        gaps([0, 0.2, 0.2], [True] * 3)


def test_decode_exact_timestamps(monkeypatch):
    def probe(cmd):
        assert "best_effort_timestamp" in " ".join(cmd)
        return b'{"frames":[{"best_effort_timestamp":43},{"best_effort_timestamp":46},{"best_effort_timestamp":53}],"streams":[{"time_base":"1/100"}]}'

    monkeypatch.setattr(pose_cache.subprocess, "check_output", probe)
    assert np.allclose(pose_cache.timestamps("clip", 3), [0, 0.03, 0.1])
    with pytest.raises(ValueError):
        pose_cache.timestamps("clip", 4)


def test_shift_is_applied_before_rotation_with_vertical_positive_down():
    boxes = moving_boxes()
    reference_crop = crop_windows(boxes, 60, 1920, 1080, adaptive=True)[20]
    shifted = crop_windows(boxes, 60, 1920, 1080, adaptive=True, shift=0.1, vertical_shift=0.1)[20]
    assert np.array_equal(np.subtract(shifted, reference_crop), [-20, 20, 0, 0])
    with pytest.raises(ValueError):
        crop_windows(boxes, 60, 1920, 1080, vertical_shift=np.nan)


def test_cache_keeps_raw_pose_below_threshold_and_avoids_duplicate_inference(tmp_path, monkeypatch):
    calls = []

    class Clip:
        def __init__(self, *args, **kwargs):
            pass

        def regions(self, *args):
            yield 1, (0, 0, 100, 100), "pose"
            yield 2, None, None

    class Network:
        def __init__(self, *args, **kwargs):
            pass

        def infer_raw(self, rgb):
            calls.append(rgb)
            return 0.35, np.full((39, 5), 128.0), np.ones((39, 3))

    monkeypatch.setattr(pose_cache, "Clip", Clip)
    monkeypatch.setattr(pose_cache, "TrackedPose", Network)
    monkeypatch.setattr(pose_cache, "ROOT", tmp_path)
    monkeypatch.setattr(pose_cache, "version", lambda _: "test")
    monkeypatch.setattr(pose_cache, "timestamps", lambda *args: np.array([0, 0.1]))
    model = tmp_path / "pose.task"
    model.write_bytes(b"1")
    d = SimpleNamespace(
        video="a",
        source=dict(video="sha", track="track"),
        boxes=moving_boxes(frames=2),
        rate=10,
        size=(100, 100),
    )
    with ExitStack() as stack:
        raw, path = PredictionCache(d, model, stack).get(START[0])
        d.source["labels"] = "different"
        saved, again = PredictionCache(d, model, stack).get(START[0])
        assert path == again and calls == ["pose"]
        assert saved["world_tensor"][0, 32, 2] == 1.0
        assert np.isnan(raw["image_tensor"][1]).all()
        path.write_bytes(b"corrupted")
        PredictionCache(d, model, stack).get(START[0])
        assert len(calls) == 2
        model.write_bytes(b"2")
        assert PredictionCache(d, model, stack).get(START[0])[1] != path
    monkeypatch.undo()
    table = project(saved, "cw", d.size)
    assert np.isnan(threshold(table, saved["presence"], 0.6).left_hip_x).all()
    assert threshold(table, saved["presence"], 0.35).left_hip_x[0] == 0.5
    assert np.isfinite(table.nose_x[0])


def test_spectral_fit_restores_periodic_gap_without_bridging_outage_or_track_conflict():
    t = np.arange(300) / 60
    t += 0.002 * np.sin(3 * t)
    truth = np.column_stack((2 * t + 0.1 * np.cos(4 * np.pi * t), 0.4 * np.sin(4 * np.pi * t)))
    obs = truth.copy()
    obs[:3] = obs[40:47] = obs[64:68] = obs[100:150] = obs[-4:] = np.nan
    clean = np.ones(len(t), bool)
    clean[65] = False
    peak = frequency(t, obs[:, 1])
    assert peak["hz"] == pytest.approx(2, abs=0.02)
    assert frequency(t, np.zeros(len(t)))["hz"] is None
    assert frequency(t, np.sin(4 * np.pi * t) + np.sin(8 * np.pi * t))["hz"] is None
    fit = bridge(t, obs, clean, 0.25, peak["hz"])
    assert np.max(abs(fit[40:47] - truth[40:47])) < 0.003
    assert np.isnan(fit[[0, 64, 65, 66, 67, 100, 149, -1]]).all()
    assert np.array_equal(fit[np.isfinite(obs)], obs[np.isfinite(obs)])
    assert np.max(abs(bridge(t, obs, clean, 0.25)[40:47] - truth[40:47])) > 0.01


def test_all_label_times_count_including_rejections_and_unsupported_intervals():
    times = np.array([0, 0.1, 0.3, 0.6, 0.8, 1.1])
    x = np.column_stack((times, np.ones_like(times)))
    truth, observed, fit = x.copy(), x.copy(), x.copy()
    truth[3] = np.nan
    observed[[1, 3, 5]] = np.nan
    fit[[3, 5]] = np.nan
    fit[1, 0] += 0.03
    stats, (_, speeds) = compare(times, {"hip": truth}, {"hip": observed}, {"hip": fit}, "hip", 1, True)
    assert stats["position"]["total"] == 5
    assert stats["position"]["unsupported"] == 1
    assert stats["position"]["reconstructed"] == 1
    assert stats["speed"]["total"] == 4 and stats["speed"]["unsupported"] == 2
    assert stats["speed"]["sse"] == pytest.approx(0.3**2 + 0.15**2)
    assert speeds.source.tolist() == ["reconstructed"] * 2 + ["unsupported"] * 2


def test_confidence_can_improve_fit_without_gaining_coverage():
    poses, boxes, _ = swim(reverse=True)
    labels = poses[
        ["frame", "left_hip_x", "left_hip_y", "left_hip_visibility", "left_ankle_x", "left_ankle_y"]
    ]
    d = SimpleNamespace(
        boxes=boxes,
        labels=labels.copy(),
        side="left",
        size=(W, H),
        eligible=np.arange(len(poses)) >= 10,
        rate=FPS,
        cal=calibration(),
    )
    t = Trajectories(d, np.arange(len(poses)) / FPS)
    poses.loc[60, "left_hip_x"] += 0.05
    poses.loc[60, "left_hip_visibility"] = 0.45
    boxes.loc[80, "conflict"] = True
    loose, _ = t.evaluate(poses, 0.3, 0.25)
    strict, tables = t.evaluate(poses, 0.5, 0.25, details=True)
    assert strict["counts"]["hip_and_ankle_frames"] == 229
    assert loose["counts"]["hip_and_ankle_frames"] == 230
    assert strict["estimates"]["direct"]["position"]["total"] == 462
    assert strict["estimates"]["lomb"]["position"]["unsupported"] == 2
    assert strict["estimates"]["lomb"]["speed"]["reconstructed"] == 2
    assert strict["estimates"]["lomb"]["speed"]["sse"] < loose["estimates"]["lomb"]["speed"]["sse"]
    assert (tables["lomb"][1].truth_mean_m_s > 0).all()


def sample(factor=1.0, mask=(1, 1, 0)):
    metric = residuals(np.array([factor, 2 * factor, np.nan]), np.zeros(3, bool))
    return dict(
        estimates={m: dict(position=metric, speed=metric) for m in ESTIMATORS},
        gaps=gaps([0, 0.1, 0.8], mask),
    )


def test_equal_normalized_rms_fixed_scales_and_missing_cost():
    scales = reference({"a": sample()}, 2)
    baseline = loss(sample(), "direct", scales, 1.0, 0.5)
    assert baseline["error"] == pytest.approx(1.0)
    assert baseline["G"] == pytest.approx(0.7 / 1.5)
    assert baseline["loss"] == pytest.approx(1 + 0.7 / 1.5)
    assert scales["position"]["baseline_rmse"] == pytest.approx(np.sqrt(5))
    r = sample()
    r["estimates"]["direct"]["speed"] = residuals(np.array([0.0, 0.0, 0.0]), np.zeros(3, bool))
    terms = loss(r, "direct", scales, 2, 1)
    assert terms["loss"] == pytest.approx(np.sqrt(0.5) + baseline["G"])
    assert loss(sample(mask=[0] * 3), "direct", scales, 1, 0.5)["loss"] is None
    with pytest.raises(ValueError):
        reference({"a": sample(0.0)}, 2)


def test_grid_uses_one_pair_across_clips_and_hard_comparator_never_relaxes():
    scales = reference({"a": sample()}, 2)
    pairs = [(0.1, 0.1), (0.2, 0.2), BASE]
    clips = [
        {"a": sample(0.1), "b": sample(3.0)},
        {"a": sample(2.0), "b": sample(0.1)},
        {"a": sample(0.01), "b": sample(0.01, [0, 0, 1])},
    ]

    def evaluate(point):
        return dict(original_loss=1.0, grid=dict(zip(pairs, clips)))

    results = search(evaluate, 2, 0, pairs, scales, 1, 0.5)
    assert results["selected"]["direct"]["thresholds"] == pairs[1]
    assert results["selected"]["control"]["thresholds"] == BASE
    options = [score(START[0], p, c, "direct", scales, 1, 0.5) for p, c in zip(pairs, clips)]
    assert best(options, True) is None
    assert best([options[-1]]) is None
    grid = START + [(1.2, -0.03, 0.06), (1.15, 0.06, -0.06)]
    args = START, np.arange(len(START)), grid, "ei_mcmc", 7
    assert propose_point(*args) == propose_point(*args) and propose_point(*args) not in START


@pytest.mark.parametrize("joint", [False, True])
def test_study_resumes_and_freezes_before_holdout(tmp_path, monkeypatch, joint):
    from analysis import experiment_review

    rendered = []
    monkeypatch.setattr(experiment_review, "render_reviews",
                        lambda folder, cache, selected, report: rendered.append((folder, cache.data.name)))
    monkeypatch.chdir(tmp_path)
    videos = tmp_path / "data/normalized"
    videos.mkdir(parents=True)
    for n in ["train", "test", "duplicate"]:
        (videos / (n + ".mp4")).write_text("one" if n != "test" else "two")
    (tmp_path / "model").write_bytes(b"file")
    seen = []

    class FakeCache:
        def __init__(self, d, *args):
            self.data = d
            self.recipe = dict(clip=d.name)
            self.times = np.arange(len(d.labels)) / FPS
            self.turn = "cw"

        def get(self, point):
            path = videos / (self.data.name + ".mp4")
            n = len(self.data.labels)
            return dict(presence=np.full(n, 0.65), poses=self.data.poses), path

    def evaluation(name, *args, **kwargs):
        if name == "test":
            assert list(tmp_path.glob("out/**/selection.json"))
        poses, boxes, _ = swim()
        labels = poses.copy()
        poses.left_hip_x += (0.001 if name == "train" else 0.003) * np.sin(np.arange(len(poses)) / 10)
        poses.left_ankle_x += 0.001

        def assess(poses):
            seen.append(name)
            return {}

        return SimpleNamespace(
            name=name,
            source=dict(clip=name),
            boxes=boxes,
            labels=labels,
            poses=poses,
            side="left",
            size=(W, H),
            eligible=np.ones(len(poses), bool),
            rate=FPS,
            cal=calibration(),
            assess=assess,
        )

    monkeypatch.setattr(pose_experiment, "PredictionCache", FakeCache)
    monkeypatch.setattr(pose_experiment, "Evaluation", evaluation)
    monkeypatch.setattr(pose_experiment, "project", lambda raw, *_: raw["poses"])
    monkeypatch.setattr(pose_experiment, "objective", lambda *args: dict(loss=1.0))
    args = build_parser().parse_args(
        [
            "experiment-pose",
            "train",
            "--model",
            "model",
            "--trials",
            "1",
            "--presence",
            ".4",
            ".8",
            "--visibility",
            ".45",
            ".6",
            "--holdout",
            "test",
        ]
    )
    args.joint_reconstruction = joint
    folder = pose_experiment.experiment(args)
    assert [name for _, name in rendered] == ["train", "test"]
    selection = read_json(folder / "selection.json")
    components = pd.read_csv(folder / "components.csv")
    assert len(components) == 4 * (17 if joint else len(ESTIMATORS))
    assert {"x_supported_rmse", "depth_supported_rmse"} <= set(components)
    arm = "joint" if joint else "lomb"
    assert selection["selected"][arm]["thresholds"][0] == 0.4
    held = read_json(next((folder / "holdout").glob("*/report.json")))
    assert held["scales"] == selection["scales"]
    assert held["holdout"]["test"]["production"]["selected"]["speed"]["normalized"] > 2
    assert pose_experiment.experiment(args) == folder
    assert seen == ["train"]
    args.holdout = ["duplicate"]
    with pytest.raises(SystemExit, match="distinct"):
        pose_experiment.experiment(args)


def test_artificial_blocks_remove_poses_before_reconstruction_and_keep_original_labels():
    from analysis.reconstruction import masked_points

    poses, boxes, _ = swim()
    labels = poses[["left_hip_x", "left_hip_y"]].copy()
    labels.loc[~poses.frame.isin([50, 100, 150]), :] = np.nan
    data = SimpleNamespace(
        boxes=boxes,
        labels=labels,
        side="left",
        size=(W, H),
        eligible=np.ones(len(poses), bool),
        rate=FPS,
        cal=calibration(),
    )
    study = Trajectories(data, np.arange(len(poses)) / FPS)
    original = poses.copy()
    rows = masked_points(study, poses, 0.5, 0.25, [1, 19])
    assert len(rows) == 3 * 2 * 4
    assert rows.loc[rows.method == "direct", "error_m"].isna().all()
    assert rows.loc[(rows.method == "lomb") & (rows.block_frames == 1), "source"].eq("reconstructed").all()
    assert rows.loc[(rows.method == "linear") & (rows.block_frames == 19), "error_m"].isna().all()
    assert rows.loc[rows.method == "unmasked", "source"].eq("observed").all()
    pd.testing.assert_frame_equal(poses, original)
