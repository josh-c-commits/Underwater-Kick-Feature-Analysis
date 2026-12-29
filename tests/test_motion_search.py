"""Experimental loss, interval integrity, crop, confidence and stopping-rule contracts."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from analysis import motion_bank as bank, motion_scores as scores, motion_search as study
from analysis import confidence_fit as cf
from analysis.calibration import series_world_x
from analysis.color_trials import variants
from analysis.motion_video import project_metric
from analysis.pose_experiment import loss, reference
from analysis.reconstruction import Trajectories, bridge
from test_kicks import FPS, swim
from test_lens_calibration import W, H, calibration


@pytest.mark.parametrize("turn", ["cw", "ccw"])
def test_stable_square_preserved_at_both_edges(turn):
    base = np.array([[0, 0, 100, 100], [800, 320, 100, 100], [400, 125, 80, 80], [0, 0, 0, 0]])
    for x, y in [(-1, 1), (1, -1), (0, .5)]:
        box = bank.expand(base, (900, 420), turn, 1.22, x, y)
        assert (box[:, :2] <= base[:, :2]).all()
        assert (box[:, :2]+box[:, 2:] >= base[:, :2]+base[:, 2:]).all()
        assert (box[:, :2]+box[:, 2:] <= [900, 420]).all()
        assert not box[-1].any()
    with pytest.raises(ValueError):
        bank.expand(base, (900, 420), turn, .99, 0, 0)


def test_mild_colour_and_fixed_inner_grid():
    mild = next(p for k, _, p in variants() if k == "mild")
    assert np.allclose(bank.colour(.5, 1.), mild["bgr_affine"])
    assert np.array_equal(bank.colour(0., 1.), np.eye(3, 4))
    assert len(set(scores.AXES)) == 31 and len(scores.PAIRS) == 20
    assert ("quadratic", "lomb2") in scores.AXES and ("lomb0.5", "linear") in scores.AXES
    assert study.candidates(0) == study.candidates(0)
    assert len(set(study.candidates(0))) == len(study.candidates(0))


def test_stopping_requires_two_disjoint_plateaus_and_real_incumbent():
    assert not study.plateau([1.]*59, 8)
    assert study.plateau([1.]*60, 8)
    assert not study.plateau([1.]*60, 20)
    assert not study.plateau([None]*30+[1.]*30, 8)
    assert not study.plateau([1.]*30+[.97]*30, 8)
    assert study.plateau([1.]*30+[.97]*50, 8)
    assert not study.plateau([1.]*59+[.96], 8)


def example(monkeypatch):
    labels, boxes, _ = swim()
    rng = np.random.default_rng(4)
    poses = labels.copy()
    poses["left_hip_x"] += rng.normal(0, .001, len(poses))
    poses.loc[88:90, "left_ankle_visibility"] = .45
    boxes.loc[124, "merged"] = True
    boxes["box_w"] = 650.
    d = SimpleNamespace(side="left", cal=calibration(), size=(W, H), boxes=boxes, labels=labels,
                        turn="cw", rate=FPS, eligible=labels.frame.between(5, 235).to_numpy())
    times = np.arange(len(poses))/FPS
    raw = dict(time_s=times, frame=boxes.frame.to_numpy(), presence=np.ones(len(poses)),
               crop=np.tile([0, 0, H, H], (len(poses), 1)))
    raw["presence"][59:64] = .4
    monkeypatch.setattr(scores, "project", lambda *args: poses)
    return d, raw, poses


def test_dense_grid_reproduces_existing_scoring_and_accounts_for_misses(monkeypatch):
    d, raw, poses = example(monkeypatch)
    tr = Trajectories(d, raw["time_s"], methods=("direct", "linear", "quadratic_lomb"))
    p = poses.copy()
    p.loc[raw["presence"] < .60, p.columns[1:]] = np.nan
    ref, _ = tr.evaluate(p, .50, scores.LIMIT)
    fixed = reference({"training": ref}, 2.)
    grid = scores.Grid(d, raw)
    table = scores.normalized(grid.scan([scores.BASE]), fixed)
    for x, y, label in (("direct", "direct", "direct"), ("linear", "linear", "linear"),
                         ("quadratic", "lomb", "quadratic_lomb")):
        row = table.loc[(table.x == x) & (table.y == y)].iloc[0]
        expected = loss(ref, label, fixed, 1., .5)
        assert row.loss == pytest.approx(expected["loss"])
        assert row.error == pytest.approx(expected["error"])
        assert row.coverage == pytest.approx(expected["coverage"])
        assert row.position_unsupported == expected["position"]["unsupported"]
    assert table.iloc[0].position_unsupported > table.iloc[1].position_unsupported >= 2
    assert table.iloc[0].speed_unsupported > table.iloc[1].speed_unsupported > 0


def test_coverage_free_and_constrained_can_select_different_cutoffs(monkeypatch):
    d, raw, _ = example(monkeypatch)
    grid = scores.Grid(d, raw)
    f = grid.scan([scores.BASE]).iloc[:2].copy()
    scales = reference({"train": grid.evaluate(scores.BASE, ("direct", "direct"))[0]}, 2.)
    f.loc[0, ["two_thirds", "coverage"]] = [False, .6]
    f.loc[0, ["speed_sse", "position_sse", "speed_unsupported", "position_unsupported"]] = 0.
    assert scores.select([f], scales, constrained=False)["x"] == "direct"
    assert scores.select([f], scales, constrained=True)["x"] == "linear"
    f["two_thirds"] = False
    assert scores.select([f], scales, constrained=True) is None


def test_ankle_fit_replaces_toe_and_respects_rejections(monkeypatch):
    d, raw, poses = example(monkeypatch)
    grid = scores.Grid(d, raw)
    table = cf.features(d, raw, poses, distal="ankle")
    assert "ankle" in set(table.part) and "foot_index" not in set(table.part)
    train = cf.labeled_errors(d, table)
    model = cf.Calibration.fit(train, "constant")
    metrics, tables, _ = study.weighted(grid, raw, model, 1, [scores.BASE], details=True)
    assert metrics["position"]["reconstructed"] > 0
    t = tables[0]
    assert t[t.frame == 125].x_m.isna().all()
    frame = t[t.frame == 61]
    assert frame[frame.landmark.str.startswith("left_")].source.eq("reconstructed").all()
    assert frame[frame.landmark.str.startswith("right_")].source.eq("unsupported").all()


def test_spectral_periods_and_projection_round_trip():
    t = np.arange(250)/60
    xy = np.column_stack([t, .1*np.sin(4*np.pi*t)])
    xy[60:65] = np.nan
    xy[108, 1] += .4
    clean = np.ones(len(t), bool)
    small = bridge(t, xy, clean, .25, 2., flank_periods=.5)
    large = bridge(t, xy, clean, .25, 2., flank_periods=2)
    assert not np.allclose(small[60:65], large[60:65])
    assert np.allclose(small[60:65, 1], .1*np.sin(4*np.pi*t[60:65]))
    with pytest.raises(ValueError):
        bridge(t, xy, clean, .25, 2., flank_periods=0)
    for cal in (calibration(roll=.03, under_rope=True), calibration(rope_offset=.8)):
        x, z = np.array([3., 7., 15.]), np.array([.6, .8, 1.])
        u, v = project_metric(cal, x, z).T
        np.testing.assert_allclose(series_world_x(cal, u, v), x)
        np.testing.assert_allclose(cal.depth(u, v), z)


def test_confirmed_ankle_snapshot_uses_actual_queue_and_preserves_source(tmp_path, monkeypatch):
    from pathlib import Path
    from analysis import groundtruth
    from analysis.cache import fingerprint, write_json
    from analysis.motion_inputs import export_confirmed_ankles, snapshot
    from analysis.validation import load_labels
    from analysis.label_motion import landmarks

    monkeypatch.chdir(tmp_path)
    old = Path("data/labels/test.csv")
    src = Path("data/motion-labels/foot_index/test.csv")
    groundtruth.write_labels(str(old), {1: {"left_foot_index": (12, 10)},
                                       2: {"left_foot_index": (13, 10)}}, 100, 100)
    groundtruth.write_labels(str(src), {1: {"left_foot_index": (12, 10)},
                                       2: {"left_foot_index": (13, 10), "left_hip": (23, 10)},
                                       3: {"left_foot_index": (17, 13), "left_hip": (26, 12)},
                                       4: {"left_hip": (27, 10)}}, 100, 100)
    source = dict(video="verified", labels=fingerprint(old))
    d = SimpleNamespace(name="test", labels=load_labels(old, 4), out=tmp_path, source=source,
                        boxes=pd.DataFrame(dict(frame=[1,2,3,4])), eligible=np.ones(4, bool),
                        side="left", measure=lambda *args: None)
    write_json(src.with_suffix(".json"), dict(video=source["video"], original_labels=source["labels"],
               side=d.side, landmarks=landmarks(d.side,"foot_index")))
    q = tmp_path/"motion-foot_index.csv"
    q.write_text("frame,all\n1,False\n2,True\n3,True\n4,True\n")
    write_json(q.with_suffix(".json"), dict(source=source, foot="foot_index", queue=fingerprint(q)))
    before = fingerprint(src)
    data = export_confirmed_ankles(d, tmp_path/"derived")
    t = data.labels
    assert t.left_ankle_x.notna().tolist() == [False, False, True, False]
    assert t.left_ankle_x.iat[2] == pytest.approx(.17)
    assert fingerprint(src) == before
    copy = snapshot(d, "ankle", "ankle", tmp_path/"derived")
    pd.testing.assert_frame_equal(t, copy.labels)
    with pytest.raises(FileExistsError):
        export_confirmed_ankles(d, tmp_path/"derived")


def test_fixed_folds_have_independent_calibration_and_duplicate_free_resume(tmp_path, monkeypatch):
    runner = study.Study.__new__(study.Study)
    runner.root = tmp_path
    runner.grid = study.candidates(0)
    runner.seed = 0
    calls = []

    def evaluate(point):
        calls.append(point)
        return dict(point=point, score=1.)

    runner.evaluate = evaluate
    monkeypatch.setattr(study.search, "propose_point", lambda seen, values, grid, arm, seed: grid[len(seen)])
    assert len(runner.optimize("ei_mcmc", 19)) == 19
    assert len(runner.optimize("ei_mcmc")) == 60
    assert len(runner.optimize("ei_mcmc")) == 60
    assert len(calls) == len(set(calls)) == 60
