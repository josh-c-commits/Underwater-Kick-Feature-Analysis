import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from test_kicks import swim

from analysis.cadence import SOURCES, cadence_report, passes, spectrum, supported
from analysis.pose_tuning import WEIGHTS, objective
from analysis.search import INITIAL, integrated_log_ei, log_ei, posterior, propose
from analysis.validation import label_errors


def test_log_ei_central_and_extreme_tail_and_marginalization():
    z = np.array([-4.0, -1.0, 0.0, 10.0])
    assert np.allclose(np.exp(log_ei(z, 1.0)), norm.pdf(z) + z * norm.cdf(z), rtol=1e-10)
    assert np.isfinite(log_ei(-1e6, 0.1))
    assert np.all(np.diff(log_ei(np.array([-1e4, -100.0, -21.0, -20.0]), 1.0)) > 0)
    values = np.array([[-1.0, -2000.0], [-100.0, -2000.0]])
    assert np.allclose(integrated_log_ei(values), [-1 - np.log(2), -2000.0])


def test_search_starts_identically_and_mcmc_samples_vary():
    history = []
    for x in INITIAL:
        assert x == propose(history) == propose(history, "maximin")
        history.append(dict(scale=x[0], shift=x[1], loss=sum(x)))
    assert propose(history) == propose(history)
    assert propose(history) not in INITIAL and propose(history, "maximin") not in INITIAL
    samples = list(posterior(np.array(INITIAL), np.arange(7) / 7, 7))
    assert len(np.unique([tuple(p) for p, _, _ in samples], axis=0)) > 1


def test_temporal_penalty_changes_rank_and_missing_errors_cost_availability():
    def score(n, step, measured=10):
        stats = dict(
            coverage=dict(interval_frames=100, observed_pair_frames=n),
            body_scale_px=100.0,
            labels={
                "hip": dict(
                    mean_px=0,
                    labelled=10,
                    measured=measured,
                    false_visible=0,
                    labelled_steps=9,
                    adjacent_steps=9,
                )
            },
            adjacent_label_error_px=step,
            second_difference_px=3,
            supported_triplets=90,
            centered_speed_frames=90,
            derived_loss=None,
        )
        return objective(stats, WEIGHTS)

    smooth, noisy = score(95, 0), score(98, 9)
    assert smooth["loss"] < noisy["loss"]
    assert smooth["loss_without_temporal"] > noisy["loss_without_temporal"]
    assert score(95, 0, 5)["loss"] > smooth["loss"]
    poses, _, _ = swim()
    visible = {k: np.ones(len(poses), bool) for k in ("left_hip", "left_ankle")}
    flat = poses.copy()
    flat["left_ankle_y"] = flat.left_ankle_y.mean()
    args = poses, visible, np.ones(len(poses), bool), (3840, 2160), "left"
    assert label_errors(poses, *args)[1] == 0
    assert label_errors(flat, *args)[1] > 0


POLICY = dict(
    min_samples=30,
    min_fraction=0.4,
    min_per_quartile=3,
    max_gap_s=0.6,
    min_cycles=3,
    min_power=0.4,
    max_rival=0.5,
    max_camera_power=0.4,
    min_clips=1,
    max_error_hz=0.1,
)


def evidence(r, expected=2.0):
    return dict(
        version=1,
        policy=POLICY,
        conditions="synthetic",
        checks=[dict(r, counted_hz=expected, video_sha256="separate")],
    )


def test_irregular_timestamps_harmonic_and_camera_screens():
    t = np.arange(300) / 60
    wave = np.sin(4 * np.pi * t)
    y = wave.copy()
    y[::3] = np.nan
    y[61:80] = np.nan
    r = spectrum(y, None, 60, 1, len(t), SOURCES[0])
    assert abs(r["candidate_hz"] - 2) < 0.01 and r["cadence_hz"] is None
    assert r["observed"] == np.isfinite(y).sum() == sum(r["quartile_counts"])
    assert passes(r, POLICY) and supported(evidence(r), SOURCES[0])
    for counted in (1.0, 4.0):
        assert not supported(evidence(r, counted), SOURCES[0])
    assert not passes(spectrum(y, wave[:, None], 60, 1, len(t), SOURCES[0]), POLICY)
    assert not passes(spectrum(np.ones_like(y), None, 60, 1, len(t), SOURCES[0]), POLICY)
    assert not passes(spectrum(wave + np.sin(8 * np.pi * t), None, 60, 1, len(t), SOURCES[0]), POLICY)
    assert not passes(spectrum(y[:6], None, 60, 1, 6, SOURCES[0]), POLICY)


def test_only_validated_clean_silhouette_can_report_outage_cadence():
    t = np.arange(480) / 60
    wave = np.sin(4 * np.pi * t)
    boxes = pd.DataFrame(
        dict(frame=np.arange(len(t)) + 1, centroid_y=wave, found=True, merged=False, conflict=False)
    )
    boxes.loc[200:208, "merged"] = True
    pairs = (t < 2) | (t >= 6)
    samples = pd.DataFrame(dict(pair_observed=pairs, ankle_relative_raw_m=wave))
    args = boxes, samples, 60, np.ones(len(t), bool)
    unverified = cadence_report(*args, None)
    r = unverified["outages"][0]
    assert r["observed"] == 231 and r["cadence_hz"] is None
    result = cadence_report(*args, evidence(r))
    assert result["outages"][0]["source"] == SOURCES[1]
    assert result["outages"][0]["cadence_hz"] == pytest.approx(2.0, abs=0.01)
    assert result["interval"][0]["cadence_hz"] is None
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_tuning_resume_holdout_and_weights_get_new_study(tmp_path, monkeypatch):
    from pathlib import Path

    from analysis import pose_tuning as tuning
    from analysis.cache import fingerprint, read_json

    monkeypatch.chdir(tmp_path)
    normalized = Path("data/normalized")
    normalized.mkdir(parents=True)
    for name in ("training", "holdout"):
        (normalized / f"{name}.mp4").write_bytes(name.encode())
    model = Path("network.task")
    model.write_bytes(b"test")
    calls = []

    class Data:
        def __init__(self, name, settings):
            self.name = name
            self.source = dict(video=fingerprint(normalized / f"{name}.mp4"))
            calls.append(("open", name))

    class Clip:
        def __init__(self, evaluation, stack):
            self.name = evaluation.name

        def evaluate(self, network, scale, shift, weights):
            calls.append(("evaluate", self.name))
            loss = abs(scale - 1.2) + abs(shift)
            return dict(
                objective=dict(
                    position=loss, temporal=0, gaps=0, derived=0, loss=loss, loss_without_temporal=loss
                ),
                coverage=dict(pose_frames=10, observed_pair_frames=7, hip_and_ankle_frames=6),
                phases=0,
                cycles=0,
                supported_delta_v=0,
                matched_lags=0,
            )

    monkeypatch.setattr(tuning, "Evaluation", Data)
    monkeypatch.setattr(tuning, "Clip", Clip)
    monkeypatch.setattr(tuning, "TrackedPose", lambda *a, **kw: object())
    first = tuning.tune(["training"], "holdout", model, 8)
    assert calls.index(("open", "holdout")) > max(
        i for i, c in enumerate(calls) if c == ("evaluate", "training")
    )
    calls.clear()
    resumed = tuning.tune(["training"], "holdout", model, 8)
    assert not any(c[0] == "evaluate" for c in calls)
    assert first["methods"] == resumed["methods"]
    logs = Path("out/pose-tuning")
    saved = read_json(next(logs.glob("*/trials.json")))
    a, b = saved["histories"].values()
    assert len(a) == len(b) == 8 and a[:7] == b[:7]
    tuning.tune(["training"], None, model, 1, weights=dict(temporal=3))
    assert len(list(logs.glob("*/trials.json"))) == 2
    with pytest.raises(SystemExit, match="distinct"):
        tuning.tune(["training"], "training", model, 1)
