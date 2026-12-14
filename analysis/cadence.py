"""Window-level evidence only. No spectral result creates a measured event."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lombscargle

from .analysis import camera_path
from .cache import digest, fingerprint, read_json, write_json
from .observations import clean_track, runs

SOURCES = ("pose_relative_depth", "silhouette_centroid")
VERSION = 1


def signals(boxes, samples):
    """Observed, camera-corrected centroid from the track, never the filled path."""
    dx, dy = camera_path(boxes)
    ok = clean_track(boxes)
    if "cam_dy" in boxes:
        ok &= np.isfinite(boxes.cam_dy.to_numpy(float)) & np.isfinite(boxes.cam_dx.to_numpy(float))
    centroid = np.where(ok, boxes.centroid_y.to_numpy(float) - dy, np.nan)
    relative = np.full(len(boxes), np.nan)
    if samples is not None and "ankle_relative_raw_m" in samples:
        relative = np.where(samples.pair_observed, samples.ankle_relative_raw_m, np.nan)
    return {SOURCES[0]: relative, SOURCES[1]: centroid}, np.column_stack((dx, dy))


def spectrum(values, camera, rate, first, last, source):
    """Time is from the original frames, including time spent in every gap."""
    values = np.asarray(values, float)[first - 1 : last]
    observed = np.isfinite(values)
    i = np.flatnonzero(observed)
    t = (i + first - 1) / rate
    report = dict(
        source=source,
        first_frame=first,
        last_frame=last,
        cadence_hz=None,
        observed=len(i),
        frames=len(values),
        observed_fraction=float(observed.mean()),
        longest_gap_s=max((float((b - a) / rate) for a, b in runs(~observed)), default=0.0),
        quartile_counts=[int(group.sum()) for group in np.array_split(observed, 4)],
        status="insufficient_data",
    )
    if i.size:
        report.update(first_observed_s=float(t[0]), last_observed_s=float(t[-1]), span_s=float(np.ptp(t)))
    if len(t) < 8 or rate <= 1:
        return report
    freq = np.linspace(0.5, min(8.0, np.nextafter(rate / 2, 0)), 1500)

    def powers(v):
        residual = v - np.polyval(np.polyfit(t, v, 1), t)
        if np.linalg.norm(residual) <= 1e-10 * max(1.0, np.linalg.norm(v)):
            return np.zeros_like(freq)
        return lombscargle(t, residual, 2 * np.pi * freq, normalize=True)

    power = powers(values[observed])
    peak = int(np.argmax(power))
    hz, strength = float(freq[peak]), float(power[peak])
    if not np.isfinite(strength) or strength <= 0 or peak in (0, len(power) - 1):
        report["status"] = "flat_or_band_edge"
        return report
    # A second peak outside the main lobe, plus explicit harmonic checks.
    resolution = 1 / np.ptp(t)
    competing = power[np.abs(freq - hz) >= resolution]
    harmonics = [
        float(np.interp(f, freq, power) / strength) if freq[0] <= f <= freq[-1] else None
        for f in (hz / 2, hz * 2)
    ]
    camera_power = 0.0
    if camera is not None:
        for axis in camera[first - 1 : last][observed].T:
            camera_power = max(camera_power, float(powers(axis)[peak]))
    report.update(
        candidate_hz=hz,
        peak_power=strength,
        supported_cycles=hz * float(np.ptp(t)),
        rival_ratio=float(competing.max() / strength) if competing.size else 1.0,
        half_ratio=harmonics[0],
        double_ratio=harmonics[1],
        camera_power=camera_power,
        status="unvalidated",
    )
    return report


def passes(r, policy):
    return (
        "candidate_hz" in r
        and r["observed"] >= policy["min_samples"]
        and r["observed_fraction"] >= policy["min_fraction"]
        and min(r["quartile_counts"]) >= policy["min_per_quartile"]
        and r["longest_gap_s"] <= policy["max_gap_s"]
        and r["supported_cycles"] >= policy["min_cycles"]
        and r["peak_power"] >= policy["min_power"]
        and max(r["rival_ratio"], r["half_ratio"] or 0.0, r["double_ratio"] or 0.0) <= policy["max_rival"]
        and r["camera_power"] <= policy["max_camera_power"]
    )


def supported(evidence, source):
    """Require independent manual counts and reject half/double-rate aliases."""
    if not evidence or evidence.get("version") != VERSION:
        return False
    policy = evidence["policy"]
    checked = [r for r in evidence["checks"] if r["source"] == source and passes(r, policy)]
    if not checked or len({r["video_sha256"] for r in checked}) < policy["min_clips"]:
        return False
    for r in checked:
        expected = r["counted_hz"]
        err = abs(r["candidate_hz"] - expected)
        if err > policy["max_error_hz"] or any(
            abs(r["candidate_hz"] - expected * k) <= err for k in (0.5, 2)
        ):
            return False
    return True


def cadence_windows(boxes, samples, rate, eligible, evidence=None):
    values, camera = signals(boxes, samples)
    windows = []
    for a, b in runs(eligible):
        for source in SOURCES:
            r = spectrum(values[source], camera, rate, int(a + 1), int(b), source)
            if supported(evidence, source):
                if passes(r, evidence["policy"]):
                    r.update(status="accepted", cadence_hz=r["candidate_hz"])
                elif "candidate_hz" in r:
                    r["status"] = "weak_or_ambiguous"
            windows.append(r)
            if r["cadence_hz"] is not None:
                break
    return windows


def cadence_report(boxes, samples, rate, eligible, evidence):
    windows = cadence_windows(boxes, samples, rate, eligible, evidence)
    outages = []
    if samples is not None:
        missing = eligible & ~samples.pair_observed.to_numpy(bool)
        values, camera = signals(boxes, samples)
        for a, b in runs(missing):
            if b - a < 8 or (missing == eligible).all():
                continue
            source = SOURCES[1]
            r = spectrum(values[source], camera, rate, int(a + 1), int(b), source)
            if supported(evidence, source) and passes(r, evidence["policy"]):
                r.update(status="accepted", cadence_hz=r["candidate_hz"])
            outages.append(r)
    return dict(
        interval=windows,
        outages=outages,
        evidence=digest(evidence) if evidence else None,
        conditions=evidence["conditions"] if evidence else None,
    )


def validate_cadence(path):
    """Build a portable evidence file from manually counted, like-for-like windows."""
    spec = read_json(Path(path))
    policy = spec["policy"]
    for key in (
        "min_samples",
        "min_fraction",
        "min_per_quartile",
        "max_gap_s",
        "min_cycles",
        "min_power",
        "max_rival",
        "max_camera_power",
        "min_clips",
        "max_error_hz",
    ):
        if key not in policy or not np.isfinite(policy[key]) or policy[key] < 0:
            raise ValueError(f"Supply a finite nonnegative {key}.")
    if (
        not spec["conditions"]
        or not spec["windows"]
        or policy["min_clips"] < 1
        or policy["min_power"] <= 0
        or policy["min_cycles"] <= 0
        or policy["max_rival"] >= 1
        or policy["max_camera_power"] >= 1
    ):
        raise ValueError("Specify comparable conditions, manual counts and meaningful spectral checks.")
    evidence = dict(version=VERSION, policy=policy, conditions=spec["conditions"], checks=[])
    for window in spec["windows"]:
        name = Path(window["clip"]).stem
        out = Path("out") / name
        video = Path("data/normalized") / (name + ".mp4")
        summary = read_json(out / "summary.json")
        record = read_json(out / "run.json")
        files = ["kinematics.csv", "kick_phases.csv", "kicks.csv", "summary.json"]
        if (
            fingerprint(video) != window["video_sha256"]
            or record["analyze"]["outputs"] != [fingerprint(out / f) for f in files]
            or record["track"]["outputs"][0] != fingerprint(out / "boxes.csv")
            or read_json(Path("data/events") / (name + ".json"))["video_sha256"] != fingerprint(video)
        ):
            raise ValueError("Verify the counted video, track and measurement receipts.")
        samples = pd.read_csv(out / "kinematics.csv")
        boxes = pd.read_csv(out / "boxes.csv")
        a, b, cycles = window["first_frame"], window["last_frame"], window["cycles"]
        if not (
            1 <= a < b <= len(boxes)
            and np.isfinite(cycles)
            and cycles >= 0
            and samples.eligible.iloc[a - 1 : b].all()
        ):
            raise ValueError("Count cycles over an eligible interval between known boundaries.")
        traces, camera = signals(boxes, samples)
        for source in SOURCES:
            r = spectrum(traces[source], camera, summary["fps"], a, b, source)
            r.update(
                video_sha256=fingerprint(video),
                clip=name,
                cycles=cycles,
                measurement_sha256=fingerprint(out / "kinematics.csv"),
                counted_hz=cycles * summary["fps"] / (b - a),
            )
            if "candidate_hz" in r:
                r["error_hz"] = r["candidate_hz"] - r["counted_hz"]
            evidence["checks"].append(r)
    evidence["approved_sources"] = [s for s in SOURCES if supported(evidence, s)]
    target = Path("out/validation") / ("cadence-" + digest(evidence)[:16] + ".json")
    write_json(target, evidence)
    print(f"Saved {target}. Passed checks: {evidence['approved_sources']}")
    return evidence
