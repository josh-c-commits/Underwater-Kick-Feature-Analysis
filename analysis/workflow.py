"""Run a single swim from the project root. Human inputs live outside out/."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from . import frames, normalize, tracking
from .analysis import kinematics, summarize
from .association import Keyframe, keyframes_path, load_keyframes, merge_keyframes, save_keyframes
from .cache import Records, atomic_target, digest, fingerprint, read_json, write_json
from .calibration import Calibration, calibration_path
from .kicks import CYCLE_COLUMNS, PHASE_COLUMNS, measure_kicks, runs, validate_pose_frames
from .landmarks import POSE_BACKENDS


def clip_paths(name):
    """Prefer the project's normalized clip. An explicit raw path cannot take
    over another recording's output just because its basename matches."""
    arg = Path(name).expanduser()
    video = Path("data/normalized") / (arg.stem + ".mp4")
    if arg.exists() and not arg.is_file():
        raise SystemExit(f"Expected a video file: {arg}")
    if arg.is_file() and arg.absolute() != video.absolute():
        raw = arg
    elif not arg.is_file() and (arg.parent != Path(".") or arg.is_absolute()):
        raise SystemExit(f"No video at {arg}")
    else:
        raw_dir = Path("data/raw")
        matches = sorted(p for p in raw_dir.glob("*") if p.is_file() and p.stem == arg.stem
                         and p.suffix.lower() in {".mp4", ".mov", ".avi", ".m4v"})
        exact = [p for p in matches if p.name == arg.name]
        if len(matches) > 1 and not exact:
            raise SystemExit(f"Several raw clips match {arg.stem}: {matches}. Give the exact path.")
        raw = next(iter(exact or matches), None)
    if (video.is_file() and not Path(normalize.info_path(str(video))).is_file()
            and (not arg.is_file() or arg.absolute() == video.absolute())):
        # Use a legacy normalized recording as supplied. Its basename alone
        # cannot establish which raw file made it.
        raw = None
    if not video.is_file() and raw is None:
        raise SystemExit(f"No raw or normalized clip named {name}.")
    return raw, video, Path("out") / arg.stem


def prepare_video(raw, video, settings, redo):
    from .cli import pick_level_line

    info = normalize.read_clip_info(str(video)) if video.is_file() else None
    if video.is_file() and raw is not None:
        if info and info.source_sha256:
            if fingerprint(raw) != info.source_sha256:
                raise SystemExit("The raw file differs from the source of this normalized video. "
                                 "Use a new clip name or explicitly normalize and verify the saved clicks.")
        elif info and info.source and Path(info.source).is_file():
            if Path(info.source).resolve() != raw.resolve() and fingerprint(info.source) != fingerprint(raw):
                raise SystemExit("Different recordings share this clip name. Use a distinct name.")
            if raw.stat().st_mtime_ns > video.stat().st_mtime_ns:
                raise SystemExit("The raw source is newer than this legacy normalized video. "
                                 "Verify the source and re-run normalize-video explicitly.")
        elif info is None or raw.parent.absolute() != Path("data/raw").absolute():
            raise SystemExit("A normalized video with this name already exists; cannot verify its source.")
    if video.is_file() and not redo:
        return info
    if raw is None or raw.resolve() == video.resolve():
        raise SystemExit("Rebuilding normalization needs the original raw recording.")
    # A deterministic rebuild retains the existing rotation, size and masking.
    level = info.level_line if info else pick_level_line(str(raw))
    rotation = info.rotation_deg if info and not level else None
    ignore = (float(info.ignore_above or 0)/info.height if info else settings.get("ignore_top"))
    with atomic_target(video) as tmp:
        info = normalize.normalize_video(str(raw), str(tmp), level_line=level, rotate=rotation,
                                         width=info.width if info else None, ignore_top=ignore,
                                         tone_map=bool(info.tone_mapped) if info else True)
    info.save(normalize.info_path(str(video)))
    return info


def metric_calibration(video, settings, existing, top):
    from .cli import _pick_surface, _run_calibrate, build_parser
    from .lens import lens_for_video

    path = Path(calibration_path(str(video)))
    size = frames.frame_size(str(video))
    if existing and (existing.frame_size != size or
                     (existing.video and Path(existing.video.replace("\\", "/")).stem != video.stem)):
        raise SystemExit("Saved calibration belongs to a different clip or frame size. "
                         "Calibrate this normalized video explicitly.")
    focal = settings.get("lens_focal_px")
    if focal is not None and not (np.isfinite(focal) and focal > 0):
        raise SystemExit("lens_focal_px must be a measured positive focal length at this video width.")
    lens = existing.lens if existing else None
    if lens is None and not focal and lens_for_video(str(video)) is None:
        raise SystemExit("Metric depth needs a measured lens model as well as surface-rope clicks. "
                         "Set lens_focal_px for this camera in the settings, or calibrate with "
                         "--lens-focal and --surface. No pixel-only swim report was written.")
    if existing and existing.lines and lens:
        if len(existing.surface) < 2:
            reference, _ = tracking.calibration_reference(
                str(video), existing.frames, existing.reference == "stabilized",
                existing.max_samples, ignore_above=top, cache_dir=tracking.project_reference_cache(video))
            existing.surface = _pick_surface(reference)
            existing.save(str(path))
        cal = existing
    else:
        marks = settings.get("marks_m")
        if not marks or len(marks) < 2 or not all(np.isfinite(marks)):
            raise SystemExit("Set marks_m to the measured distances of your pool marks in the settings.")
        argv = ["calibrate", str(video), str(path), "--line", "lane", "--marks", *map(str, marks),
                "--surface", "--max-samples", str(settings.get("max_samples", 120))]
        if settings.get("stabilize", True):
            argv.append("--stabilize")
        if focal:
            argv += ["--lens-focal", str(focal)]
        if existing:
            # Don't replace a hand-built, multi-line calibration with new defaults.
            raise SystemExit(f"Existing calibration at {path} needs a metric ruler and lens. "
                             "Reopen it with calibrate --edit --surface and the original line settings.")
        _run_calibrate(build_parser().parse_args(argv))
        cal = Calibration.load(str(path))
    if (not cal.lens or len({x for x, y in cal.surface}) < 2
            or not cal.lines or not all(np.isfinite(cal.world_range()))
            or cal.world_range()[0] == cal.world_range()[1]
            or not np.isfinite(cal.depth([size[0]/2], [size[1]/2])).all()):
        raise SystemExit("A usable metric ruler and distinct surface-rope points are mandatory. "
                         "Check the calibration before measuring this swim.")
    return cal


def collect_swim_inputs(video, video_hash, args, want_pose):
    from .pointpicker import pick_swim

    key_file = Path(keyframes_path(str(video)))
    event_file = Path("data/events") / (video.stem + ".json")
    saved = read_json(event_file) if event_file.exists() else {}
    if saved.get("video_sha256", video_hash) != video_hash and not args.accept_verified_clicks:
        raise SystemExit("Saved wall/interval frames refer to a different video; verify them first.")
    keys = load_keyframes(str(key_file))
    count = frames.frame_count(str(video))
    width, height = frames.frame_size(str(video))
    if any(not 1 <= k.frame <= count or (not k.absent and
           not (0 <= k.x < width and 0 <= k.y < height)) for k in keys):
        raise SystemExit(f"Saved keyframes in {key_file} are outside this clip; verify them first.")
    departure = saved.get("departure")
    if args.push_off_frame is not None:
        departure = {"push_off_frame": args.push_off_frame}
    elif args.already_swimming:
        departure = {"already_swimming": True}
    if departure and departure != {"already_swimming": True}:
        wall = departure.get("push_off_frame")
        if not isinstance(wall, int) or not 1 <= wall <= count:
            raise SystemExit(f"Push-off frame must be between 1 and {count}.")
    start = args.start_frame if args.start_frame is not None else saved.get("start_frame", 1)
    end = args.end_frame if args.end_frame is not None else saved.get("end_frame", count)
    if not 1 <= start <= end <= count:
        raise SystemExit(f"The measurement interval must be within frames 1 to {count}.")
    need_seed = not any(not k.absent for k in keys)
    need_wall = departure is None and (want_pose or need_seed)
    if need_seed or need_wall:
        picked = pick_swim(str(video), step=args.step_seconds, need_seed=need_seed,
                           need_departure=need_wall)
        if picked is None:
            raise SystemExit("Swim setup cancelled. No seed or push-off mark was changed.")
        if need_seed:
            keys = merge_keyframes(keys, [Keyframe(*picked["seed"])])
            save_keyframes(str(key_file), keys, video=str(video))
        if need_wall:
            departure = picked["departure"]
    events = dict(departure=departure, start_frame=start, end_frame=end, video_sha256=video_hash)
    override = args.guard_seconds if args.guard_seconds is not None else saved.get("guard_s")
    if override is not None:
        events["guard_s"] = override
    if events != saved and (departure or start != 1 or end != count or saved or override is not None):
        write_json(event_file, events)
    return keys, events


def pose_worker(video, boxes, model, target, backend="mediapipe"):
    # Certain macOS builds abort inside native code, even with the CPU delegate.
    # Isolate that one call; a crash must not kill the run or publish a partial CSV.
    subprocess.run([sys.executable, "-m", "analysis", "extract", str(video), str(target),
                    "--boxes", str(boxes), "--model", str(model), "--pose-backend", backend,
                    "--cpu", "--no-normalize"],
                   check=True, stdout=subprocess.DEVNULL)


def pose_input(video, boxes_path, boxes, out, model, imported, redo, backend="mediapipe"):
    path, receipt = out / "poses.csv", out / "poses.json"
    base = {"version": 1, "video_sha256": fingerprint(video), "boxes_sha256": fingerprint(boxes_path)}
    previous = read_json(receipt) if receipt.exists() else {}
    if imported:
        csv = Path(imported)
        other = csv.with_suffix(".json")
        origin = {}
        if other.is_file():
            origin = read_json(other)
            if (origin.get("video_sha256") != base["video_sha256"]
                    or origin.get("boxes_sha256") not in (None, base["boxes_sha256"])
                    or origin.get("csv_sha256") != fingerprint(csv)):
                raise SystemExit("The imported pose receipt does not match this video, track, or CSV.")
        table = pd.read_csv(csv)
        validate_pose_frames(table, boxes)
        if not path.is_file() or fingerprint(csv) != fingerprint(path):
            with atomic_target(path) as tmp:
                shutil.copyfile(csv, tmp)
        record = dict(base, csv_sha256=fingerprint(path), source="import")
        for key in ("model_sha256", "backend", "backend_version", "extraction_options"):
            if key in origin:
                record[key] = origin[key]
        if record != previous:
            write_json(receipt, record)
        return table, "available"
    model_hash = fingerprint(model) if model else None
    previous_matches = (path.is_file() and all(previous.get(k) == v for k, v in base.items())
                        and previous.get("csv_sha256") == fingerprint(path))
    # Version 1 receipts without a backend predate direct landmark inference.
    same_recipe = (previous.get("backend", "mediapipe") == backend
                   and previous.get("backend_version", 1) == POSE_BACKENDS[backend]
                   and previous.get("model_sha256") == model_hash
                   and not previous.get("extraction_options"))
    if not redo and previous_matches and (model is None or same_recipe):
        print(f"Reusing pose landmarks from {path}.")
        return pd.read_csv(path), "available"
    if model is None:
        return None, "deferred"
    try:
        with atomic_target(path) as tmp:
            print(f"Extracting pose landmarks with {backend}...", flush=True)
            pose_worker(video, boxes_path, model, tmp, backend)
            table = pd.read_csv(tmp)
            validate_pose_frames(table, boxes)
    except subprocess.CalledProcessError:
        if previous_matches and same_recipe:
            return pd.read_csv(path), "extraction_failed_previous_retained"
        if previous_matches:
            raise SystemExit(f"Extraction with {backend} failed. The previous pose and measurements "
                             "are still available with their original settings.") from None
        return None, "extraction_failed"
    write_json(receipt, dict(base, csv_sha256=fingerprint(path), model_sha256=model_hash,
                             source=backend, backend=backend, backend_version=POSE_BACKENDS[backend]))
    return table, "available"


def tracking_quality(boxes, kin):
    found = boxes.found.to_numpy(bool)
    merged = boxes.merged.fillna(False).to_numpy(bool)
    gaps = list(runs(~found | merged))
    return dict(frames=len(boxes), tracked_pct=100*float(found.mean()),
                filled_pct=100*float(kin.filled.mean()), merged_pct=100*float(merged.mean()),
                conflict_frames=int(boxes.conflict.sum()),
                longest_lost_or_merged_frames=int(max((b-a for a, b in gaps), default=0)))


def write_measurements(out, boxes, poses, status, cal, fps, events, guard, excursion):
    kin = kinematics(boxes, fps, cal)
    if not np.isfinite(kin["depth_m"]).any() or not np.isfinite(kin["world_x_m"]).any():
        raise SystemExit("No usable calibrated swimmer positions. Check the seed and track before measuring.")
    start, end = events["start_frame"], events["end_frame"]
    baseline = summarize(kin[kin.frame.between(start, end)], fps, include_rhythm=False)
    summary = dict(clip=out.name, fps=fps, units={"distance": "m", "depth": "m", "speed": "m/s"},
                   pose_status=status, departure=events["departure"], analysis_frames=[start, end],
                   tracking_quality=tracking_quality(boxes, kin), silhouette_baseline=baseline,
                   pose_measurements=None)
    phases, cycles = pd.DataFrame(columns=PHASE_COLUMNS), pd.DataFrame(columns=CYCLE_COLUMNS)
    if poses is not None:
        samples, phases, cycles, report = measure_kicks(
            poses, boxes, cal, fps, events["departure"], guard_s=guard, prominence_m=excursion,
            start_frame=start, end_frame=end)
        kin = kin.merge(samples, on="frame", validate="one_to_one")
        summary["pose_measurements"] = report
        if not status.startswith("extraction_failed"):
            summary["pose_status"] = ("measured" if len(phases) else "no_complete_observed_phases"
                                      if report["hip_and_ankle_frames"] else "no_usable_pose")
    for event_table in (phases, cycles):
        event_table.insert(0, "clip", out.name)
    for table, name in [(kin, "kinematics.csv"), (phases, "kick_phases.csv"), (cycles, "kicks.csv")]:
        with atomic_target(out / name) as tmp:
            table.to_csv(tmp, index=False)
    summary["silhouette_baseline"] = {k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                                      for k, v in baseline.items()}
    write_json(out / "summary.json", summary)


def render_requested(names, video, boxes, cal, out, records, poses, top):
    for name in dict.fromkeys(names):
        needs_pose = name in ("pose", "pose-follow")
        if needs_pose and poses is None:
            raise SystemExit(f"Pose is deferred: --render {name} needs a completed pose CSV. "
                             "Metric tracking and the summary are saved.")
        target = out / {"calibration": "calibration.png", "pose": "annotated.mp4"}.get(name, name+".mp4")
        render_version = 2 if name in ("spotlight", "follow") else 1
        inputs = [render_version, fingerprint(video)]
        if needs_pose:
            inputs.append(fingerprint(out/"poses.csv"))
        else:
            inputs.extend([cal.to_dict(), top])
        if name not in ("calibration", "pose"):
            inputs.append(fingerprint(out/"boxes.csv"))
        if records.current("render_"+name, inputs, [target]):
            print(f"Reusing {target}")
            continue
        with atomic_target(target) as tmp:
            if name == "calibration":
                from .overlay import draw_calibration_still
                ref, _ = tracking.calibration_reference(
                    str(video), cal.frames, cal.reference == "stabilized", cal.max_samples,
                    ignore_above=top, cache_dir=tracking.project_reference_cache(video))
                draw_calibration_still(ref, cal, str(tmp))
            elif name == "overlay":
                from .overlay import draw_overlay
                draw_overlay(str(video), str(tmp), boxes=boxes, calibration=cal)
            elif name == "pose":
                from .annotate import annotate
                annotate(str(video), str(out/"poses.csv"), str(tmp))
            else:
                from .export import export_video
                if name == "pose-follow":
                    export_video(str(video), boxes, str(tmp), mode="follow", zoom=2.0, poses=poses)
                else:
                    export_video(str(video), boxes, str(tmp), mode=name, calibration=cal)
        records.done("render_"+name, inputs, [target])
        print(f"Saved {target}")


def run(args):
    settings_path = Path(args.settings)
    if not settings_path.exists() and args.settings != "workflow.json":
        raise SystemExit(f"Settings file missing: {settings_path}")
    settings = read_json(settings_path) if settings_path.exists() else {}
    raw, video, out = clip_paths(args.clip)
    model = args.model or os.getenv("KICK_POSE_MODEL")
    if not model and settings.get("model"):
        model = settings_path.parent / settings["model"]
    if args.poses or args.defer_pose:
        model = None
    backend = args.pose_backend or settings.get("pose_backend", "mediapipe")
    if backend not in POSE_BACKENDS:
        raise SystemExit("Set pose_backend to mediapipe or tracked in the settings file.")
    if args.pose_backend and not model:
        raise SystemExit("--pose-backend selects an inference method. Supply --model or configure "
                         "KICK_POSE_MODEL. To reuse a saved pose, omit --pose-backend.")
    for path in (model, args.poses):
        if path and not Path(path).is_file():
            raise SystemExit(f"File not found: {path}")
    if "pose" in args.redo and not (model or args.poses):
        raise SystemExit("--redo pose requires --model, a configured model, or --poses.")
    guard = args.guard_seconds if args.guard_seconds is not None else settings.get("push_off_guard_s", 0.15)
    excursion = settings.get("min_excursion_m", 0.04)
    if not (np.isfinite(guard) and guard >= 0 and np.isfinite(excursion) and excursion > 0
            and np.isfinite(args.step_seconds) and args.step_seconds > 0):
        raise SystemExit("Invalid guard, minimum excursion, or picker step.")
    info = prepare_video(raw, video, settings, "normalize" in args.redo)
    video_hash = fingerprint(video)
    records = Records(out / "run.json")
    top = info.ignore_above if info else None
    geometry = digest([video_hash, top])
    if (records.data.get("geometry", geometry) != geometry and not args.accept_verified_clicks):
        raise SystemExit("Video or reference geometry changed. Verify the saved keyframes, "
                         "calibration and wall frames, then pass --accept-verified-clicks. "
                         "Your clicks have been preserved.")
    cal_file = Path(calibration_path(str(video)))
    existing = Calibration.load(str(cal_file)) if cal_file.exists() else None
    # Validate/collect geometry and wall marks during intake. No UI after this point.
    cal = metric_calibration(video, settings, existing, top)
    keys, events = collect_swim_inputs(video, video_hash, args,
                                       bool(model or args.poses or (out / "poses.json").exists()))
    guard = events.get("guard_s", guard)
    boxes_path = out / "boxes.csv"
    detect_files = [Path(tracking.candidates_path(str(boxes_path))), out / ".cache/boxes_camera.npy",
                    out / ".cache/boxes_detection.json"]
    key_file = Path(keyframes_path(str(video)))
    track_key = [1, geometry, cal.max_samples, cal.reference, fingerprint(key_file)]
    if ({"detect", "track"}.intersection(args.redo)
            or not records.current("track", track_key, [boxes_path, *detect_files])):
        candidates = tracking.cached_candidates(
            str(video), boxes_path, stabilize=cal.reference == "stabilized", max_samples=cal.max_samples,
            ignore_above=top, force="detect" in args.redo)
        boxes = tracking.detect_boxes(str(video), keyframes=keys, candidates=candidates)
        with atomic_target(boxes_path) as tmp:
            boxes.to_csv(tmp, index=False)
        records.data["geometry"] = geometry
        records.done("track", track_key, [boxes_path, *detect_files])
    else:
        boxes = pd.read_csv(boxes_path, float_precision="round_trip")
        print("Reusing tracking.")
    poses, status = pose_input(video, boxes_path, boxes, out, model, args.poses, "pose" in args.redo,
                               backend=backend)
    outputs = [out / n for n in ("kinematics.csv", "kick_phases.csv", "kicks.csv", "summary.json")]
    inputs = [1, video_hash, fingerprint(boxes_path), fingerprint(cal_file), events, guard, excursion,
              status, fingerprint(out / "poses.csv") if poses is not None else None]
    if "analyze" in args.redo or not records.current("analyze", inputs, outputs):
        write_measurements(out, boxes, poses, status, cal, frames.fps(str(video)), events, guard, excursion)
        records.done("analyze", inputs, outputs)
    summary = read_json(out / "summary.json")
    print(f"Metric measurements: {out / 'kinematics.csv'}; summary: {out / 'summary.json'}")
    q = summary["tracking_quality"]
    print(f"Tracking: {q['tracked_pct']:.0f}% found, {q['filled_pct']:.0f}% filled, "
          f"{q['merged_pct']:.0f}% merged; longest loss/merge {q['longest_lost_or_merged_frames']} frames.")
    if status.startswith("extraction_failed"):
        if backend == "tracked":
            raise SystemExit("Tracked pose extraction failed. Metric tracking is saved. "
                             "Check the model and LiteRT error above before retrying.")
        raise SystemExit("MediaPipe exited without completing. Metric tracking is saved; "
                         "resume on the PC with --model, or import its CSV with --poses.")
    if poses is None:
        print("Pose deferred. No individual kicks measured; resume with --model or --poses.")
    else:
        m = summary["pose_measurements"]
        print(f"Usable {m['side']} hip and ankle in {m['hip_and_ankle_frames']}/{m['interval_frames']} "
              f"measurement frames. Landmarks saved in {out / 'poses.csv'}.")
        print(f"Observed {m['upkicks']} upkicks, {m['downkicks']} downkicks, "
              f"{m['complete_cycles']} paired cycles. See {out / 'kick_phases.csv'}.")
    render_requested(args.render, video, boxes, cal, out, records, poses, top)
