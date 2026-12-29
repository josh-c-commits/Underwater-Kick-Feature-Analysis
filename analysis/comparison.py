"""Clean per-swim review videos. All panels use the same source frame and crop."""
from __future__ import annotations

from contextlib import ExitStack
from html import escape
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from . import annotate, export, frames
from .cache import Records, atomic_target, digest, fingerprint
from .observations import validate_pose_frames
from .tracking import fixed_box

PLAIN = "01-before-plain.mp4"
SPOT = "02-after-spotlight.mp4"
FOLLOW = "03-after-follow.mp4"
POSE = "04-after-annotated.mp4"
GAPS = "05-after-annotated-with-interpolation.mp4"
PAIR = "06-before-after.mp4"
VIEWS = (PLAIN, SPOT, FOLLOW, POSE, GAPS, PAIR)


def _page(folder, title, has_gaps):
    """Keep captions outside the pictures, including in standalone downloads."""
    note = ("Green diamonds mark interpolated hip or ankle positions." if has_gaps else
            "No gaps qualified for interpolation. The final two views are identical.")
    links = "".join(f'<li><a href="{file}">{label}</a></li>' for file, label in zip(
        VIEWS, ("Plain", "Spotlight", "Follow", "Annotated", "Annotated with interpolation")))
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)} · Before and after</title>
<style>
body{{max-width:1320px;margin:4vh auto;padding:0 3%;font:16px/1.5 system-ui;color:#123341}}
h1{{font-size:1.6rem}}div,ol{{display:flex;gap:1rem;justify-content:space-around}}
ol{{padding:0;list-style:none;flex-wrap:wrap}}video{{width:100%;display:block;margin:.5rem 0}}
a{{color:#006574;text-underline-offset:.2rem}}p{{text-align:center}}
</style><h1>{escape(title)}</h1><div><b>Before</b><b>After</b></div>
<video src="{PAIR}" controls playsinline preload="metadata"></video>
<ol>{links}</ol><p>{note}</p></html>"""
    target = folder / "comparisons.html"
    if not target.exists() or target.read_bytes() != html.encode():
        with atomic_target(target) as tmp:
            tmp.write_text(html, encoding="utf-8")


def _encode(video, boxes, poses, linear, folder, needed, rate, size):
    width, height = size
    path = export.swimmer_path(boxes, rate)
    length = export.typical_width(path)
    if not np.isfinite(length):
        length = .05 * width
    cx, cy = export.camera_track(path, rate)
    # Use the same two-body-length camera as pose-follow for all three close-ups.
    crop_w = min(max(int(2 * length), 64), width, round(height * 16 / 9))
    crop_h = round(crop_w * 9 / 16)
    view_w = export._even(min(1280, width))
    view_h = export._even(view_w * 9 / 16)
    left_w = export._even(view_h * width / height)
    full_w = export._even(min(width, 1920))
    full_h = export._even(height * full_w / width)
    scale = full_w / width
    sizes = {PLAIN: size, SPOT: (full_w, full_h), FOLLOW: (view_w, view_h),
             POSE: (view_w, view_h), GAPS: (view_w, view_h), PAIR: (left_w + view_w, view_h)}
    count = 0
    with ExitStack() as stack:
        writers = {}
        for key in needed:
            writer = export.VideoOut(str(folder / key), *sizes[key], rate, crf=17, concurrent=True)
            stack.callback(writer.close)
            writers[key] = writer
        for count, frame in frames.iter_frames(str(video)):
            i = count - 1
            if i >= len(path) or frame.shape[1::-1] != size:
                raise ValueError("Comparison frame does not match the saved track.")
            if count == 1 or count % 100 == 0 or count == len(path):
                print(f"Rendering comparisons: {count}/{len(path)}", flush=True)
            if PLAIN in writers:
                writers[PLAIN].write(frame)
            if SPOT in writers:
                row = path.iloc[i]
                small = cv2.resize(frame, sizes[SPOT], interpolation=cv2.INTER_AREA)
                centre = None if row.status == "lost" else (row.x * scale, row.y * scale)
                extent = (max(row.w, length) * scale, row.h * scale)
                writers[SPOT].write(export.spotlight(small, centre, extent, colour=None))
            if not needed.intersection((FOLLOW, POSE, GAPS, PAIR)):
                continue
            centre = cx[i], cy[i]
            box = fixed_box(*centre, crop_w, crop_h, width, height)
            view = export.follow_crop(frame, centre, (crop_w, crop_h), output_size=sizes[FOLLOW])
            if FOLLOW in writers:
                writers[FOLLOW].write(view)
            if not needed.intersection((POSE, GAPS, PAIR)):
                continue
            annotate.draw_pose_review(view, poses.iloc[i], size, box, legend=False)
            if POSE in writers:
                writers[POSE].write(view)
            annotate.draw_estimates(view, linear.iloc[i], box, labels=False)
            if GAPS in writers:
                writers[GAPS].write(view)
            if PAIR in writers:
                before = cv2.resize(frame, (left_w, view_h), interpolation=cv2.INTER_AREA)
                writers[PAIR].write(np.hstack((before, view)))
        if count != len(path):
            raise ValueError("Video ended before the last tracked frame.")


def render_comparison(video, boxes, poses, linear, out):
    """Render directly from verified workflow inputs, with no inference or scoring."""
    validate_pose_frames(poses, boxes)
    if not np.array_equal(linear.frame, boxes.frame) or linear.rts.any():
        raise ValueError("Comparison needs frame-aligned, unsmoothed review trajectories.")
    folder = Path(out) / "videos"
    folder.mkdir(parents=True, exist_ok=True)
    records = Records(folder.parent / ".cache" / "comparison.json")
    # Receipts depend on the tables actually rendered, including for a pixel-only preview.
    base = [1, fingerprint(video), fingerprint(__file__)]
    track = [base, fingerprint(export.__file__), digest(boxes.to_csv(index=False))]
    landmarks = [track, fingerprint(annotate.__file__), digest(poses.to_csv(index=False))]
    estimates = [landmarks, digest(linear.to_csv(index=False))]
    inputs = {PLAIN: base, SPOT: track, FOLLOW: track, POSE: landmarks, GAPS: estimates, PAIR: estimates}
    needed = {k for k in VIEWS if not records.current(k, inputs[k], [folder / k])}
    has_gaps = linear.hip_source.eq("linear").any() or linear.ankle_source.eq("linear").any()
    if needed:
        rate, size = frames.fps(str(video)), frames.frame_size(str(video))
        # Stage all changes before replacing any previous successful videos.
        with TemporaryDirectory(dir=folder, prefix=".pending-") as temp:
            tmp = Path(temp)
            encode = needed.copy()
            if PLAIN in needed and np.allclose(linear.time_s, np.arange(len(linear)) / rate,
                                               rtol=0, atol=1e-4):
                shutil.copyfile(video, tmp / PLAIN)
                encode.remove(PLAIN)
            if not has_gaps:
                encode.discard(GAPS)
            if encode:
                _encode(video, boxes, poses, linear, tmp, encode, rate, size)
            if GAPS in needed and not has_gaps:
                shutil.copyfile((tmp if POSE in needed else folder) / POSE, tmp / GAPS)
            for key in needed:
                if frames.frame_count(str(tmp / key)) != len(boxes):
                    raise ValueError(f"Incomplete comparison video: {key}")
            for key in needed:
                (tmp / key).replace(folder / key)
                records.done(key, inputs[key], [folder / key])
    _page(folder, Path(out).name, has_gaps)
    print(f"{'Saved' if needed else 'Reusing'} comparisons: {folder / 'comparisons.html'}")
