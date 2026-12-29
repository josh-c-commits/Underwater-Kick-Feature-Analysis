"""Project scored paths back through each recording's calibration for silent crop reviews."""
from __future__ import annotations

from contextlib import ExitStack

import cv2
import numpy as np
import pandas as pd

from . import experiment_review, frames
from .analysis import camera_path
from .cache import Records, atomic_target, fingerprint, write_json
from .experiment_review import DARK, GOOD, HEADER, HEIGHT, MUTED, WHITE, WIDTH, Review, text
from .export import VideoOut
from .motion_bank import colour
from .observations import joint


def project_metric(cal, x, depth):
    """Invert the mean of the lane rulers, then depth and the flat-port model."""
    rulers = cal.swimmer_rulers()
    u = np.full(len(x), cal.lens.cx, float)
    for _ in range(6):
        slope = np.mean([r.slope(u) for r in rulers], axis=0)
        u += (x - np.mean([r(u) for r in rulers], axis=0))/slope
    scale = abs(np.mean([r.slope(u) for r in rulers], axis=0))
    _, sy = cal.ideal(*np.array(cal.surface, dtype=float).T)
    offset = 0.
    if cal.rope_offset and not cal.under_rope:
        dist = cal.swimmer_distance()
        offset = cal.camera_depth*(dist/(dist-cal.rope_offset)-1)
    v = np.mean(sy)+(depth+offset)/scale
    return np.column_stack(cal._from_ideal(u, v))


def prepare(data, raw, pair, positions, title):
    neutral = pd.DataFrame(dict(frame=raw["frame"], hip_source="unsupported", ankle_source="unsupported"))
    review = Review(data, raw, data.turn, pair, title, trajectory=neutral)
    names = list(positions.landmark.unique())
    review.labels = {k.replace(data.side+"_", ""): np.column_stack(joint(data.labels, k)[:2])*data.size
                     for k in names}
    camera = np.column_stack(camera_path(data.boxes))
    xy, inferred = [], []
    for k in names:
        rows = positions.loc[positions.landmark == k]
        if not np.array_equal(rows.frame, raw["frame"]):
            raise ValueError("Review positions have a different frame order")
        pixel = project_metric(data.cal, rows.x_m.to_numpy(), rows.depth_m.to_numpy())
        xy.append(pixel + camera)
        inferred.append(rows.source.eq("reconstructed").to_numpy())
    return review, np.stack(xy, axis=1), np.stack(inferred, axis=1)


def draw(state, i, frame, matrix):
    review, xy, gap = state
    x, y, w, h = review.raw["crop"][i]
    if w and matrix is not None:
        # Limit the transform to displayed pixels. The same matrix was used for every crop pixel.
        patch = frame[y:y+h, x:x+w]
        original = patch.copy()
        cv2.transform(original, matrix, dst=patch)
        try:
            canvas = review.draw(i, frame)
        finally:
            patch[:] = original
    else:
        canvas = review.draw(i, frame)
    image = canvas[HEADER:HEADER+WIDTH]
    if w:
        for point, fill in zip((xy[i]-(x, y))*WIDTH/w, gap[i]):
            if not ((point >= 0) & (point < WIDTH)).all():
                continue
            marker = cv2.MARKER_DIAMOND if fill else cv2.MARKER_CROSS
            for c, thick in ((DARK, 4), (GOOD, 2)):
                cv2.drawMarker(image, tuple(point.astype(int)), c, marker, 14, thick, cv2.LINE_AA)
    canvas[-64:] = DARK
    text(canvas, "Dots = raw pose     Grey = filtered     White rings = hand labels", 14, HEIGHT-40, .5)
    text(canvas, "Green + scored fit     Diamond = gap estimate", 14, HEIGHT-14, .46, GOOD)
    p, v = review.thresholds
    text(canvas, f"Presence {p:.2f}    Visibility {v:.2f}", 421, HEIGHT-14, .45, MUTED)
    return canvas


def render(study, name, folder, arms, reviews):
    records = Records(folder/"reviews.json")
    tasks = {}
    for label, (data, raw, pair, position) in reviews.items():
        p = arms[label]["point"]
        matrix = colour(*p[4:6]) if len(p) >= 6 else None
        output = folder/label/"review.mp4"
        key = [arms[label], fingerprint(folder/label/"positions.csv"), data.source,
               fingerprint(__file__), fingerprint(experiment_review.__file__)]
        if records.current(label, key, [output]):
            continue
        title = ("HELD OUT" if name not in study.training else "DEVELOPMENT")+"   /   "+label.upper()
        state = prepare(data, raw, pair, position, title)
        tasks[label] = state, matrix, output, key
    if not tasks:
        return
    with ExitStack() as files, ExitStack() as videos:
        writers = {}
        for label, (_, _, output, _) in tasks.items():
            writer = VideoOut(str(files.enter_context(atomic_target(output))), WIDTH, HEIGHT, data.rate)
            videos.callback(writer.close)
            writers[label] = writer
        count = 0
        for count, image in frames.iter_frames(data.video):
            for label, (state, matrix, _, _) in tasks.items():
                writers[label].write(draw(state, count-1, image, matrix))
        if count != len(data.boxes):
            raise ValueError("Incomplete video review")
    for label, (_, _, output, key) in tasks.items():
        records.done(label, key, [output])
    write_json(folder/"videos.json", {k: str(folder/k/"review.mp4") for k in reviews})
