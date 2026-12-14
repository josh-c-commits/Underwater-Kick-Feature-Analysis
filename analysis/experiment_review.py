"""Frame-aligned, silent reviews of the actual unrotated network crops."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from . import frames
from .annotate import SIDE_COLOURS, ESTIMATE_COLOUR, draw_estimates
from .cache import Records, atomic_target, fingerprint, write_json
from .export import VideoOut
from .landmarks import LANDMARK_NAMES, POSE_CONNECTIONS
from .observations import clean_track, joint
from .pose_cache import project, threshold
from .joint_trajectories import trajectories

WIDTH, HEADER, FOOTER = 720, 72, 64
HEIGHT = WIDTH + HEADER + FOOTER
DARK, WHITE, MUTED = (30, 23, 15), (250, 249, 244), (195, 184, 166)
ALERT, GOOD = (87, 140, 255), (170, 225, 102)


def text(canvas, message, x, y, scale=0.52, colour=WHITE, weight=1):
    cv2.putText(canvas, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, weight, cv2.LINE_AA)


def skeleton(view, xy, accepted, labels):
    """Use hollow grey points for rejected raw output. Never draw an inferred pose."""
    points = {}
    for i, (x, y) in enumerate(xy):
        if not (0 <= x < WIDTH and 0 <= y < WIDTH):
            continue
        points[i] = (int(x), int(y))
    colours = [SIDE_COLOURS.get(name.split("_")[0], WHITE) for name in LANDMARK_NAMES]
    for a, b in POSE_CONNECTIONS:
        if a not in points or b not in points:
            continue
        if accepted[a] and accepted[b]:
            colour = colours[a] if colours[a] == colours[b] else WHITE
            cv2.line(view, points[a], points[b], DARK, 4, cv2.LINE_AA)
            cv2.line(view, points[a], points[b], colour, 2, cv2.LINE_AA)
        else:
            cv2.line(view, points[a], points[b], MUTED, 1, cv2.LINE_AA)
    for i, point in points.items():
        radius = 2 if 1 <= i <= 10 or 17 <= i <= 22 else 4
        if accepted[i]:
            cv2.circle(view, point, radius + 1, DARK, -1, cv2.LINE_AA)
            cv2.circle(view, point, radius, colours[i], -1, cv2.LINE_AA)
        else:
            cv2.circle(view, point, radius, MUTED, 1, cv2.LINE_AA)
    outside = []
    for name, (x, y) in labels.items():
        if not np.isfinite([x, y]).all():
            continue
        if 0 <= x < WIDTH and 0 <= y < WIDTH:
            point = (int(x), int(y))
            cv2.circle(view, point, 9, DARK, 4, cv2.LINE_AA)
            cv2.circle(view, point, 9, WHITE, 2, cv2.LINE_AA)
        else:
            outside.append(name)
            border = np.clip([x, y], 3, WIDTH - 4)
            origin = np.clip([x, y], 26, WIDTH - 27)
            cv2.arrowedLine(view, tuple(origin.astype(int)), tuple(border.astype(int)),
                            ALERT, 3, cv2.LINE_AA, tipLength=0.4)
    return outside


class Review:
    def __init__(self, data, raw, turn, thresholds, title, guide=None, *, trajectory=None):
        self.data, self.raw, self.title = data, raw, title
        self.guide = guide
        self.clean = clean_track(data.boxes)
        self.thresholds = thresholds
        if not np.array_equal(raw["frame"], data.boxes.frame.to_numpy()):
            raise ValueError("Review requires one cached crop per source frame, in order.")
        poses = project(raw, turn, data.size)
        if trajectory is None:
            table = threshold(poses, raw["presence"], thresholds[0])
            trajectory = trajectories(table, data.boxes, data.size, raw["time_s"],
                                      eligible=data.eligible, side=data.side, visibility=thresholds[1])
        if not np.array_equal(trajectory.frame, raw["frame"]):
            raise ValueError("Trajectory overlays must match the source frames.")
        self.trajectory = trajectory
        values = np.stack([np.column_stack(joint(poses, name)) for name in LANDMARK_NAMES], axis=1)
        self.xy = values[:, :, :2] * data.size
        self.accepted = ((raw["presence"] >= thresholds[0])[:, None]
                         & (values[:, :, 2] >= thresholds[1]))
        names = ["nose"] + [data.side + "_" + k for k in ("hip", "knee", "ankle", "foot_index", "wrist")]
        self.labels = {name.replace(data.side + "_", "").replace("foot_index", "toe"):
                       np.column_stack(joint(data.labels, name)[:2]) * data.size for name in names
                       if data.labels is not None}

    def draw(self, i, frame):
        canvas = np.full((HEIGHT, WIDTH, 3), DARK, dtype=np.uint8)
        view = canvas[HEADER:HEADER + WIDTH]
        x, y, w, h = map(int, self.raw["crop"][i])
        score = self.raw["presence"][i]
        p, v = self.thresholds
        status, colour = "TRACK OK", GOOD
        if not self.data.eligible[i]:
            status, colour = "OUTSIDE INTERVAL", MUTED
        elif not self.clean[i]:
            status, colour = "TRACK EXCLUDED", ALERT
        elif not np.isfinite(score) or score < p:
            status, colour = "POSE REJECTED", ALERT
        if w and h:
            patch = frame[y:y + h, x:x + w]
            if w != h or min(x, y) < 0 or patch.shape[:2] != (h, w):
                raise ValueError(f"Invalid crop for review frame {i+1}")
            cv2.resize(patch, (WIDTH, WIDTH), dst=view, interpolation=cv2.INTER_LINEAR)
            scale = WIDTH / w
            labels = {k: (a[i] - (x, y)) * scale for k, a in self.labels.items()}
            outside = skeleton(view, (self.xy[i] - (x, y)) * scale, self.accepted[i], labels)
            draw_estimates(view, self.trajectory.iloc[i], (x, y, w, h))
            info = f"Crop {w} px"
            if self.guide is not None:
                info += "   " + self.guide.anchor.iat[i].upper()
                if self.guide.video_edge.iat[i]:
                    info += "  /  EDGE"
            if outside:
                info = "Outside crop   " + ", ".join(outside)
        else:
            height, width = frame.shape[:2]
            factor = WIDTH / max(height, width)
            ww, hh = max(1, round(width * factor)), max(1, round(height * factor))
            dx, dy = (WIDTH - ww) // 2, (WIDTH - hh) // 2
            view[dy:dy + hh, dx:dx + ww] = cv2.resize(frame, (ww, hh))
            draw_estimates(view[dy:dy + hh, dx:dx + ww], self.trajectory.iloc[i], (0, 0, width, height))
            info, status, colour = "Full frame", "NO CROP", ALERT

        text(canvas, self.title, 16, 28, 0.63, WHITE, 2)
        text(canvas, f"Frame {i + 1:04d}    {self.raw['time_s'][i]:.3f} s", 451, 28, 0.63, WHITE, 2)
        text(canvas, info, 16, 56, 0.51, MUTED)
        text(canvas, status, 502, 56, 0.51, colour, 1)
        bottom = HEADER + WIDTH
        text(canvas, "LEFT", 16, bottom + 23, 0.50, SIDE_COLOURS["left"], 2)
        text(canvas, "RIGHT", 83, bottom + 23, 0.50, SIDE_COLOURS["right"], 2)
        text(canvas, "Grey = filtered", 170, bottom + 23, 0.48, MUTED)
        text(canvas, "Green = estimate", 304, bottom + 23, 0.48, ESTIMATE_COLOUR)
        if self.labels:
            text(canvas, "White ring = hand label", 478, bottom + 23, 0.48)
        score_text = f"{score:.2f}" if np.isfinite(score) else "--"
        text(canvas, f"Pose {score_text}   /   minimum {p:.2f}       Visibility minimum {v:.2f}       Side {self.data.side}",
             16, bottom + 49, 0.48, MUTED)
        return canvas


def render_reviews(folder, cache, selected, reports):
    """One MP4 per distinct selected crop and confidence pair, decoding the source once."""
    d = cache.data
    folder = Path(folder) / "reviews"
    records = Records(folder / "receipts.json")
    videos, index = {}, {}
    for arm, report in reports.items():
        pair = tuple(selected[arm]["thresholds"])
        key = (report["raw"], pair)
        if key not in videos:
            videos[key] = arm
        index[arm] = videos[key] + ".mp4"

    pending = []
    with ExitStack() as stack:
        for (path, pair), arm in videos.items():
            target = folder / index[arm]
            guide = cache.guide if arm not in ("production", "control") else None
            inputs = dict(raw=fingerprint(path), thresholds=pair, source=d.source,
                          renderer=fingerprint(__file__), arm=arm)
            if records.current(arm, inputs, [target]):
                continue
            print(f"Rendering {target}", flush=True)
            with np.load(path, allow_pickle=False) as f:
                raw = dict(f)
            title = arm.replace("_", " ").upper() + ("  /  GUIDED" if guide is not None else "")
            review = Review(d, raw, cache.turn, pair, title, guide)
            temp = stack.enter_context(atomic_target(target))
            writer = VideoOut(str(temp), WIDTH, HEIGHT, d.rate)
            stack.callback(writer.close)
            pending.append((arm, inputs, target, review, writer))
        if pending:
            count = 0
            for count, image in frames.iter_frames(d.video):
                for _, _, _, review, writer in pending:
                    writer.write(review.draw(count - 1, image))
            if count != len(d.boxes):
                raise ValueError(f"Review decoded {count} of {len(d.boxes)} expected frames.")
    for arm, inputs, target, _, _ in pending:
        records.done(arm, inputs, [target])
    write_json(folder / "index.json", index)
