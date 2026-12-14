"""Four synchronized views of the same crop. White rings denote manual labels."""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from . import annotate, frames
from .cache import Records, atomic_target, fingerprint
from .export import VideoOut
from .landmarks import LANDMARK_NAMES
from .mode_inference import inputs, parser, predictions
from .observations import clean_track, joint
from .tracking import fixed_box

W, HEADER = 656, 36
HEADINGS = {"litert": "LiteRT", "image": "MediaPipe IMAGE", "video": "MediaPipe VIDEO"}


def panel(title, pixels):
    canvas = np.zeros((W+HEADER, W, 3), np.uint8)
    canvas[HEADER:] = pixels
    font = cv2.FONT_HERSHEY_DUPLEX
    length = cv2.getTextSize(title, font, .61, 1)[0][0]
    cv2.putText(canvas, title, ((W-length)//2, 24), font, .61, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def marks(data):
    if data.labels is None:
        return [[] for _ in data.boxes.frame]
    points = np.stack([np.column_stack(joint(data.labels, name)[:2]) for name in LANDMARK_NAMES], 1)
    return [line[np.isfinite(line).all(axis=1)] * data.size for line in points]


def context(frame, box, size):
    x, y, w, h = box
    a, b, width, height = fixed_box(x+w/2, y+h/2, size, size, frame.shape[1], frame.shape[0])
    view = cv2.resize(frame[b:b+height, a:a+width], (W, W), interpolation=cv2.INTER_AREA)
    if w:
        left, top = round((x-a)*W/width), round((y-b)*W/height)
        right, bottom = round((x+w-a)*W/width)-1, round((y+h-b)*W/height)-1
        cv2.rectangle(view, (left, top), (right, bottom), (250, 245, 235), 1, cv2.LINE_AA)
    return view


def render(data, raw, correct, tables, folder):
    clean, labels = clean_track(data.boxes), marks(data)
    records = Records(folder / "video-receipts.json")
    recipe = dict(source=data.source, control=data.control, renderer=fingerprint(__file__),
                  overlay=fingerprint(annotate.__file__), poses={
                      k: fingerprint(folder / k / "poses.csv") for k in tables})
    views = [("comparison", data.rate), ("two-pose", data.rate)]
    if data.labels is not None:
        views.append(("labeled-frames", 1.0))
    size = min(*data.size, int(raw["crop"][:, 2].max()*1.85))
    outputs = {}
    with ExitStack() as stack:
        for name, fps in views:
            path = folder / (name+".mp4")
            if records.current(name, recipe, [path]):
                continue
            tmp = stack.enter_context(atomic_target(path))
            outputs[name] = VideoOut(str(tmp), 2*W, 2*(W+HEADER), fps, crf=17)
            stack.callback(outputs[name].close)
        if not outputs:
            return
        number = 0
        for number, frame in frames.iter_frames(data.video):
            i = number-1
            box = tuple(map(int, raw["crop"][i]))
            x, y, w, h = box
            status = ("   /   Outside interval" if not data.eligible[i]
                      else "   /   Track excluded" if not clean[i] else "")
            original = panel(f"Original   /   Frame {number}{status}", context(frame, box, size))
            if w:
                crop = cv2.resize(correct(frame)[y:y+h, x:x+w], (W, W), interpolation=cv2.INTER_LINEAR)
            else:
                crop = context(frame, box, size)
            tiles = {}
            for arm, table in tables.items():
                view = crop.copy()
                heading = HEADINGS[arm.split("_")[0]] + ("   /   up to 2" if arm.endswith("_2") else "")
                row = table.iloc[i]
                if w:
                    annotate.draw_pose_review(view, row, data.size, box, legend=False)
                    for u, v in labels[i]:
                        center = round((u-x)*W/w), round((v-y)*W/h)
                        cv2.circle(view, center, 8, (15, 20, 25), 4, cv2.LINE_AA)
                        cv2.circle(view, center, 8, (255, 255, 255), 2, cv2.LINE_AA)
                    if not np.isfinite(row.nose_x):
                        heading += "   /   No pose"
                else:
                    heading += "   /   No crop"
                tiles[arm] = panel(heading, view)
            top = np.hstack([original, tiles["litert"]])
            for name, writer in outputs.items():
                if name == "labeled-frames" and (not data.eligible[i] or not len(labels[i])):
                    continue
                suffix = "_2" if name == "two-pose" else ""
                lower = np.hstack([tiles["image"+suffix], tiles["video"+suffix]])
                writer.write(np.vstack([top, lower]))
        if number != len(data.boxes):
            raise ValueError("Video ended before the last prediction.")
    for name in outputs:
        records.done(name, recipe, [folder/(name+".mp4")])


if __name__ == "__main__":
    args = parser().parse_args()
    for clip in args.clips:
        data, raw, correct = inputs(args, clip)
        tables = predictions(args, data, raw, correct, cached_only=True)
        render(data, raw, correct, tables, args.out / clip)
        print(clip, "review complete", flush=True)
