"""Review frozen pilot, weighted joint estimates and VIDEO candidate choices together."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import frames, mode_inference, overlap_study
from .cache import Records, atomic_target, fingerprint, read_json
from .confidence_fit import PARTS
from .experiment_review import ALERT, DARK, GOOD, HEADER, HEIGHT, MUTED, WHITE, WIDTH, Review, text
from .export import VideoOut
from .landmarks import LANDMARK_NAMES, POSE_CONNECTIONS
from .observations import joint
from .pose_cache import ROOT
from .pose_experiment import BASE


def draw_chain(view, xy, visible, edges, colour, hollow=False):
    points = {k: tuple(p.astype(int)) for k, p in enumerate(xy)
              if visible[k] and (p >= 0).all() and (p < WIDTH).all()}
    for a, b in edges:
        if a in points and b in points:
            cv2.line(view, points[a], points[b], DARK, 4, cv2.LINE_AA)
            cv2.line(view, points[a], points[b], colour, 2, cv2.LINE_AA)
    for p in points.values():
        cv2.circle(view, p, 5, DARK, 3, cv2.LINE_AA)
        cv2.circle(view, p, 5, colour, 2 if hollow else -1, cv2.LINE_AA)


def run(args, name):
    d, raw, correct = mode_inference.inputs(args, name)
    folder = args.out/name
    root = args.tasks/name
    meta = read_json(folder/"overlap/inputs.json")
    prediction = root/"video_2/raw.npz"
    if (meta["control"] != d.control or meta["recipe"] != fingerprint(root/"recipe.json")
            or fingerprint(prediction) != read_json(root/"recipe.json")["tasks"]["video_2"]["sha256"]):
        raise ValueError("Rebuild the overlap study for this clip")
    path = folder/"overlap/video_2/decisions.csv"
    decisions = pd.read_csv(path)
    if not np.array_equal(decisions.frame, raw["frame"]):
        raise ValueError("Incorrect decision frames")
    trajectory = folder/"confidence/linear_soft_anatomy/trajectory.csv"
    points = None
    if d.cal is not None:
        source = read_json(folder/"confidence/recipe.json")["sources"][name]
        table = pd.read_csv(trajectory)
        if (source["raw"] != d.control or not np.array_equal(table.frame, np.tile(raw["frame"], len(PARTS)))):
            raise ValueError("Rebuild the confidence study for this clip")
        points = table[["x_px", "y_px"]].to_numpy().reshape(len(PARTS), -1, 2)
    output = folder/"comparison.mp4"
    records = Records(folder/"comparison.json")
    key = [meta, fingerprint(path), fingerprint(__file__), fingerprint(trajectory) if points is not None else None]
    if records.current("comparison", key, [output]):
        return
    with np.load(prediction, allow_pickle=False) as f:
        candidates = overlap_study.candidates(dict(f), d)
    people = [np.stack([np.column_stack(joint(t, k)) for k in LANDMARK_NAMES], axis=1) for t in candidates]
    neutral = pd.DataFrame(dict(frame=raw["frame"], hip_source="unsupported", ankle_source="unsupported"))
    review = Review(d, raw, d.turn, BASE, "LITERT   /   FROZEN CROP", trajectory=neutral)
    with atomic_target(output) as tmp:
        writer = VideoOut(str(tmp), WIDTH*2, HEIGHT, d.rate)
        try:
            number = 0
            for number, frame in frames.iter_frames(d.video):
                i = number-1
                x, y, w, h = map(int, raw["crop"][i])
                source = correct(frame)
                left = review.draw(i, source)
                right = np.full_like(left, DARK)
                view = right[HEADER:HEADER+WIDTH]
                chosen = int(decisions.path.iat[i])
                if w:
                    cv2.resize(source[y:y+h, x:x+w], (WIDTH, WIDTH), dst=view)
                    for j in sorted(range(2), key=lambda k: k == chosen):
                        xy = (people[j][i, :, :2]*d.size-(x, y))*(WIDTH/w)
                        draw_chain(view, xy, people[j][i, :, 2] >= BASE[1], POSE_CONNECTIONS,
                                   GOOD if j == chosen else ALERT, j != chosen)
                    if points is not None:
                        xy = (points[:, i] - (x, y))*(WIDTH/w)
                        draw_chain(left[HEADER:HEADER+WIDTH], xy, np.isfinite(xy).all(axis=1),
                                   (), GOOD, True)
                else:
                    view[:] = left[HEADER:HEADER+WIDTH]
                top = HEADER+WIDTH
                left[top:] = DARK
                text(left, "Coloured dots = LiteRT     Grey = filtered", 16, top+23, .52)
                if points is not None:
                    text(left, "Green rings = weighted fit + anatomy", 16, top+48, .49, GOOD)
                    text(left, "White rings = hand labels", 416, top+48, .49, WHITE)
                text(right, "MEDIAPIPE VIDEO   /   TWO SLOTS", 16, 28, .62, WHITE, 2)
                text(right, f"Frame {number:04d}    {raw['time_s'][i]:.3f} s", 451, 28, .63, WHITE, 2)
                text(right, f"Returned {decisions.returned.iat[i]}   /   " +
                     ("Selection changed" if decisions.changed.iat[i] else "Selection unchanged"), 16, 56, .51, MUTED)
                text(right, "Green = selected path", 16, top+23, .52, GOOD, 2)
                text(right, "Orange = other candidate", 295, top+23, .52, ALERT, 2)
                text(right, "Only visible joints shown. Candidates can overlap or duplicate the same swimmer.",
                     16, top+48, .46, MUTED)
                status = ("OUTSIDE INTERVAL" if not d.eligible[i] else
                          "TRACK OK" if review.clean[i] else "TRACK EXCLUDED")
                text(right, status, 502, 56, .51, GOOD if status == "TRACK OK" else ALERT)
                writer.write(np.hstack([left, right]))
            if number != len(decisions):
                raise ValueError("Incomplete review")
        finally:
            writer.close()
    records.done("comparison", key, [output])
    print(output, flush=True)


if __name__ == "__main__":
    parser = mode_inference.parser()
    parser.set_defaults(out=ROOT/"reliability")
    parser.add_argument("--tasks", type=Path, default=ROOT/"mode-tests")
    options = parser.parse_args()
    for clip in options.clips:
        run(options, clip)
