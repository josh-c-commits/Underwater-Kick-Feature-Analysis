"""video + csv -> annotated video.

No MediaPipe needed here -- this just draws landmark positions that
are already sitting in a CSV onto the matching frames of an unedited
video. Frames are matched to CSV rows by the 'frame' column.
"""

from __future__ import annotations

import cv2
import pandas as pd

from .landmarks import (
    LANDMARK_NAMES,
    NUM_LANDMARKS,
    POSE_CONNECTIONS,
    DEFAULT_VISIBILITY_THRESHOLD,
    detect_column_style,
    landmark_columns,
)

# BGR colours for the two sides in a close-up review.
SIDE_COLOURS = {"left": (35, 209, 255), "right": (255, 116, 225)}
ESTIMATE_COLOUR = (162, 255, 54)


def draw_estimates(image, row, crop, *, include_observed=False, labels=True):
    """Project review-only coordinates into the exact displayed rectangle."""
    if row is None:
        return
    x0, y0, w, h = crop
    height, width = image.shape[:2]
    scale = min(2., max(.70, width / 1050))
    for part in ("hip", "ankle"):
        source = row[part + "_source"]
        if source not in ("linear", "rts_gap", "smoothed") and not (include_observed and source == "observed"):
            continue
        x, y = row[part + "_x_px"], row[part + "_y_px"]
        if not (x0 <= x < x0+w and y0 <= y < y0+h):
            continue
        pt = round((x-x0)*width/w), round((y-y0)*height/h)
        label = part.upper() + {"smoothed": " RTS", "observed": ""}.get(source, " EST")
        font = cv2.FONT_HERSHEY_SIMPLEX
        length = cv2.getTextSize(label, font, .52*scale, 1)[0][0]
        origin = (max(2, min(width-length-2, pt[0]+round(12*scale))),
                  max(round(16*scale), min(height-4, pt[1]-round(13*scale))))
        mark = cv2.MARKER_CROSS if source == "smoothed" else cv2.MARKER_DIAMOND
        bright = SIDE_COLOURS[row["side"]] if source == "observed" else ESTIMATE_COLOUR
        for colour, weight in (((28, 22, 13), 5), (bright, 2)):
            if source == "observed":
                cv2.circle(image, pt, round(7*scale), colour, weight, cv2.LINE_AA)
            else:
                cv2.drawMarker(image, pt, colour, mark, round(22*scale), weight, cv2.LINE_AA)
            if labels:
                cv2.putText(image, label, origin, font, .52*scale, colour, weight, cv2.LINE_AA)


def _row_to_points(row, style, width, height, threshold):
    """dict[landmark_index] -> (x_px, y_px, visibility) for visible landmarks in this row."""
    points = {}
    for i in range(NUM_LANDMARKS):
        x_col, y_col, _, vis_col = landmark_columns(i, style)
        x, y, vis = row.get(x_col), row.get(y_col), row.get(vis_col)
        if pd.isna(x) or pd.isna(y) or pd.isna(vis):
            continue
        vis = float(vis)
        if vis < threshold:
            continue
        points[i] = (int(float(x) * width), int(float(y) * height), vis)
    return points


def draw_landmarks(frame, points):
    annotated = frame.copy()
    for start_idx, end_idx in POSE_CONNECTIONS:
        if start_idx not in points or end_idx not in points:
            continue
        x1, y1, _ = points[start_idx]
        x2, y2, _ = points[end_idx]
        cv2.line(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for x, y, _ in points.values():
        cv2.circle(annotated, (x, y), 4, (0, 0, 255), -1)
        cv2.circle(annotated, (x, y), 4, (255, 255, 255), 1)
    return annotated


def draw_pose_review(image, row, frame_size, crop, *, legend=True):
    """Draw visible joints in the follow view using full-frame pose coordinates."""
    x0, y0, w, h = crop
    height, width = image.shape[:2]
    points = _row_to_points(row, "named", *frame_size, DEFAULT_VISIBILITY_THRESHOLD)
    # Omit the small clusters of face and finger points so they don't hide the swimmer.
    joints = {i: (round((x-x0)*width/w), round((y-y0)*height/h))
              for i, (x, y, _) in points.items() if i == 0 or 11 <= i <= 16 or i >= 23}
    white = (245, 245, 245)
    dark = (39, 28, 16)
    for a, b in POSE_CONNECTIONS:
        if a in joints and b in joints:
            side = LANDMARK_NAMES[a].split("_")[0]
            colour = SIDE_COLOURS[side] if LANDMARK_NAMES[b].startswith(side) else white
            cv2.line(image, joints[a], joints[b], dark, 5, cv2.LINE_AA)
            cv2.line(image, joints[a], joints[b], colour, 3, cv2.LINE_AA)
    for i, point in joints.items():
        colour = SIDE_COLOURS.get(LANDMARK_NAMES[i].split("_")[0], white)
        cv2.circle(image, point, 6, dark, -1, cv2.LINE_AA)
        cv2.circle(image, point, 4, colour, -1, cv2.LINE_AA)
    if legend:
        band = image[:50, :184 if joints else 410]
        band[:] = (band * .28).astype("uint8")
        for n, (side, colour) in enumerate(SIDE_COLOURS.items()):
            origin = (18 + 88*n, 33)
            cv2.putText(image, side.upper(), origin, cv2.FONT_HERSHEY_SIMPLEX, .7, colour, 2, cv2.LINE_AA)
        if not joints:
            cv2.putText(image, "No visible joints", (190, 33), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, white, 2, cv2.LINE_AA)


def annotate(
    input_video: str,
    csv_path: str,
    output_video: str,
    visibility_threshold: float = DEFAULT_VISIBILITY_THRESHOLD,
    *,
    trajectories=None,
) -> None:
    """
    Draw the landmark positions from csv_path onto input_video (an
    unedited video) and write the result to output_video.
    """
    df = pd.read_csv(csv_path)
    style = detect_column_style(list(df.columns))
    df = df.set_index("frame")
    if trajectories is not None:
        trajectories = trajectories.set_index("frame")

    vid_capture = cv2.VideoCapture(input_video)
    if not vid_capture.isOpened():
        raise RuntimeError(f"Could not open {input_video} with OpenCV.")

    fps = vid_capture.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 30.0

    success, frame = vid_capture.read()
    if not success:
        raise RuntimeError("Could not read first frame from input video.")
    height, width = frame.shape[:2]

    out = cv2.VideoWriter(
        output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not out.isOpened():
        raise RuntimeError("VideoWriter failed to open. Check codec availability or output path.")

    frame_count = 0
    try:
        while True:
            frame_count += 1
            if frame.shape[0] != height or frame.shape[1] != width:
                frame = cv2.resize(frame, (width, height))

            points = {}
            if frame_count in df.index:
                row = df.loc[frame_count]
                points = _row_to_points(row, style, width, height, visibility_threshold)

            image = draw_landmarks(frame, points)
            if trajectories is not None:
                draw_estimates(image, trajectories.loc[frame_count], (0, 0, width, height))
            out.write(image)

            success, frame = vid_capture.read()
            if not success:
                break
    finally:
        vid_capture.release()
        out.release()
