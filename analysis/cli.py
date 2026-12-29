"""Command-line entry point for analysis.

Typical pipeline:

    python -m analysis normalize-video raw.mov clip.mp4
    python -m analysis track clip.mp4 boxes.csv --seed X Y --sheet sheet.png
    python -m analysis calibrate clip.mp4 calib.json --line floor --mark-range 0 15 1
    python -m analysis analyze boxes.csv kinematics.csv --calibration calib.json
    python -m analysis extract clip.mp4 poses.csv --model PATH --boxes boxes.csv
"""

from __future__ import annotations

import argparse
import math
import os
from typing import List, Optional, Tuple

from .landmarks import DEFAULT_VISIBILITY_THRESHOLD, LANDMARK_NAMES, POSE_BACKENDS, RUN_BACKENDS


def _ensure_parent(path: str) -> str:
    """Create the directory an output file is about to be written into.

    Called before the work starts, not after: tracking a long clip and then
    failing on a missing directory throws away minutes of computation for a
    reason that was knowable up front.
    """
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    return path


def _ignored_rows(video_path: str) -> Optional[int]:
    """Rows above this are to be ignored, per the clip's normalize-video sidecar."""
    from .normalize import ignore_above

    top = ignore_above(video_path)
    if top:
        print(f"Ignoring rows above {top}, as set when the clip was normalized.")
    return top


def _add_duration_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--start-time", type=float, default=None, help="seconds")
    parser.add_argument("--end-time", type=float, default=None, help="seconds")
    parser.add_argument("--fps", type=float, default=None,
                         help="required if using --start-time/--end-time")


def _add_mapping_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mapping", type=str, default=None,
                         help="index,name file for CSVs with numbered columns")


def _validate_duration_args(args: argparse.Namespace) -> None:
    frame_given = args.start_frame is not None or args.end_frame is not None
    time_given = args.start_time is not None or args.end_time is not None
    if frame_given and time_given:
        raise SystemExit(
            "Use either --start-frame/--end-frame OR --start-time/--end-time, not both."
        )
    if time_given and args.fps is None:
        raise SystemExit("--fps is required when using --start-time/--end-time.")


class _MarkRange(argparse.Action):
    """--mark-range START STOP STEP: evenly spaced marks, STOP included when a
    step lands on it. Appends to the same list as --marks, so the two can be
    mixed and still pair up with --line in command-line order."""

    def __call__(self, parser, namespace, values, option_string=None):
        start, stop, step = values
        if step <= 0 or stop <= start:
            parser.error(f"{option_string} needs START below STOP and a positive STEP, "
                         f"got {start:g} {stop:g} {step:g}")
        count = int(math.floor((stop - start) / step + 1e-9)) + 1
        # rounded so 0.1 steps give 0.3, not 0.30000000000000004
        marks = [round(start + i * step, 6) for i in range(count)]
        setattr(namespace, self.dest, (getattr(namespace, self.dest) or []) + [marks])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="measure one clip in metres; resume completed work")
    p_run.add_argument("clip", help="clip name, raw video path, or normalized video path")
    p_run.add_argument("--settings", default="workflow.json", help="pool and camera settings")
    p_run.add_argument("--redo", action="append", choices=["normalize", "detect", "track", "pose", "analyze"],
                       default=[], help="force a computed stage; can be repeated")
    pose = p_run.add_mutually_exclusive_group()
    pose.add_argument("--model", help="MediaPipe Pose Landmarker .task file")
    backend_help = ("mediapipe runs the full detector, tracked runs the landmark model "
                    "directly on the swimmer track using the CPU")
    p_run.add_argument("--pose-backend", choices=RUN_BACKENDS,
                       help="stable (default) runs two head-up CPU passes with a stabilized crop "
                            "and mild color correction. " + backend_help)
    pose.add_argument("--poses", help="import full-frame landmarks from this exact normalized clip")
    pose.add_argument("--defer-pose", action="store_true", help="finish metric tracking without running MediaPipe")
    wall = p_run.add_mutually_exclusive_group()
    wall.add_argument("--push-off-frame", type=int, help="frame where the feet leave the wall (saved per clip)")
    wall.add_argument("--already-swimming", action="store_true",
                      help="the clip starts after the wall exclusion interval (saved per clip)")
    p_run.add_argument("--guard-seconds", type=float, help="exclude this long after push-off (default 0.15 s)")
    p_run.add_argument("--start-frame", type=int, help="optional first measurement frame, independent of the seed")
    p_run.add_argument("--end-frame", type=int, help="optional last underwater measurement frame")
    p_run.add_argument("--step-seconds", type=float, default=1.0, help="initial time jump in the picker")
    p_run.add_argument("--swimmer", help="reusable profile in the settings swimmers map")
    p_run.add_argument("--side", choices=["left", "right"], help="fix anatomical side for this swim")
    p_run.add_argument("--trajectory-rts", action="store_true",
                       help="export experimental hip and ankle RTS estimates for review only (default off)")
    p_run.add_argument("--review-turn", type=int, metavar="FRAME",
                       help="step through a dropout or correct a turn, Esc skips")
    p_run.add_argument("--mark-turn", nargs=2, action="append", metavar=("FRAME", "KIND"),
                       help="add or update a deep/shallow timing mark, repeatable")
    p_run.add_argument("--remove-turn", action="append", type=int, metavar="FRAME",
                       help="remove a manual mark and restore automatic evidence")
    p_run.add_argument("--render", nargs="+", default=[],
                       choices=["calibration", "overlay", "spotlight", "follow", "pose", "pose-follow",
                                "comparison"],
                       help="optional visuals. 'comparison' saves five clean views and a synchronized "
                            "before/after video under out/<clip>/videos/")
    p_run.add_argument("--accept-verified-clicks", action="store_true",
                       help="confirm you have checked saved inputs after a change of video/reference")

    p_mark = sub.add_parser("mark-swim", help="mark first and last underwater frames on normalized clips")
    p_mark.add_argument("clips", nargs="+", help="clip names, in review order")
    p_mark.add_argument("--step-seconds", type=float, default=1.0, help="initial time jump in the picker")
    p_mark.add_argument("--settings", default="workflow.json", help="settings for the push-off guard")

    p_normalize = sub.add_parser(
        "normalize-video",
        help="re-encode a video once (HDR to SDR, optional levelling) so every later "
             "stage decodes identical frames",
    )
    p_normalize.add_argument("input_video")
    p_normalize.add_argument("output_video")
    tilt = p_normalize.add_mutually_exclusive_group()
    tilt.add_argument("--level", action="store_true",
                      help="click two points on a line that's horizontal in the pool (e.g. the "
                           "lane rope) and rotate the frame to make it level")
    tilt.add_argument("--rotate", type=float, default=None, metavar="DEGREES",
                      help="rotate counter-clockwise by this many degrees instead of clicking a "
                           "level line")
    p_normalize.add_argument("--ignore-top", type=float, default=None, metavar="FRACTION",
                              help="have later stages ignore this fraction of the frame from the "
                                   "top, e.g. 0.33 for the water surface. The pixels are kept; "
                                   "only measurement skips them.")
    p_normalize.add_argument("--width", type=int, default=None, metavar="PX",
                              help="downscale to this width (default: full resolution)")
    p_normalize.add_argument("--no-tone-map", action="store_true",
                              help="keep HDR (HLG) values as they are instead of converting "
                                   "to standard range")

    p_track = sub.add_parser(
        "track", help="video -> per-frame swimmer boxes (median background subtraction)"
    )
    p_track.add_argument("input_video")
    p_track.add_argument("out_csv")
    p_track.add_argument("--seed", type=float, nargs=2, metavar=("X", "Y"), default=None,
                          help="the swimmer's position on frame 1 (a keyframe there). Without "
                               "any keyframe the largest blob wins, which is usually whoever "
                               "is nearest the camera rather than your subject.")
    p_track.add_argument("--pick-seed", type=int, nargs="?", const=1, default=None,
                          metavar="FRAME",
                          help="click the swimmer on this frame (default 1) in a zoomable window")
    p_track.add_argument("--seed-at", type=float, nargs=3, action="append", default=[],
                          metavar=("FRAME", "X", "Y"),
                          help="the swimmer's position on any frame; repeat for more keyframes")
    p_track.add_argument("--absent", type=int, action="append", default=[], metavar="FRAME",
                          help="a frame where the swimmer isn't visible; tracking won't place "
                               "them there")
    p_track.add_argument("--keyframes", default=None, metavar="JSON",
                          help="keyframes file (default data/keyframes/<clip>.json). Keyframes "
                               "given with --seed/--pick-seed/--seed-at/--absent are added to it "
                               "and saved, so they accumulate.")
    p_track.add_argument("--roi", type=int, nargs=2, metavar=("Y0", "Y1"), default=None,
                          help="restrict the search to this row band; omit to auto-detect "
                               "(which excludes persistently moving rows like lane ropes)")
    p_track.add_argument("--no-auto-roi", action="store_true",
                          help="search the whole frame instead of auto-detecting a band")
    p_track.add_argument("--sigma", type=float, default=6.0,
                          help="detection threshold in robust deviations above the ROI median")
    p_track.add_argument("--max-samples", type=int, default=120,
                          help="frames median-composited into the background plate. All are "
                               "held in RAM at once, so ~120 is fine for small clips but 1080p "
                               "wants 40-60 (120 frames of 1920x1080 is ~750MB).")
    p_track.add_argument("--stabilize", action="store_true",
                          help="measure and compensate camera drift, for footage where the "
                               "camera may not have stayed put. Positions are corrected into "
                               "fixed pool coordinates. Switches itself off (identical output) "
                               "when it finds no camera motion beyond water noise. Corrects "
                               "sliding only, not rotation or zoom; reads the video ~3x, so "
                               "it's noticeably slower at 1080p. Use the same flag with "
                               "`calibrate` so both share one reference.")
    p_track.add_argument("--min-area", type=int, default=None,
                          help="smallest blob, in pixels (default: 80, scaled up above 1920 wide)")
    p_track.add_argument("--preview", default=None, metavar="OUT_VIDEO",
                          help="also write the video with the tracked box drawn on it")
    p_track.add_argument("--sheet", default=None, metavar="OUT_PNG",
                          help="also write a contact sheet of crops for quick verification")
    p_track.add_argument("--sheet-stride", type=int, default=30)
    p_track.add_argument("--redetect", action="store_true",
                         help="rebuild the motion candidates even if video and settings match")
    p_track.add_argument("--auto-seed", action="store_true",
                         help="allow the largest-object fallback instead of picking a new swimmer")
    p_track.add_argument("--step-seconds", type=float, default=1.0,
                         help="initial time jump in the swimmer picker")

    p_review = sub.add_parser(
        "review", help="step through a tracked clip frame by frame and fix it with keyframes"
    )
    p_review.add_argument("input_video")
    p_review.add_argument("boxes_csv", help="the output of `track` (updated in place on save)")
    p_review.add_argument("--keyframes", default=None, metavar="JSON",
                          help="keyframes file (default data/keyframes/<clip>.json)")
    p_review.add_argument("--calibration", default=None,
                          help="calibration json: shows distance lines and readings in metres")
    p_review.add_argument("--display-width", type=int, default=1920, metavar="PX",
                          help="frames are shown at most this wide (clicks map back to full size)")
    p_review.add_argument("--every", type=float, default=1.0, metavar="METRES",
                          help="spacing of the calibration's distance lines")

    p_calib = sub.add_parser(
        "calibrate", help="click known distance marks to build an image->world map"
    )
    p_calib.add_argument("input_video")
    p_calib.add_argument("out_json", nargs="?", default=None,
                         help="where to save it (default: data/calibrations/<clip>.json, which "
                              "analyze, overlay and export then find on their own)")
    p_calib.add_argument("--line", action="append", required=True, metavar="NAME",
                          help="name of a line of marks to click along, e.g. floor for "
                               "markers placed along the swimmer's lane line. Repeat for "
                               "each line, e.g. a second row of markers at swimmer depth.")
    p_calib.add_argument("--marks", type=float, nargs="+", action="append", dest="mark_lists",
                          metavar="METRES",
                          help="distances from the wall of the marks you'll click, e.g. "
                               "0 2.5 5 10 15. Give it once for every line to share, or once "
                               "per --line, in the same order, when lines differ.")
    p_calib.add_argument("--mark-range", type=float, nargs=3, action=_MarkRange,
                          dest="mark_lists", metavar=("START", "STOP", "STEP"),
                          help="evenly spaced marks, e.g. 0 15 1 for a marker every metre "
                               "out to 15m. Counts as one --marks list.")
    p_calib.add_argument("--feet", action="store_true",
                         help="the --marks / --mark-range numbers are in feet (converted to "
                              "metres), e.g. --mark-range 6 69 9 --feet for floor lines 6 ft from "
                              "the wall and every 9 ft after")
    when = p_calib.add_mutually_exclusive_group()
    when.add_argument("--frames", type=int, nargs=2, metavar=("FIRST", "LAST"),
                      help="build the reference image from only these frames (1-indexed, "
                           "inclusive): when the markers were down, if they came out before "
                           "the swim. Otherwise the whole clip is used, and markers that "
                           "were only there briefly vanish from it.")
    when.add_argument("--seconds", type=float, nargs=2, metavar=("FROM", "TO"),
                      help="the same as --frames, in seconds from the start of the video")
    p_calib.add_argument("--edit", action="store_true",
                          help="reopen the clicks already saved in OUT_JSON, to fix one mark "
                               "without redoing the rest")
    p_calib.add_argument("--max-samples", type=int, default=120,
                          help="frames to median-composite into the reference image")
    p_calib.add_argument("--stabilize", action="store_true",
                          help="build the reference image the same way `track --stabilize` "
                               "builds its plate. Use it whenever you track with --stabilize: "
                               "on a moving camera a plain median is smeared and sits in a "
                               "different position, so clicked marks wouldn't line up with "
                               "measured positions. With --frames it also corrects for the "
                               "camera moving between the markers going down and the swim.")
    lens = p_calib.add_mutually_exclusive_group()
    lens.add_argument("--no-lens", action="store_true",
                      help="interpolate between marks instead of undoing the lens, even when the "
                           "clip's lens is known (the 0.5x lens is detected automatically)")
    lens.add_argument("--lens-focal", type=float, default=None, metavar="PX",
                      help="undo a flat underwater window with this focal length (px at this "
                           "video's width) instead of the detected lens")
    p_calib.add_argument("--surface", action="store_true",
                         help="also click points along the lane rope, which floats on the surface: "
                              "the reference for depth below the surface")
    p_calib.add_argument("--under-rope", action="store_true",
                         help="you swam directly beneath the rope: give two --line names, the "
                              "floor lines either side of it, and click the rope (implies "
                              "--surface). The most accurate depth")
    p_calib.add_argument("--rope-offset", type=float, default=0.0, metavar="METRES",
                         help="how much nearer the camera the rope is than your lane (negative "
                              "if farther), to correct depth for it; 0 assumes the same distance")
    p_calib.add_argument("--camera-depth", type=float, default=0.5, metavar="METRES",
                         help="how deep the camera was, used with --rope-offset (default 0.5; "
                              "within 25 cm is plenty)")

    p_label = sub.add_parser(
        "label", help="hand-label keypoints on sampled frames to create ground truth"
    )
    p_label.add_argument("input_video")
    p_label.add_argument("out_csv", nargs="?", default=None,
                         help="where the labels go (default: data/labels/<clip>.csv). If it "
                              "exists, labelling resumes: frames already done are skipped")
    p_label.add_argument("--frames", type=int, nargs="+", default=None,
                         help="explicit 1-indexed frames to label")
    p_label.add_argument("--sequence", nargs=2, type=int, metavar=("FIRST", "LAST"),
                         help="label every frame in a short inclusive validation interval")
    p_label.add_argument("--sample", type=int, default=None,
                         help="instead, label this many frames spread across the clip (default 40)")
    p_label.add_argument("--side", choices=["left", "right"], default=None,
                         help="the side of the body facing the camera; selects a --preset. For a "
                              "swimmer crossing right to left: left when swimming on the front, "
                              "right when on the back")
    p_label.add_argument("--preset", choices=["track", "body"], default="track",
                         help="with --side: 'track' is nose, hip and toes (enough to score the "
                              "tracker); 'body' is the whole near-side chain, for scoring pose "
                              "estimation (default: track)")
    p_label.add_argument("--landmarks", nargs="+", default=None,
                         help="exact landmark names to place instead of a preset")
    p_label.add_argument("--redo", action="store_true",
                         help="show frames that are already labelled too, to correct them")
    p_label.add_argument("--boxes", default=None,
                         help="tracking csv; start each frame zoomed on the tracker's box instead "
                              "of following your own previous clicks")

    motion = sub.add_parser("label-motion", help="review dense source frames near kick reversals")
    motion.add_argument("clips", nargs="+", help="calibrated clips with existing hand labels")
    motion.add_argument("--prepare", action="store_true", help="save frame queues only, without opening a window")
    motion.add_argument("--windows-root", help="use saved window-tests/<clip>/mild predictions during preparation")
    motion.add_argument("--settings", default="workflow.json")
    motion.add_argument("--subset", choices=["centers", "turns", "regular", "dense", "all", "full"],
                        default="all", help="all combines turn neighborhoods, regular samples and dense blocks")
    motion.add_argument("--pair-only", action="store_true", help="request only hip and one foot point")
    motion.add_argument("--fast", action="store_true", help="reuse one OpenCV window and preload the next frame")
    motion.add_argument("--review-frame", type=int, metavar="FRAME",
                        help="edit this frame of the first clip before resuming, using the fast picker")
    motion.add_argument("--foot", choices=["foot_index", "ankle"], default="foot_index",
                        help="one foot reference per label set (default matches the existing foot tip)")

    p_evaluate = sub.add_parser(
        "evaluate-track", help="score a tracking csv against hand labels from 'label'"
    )
    p_evaluate.add_argument("input_video")
    p_evaluate.add_argument("boxes_csv")
    p_evaluate.add_argument("labels_csv", nargs="?", default=None,
                            help="default: data/labels/<clip>.csv")
    p_evaluate.add_argument("--reach", type=float, default=0.5,
                            help="how near, in body lengths, the tracker's centre must be to the "
                                 "labelled hip to count as the right swimmer (default 0.5)")
    p_evaluate.add_argument("--out", default=None,
                            help="also save the frame-by-frame comparison as csv")

    p_analyze = sub.add_parser("analyze", help="boxes csv -> kinematics csv + summary")
    p_analyze.add_argument("boxes_csv")
    p_analyze.add_argument("out_csv")
    p_analyze.add_argument("--video", default=None,
                            help="source video, to read fps from (else pass --fps)")
    p_analyze.add_argument("--fps", type=float, default=None)
    p_analyze.add_argument("--calibration", default=None,
                            help="calibration json (default: the clip's own at "
                                 "data/calibrations/<clip>.json, found via --video); required "
                                 "for measurements unless --diagnostic is given")
    p_analyze.add_argument("--smooth-window", type=int, default=11)
    p_analyze.add_argument("--diagnostic", action="store_true",
                           help="allow a partial ruler or pixel-only output for checking tracking")
    p_analyze.add_argument("--box-rhythm", action="store_true",
                           help="also print the legacy silhouette frequency estimate; not individual kicks")

    p_overlay = sub.add_parser(
        "overlay",
        help="draw distance lines (and optionally tracking) onto the video to check them",
    )
    p_overlay.add_argument("input_video")
    p_overlay.add_argument("out_video")
    p_overlay.add_argument("--calibration", default=None,
                            help="calibration json: draws lines of constant distance along "
                                 "the pool. Solid where it interpolates between reference "
                                 "lines, dashed where it's extrapolating -- trust those less.")
    p_overlay.add_argument("--boxes", default=None,
                            help="tracking csv: draws box, centroid, leading edge, and the "
                                 "swimmer's distance when a calibration is also given")
    p_overlay.add_argument("--every", type=float, default=1.0, metavar="METRES",
                            help="spacing of the distance lines (every 5m drawn heavier)")
    p_overlay.add_argument("--still", action="store_true",
                            help="draw onto the pool's median image (no swimmers, no ripple) "
                                 "and save a picture instead of a video, with your clicked "
                                 "marks shown. Rebuilds exactly the image the marks were "
                                 "clicked on: stabilized or not, from the same --frames. "
                                 "OUT should be a .png.")
    p_overlay.add_argument("--max-samples", type=int, default=None,
                            help="frames median-composited into the still's reference image")

    p_export = sub.add_parser(
        "export", help="video of the tracked swimmer: spotlit in the full frame, or followed"
    )
    p_export.add_argument("input_video")
    p_export.add_argument("boxes_csv")
    p_export.add_argument("out_video")
    p_export.add_argument("--mode", choices=["spotlight", "follow"], default="spotlight",
                          help="spotlight: the whole frame greyed out except the swimmer; "
                               "follow: a camera that glides along with the swimmer, showing only "
                               "them (default: spotlight)")
    p_export.add_argument("--width", type=int, default=None,
                          help="output width in px (default: 1920 for spotlight, 1280 for follow)")
    p_export.add_argument("--zoom", type=float, default=3.0,
                          help="follow: how many of the swimmer's lengths the view spans (default 3)")
    p_export.add_argument("--calibration", default=None,
                          help="calibration json, to show speed in m/s rather than px/s")
    p_export.add_argument("--no-hud", action="store_true",
                          help="leave out the time / status / speed line")

    p_bodylen = sub.add_parser(
        "body-length",
        help="plot MediaPipe's world-landmark body length against image position",
    )
    p_bodylen.add_argument("csv_path", help="landmark csv containing world columns")
    p_bodylen.add_argument("out_png")
    p_bodylen.add_argument("--chain", nargs="+", default=None,
                            help="landmark chain to measure along")

    p_cadence = sub.add_parser("validate-cadence", help="check spectral evidence against counted windows")
    p_cadence.add_argument("counts", help="JSON with manual counts, recording conditions and proposed checks")

    p_validate = sub.add_parser("validate-pose", help="evaluate saved poses, separately from run")
    p_validate.add_argument("clips", nargs="+")
    p_validate.add_argument("--settings", default="workflow.json")
    p_validate.add_argument("--poses", help="receipted CSV for a single clip")
    p_validate.add_argument("--whole-clip", action="store_true",
                            help="coverage and pixel diagnostics only, without wall or metric inputs")
    p_validate.add_argument("--windows", type=float, nargs="+", default=[0.08])
    p_validate.add_argument("--visibility", type=float, nargs="+", default=[DEFAULT_VISIBILITY_THRESHOLD])
    p_validate.add_argument("--mask", type=int, nargs="+", metavar="LENGTH", help="missing block sizes in frames")
    p_validate.add_argument("--bridge-seconds", type=float, default=0.05)
    p_validate.add_argument("--bridge-visibility", type=float, default=DEFAULT_VISIBILITY_THRESHOLD)
    p_validate.add_argument("--slope-ratio", type=float, default=2.0)

    experiment = sub.add_parser("experiment-pose", help="offline nested crop and reconstruction study")
    experiment.add_argument("clips", nargs="+", help="labelled, calibrated training clips")
    experiment.add_argument("--holdout", action="append", default=[], help="repeat for unseen clips")
    experiment.add_argument("--model", help="tracked .task file")
    experiment.add_argument("--settings", default="workflow.json")
    experiment.add_argument("--events-dir", default="data/events")
    experiment.add_argument("--labels-dir", default="data/labels")
    experiment.add_argument("--trials", type=int, default=14, help="spatial budget per arm, including initial crops")
    experiment.add_argument("--seed", type=int, default=0)
    experiment.add_argument("--guided-crop", choices=["reach", "motion", "anatomy", "all"],
                            help="experimental reach guidance, optionally with motion, anatomy or both")
    experiment.add_argument("--presence", type=float, nargs="+", default=[.3,.45,.6,.75,.9])
    experiment.add_argument("--visibility", type=float, nargs="+", default=[.3,.5,.7,.9])
    experiment.add_argument("--gap-weight", type=float, default=1., help="experimental lambda")
    experiment.add_argument("--tau", type=float, default=.5, help="gap time scale in seconds")
    experiment.add_argument("--missing-cost", type=float, default=2., help="multiple of supported baseline RMSE")
    experiment.add_argument("--joint-reconstruction", action="store_true",
                            help="jointly select the X and depth gap models with confidence thresholds")
    experiment.add_argument("--mask", type=int, nargs="+", default=[], metavar="FRAMES",
                            help="also mask blocks around hand labels on the training baseline")
    experiment.add_argument("--bridge-seconds", type=float, default=.25, help="maximum internal bracket span")

    p_tune = sub.add_parser("tune-pose", help="tune tracked crops on labelled clips, separately from run")
    p_tune.add_argument("clips", nargs="+", help="one or more labelled clip names for optimization")
    p_tune.add_argument("--holdout", help="different labelled clip to check after selecting the best crop")
    p_tune.add_argument("--model", help="Pose Landmarker .task file, as for run")
    p_tune.add_argument("--settings", default="workflow.json", help="same model settings as run")
    p_tune.add_argument("--seed", type=int, default=0, help="MCMC seed")
    p_tune.add_argument("--trials", type=int, default=24, help="trials per method including shared baseline (default 24)")

    p_extract = sub.add_parser("extract", help="video -> csv (run pose detection)")
    p_extract.add_argument("input_video")
    p_extract.add_argument("csv_path")
    p_extract.add_argument("--model", required=True, help="path to pose_landmarker .task file")
    p_extract.add_argument("--pose-backend", choices=POSE_BACKENDS, default="mediapipe",
                           help=backend_help)
    p_extract.add_argument("--no-normalize", action="store_true",
                            help="skip the ffmpeg re-encode step")
    p_extract.add_argument("--boxes", default=None,
                            help="tracking csv; crops around the swimmer before detection, "
                                 "which is what makes a ~0.3%%-of-frame subject detectable")
    p_extract.add_argument("--crop-size", type=int, nargs=2, metavar=("W", "H"), default=None,
                            help="fixed crop size (default: a square --crop-scale body lengths "
                                 "across)")
    p_extract.add_argument("--crop-scale", type=float,
                            help="crop side in body lengths (mediapipe 2, tracked 1.25)")
    p_extract.add_argument("--crop-shift", type=float, default=0.0,
                           help="tracked crop shift as a fraction of its width, positive towards the head")
    p_extract.add_argument("--rotate-crop", choices=["none", "cw", "ccw", "auto"],
                            help="auto turns the swimmer head up (default for tracked). "
                                 "The mediapipe backend defaults to none.")
    p_extract.add_argument("--no-world", action="store_true",
                            help="skip pose_world_landmarks columns")
    p_extract.add_argument("--cpu", action=argparse.BooleanOptionalAction, default=False,
                            dest="use_cpu",
                            help="use the CPU delegate for the mediapipe backend. "
                                 "The tracked backend always uses the CPU.")

    p_annotate = sub.add_parser("annotate", help="video + csv -> annotated video")
    p_annotate.add_argument("input_video")
    p_annotate.add_argument("csv_path")
    p_annotate.add_argument("output_video")
    p_annotate.add_argument("--visibility-threshold", type=float,
                             default=DEFAULT_VISIBILITY_THRESHOLD)

    p_rank_v = sub.add_parser("rank-visibility", help="rank landmarks by average visibility")
    p_rank_v.add_argument("csv_path")
    p_rank_v.add_argument("--out", default=None, help="optional path to save the table as csv")
    _add_duration_args(p_rank_v)
    _add_mapping_arg(p_rank_v)

    return parser


DEFAULT_LABEL_SET = [
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle", "left_foot_index", "right_foot_index",
]


def _run_track(args) -> None:
    from .overlay import draw_overlay
    from .cache import atomic_target
    from .tracking import cached_candidates, contact_sheet, detect_boxes

    for path in (args.out_csv, args.preview, args.sheet):
        if path:
            _ensure_parent(path)

    top = _ignored_rows(args.input_video)
    roi = tuple(args.roi) if args.roi else None

    from .association import (
        Keyframe, keyframes_path, load_keyframes, merge_keyframes, save_keyframes,
    )

    key_file = args.keyframes or keyframes_path(args.input_video)
    stored = load_keyframes(key_file)
    added = [Keyframe(1, *args.seed)] if args.seed else []
    added += [Keyframe(int(frame), x, y) for frame, x, y in args.seed_at]
    added += [Keyframe(int(frame)) for frame in args.absent]
    if args.pick_seed is not None or (not args.auto_seed and not any(
            not k.absent for k in stored + added)):
        from .pointpicker import pick_swim

        picked = pick_swim(args.input_video, first=args.pick_seed or 1, step=args.step_seconds)
        if picked is None:
            raise SystemExit("No point selected.")
        added.append(Keyframe(*picked["seed"]))
    keyframes = merge_keyframes(stored, added)
    if added:
        save_keyframes(key_file, keyframes, video=args.input_video)
        print(f"Keyframes saved to: {key_file}")
    if keyframes:
        marks = ", ".join(str(k.frame) + (" (absent)" if k.absent else "") for k in keyframes)
        print(f"Keyframes on frames: {marks}")
    else:
        print("No keyframes: following the largest moving object, which on footage with "
              "more than one lane occupied is often the wrong swimmer. Add one with "
              "--pick-seed FRAME.")

    candidates = cached_candidates(
        args.input_video, args.out_csv, roi=roi, auto_roi=not args.no_auto_roi,
        force=args.redetect, min_area=args.min_area, sigma=args.sigma,
        stabilize=args.stabilize, max_samples=args.max_samples, ignore_above=top,
    )
    boxes = detect_boxes(args.input_video, keyframes=keyframes, candidates=candidates)
    with atomic_target(args.out_csv) as tmp:
        boxes.to_csv(tmp, index=False)
    print(f"Boxes saved to: {args.out_csv}")
    print(f"To review frame by frame and fix it with keyframes:\n"
          f"  uv run python -m analysis review {args.input_video} {args.out_csv}")

    if args.preview:
        draw_overlay(args.input_video, args.preview, boxes=boxes)
    if args.sheet:
        contact_sheet(args.input_video, boxes, args.sheet, stride=args.sheet_stride)


def _mark_lists(args) -> List[List[float]]:
    """One list of mark distances per --line: a single list is shared by
    every line, otherwise lists pair with lines in command-line order."""
    lists = args.mark_lists
    if lists and getattr(args, "feet", False):
        lists = [[round(value * 0.3048, 4) for value in marks] for marks in lists]
    if not lists:
        raise SystemExit("Give the distances of the marks you'll click, with --marks "
                         "(e.g. --marks 0 5 10 15) or --mark-range (e.g. --mark-range 0 15 1).")
    if len(lists) == 1:
        lists = lists * len(args.line)
    elif len(lists) != len(args.line):
        raise SystemExit(f"{len(lists)} lists of marks for {len(args.line)} --line(s). Give "
                         "one list for every line to share, or one per line, in order.")
    for name, marks in zip(args.line, lists):
        if len(marks) < 2:
            raise SystemExit(f"{name} needs at least two distances: a single known point "
                             "can't define a scale.")
        if len(set(marks)) != len(marks):
            raise SystemExit(f"{name}'s marks repeat a distance: {marks}")
    return lists


def _frame_range(args) -> Optional[Tuple[int, int]]:
    """--frames or --seconds as a checked (first, last) frame range, or None."""
    from .frames import fps, frame_count

    if args.frames is None and args.seconds is None:
        return None
    if args.seconds is not None:
        begin, finish = args.seconds
        if begin < 0 or finish <= begin:
            raise SystemExit(f"--seconds needs FROM before TO, got {begin:g} {finish:g}")
        rate = fps(args.input_video)
        first = int(math.floor(begin * rate)) + 1
        last = max(first, int(math.ceil(finish * rate)))
    else:
        first, last = args.frames
        if first < 1 or last < first:
            raise SystemExit(f"--frames needs 1 <= FIRST <= LAST, got {first} {last} "
                             "(frames count from 1)")
    total = frame_count(args.input_video)
    if total > 0 and first > total:
        raise SystemExit(f"{args.input_video} has only {total} frames.")
    if total > 0 and last > total:
        print(f"The video ends at frame {total}, so using frames {first}-{total}.")
        last = total
    return first, last


def _check_calibration_frames(args, reference, plate, frames, top=None) -> None:
    """Warn if the reference from `frames` doesn't sit where tracking's plate does."""
    from .frames import median_background
    from .tracking import plate_offset

    if plate is None:
        print("Building the plate tracking will use, to check the camera didn't move...")
        plate = median_background(args.input_video, max_samples=args.max_samples,
                                  ignore_above=top)
    shift = plate_offset(reference, plate, ignore_above=top)
    span = f"frames {frames[0]}-{frames[1]}"
    if shift is None:
        if args.stabilize:
            print(f"Warning: couldn't line {span} up with the stabilized plate. Stabilization "
                  "may have gone wrong on this clip: compare `overlay --still` images made "
                  "with and without --stabilize before trusting either.")
        else:
            print(f"Warning: couldn't compare {span} with the rest of the clip. The whole-clip "
                  "image is too blurred or featureless to measure against, which is what a "
                  "camera drifting throughout looks like. If it did, use --stabilize here "
                  "and on `track`.")
        return
    distance = math.hypot(*shift)
    if distance <= 2.0:
        print(f"Camera check: {span} line up with the rest of the clip "
              f"(within {distance:.1f}px).")
    elif args.stabilize:
        print(f"Warning: even after stabilizing, {span} sit {distance:.1f}px off the plate "
              "tracking uses, so readings may be off by that much. Stabilization treats "
              "shifts under ~4px as water noise, or couldn't measure these frames.")
    else:
        print(f"Warning: during {span} the camera sits {distance:.1f}px from where it is for "
              "the rest of the clip. It moved, perhaps knocked while the markers went in or "
              "out. Every mark would be off by that much against tracked positions. Re-run "
              "this and `track` with --stabilize, which corrects for it.")


def _pick_surface(reference, existing=None):
    from .pointpicker import label_keypoints

    names = [f"rope {i}" for i in range(1, 6)]
    placed = label_keypoints(reference, names, title="Click 3-5 points along the surface rope, "
                             "spread across the frame (s=skip, Enter=finish).", existing=existing)
    if placed is None:
        raise SystemExit("Cancelled while clicking the rope.")
    surface = [placed[name] for name in names if placed.get(name) is not None]
    if len({p[0] for p in surface}) < 2:
        raise SystemExit("The rope needs at least two points spread across the frame; nothing was saved.")
    return surface


def _run_calibrate(args) -> None:
    from .calibration import (
        Calibration, bend_report, calibration_path, coincident_lines, reference_line_from_clicks,
        ruler_report,
    )
    from .frames import frame_size
    from .pointpicker import label_keypoints
    from .tracking import calibration_reference, project_reference_cache

    # Fail before building the reference image or opening any window.
    mark_lists = _mark_lists(args)
    frames = _frame_range(args)
    if args.out_json is None:
        args.out_json = calibration_path(args.input_video)
    if args.under_rope:
        if len(args.line) != 2:
            raise SystemExit("--under-rope needs two --line names: the floor lines on either side "
                             "of the rope you swam beneath.")
        args.surface = True
    lens = None
    if args.lens_focal:
        from .lens import FlatPort

        width, height = frame_size(args.input_video)
        lens = FlatPort(args.lens_focal, width / 2.0, height / 2.0)
    elif not args.no_lens:
        from .lens import lens_for_video

        lens = lens_for_video(args.input_video)
    print(f"Lens: undoing the underwater window's refraction (focal length {lens.focal:.0f} px)."
          if lens else "Lens: none known, so distances are interpolated between marks.")
    reference_kind = "stabilized" if args.stabilize else "median"
    previous = {}
    if args.edit:
        if not os.path.exists(args.out_json):
            raise SystemExit(f"--edit reopens the clicks saved in {args.out_json}, "
                             "which doesn't exist yet.")
        saved = Calibration.load(args.out_json)
        previous = {line.name: {f"{w:g}m": (x, y) for x, y, w in line.knots}
                    for line in saved.lines}
        previous["surface"] = {f"rope {i + 1}": point for i, point in enumerate(saved.surface)}
        if (saved.reference, saved.frames) != (reference_kind, frames):
            print("Note: those clicks were made on a different reference image "
                  f"({saved.reference}, frames {saved.frames or 'all'}); check each still "
                  "sits on its mark.")

    _ensure_parent(args.out_json)
    top = _ignored_rows(args.input_video)
    reference, plate = calibration_reference(args.input_video, frames, args.stabilize,
                                             args.max_samples, progress=True, ignore_above=top,
                                             cache_dir=project_reference_cache(args.input_video))
    if frames is not None:
        _check_calibration_frames(args, reference, plate, frames, top)

    lines = []
    for line_name, marks in zip(args.line, mark_lists):
        names = [f"{mark:g}m" for mark in marks]
        existing = {k: v for k, v in previous.get(line_name, {}).items() if k in names}
        title = (f"{line_name}: click where each floor line crosses the line you swam along, "
                 "starting from the wall you pushed off from (s = not visible)." if lens else
                 f"{line_name}: click each mark along this line (s = not visible here).")
        placed = label_keypoints(reference, names, title=title, existing=existing or None)
        if placed is None:
            raise SystemExit(f"Cancelled while labelling {line_name}.")
        line, reason = reference_line_from_clicks(line_name, placed, names, marks)
        if line is None:
            print(f"Skipping {line_name}: {reason}.")
            continue
        lines.append(line)
        print(f"{line_name}: {len(line.knots)} marks recorded.")

    if not lines:
        raise SystemExit(
            "No usable reference lines, so nothing was saved. Each line needs at least "
            "two visible marks whose real distances you know -- try different --marks."
        )
    # A known lens can give metric depth, so its normal calibration always includes the rope.
    surface = (_pick_surface(reference, previous.get("surface") or None)
               if args.surface or lens is not None else [])
    for first, second in coincident_lines(lines):
        print(f"Warning: '{first}' and '{second}' were clicked in the same places, so they "
              "are one line counted twice. The second line should run somewhere else in "
              "the frame, e.g. a row of markers at swimmer depth above a floor row.")
    if len(lines) == 1 and lens is None:
        print("One reference line: every reading comes from it whatever the swimmer's "
              "height in the frame, which is right for a level camera square-on to the "
              "lane. A second row of markers at swimmer depth would measure any tilt.")

    calibration = Calibration(
        lines=lines, frame_size=frame_size(args.input_video), video=args.input_video,
        reference=reference_kind, frames=frames, lens=lens, surface=surface,
        under_rope=args.under_rope, rope_offset=args.rope_offset, camera_depth=args.camera_depth,
        max_samples=args.max_samples,
    )
    if args.under_rope and len(lines) < 2:
        raise SystemExit("--under-rope needs both floor lines usable; nothing was saved.")
    calibration.save(args.out_json)
    print(f"Calibration saved to: {args.out_json}")

    if lens is not None:
        print("\nHow the marks fit the lens model:")
        for line in lines:
            print("\n".join(ruler_report(calibration, line)))
        where = "halfway between the two lines" if args.under_rope else f"along '{lines[0].name}'"
        print(f"\nYour lane ({where}) is {calibration.swimmer_distance():.1f} m from the camera.")
        if surface:
            print(f"Rope: the camera's leftover roll is {math.degrees(calibration.roll()):+.2f} degrees, "
                  "taken out of every reading.")
            if not args.under_rope and not args.rope_offset:
                print("Depth assumes the rope is at your lane's distance. If it borders your lane, "
                      "depth can be off by ~camera depth x half a lane / that distance (a few cm); "
                      "--rope-offset corrects it, and swimming beneath the rope (--under-rope) "
                      "removes it.")
        else:
            print("No rope clicked, so no depth below the surface: add --surface for it.")
    else:
        low, high = calibration.covered_image_x()
        print(f"Calibrated image-x range: {low:.0f}-{high:.0f}px (outside this is extrapolation).")
        if len(lines) >= 2:
            middle = (low + high) / 2
            print(f"Depth ambiguity at x={middle:.0f}px: "
                  f"{calibration.depth_ambiguity(middle):.2f}m between reference lines.")
        print("\nHow the marks check out against each other:")
        for line in lines:
            print("\n".join(bend_report(line)))
    print("\nTo see the lines and your clicked marks on the reference image:\n"
          f"  uv run python -m analysis overlay {args.input_video} <out.png> "
          f"--calibration {args.out_json} --still")


def _run_label(args) -> None:
    from .frames import frame_count
    from .groundtruth import labels_path, preset_names, sample_frames

    if args.sequence:
        a, b = args.sequence
        if args.frames or not 1 <= a <= b <= frame_count(args.input_video):
            raise SystemExit("Choose one sequence inside this video.")
        args.frames = list(range(a, b+1))
    if args.frames is not None and args.sample is not None:
        raise SystemExit("Give --frames or --sample, not both.")
    if args.landmarks:
        unknown = [name for name in args.landmarks if name not in LANDMARK_NAMES]
        if unknown:
            raise SystemExit(f"Unknown landmark name(s): {', '.join(unknown)}.")
        names = list(args.landmarks)
    elif args.side:
        names = preset_names(args.preset, args.side)
    else:
        names = DEFAULT_LABEL_SET

    out = args.out_csv or labels_path(args.input_video)
    targets = (sorted(set(args.frames)) if args.frames
               else sample_frames(frame_count(args.input_video), args.sample or 40))
    _label_frames(args.input_video, out, targets, names, args.redo, args.boxes)


def _label_frames(video, out, targets, names, redo=False, boxes_csv=None, *, initial=None):
    """For an expansion, preserve previous human answers and request only missing points."""
    import cv2
    import pandas as pd
    from . import pointpicker
    from .frames import frame_size
    from .groundtruth import box_view, follow_view, read_labels, write_labels
    from .review import FrameSource

    width, height = frame_size(video)
    labels = read_labels(out, width, height)
    if initial is not None and not os.path.exists(out):
        labels = initial
    todo = [f for f in targets
            if redo or any(name not in labels.get(f, {}) for name in names)]
    if not todo:
        if initial is None:
            print(f"All {len(targets)} frames already have {', '.join(names)} in {out}. "
                  "Use --redo to go through them again.")
        else:
            print(f"All {len(targets)} requested frames have hand labels for {', '.join(names)}.")
        return True
    if len(todo) < len(targets):
        print(f"Resuming: {len(targets) - len(todo)} of {len(targets)} frames are already labelled.")
    boxes = pd.read_csv(boxes_csv).set_index("frame") if boxes_csv else None

    requested = names
    source = FrameSource(video, display_width=width)  # full resolution
    done = 0
    try:
        for number in todo:
            if initial is not None:
                names = [k for k in requested if k not in labels.get(number, {})]
            image = cv2.cvtColor(source.get(number), cv2.COLOR_RGB2BGR)
            if boxes is not None:
                view = box_view(boxes.loc[number] if number in boxes.index else None, width, height)
            else:
                view = follow_view(labels, number, width, height)
            existing = {name: point for name, point in labels.get(number, {}).items()
                        if name in names}
            placed = pointpicker.label_keypoints(
                image, names, existing=existing, view=view,
                title=f"Frame {number}  ({done + 1} of {len(todo)} to go).  Label the swimmer "
                      "you're analysing; 'a' if they're not in view.",
            )
            if placed is None:
                break
            points = dict(labels.get(number, {}))
            for name in names:  # a point cleared with 'u' is removed, not kept from before
                if name in placed:
                    points[name] = placed[name]
                else:
                    points.pop(name, None)
            if points:
                labels[number] = points
            else:
                labels.pop(number, None)
            write_labels(out, labels, width, height)  # after every frame, so stopping loses nothing
            done += 1
            seen = sum(1 for name in names if points.get(name) is not None)
            print(f"frame {number}: {seen}/{len(names)} placed")
    finally:
        source.close()
    left = len(todo) - done
    print(f"Labelled {done} frame(s); saved to: {out}"
          + (f"\n{left} left. Run the same command again to carry on." if left else ""))
    return left == 0


def _run_evaluate(args) -> None:
    import pandas as pd

    from .analysis import kinematics
    from .frames import fps as video_fps
    from .frames import frame_size
    from .groundtruth import format_summary, labels_path, read_labels, score_tracking

    labels_csv = args.labels_csv or labels_path(args.input_video)
    if not os.path.exists(labels_csv):
        raise SystemExit(f"No labels at {labels_csv}. Make them with: "
                         f"python -m analysis label {args.input_video} --side left|right")
    if os.path.getmtime(args.input_video) > os.path.getmtime(labels_csv):
        print(f"Warning: {args.input_video} changed after the labels were made. If it was "
              "re-normalized with a different level, the labels no longer line up.")
    width, height = frame_size(args.input_video)
    rate = video_fps(args.input_video)
    labels = read_labels(labels_csv, width, height)
    boxes = pd.read_csv(args.boxes_csv)
    table, summary = score_tracking(boxes, labels, rate, kinematics(boxes, rate), reach=args.reach)
    print(format_summary(summary))
    if args.out:
        _ensure_parent(args.out)
        table.to_csv(args.out, index=False)
        print(f"Frame-by-frame comparison saved to: {args.out}")


def _load_calibration(path: Optional[str], video: Optional[str]):
    """The calibration given, or else the clip's own at data/calibrations/<clip>.json."""
    from .calibration import Calibration, find_calibration

    if path is None:
        path = find_calibration(video)
        if path is not None:
            print(f"Using the clip's calibration: {path}")
    return Calibration.load(path) if path else None


def _run_analyze(args) -> None:
    import json

    import pandas as pd

    from .analysis import kinematics, summarize
    from .frames import fps as video_fps

    _ensure_parent(args.out_csv)
    if args.fps is None and args.video is None:
        raise SystemExit("Provide --fps or --video so the frame rate is known.")
    fps = args.fps if args.fps is not None else video_fps(args.video)

    calibration = _load_calibration(args.calibration, args.video)
    if not args.diagnostic and (calibration is None or not calibration.lens
                                or not calibration.lines or len(calibration.surface) < 2):
        raise SystemExit("Swim measurements need a metric ruler, lens and surface-rope calibration. "
                         "Use run for setup, or --diagnostic for tracking checks only.")

    boxes = pd.read_csv(args.boxes_csv)
    table = kinematics(boxes, fps, calibration=calibration,
                       smooth_window=args.smooth_window)
    table.to_csv(args.out_csv, index=False)
    print(f"Kinematics saved to: {args.out_csv}\n")
    print(json.dumps(summarize(table, fps, include_rhythm=args.box_rhythm), indent=2))
    if calibration is None:
        print("\nSpeeds are in px/s. Pass --calibration for metres, or compare the "
              "velocity fluctuation index, which is dimensionless.")


def _run_body_length(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from .analysis import body_length_series

    _ensure_parent(args.out_png)
    table = pd.read_csv(args.csv_path)
    lengths = body_length_series(table, chain=args.chain)
    finite = np.isfinite(lengths)
    if not finite.any():
        raise SystemExit("No frames had usable world landmarks.")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(table["frame"], lengths, lw=1)
    axes[0].set_xlabel("frame")
    axes[0].set_ylabel("body length (m)")
    axes[0].set_title("Body length over time")

    x_col = "nose_x" if "nose_x" in table.columns else None
    if x_col:
        axes[1].scatter(table[x_col][finite], lengths[finite], s=4)
        axes[1].set_xlabel("normalized image x")
        axes[1].set_ylabel("body length (m)")
        axes[1].set_title("Body length vs image position")
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=120)

    values = lengths[finite]
    print(f"body length: mean {values.mean():.3f}m  sd {values.std():.3f}m  "
          f"spread {values.max() - values.min():.3f}m over {finite.sum()} frames")
    print("A roughly flat line means the world landmarks are metrically consistent; "
          "drift with image position points at lens distortion or model failure.")
    print(f"Plot saved to: {args.out_png}")


def pick_level_line(video):
    from .normalize import median_frame
    from .pointpicker import label_keypoints

    names = ["a point near the left edge", "a point near the right edge"]
    placed = label_keypoints(median_frame(video), names,
                             title="Click two points far apart on the same horizontal rope, "
                                   "about equally far from the image centre.")
    if not placed or any(placed.get(name) is None for name in names):
        raise SystemExit("Levelling needs both points; nothing was written.")
    return [list(placed[name]) for name in names]


def main(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        from .workflow import run
        run(args)

    elif args.command == "mark-swim":
        from .swim_interval import mark_swims
        mark_swims(args.clips, args.step_seconds, args.settings)

    elif args.command == "validate-cadence":
        from .cadence import validate_cadence
        validate_cadence(args.counts)

    elif args.command == "validate-pose":
        from .validation import validate
        if args.poses and len(args.clips) != 1:
            parser.error("--poses needs exactly one clip.")
        if args.mask and (args.whole_clip or min(args.mask) < 1 or not 0 <= args.bridge_visibility <= 1
                          or args.bridge_seconds <= 0 or args.slope_ratio < 1):
            parser.error("Mask positive block sizes on a calibrated interval with valid bridge options.")
        validate(args)

    elif args.command == "experiment-pose":
        from .pose_experiment import experiment
        experiment(args)

    elif args.command == "tune-pose":
        from .pose_tuning import tune
        from .workflow import model_settings
        settings, model = model_settings(args)
        if not model:
            parser.error("tune-pose needs --model, KICK_POSE_MODEL or a model path in the settings")
        tune(args.clips, args.holdout, model, args.trials, settings, settings.get("tuning_weights"), args.seed)

    elif args.command == "normalize-video":
        from .normalize import info_path, normalize_video, roll_from_points

        if args.ignore_top is not None and not 0 < args.ignore_top < 1:
            raise SystemExit("--ignore-top is a fraction of the frame height, between 0 and 1.")
        _ensure_parent(args.output_video)
        level_line = None
        if args.level:
            level_line = pick_level_line(args.input_video)
            print(f"Camera roll from your line: {roll_from_points(*level_line):+.2f} degrees.")
        print("Normalizing (4K takes a few minutes)...")
        info = normalize_video(args.input_video, args.output_video, rotate=args.rotate,
                               level_line=level_line, tone_map=not args.no_tone_map,
                               ignore_top=args.ignore_top, width=args.width)
        print(f"Normalized video saved to: {args.output_video} ({info.width}x{info.height})")
        if info.tone_mapped:
            print("Converted from HLG HDR (BT.2020) to standard dynamic range (BT.709).")
        if info.rotation_deg:
            print(f"Rotated {info.rotation_deg:+.2f} degrees counter-clockwise to level it.")
        if info.ignore_above:
            print(f"Later stages will ignore rows above {info.ignore_above}.")
        print(f"Details saved to: {info_path(args.output_video)}")
        print("Use this exact file for every later stage so frame numbering stays consistent.")

    elif args.command == "track":
        _run_track(args)

    elif args.command == "calibrate":
        _run_calibrate(args)

    elif args.command == "review":
        from .association import keyframes_path
        from .review import run_review

        calibration = _load_calibration(args.calibration, args.input_video)
        key_file = args.keyframes or keyframes_path(args.input_video)
        saved = run_review(args.input_video, args.boxes_csv, key_file, calibration,
                           args.display_width, args.every)
        print(f"Saved keyframes to {key_file} and re-tracked boxes to {args.boxes_csv}."
              if saved else "Closed without saving.")

    elif args.command == "label":
        _run_label(args)

    elif args.command == "label-motion":
        from .label_motion import run
        run(args)

    elif args.command == "evaluate-track":
        _run_evaluate(args)

    elif args.command == "analyze":
        _run_analyze(args)

    elif args.command == "overlay":
        import pandas as pd

        from .overlay import draw_calibration_still, draw_overlay

        calibration = _load_calibration(args.calibration, args.input_video)
        if calibration is None and args.boxes is None:
            raise SystemExit("Give --calibration, --boxes, or both (the clip has no calibration "
                             "at data/calibrations/ yet).")
        _ensure_parent(args.out_video)
        if args.still:
            if calibration is None:
                raise SystemExit("--still draws a calibration's lines; pass --calibration.")
            if not args.out_video.lower().endswith((".png", ".jpg", ".jpeg")):
                raise SystemExit("--still writes a picture: give an output path ending .png")
            from .tracking import calibration_reference, project_reference_cache

            # Rebuilt exactly as calibrate built it, so the marks show under
            # their rings -- including markers only down for calibration.frames.
            reference, _ = calibration_reference(
                args.input_video, calibration.frames, calibration.reference == "stabilized",
                args.max_samples or calibration.max_samples, progress=True,
                ignore_above=_ignored_rows(args.input_video),
                cache_dir=project_reference_cache(args.input_video),
            )
            draw_calibration_still(reference, calibration, args.out_video, every=args.every)
            return
        draw_overlay(
            args.input_video,
            args.out_video,
            boxes=pd.read_csv(args.boxes) if args.boxes else None,
            calibration=calibration,
            every=args.every,
        )

    elif args.command == "export":
        import pandas as pd

        from .export import export_video

        _ensure_parent(args.out_video)
        export_video(args.input_video, pd.read_csv(args.boxes_csv), args.out_video, mode=args.mode,
                     width=args.width, zoom=args.zoom, hud=not args.no_hud,
                     calibration=_load_calibration(args.calibration, args.input_video))
        print(f"Saved {args.out_video}")

    elif args.command == "body-length":
        _run_body_length(args)

    elif args.command == "extract":
        from pathlib import Path
        from .cache import atomic_target, fingerprint, write_json
        from .pose_extraction import extract
        if args.pose_backend == "tracked" and not args.boxes:
            parser.error("--pose-backend tracked needs --boxes from the matching clip")
        with atomic_target(args.csv_path) as tmp:
            extract(
                args.input_video, str(tmp), args.model,
                normalize=not args.no_normalize, use_cpu=args.use_cpu, boxes_csv=args.boxes,
                crop_size=tuple(args.crop_size) if args.crop_size else None,
                include_world=not args.no_world, crop_scale=args.crop_scale,
                turn=args.rotate_crop, backend=args.pose_backend, crop_shift=args.crop_shift,
            )
        receipt = dict(version=1, video_sha256=fingerprint(args.input_video),
                       boxes_sha256=fingerprint(args.boxes) if args.boxes else None,
                       model_sha256=fingerprint(args.model), csv_sha256=fingerprint(args.csv_path),
                       source=args.pose_backend, backend=args.pose_backend,
                       backend_version=POSE_BACKENDS[args.pose_backend])
        if args.crop_size or args.crop_scale is not None or args.crop_shift or args.rotate_crop or args.no_world:
            receipt["extraction_options"] = dict(crop_size=args.crop_size, crop_scale=args.crop_scale,
                                                  crop_shift=args.crop_shift, rotate_crop=args.rotate_crop,
                                                  world=not args.no_world)
        write_json(Path(args.csv_path).with_suffix(".json"), receipt)
        print(f"Pose CSV saved to: {args.csv_path}")

    elif args.command == "annotate":
        from .annotate import annotate
        _ensure_parent(args.output_video)
        annotate(
            args.input_video,
            args.csv_path,
            args.output_video,
            visibility_threshold=args.visibility_threshold,
        )
        print(f"Saved {args.output_video}")

    elif args.command == "rank-visibility":
        _validate_duration_args(args)
        from .ranking import rank_by_visibility
        table = rank_by_visibility(
            args.csv_path,
            start_frame=args.start_frame,
            end_frame=args.end_frame,
            start_time=args.start_time,
            end_time=args.end_time,
            fps=args.fps,
            mapping_path=args.mapping,
        )
        print(table.to_string(index=False))
        if args.out:
            table.to_csv(args.out, index=False)
            print(f"\nSaved table to: {args.out}")


if __name__ == "__main__":
    main()
