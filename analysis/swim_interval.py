"""Review inclusive underwater boundaries directly on normalized source frames."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import frames
from .cache import fingerprint, read_json, write_json
from .observations import interval
from .pointpicker import _SwimPicker
from .review import FrameSource


class IntervalPicker(_SwimPicker):
    """Frame-only annotations, independent of the tracking seed and pose predictions."""

    def __init__(self, source, fps, count, name, saved, step, guard):
        self.name, self.guard = name, guard
        self.start = saved.get("start_frame")
        self.end = saved.get("end_frame")
        self.number = ""
        self.confirmed = False
        super().__init__(source, fps, count, 1, step, False, True)
        self.departure = saved.get("departure")
        self.fig.canvas.manager.set_window_title(f"Mark swim • {name}")
        self.fig.subplots_adjust(top=0.83, bottom=0.09, left=0.03, right=0.97)
        self.ax.set_axis_off()
        self.timeline = self.fig.add_axes([0.07, 0.045, 0.86, 0.025])
        self.fig.canvas.mpl_connect("button_press_event", self._seek)
        self._redraw()

    def _seek(self, event):
        if event.inaxes is self.timeline and event.xdata is not None:
            self._goto(round(event.xdata))

    def _goto(self, frame):
        self.number = ""
        self.frame = min(self.count, max(1, frame))
        self.ax.images[0].set_data(self.source.get(self.frame))
        self._redraw()

    def _problem(self):
        if not self.start or not self.end:
            return "Mark both start and end"
        if not 1 <= self.start <= self.end <= self.count:
            return "Start must be on or before end"
        if self.departure:
            _, first, _ = interval(self.count, self.fps, self.departure, self.guard, self.start, self.end)
            if first > self.end:
                return "End falls inside the push-off exclusion"
        return ""

    def _on_key(self, event):
        key = (event.key or "").lower()
        if self.editing is not None:
            return super()._on_key(event)
        if len(key) == 1 and key.isdigit():
            self.number += key
        elif key == "backspace":
            self.number = self.number[:-1]
        elif self.number and key == "enter":
            self._goto(int(self.number))
            return
        elif self.number and key == "escape":
            self.number = ""
        elif key == "s":
            self.start = self.frame
        elif key == "e":
            self.end = self.frame
        elif key == "enter":
            if not self._problem():
                self.confirmed = True
                self._finish()
                return
        elif key == "u":
            self.departure = None
        else:
            self.number = ""
            return super()._on_key(event)
        self._redraw()

    def _update_title(self):
        if not hasattr(self, "timeline"):
            return
        wall = "unset"
        if self.departure:
            wall = self.departure.get("push_off_frame", "already swimming")
        status = self._problem() or "Ready to save"
        if self.number:
            status = f"Go to frame {self.number} with Enter"
        if self.editing is not None:
            status = f"Jump seconds {self.editing}  Enter to set"
        self.ax.set_title(
            f"{self.name}     Frame {self.frame} / {self.count}    {(self.frame - 1) / self.fps:.3f} s"
            f"     Start {self.start or '—'}    End {self.end or '—'}    Wall {wall}\n"
            "S = first frame    E = last frame    Enter = save and continue    Esc = cancel\n"
            f"← / → one frame    ↓ / ↑ {self.step:g} s    J change jump    Type frame + Enter or click timeline\n"
            f"Optional    P feet leave wall    A already swimming    U clear wall     •     {status}",
            fontsize=11,
            pad=9,
        )
        ax = self.timeline
        ax.clear()
        ax.set_xlim(0.5, self.count + 0.5)
        ax.set_yticks([])
        if self.start and self.end and self.end >= self.start:
            ax.axvspan(self.start - 0.5, self.end + 0.5, color="#a2e6d6")
        for mark, color in ((self.start, "#006b54"), (self.end, "#ad5900"), (self.frame, "#0054ce")):
            if mark:
                ax.axvline(mark, color=color, lw=2)

    def _result(self):
        if self.confirmed and not self._cancelled and not self._problem():
            return dict(start_frame=self.start, end_frame=self.end, departure=self.departure)
        return None


def mark_swims(clips, step=1.0, settings="workflow.json"):
    from .workflow import clip_paths

    config = read_json(settings) if Path(settings).is_file() else {}
    for clip in clips:
        _, video, _ = clip_paths(clip)
        if not video.is_file():
            raise SystemExit(f"Normalize {clip} before marking frames.")
        path = Path("data/events") / (video.stem + ".json")
        original = read_json(path) if path.exists() else {}
        sha = fingerprint(video)
        if original.get("video_sha256", sha) != sha:
            raise SystemExit(f"Saved timing marks belong to another video. Check {path}.")
        count, rate = frames.frame_count(str(video)), frames.fps(str(video), default=np.nan)
        if count < 1 or not np.isfinite(rate) or rate <= 0:
            raise SystemExit(f"Missing video frame count or frame rate for {video}.")
        guard = original.get("guard_s", config.get("push_off_guard_s", 0.15))
        source = FrameSource(str(video))
        try:
            print(f"Marking {video.stem}, {count} frames", flush=True)
            marks = IntervalPicker(source, rate, count, video.stem, original, step, guard).run()
        finally:
            source.close()
        if marks is None:
            print(f"Cancelled. No changes to {path}.", flush=True)
            return
        if fingerprint(video) != sha or (read_json(path) if path.exists() else {}) != original:
            raise SystemExit(
                "The video or annotations changed during review. Reopen to avoid overwriting edits."
            )
        write_json(path, dict(original, **marks, video_sha256=sha))
        print(f"Saved {path}   frames {marks['start_frame']}–{marks['end_frame']} inclusive", flush=True)
