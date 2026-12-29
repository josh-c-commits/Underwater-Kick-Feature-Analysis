"""Single-window, source-resolution motion labeling. No model coordinates enter the UI."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import groundtruth
from .review import FrameSource

WINDOW = "Swim labels"
WIDTH, TOP, BOTTOM = 1120, 74, 56
BG, WHITE, DIM = (33, 27, 21), (248, 248, 248), (204, 190, 175)
GREEN, YELLOW = (148, 239, 81), (65, 224, 255)


def caption(canvas, message, x, y, color=WHITE, size=.52, weight=1):
    cv2.putText(canvas, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)


def display_name(key):
    return key.removeprefix("left_").removeprefix("right_").replace("foot_index", "foot tip")


class Picker:
    """One mutable frame. All coordinates and undo snapshots are original image pixels."""
    def __init__(self, image, names, existing, title, view=None, editing=False):
        self.image, self.names, self.title = image, names, title
        self.points = {k: v for k, v in existing.items() if k in names}
        self.index = next((i for i, k in enumerate(names) if k not in self.points), 0)
        self.undo = []
        self.h, self.w = image.shape[:2]
        self.height = round(self.h * WIDTH / self.w)
        self.home = (0., 0., float(self.w))
        self.initial = self.home if view is None else (view[0], view[2], view[1]-view[0])
        self.view = self.initial
        self.dirty, self.base, self.press = True, None, None
        self.editing = editing

    def transform(self, x, y):
        left, top, width = self.view
        return (int(np.clip(round(left + x*width/WIDTH), 0, self.w-1)),
                int(np.clip(round(top + (y-TOP)*width/WIDTH), 0, self.h-1)))

    def viewport(self, x, y, width):
        width = min(self.w, max(32., width))
        self.view = (float(np.clip(x, 0, self.w-width)), float(np.clip(y, 0, self.h*(1-width/self.w))), width)
        self.base, self.dirty = None, True

    def zoom(self, x, y, factor):
        left, top, width = self.view
        new = min(self.w, max(32., width*factor))
        self.viewport(left+x*(width-new)/WIDTH, top+(y-TOP)*(width-new)/WIDTH, new)

    def place(self, point):
        self.undo.append((self.index, self.points.copy()))
        self.points[self.names[self.index]] = point
        if self.editing:
            self.index = min(self.index+1, len(self.names)-1)
        else:
            self.index = next((i for i in range(self.index+1, len(self.names))
                               if self.names[i] not in self.points), self.index)
        self.dirty = True

    def mouse(self, event, x, y, flags, _):
        inside = 0 <= x < WIDTH and TOP <= y < TOP+self.height
        if event == cv2.EVENT_MOUSEWHEEL and inside:
            delta = (flags >> 16) & 0xffff
            if delta:
                self.zoom(x, y, .82 if delta < 32768 else 1/.82)
        elif event == cv2.EVENT_LBUTTONDOWN and inside:
            self.press = x, y, self.view
        elif self.press is not None:
            px, py, (left, top, width) = self.press
            drag = abs(x-px)+abs(y-py) >= 5
            if event == cv2.EVENT_MOUSEMOVE and drag:
                self.viewport(left-(x-px)*width/WIDTH, top-(y-py)*width/WIDTH, width)
            elif event == cv2.EVENT_LBUTTONUP:
                if inside and not drag:
                    self.place(self.transform(x, y))
                self.press = None

    def key(self, code):
        if code in (10, 13):
            return "save"
        if code == 27:
            return "stop"
        k = chr(code).lower() if 0 <= code < 128 else ""
        if k == "b":
            return "back"
        if k in ("n", " "):
            self.index = min(self.index+1, len(self.names)-1)
        elif k == "p":
            self.index = max(0, self.index-1)
        elif k == "s":
            self.place(None)
        elif k == "a":
            self.undo.append((self.index, self.points.copy()))
            for name in self.names:
                self.points.setdefault(name, None)
        elif k == "c":
            self.undo.append((self.index, self.points.copy()))
            self.points.clear()
            self.index = 0
        elif k in ("u", "\b", "\x7f") and self.undo:
            self.index, self.points = self.undo.pop()
        elif k in ("r", "f"):
            self.viewport(*(self.home if k == "r" else self.initial))
        elif k in ("+", "=", "-"):
            self.zoom(WIDTH/2, TOP+self.height/2, 1.3 if k == "-" else 1/1.3)
        else:
            return None
        self.dirty = True
        return None

    def render(self):
        left, top, width = self.view
        scale = WIDTH/width
        if self.base is None:
            # Only resample the visible area on a view change. Clicks reuse it.
            self.base = np.full((TOP+self.height+BOTTOM, WIDTH, 3), BG, np.uint8)
            matrix = np.array([[scale, 0., -scale*left], [0., scale, -scale*top]])
            cv2.warpAffine(self.image, matrix, (WIDTH, self.height), dst=self.base[TOP:-BOTTOM],
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        canvas = self.base.copy()
        image = canvas[TOP:-BOTTOM]
        current = self.names[self.index]
        caption(canvas, self.title, 15, 25, WHITE, .63, 2)
        action = "Edit" if self.editing or current in self.points else "Place"
        prompt = f"{action}   {self.index+1}/{len(self.names)}   {current.replace('_', ' ')}"
        if len(self.points) == len(self.names):
            prompt = f"{display_name(current)}    Enter to save"
        caption(canvas, prompt, 720, 25, YELLOW, .61, 2)
        for i, key in enumerate(self.names):
            active = key == current
            status = "open" if key not in self.points else "hidden" if self.points[key] is None else "set"
            colour = YELLOW if active else GREEN if status == "set" else DIM
            caption(canvas, f"{display_name(key)}  {status}", 15+181*i, 57, colour, .49, 2 if active else 1)
            if self.points.get(key) is None:
                continue
            x, y = self.points[key]
            p = round((x-left)*scale), round((y-top)*scale)
            cv2.circle(image, p, 6, BG, 4, cv2.LINE_AA)
            cv2.circle(image, p, 6, colour, 2, cv2.LINE_AA)
            caption(image, display_name(key), p[0]+9, p[1]-6, BG, .46, 3)
            caption(image, display_name(key), p[0]+9, p[1]-6, colour, .46)
        caption(canvas, "Click to place    P / N previous / next point    S hidden    A rest hidden    U undo    C clear frame",
                15, len(canvas)-34)
        caption(canvas, "Enter save    B previous frame    Esc stop    +/- or scroll zoom    Drag pan    R full view    F follow",
                15, len(canvas)-11, DIM)
        self.dirty = False
        return canvas

    def run(self):
        cv2.setMouseCallback(WINDOW, self.mouse)
        while True:
            if self.dirty:
                cv2.imshow(WINDOW, self.render())
            key = cv2.waitKey(12)
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return "stop"
            if key != -1:
                action = self.key(key)
                if action:
                    return action


def label(video, out, targets, names, initial, size, review_frame=None):
    """Keep a single window open and read one frame ahead on a dedicated decoder thread."""
    width, height = size
    labels = groundtruth.read_labels(out, width, height) if Path(out).exists() else dict(initial)
    todo = [f for f in targets if any(k not in labels.get(f, {}) for k in names)]
    if review_frame is not None:
        todo = [review_frame] + [f for f in todo if f != review_frame]
    if not todo:
        print(f"{video} already has all requested labels.")
        return True
    source = FrameSource(video, display_width=width, cache_size=3)
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        with ThreadPoolExecutor(max_workers=1) as reader:
            drafts = {}
            i, editing = 0, review_frame is not None
            future = reader.submit(source.get, todo[0])
            while i < len(todo):
                frame = todo[i]
                image = cv2.cvtColor(future.result(), cv2.COLOR_RGB2BGR)
                future = reader.submit(source.get, todo[i+1]) if i+1 < len(todo) else None
                points = drafts.pop(frame, labels.get(frame, {}))
                view = groundtruth.follow_view(labels, frame, width, height)
                title = f"{Path(video).stem}    Frame {frame}    {i+1} / {len(todo)}"
                picker = Picker(image, names, points, title, view, editing)
                action = picker.run()
                if action == "stop":
                    return False
                if action == "back":
                    drafts[frame] = {k: v for k, v in points.items() if k not in names}
                    drafts[frame].update(picker.points)
                    if future is not None:
                        future.cancel()
                    i = max(0, i-1)
                    editing = True
                    future = reader.submit(source.get, todo[i])
                    continue
                saved = {k: v for k, v in points.items() if k not in names}
                saved.update(picker.points)
                if saved:
                    labels[frame] = saved
                else:
                    labels.pop(frame, None)
                groundtruth.write_labels(out, labels, width, height)
                i += 1
                editing = False
    finally:
        source.close()
        try:
            cv2.destroyWindow(WINDOW)
            cv2.waitKey(1)
        except cv2.error:
            pass  # Window closed by the user.
    print(f"Saved to {out}")
    return True
