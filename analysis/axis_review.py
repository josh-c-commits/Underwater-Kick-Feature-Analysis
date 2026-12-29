"""Silent crop review with synchronized hip traces and matched hidden-frame errors."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from . import frames
from .cache import Records, atomic_target, fingerprint
from .experiment_review import HEIGHT, WIDTH, Review
from .export import VideoOut
from .pose_experiment import BASE
from .reconstruction import AXIS_METHODS


def chart(name, times, hip, measured, paired):
    ink, muted, grid = "#122f43", "#455e70", "#dce6ec"
    colors = ["#2770aa", "#d35f27", "#00816e", "#7756a5"]
    fig = Figure(figsize=(10, HEIGHT / 100), dpi=200, facecolor="#f9fcfd")
    canvas = FigureCanvasAgg(fig)
    fig.text(.075, .954, name.replace("_", " ").title() + "    /    Hip trajectory",
             size=18, color=ink, weight="bold")
    fig.text(.075, .921, "Time from video start (s)     •     Calibrated pool coordinates", color=muted, size=11)
    axes = []
    for j, (bottom, title) in enumerate(((.70, "X   /   distance (m)"), (.49, "Y   /   depth (m)"))):
        ax = fig.add_axes([.085, bottom, .87, .15])
        axes.append(ax)
        good = np.isfinite(hip[:, j])
        t = times[good]
        # This display fit uses all clicks. The drift CSV holds separate leave-one-click-out results.
        poly = np.polynomial.Polynomial.fit(t, hip[good, j], 2)
        domain = np.linspace(t[0], t[-1], 250)
        ax.plot(times, measured[:, j], color=colors[0], lw=1.6, label="Observed track")
        ax.plot(domain, poly(domain), color=colors[1], ls="--", lw=1.7, label="Quadratic fit to clicks")
        ax.scatter(t, hip[good, j], s=22, ec="white", lw=.6, c=ink, label="Hand labels", zorder=4)
        ax.set_title(title, loc="left", color=ink, size=11, weight="bold")
        ax.set_xlim(times[0], times[-1])
        if j == 0:
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0,
                      frameon=False, ncol=3, fontsize=9, labelcolor=ink)
        else:
            ax.invert_yaxis()
    fig.text(.075, .393, "Hidden hip positions    /    RMSE in cm", size=15, weight="bold", color=ink)
    fig.text(.075, .36, "Same hand-labeled targets for every method within each gap length. Lower is better.",
             color=muted, size=10)
    rows = paired[paired.scope.eq("hip")]
    blocks = sorted(rows.block_frames.unique())
    pos = np.arange(len(blocks))
    for i, (field, title) in enumerate((("x_cm", "X   /   horizontal"), ("depth_cm", "Y   /   vertical"))):
        ax = fig.add_axes([.085 + .465*i, .132, .406, .156])
        ax.set_title(title, loc="left", size=11, weight="bold", color=ink)
        for k, method in enumerate(AXIS_METHODS):
            group = rows[rows.method == method].set_index("block_frames").reindex(blocks)
            ax.bar(pos + (k - 1.5)*.19, group[field], .17, color=colors[k], label=method)
        ax.set_xticks(pos, [f"{b} frame{'s' if b != 1 else ''}\nn = {n}"
                            for b, n in zip(blocks, group.common)])
        ax.set_ylim(0, max(1., float(rows[["x_cm", "depth_cm"]].max().max())*1.13))
    for ax in fig.axes:
        ax.grid(axis="y", color=grid, lw=.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, labelsize=9, length=0, pad=6)
    fig.legend(fig.axes[-1].containers, ["Linear", "Lomb–Scargle", "Quadratic", "Cubic"],
               ncol=4, loc="lower center", bbox_to_anchor=(.5, .012), frameon=False, labelcolor=ink)
    canvas.draw()
    img = cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    return img, [a.get_position().bounds for a in axes]


def render(data, raw, correct, tr, fits, paired, folder):
    folder = Path(folder)
    png, video = folder / "hip-axes.png", folder / "review.mp4"
    records = Records(folder / "review.json")
    inputs = [fingerprint(f) for f in (folder/"recipe.json", __file__,
                                      Path(__file__).with_name("experiment_review.py"))]
    if records.current("video", inputs, [png, video]):
        return
    direct = fits["direct"][0]
    measured = direct.loc[direct.landmark == tr.hip, ["x_m", "depth_m"]].to_numpy()
    img, axes = chart(data.name, tr.times, tr.truth[tr.hip], measured, paired)
    with atomic_target(png) as tmp:
        if not cv2.imwrite(str(tmp), img):
            raise OSError(f"Failed to write {png}")
    panel = cv2.resize(img, (1000, HEIGHT), interpolation=cv2.INTER_AREA)
    review = Review(data, raw, data.turn, BASE, "MODEL CROP  /  LINEAR PREVIEW")
    with atomic_target(video) as tmp:
        writer = VideoOut(str(tmp), WIDTH + panel.shape[1], HEIGHT, data.rate)
        try:
            n = 0
            for n, frame in frames.iter_frames(data.video):
                view = panel.copy()
                u = (tr.times[n-1] - tr.times[0]) / np.ptp(tr.times)
                for x, y, w, h in axes:
                    col = round((x + u*w) * view.shape[1])
                    cv2.line(view, (col, round(HEIGHT*(1-y-h))), (col, round(HEIGHT*(1-y))),
                             (111, 144, 8), 2, cv2.LINE_AA)
                writer.write(np.hstack([review.draw(n-1, correct(frame)), view]))
            if n != len(tr.times):
                raise ValueError("Incomplete synchronized review.")
        finally:
            writer.close()
    records.done("video", inputs, [png, video])
