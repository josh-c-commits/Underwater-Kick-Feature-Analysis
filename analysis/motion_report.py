"""Build an offline HTML report and complete trial archive from frozen dense-study outputs."""
from __future__ import annotations

import argparse
from base64 import b64encode
from html import escape
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .cache import atomic_target, read_json
from .motion_inputs import WORK
from .motion_tables import combine
from .pose_cache import ROOT
from .pose_experiment import write_csv
import re

TITLES = dict(stable="Current stable", tracked="Single pass", control="Two-parameter",
              joint="Joint Bayesian", maximin="Space filling", coverage="Coverage rule")
CLIPS = {"josh_front_01": "Front 01", "josh_back_01": "Back 01"}
TEAL, NAVY, GOLD, RED = "#007768", "#112e45", "#af5b0b", "#ae3546"
STYLE = """
*{box-sizing:border-box}body{background:#eff4f5;color:#142e41;margin:0;font:16px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
article{max-width:1130px;margin:auto;padding:3.8rem 5.5%;background:white}
h1,h2,h3{line-height:1.15;letter-spacing:-.028em}h1{font-size:clamp(2rem,5vw,3.8rem);margin:.7em 0 .4em}
h2{font-size:1.8rem;margin:2.5em 0 .8em;border-top:2px solid #dce6e9;padding-top:1.25em}
h3{margin-top:1.9em;font-size:1.17rem}p,li{max-width:80ch}a{color:#006a68;text-decoration-thickness:1px}
nav{display:flex;flex-wrap:wrap;gap:.55em 1.4em;padding:1em 0}nav a{font-size:.9em}
.kicker{font-weight:750;font-size:.78rem;letter-spacing:.16em;color:#007768}
.lead{font-size:1.17rem}.callout{padding:1.1rem 1.3rem;border-left:4px solid #007768;background:#eff8f6}
.scroller{overflow:auto;max-height:600px;margin:1.1em 0 1.8em}table{border-collapse:collapse;font-size:.86rem;width:100%;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{text-align:right;padding:.52em .8em;border-bottom:1px solid #e0e9eb}thead{background:#19374c;color:white;position:sticky;top:0}
tr:nth-child(even){background:#f2f7f8}td:first-child,th:first-child{text-align:left}
img{max-width:100%;height:auto}details{margin:1.3em 0}summary{font-weight:650;color:#006c62;cursor:pointer}
code,pre{font: .9rem/1.5 ui-monospace,monospace}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f8f9;padding:1em}
.small{font-size:.9rem;color:#486278}figure{margin:1.2em 0}figcaption{font-size:.9em;color:#486278}
@media print{body,article{background:white;margin:0;padding:0}article{max-width:100%}h2,h3{break-after:avoid}
table{font-size:7.5pt}tr,figure{break-inside:avoid}.scroller{overflow:visible;max-height:none}nav{display:none}thead{position:static}}
"""


class Page:
    def __init__(self):
        self.parts, self.links = [], []

    def p(self, text, style=""):
        self.parts.append(f'<p class="{style}">{escape(text)}</p>')

    def section(self, title, short):
        i = len(self.links)+1
        self.parts.append(f'<h2 id="s{i}">{i:02} &nbsp; {escape(title)}</h2>')
        self.links.append(f'<a href="#s{i}">{i:02} {escape(short)}</a>')

    def h(self, title):
        self.parts.append("<h3>"+escape(title)+"</h3>")

    def table(self, table, cols=None, *, title="", digits=3):
        if cols:
            table = table[list(cols)].rename(columns=cols)
        body = table.to_html(index=False, border=0, justify="right", na_rep="—",
                             float_format=lambda f: f"{f:.{digits}f}")
        html = '<div class="scroller">'+body+'</div>'
        if title:
            html = "<details><summary>"+escape(title)+"</summary>"+html+"</details>"
        self.parts.append(html)

    def figure(self, fig, note):
        image = BytesIO()
        fig.savefig(image, format="png", dpi=155, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        uri = b64encode(image.getvalue()).decode()
        self.parts.append(f'<figure><img alt="{escape(note)}" src="data:image/png;base64,{uri}">'
                          f'<figcaption>{escape(note)}</figcaption></figure>')

    def save(self, path):
        html = ('<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width,initial-scale=1">'
                '<title>Underwater motion | Dense label study</title><style>'+STYLE+'</style>'
                '<article><div class="kicker">UNDERWATER KICK ANALYSIS &nbsp; / &nbsp; DENSE LABEL STUDY</div>'
                '<h1>Tracking the swimmer through missing poses</h1>'
                '<nav>'+"".join(self.links)+'</nav>'+"".join(self.parts)+'</article></html>')
        with atomic_target(path) as temp:
            temp.write_text(html, encoding="utf-8")


def panels(n=2, height=3.2):
    fig, axes = plt.subplots(n, 1, figsize=(10.6, height*n), constrained_layout=True, squeeze=False)
    for ax in axes[:, 0]:
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines.bottom.set_color("#a4b8bf")
        ax.tick_params(axis="both", colors="#486278", labelsize=9)
        ax.grid(axis="y", color="#d7e4e6", linewidth=.65)
        ax.set_axisbelow(True)
    return fig, axes[:, 0]


def scores(page, table):
    display = table.copy()
    display["arm"] = display.arm.map(TITLES)
    display["clip"] = display["clip"].map(CLIPS)
    display["used"] = display.pairs.astype(str)+"/"+display.eligible.astype(str)
    for k in ("position", "x", "depth"):
        display[k+"_supported_rmse"] *= 100
    display["coverage"] *= 100
    page.table(display, dict(clip="Swim", arm="Method", error="Loss", used="Pairs", coverage="%",
          position_supported_rmse="Position cm", x_supported_rmse="X cm", depth_supported_rmse="Depth cm",
          speed_supported_rmse="Speed m/s", regular_speed="Regular m/s"))
    page.table(display, dict(clip="Swim", arm="Method", pose="Pose", visible_pairs="Visible pairs",
          clean="Clean track", position_observed="P obs", position_reconstructed="P filled",
          position_unsupported="P missing", speed_observed="S obs", speed_reconstructed="S filled",
          speed_unsupported="S missing", regular_supported="Regular S", gap="Gap penalty", penalized="With gap"),
          title="Support, failures and gap costs for every method")
    page.p("P counts labeled positions and S counts speed intervals. Filled intervals include at least one "
           "reconstructed frame. A supported observation in a fitted trajectory can still be smoothed. "
           "The regular column measures intervals between consecutive regular clicks with complete support.", "small")


def subset_tables(page, folder, names):
    rows, paired, worst = [], [], []
    for name in names:
        matches = pd.read_csv(folder/"matched.csv")
        paired.append(matches[(matches["clip"] == name) & matches.comparison.isin(["stable+joint","stable+coverage"])])
        for arm in ("stable", "joint", "coverage"):
            path = folder/name/arm
            if not path.is_dir():
                continue
            x = pd.read_csv(path/"subsets.csv")
            x = x.loc[(x.part == "all") | (x.subset == "all") | (x.part == "hip_speed")].copy()
            rows.append(x.assign(clip=CLIPS[name], method=TITLES[arm]))
            t = pd.read_csv(path/"positions.csv")
            t["cm"] = 100*np.hypot(t.x_m-t.truth_x_m, t.depth_m-t.truth_depth_m)
            worst.append(t.nlargest(4, "cm").assign(clip=CLIPS[name], method=TITLES[arm]))
    page.table(pd.concat(paired), dict(clip="Clip", comparison="Pair", arm="Method", position_m_n="P n",
               position_m_rmse="P m", speed_m_s_n="S n", speed_m_s_rmse="S m/s",
               regular_speed_n="Reg n", regular_speed_rmse="Reg m/s"),
               title="Head-to-head errors on exactly the same targets")
    page.table(pd.concat(rows), dict(clip="Clip", method="Method", subset="Set", part="Landmark",
               n="Targets", supported="Used", recovered="Filled", x_rmse="X m", y_rmse="Depth m",
               rmse="RMSE m or m/s"), title="Every joint, sampling group and speed interval length")
    page.table(pd.concat(worst), dict(clip="Clip", method="Method", frame="Frame", landmark="Landmark",
               cm="Error cm", estimate="Estimate"), title="Largest supported position misses to inspect in the videos")


def paired_positions(page, directory, name):
    """Separate quality on shared targets from gains and losses of support."""
    samples = []
    for arm in ("stable", "joint"):
        t = pd.read_csv(directory/name/arm/"positions.csv")
        t = t.set_index(["frame", "landmark"])
        samples.append(((t.x_m-t.truth_x_m)**2+(t.depth_m-t.truth_depth_m)**2).rename(arm))
    table = pd.concat(samples, axis=1)
    records = []
    for part, group in [("all", table), *table.groupby(level="landmark")]:
        common = group.dropna()
        gained = group.loc[group.stable.isna(), "joint"].dropna()
        lost = group.loc[group.joint.isna(), "stable"].dropna()
        rmse = lambda v: 100*np.sqrt(v.mean())
        records.append(dict(part=part, n=len(common), stable=rmse(common.stable), joint=rmse(common.joint),
                            gained=len(gained), gain_cm=rmse(gained), lost=len(lost), lost_cm=rmse(lost)))
    frame = pd.DataFrame(records)
    write_csv(directory/name/"support-changes.csv", frame)
    first = frame.iloc[0]
    page.p(f"On {first.n:,.0f} identical hand labels, position error changed from "
           f"{first.stable:.2f} to {first.joint:.2f} cm. The fitted choice added "
           f"{first.gained:.0f} previously unavailable positions and lost {first.lost:.0f}. "
           + (f"The added positions had {first.gain_cm:.2f} cm RMSE." if first.gained else ""))
    page.table(frame, dict(part="Joint", n="Shared", stable="Stable cm", joint="Bayesian cm",
                           gained="Added", gain_cm="Added cm", lost="Lost", lost_cm="Lost cm"),digits=2)


def paths(page, root, name):
    fig, axes = panels(3, 2.28)
    for ax, (part, column, label) in zip(axes, [("hip", "x_m", "Hip position along pool (m)"),
                                               ("hip", "depth_m", "Hip depth (m)"),
                                               ("ankle", "depth_m", "Ankle depth (m)")]):
        for arm, c in (("stable", GOLD), ("joint", TEAL)):
            table = pd.read_csv(root/name/arm/"positions.csv")
            t = table.loc[table.landmark.str.endswith("_"+part)]
            ax.plot(t.time_s, t[column], color=c, label=TITLES[arm], lw=1.55)
        ok = t["truth_"+column].notna()
        fill = t.input_support.eq("reconstructed")
        ax.scatter(t.time_s[fill], t[column][fill], color=TEAL, s=11, marker="D", label="Gap fit")
        ax.scatter(t.time_s[ok], t["truth_"+column][ok], color=NAVY, s=8, label="Hand click", zorder=4)
        ax.set_xlim(t.time_s[ok].min()-.05, t.time_s[ok].max()+.05)
        ax.set_title(label, loc="left", color=NAVY, fontsize=10, weight="bold")
        if column == "depth_m":
            ax.invert_yaxis()
    axes[0].legend(frameon=False, ncol=4, fontsize=8, loc="lower right", bbox_to_anchor=(1., 1.))
    axes[-1].set_xlabel("Time from first video frame (seconds)")
    page.figure(fig, CLIPS[name]+". Lines break at unsupported positions. Depth increases downward. "
                "Green diamonds identify gap estimates, including frames with no click.")


def diagnostic_page(page, checks):
    page.section("What the clicks can establish", "Labels")
    page.p("Front has 236 labeled frames and 1,415 coordinates across six landmarks. Back has "
           "192 frames and 1,152 coordinates. Front frame 32 lacks an ankle click. All other queued "
           "positions were placed. The reviewer confirmed that the last point was the ankle in both "
           "swims, although the old picker stored it as foot_index. Only the reviewed rows were "
           "copied. None of the 427 final-point clicks matched an inherited toe label. Original files are intact.")
    page.p("Front uses the left side from frames 32–459. Back uses the right side from 48–523. "
           "These are inclusive intervals after excluding nine frames from departures 23 and 39. "
           "The regular sample is roughly 10 Hz. Other labels concentrate near proposed reversals and "
           "within one dense second. These overlapping subsets do not represent independent samples.")
    intervals = []
    for n, label in CLIPS.items():
        b = checks/n/"baseline"
        t = pd.read_csv(b/"speeds.csv")
        for step, group in t.groupby(t.end_frame-t.start_frame):
            x = group.truth_mean_m_s
            e = x-group.mean_m_s
            intervals.append(dict(clip=label, frames=step, intervals=len(x), supported=e.count(),
                                  backward=(x < 0).sum(), minimum=x.min(), maximum=x.max(),
                                  rmse=np.sqrt((e**2).mean())))
    page.table(pd.DataFrame(intervals), dict(clip="Swim", frames="Frames apart", intervals="Labels", supported="Used",
              backward="Backward", minimum="Min m/s", maximum="Max m/s", rmse="Stable RMSE m/s"))
    page.p("The hand-label speed points backward in 21 of 235 Front intervals and 15 of 191 Back "
           "intervals. The regular 10 Hz comparison has zero backward intervals for either swim. A 1 cm "
           "difference in click error contributes roughly 0.60 m/s across one frame and 0.10 m/s across "
           "six. Click variation, real hip motion and camera correction can all contribute. Keeping the "
           "same speed definition exposes this uncertainty. A lower loss alone cannot validate instantaneous speed.",
           "callout")
    page.section("Which tracking changes helped", "Tracking")
    page.p("Manual seeds still specify identity. Straight, fully visible frames supply a reference "
           "silhouette area. The adaptive trial updates that reference with 20% of each trusted new area. "
           "Grouping lets several small foreground pieces compete as one swimmer. A clean box alone "
           "does not verify the swimmer’s identity or the landmark location.")
    track_tables, matched_tables, clean = [], [], []
    for name, label in CLIPS.items():
        track_tables.append(pd.read_csv(checks/name/"tracks.csv").assign(clip=label))
        matched_tables.append(pd.read_csv(checks/name/"shared.csv").assign(clip=label))
    for name, label in {**CLIPS, "josh_back_02":"Back 02"}.items():
        clean.append(pd.read_csv(ROOT/"reliability"/name/"association.csv").assign(clip=label))
    page.table(pd.concat(track_tables), dict(clip="Swim",track="Tracker",coverage="Pair fraction",n="Positions",
               position="RMSE m", intervals="Intervals",speed="RMSE m/s",gap="Gap",loss="With gap"))
    page.p("The combined diagnostic joined a group of 15 pieces at Front frame 9. Although that frame "
           "precedes scoring, the tracker carries information forward. Grouping and adapting together "
           "raised Front error to 14.35 cm. At Back the corresponding change raised coverage from "
           "58.2% to 73.7% and raised supported position error from 5.68 to 8.20 cm. For the joint search, "
           "the grouped policy uses only proposals inside the scoring interval. It equals adaptive alone "
           "on Front and uses the 67 in-interval groups on Back.")
    page.table(pd.concat(matched_tables), title="Tracker comparisons restricted to identical hand labels and speed intervals")
    page.table(pd.concat(clean), title="Every association variant, clean-frame gains and losses, merges and conflicts")
    page.p("The uncertainty trigger is the magnitude of two smoothed centroid standard deviations divided "
           "by body length. Only the 2% trigger produced additional accepted seeds, at Back 02 frames "
           "66 and 401. At 2.5% and 3% none survived. The ordinary gap method found frame 401. "
           "Back 02 has no metric labels. Its original, 2% seed and adaptive variants yielded 359, "
           "445 and 447 accepted pairs respectively in 547 frames. This does not establish location accuracy.")
    page.section("Identity during overlap", "Two candidates")
    page.p("The direct Full LiteRT landmark network gives one skeleton per crop. The separate Tasks "
           "graphs returned up to two candidates. We compared the existing visible-point center, a "
           "nearest reliable hip-and-shoulder guide, and a path that also penalizes abrupt changes "
           "between frames. A second pose can duplicate the same swimmer. Merge and conflict flags "
           "still exclude a frame from measurements.")
    results, choices, pairs = [], [], []
    for name, label in CLIPS.items():
        archive = next((WORK/"overlap"/name).glob("*/scores.csv")).parent
        results.append(pd.read_csv(archive/"scores.csv").assign(clip=label))
        choices.append(pd.read_csv(archive/"choices.csv").assign(clip=label))
        pairs.append(pd.read_csv(archive/"matched.csv").assign(clip=label))
    page.table(pd.concat(results), dict(clip="Swim", arm="Selector", clean_pairs="Pairs",
               position_observed="P used", position_supported_rmse="RMSE m", speed_observed="S used",
               speed_supported_rmse="RMSE m/s"))
    page.p("On 1,020 identical Front positions, VIDEO selection by the path reduced error from "
           "36.28 to 4.66 cm. The nearest torso alone accounts for almost all of that improvement. "
           "On 315 identical Back positions the error stayed at 61.92 cm. Of the 33 Back frames "
           "with two returned candidates and tracking problems, only five had both usable torsos "
           "and a usable guide. No competing selector was promoted.")
    page.table(pd.concat(choices), title="Candidate availability, duplicate warnings and changed choices")
    page.table(pd.concat(pairs), title="Matched comparisons across backends and selectors")
    page.section("When to trust a detection", "Confidence")
    page.p("We fit one model per axis and joint on the opposite swim’s stable pilot. Constant variance "
           "ignores confidence. Three nonnegative curves use powers ½, 1 and 2 of the shortfall from "
           "perfect confidence. The bin model estimates nine presence and visibility combinations with "
           "shrinkage toward the joint average. The likelihood score measures agreement between predicted "
           "uncertainty and actual pixel errors. Smaller is better. It does not measure the accuracy of "
           "a reconstructed path.")
    calibration, fits, correlations = [], [], []
    for n, label in CLIPS.items():
        folder = checks/n/"confidence"
        calibration.append(pd.read_csv(folder/"calibration.csv").assign(clip=label))
        fits.append(pd.read_csv(folder/"results.csv").assign(clip=label))
        table = pd.read_csv(folder/"raw-errors.csv")
        table["error"] = np.hypot(table.dx, table.dy)
        for k, t in [("all",table), *table.groupby("part")]:
            corr = t[["visibility","presence","edge","motion","segment_error","error"]].corr(method="spearman")
            correlations.append(dict(clip=label, part=k, n=len(t), **corr.error.drop("error").to_dict()))
    page.table(pd.concat(calibration), dict(clip="Swim",model="Model",n="Labels",nll_px="Neg. log likelihood",
               within_sd="Within 1 SD", rms_px="Actual RMS px", predicted_rms_px="Predicted RMS px"))
    page.p("The square curve gave the lowest negative log likelihood on Front. Constant variance won "
           "on Back. The square curve underpredicted Front error and overpredicted Back error. "
           "Reliability varies with landmark and swim. The correlation table uses error magnitude "
           "and the scores before rejection. Positive visibility correlation means higher visibility "
           "sometimes accompanied larger errors. Motion and anatomy signals are diagnostics here.")
    page.table(pd.DataFrame(correlations), title="Spearman correlations of raw pixel error with confidence, edge, motion and anatomy")
    fit = pd.concat(fits)
    page.table(fit[fit.method.isin(["direct","constant_soft_matched","linear_soft_matched","linear_soft_anatomy_matched"])],
               dict(clip="Swim",method="Matched-support method",position_m="RMSE m",speed_m_s="RMSE m/s",loss="With gap"))
    page.p("The anatomy term pulls segment lengths toward local estimates at weight 0.8, compared with "
           "1 each for standardized measurement and motion errors. With the linear variance curve and "
           "identical support, it reduced Front position error by about 0.45 mm but increased speed "
           "error by about 0.020 m/s. Back changed by less than a millimetre in position. Hard fits "
           "drop weak points. Soft fits may use them inside short brackets. Neither can certify a "
           "hidden knee as directly observed.")
    page.table(fit, title="All constant, curved, binned, hard, soft and anatomical variants, with and without filling")
    page.section("Which curve fits a gap", "Reconstruction")
    page.p("We hid consecutive blocks of 1, 5 or 11 frames before smoothing and frequency estimation. "
           "Each comparison uses identical originally observed labels that every listed model could "
           "recover. The spectral setting counts periods on each side of a gap. The original period "
           "estimate still comes from ankle depth relative to hip. A shorter flank can follow local "
           "timing changes. A longer one has more observations but assumes the motion stays similar.")
    partial, paired = [], []
    for name, label in CLIPS.items():
        t = pd.read_csv(checks/name/"masked.csv")
        common = t.dx.notna().groupby([t.frame,t.part,t.block]).transform("all")
        for (length, key, method), group in t.groupby(["block","part","method"]):
            f = group[common.loc[group.index]]
            partial.append(dict(clip=label, block=length, part=key.split("_")[-1], method=method,
                targets=len(group), recovered=int(group.dx.notna().sum()), n=len(f),
                x=100*np.sqrt((f.dx**2).mean()), depth=100*np.sqrt((f.dy**2).mean())))
        paired.append(pd.read_csv(checks/name/"matched.csv").assign(clip=label))
    m = pd.DataFrame(partial)
    write_csv(checks/"masked-summary.csv", m)
    picked = m[(m.block == 11) & m.part.isin(["ankle", "hip"])]
    fig, axes = panels(2, 2.5)
    names = ["linear","quadratic","cubic","lomb0.5","lomb","lomb2"]
    short = ["Linear","Quadratic","Cubic","Half period","One period","Two periods"]
    for part, ax in zip(("ankle","hip"), axes):
        idx = np.arange(len(names))
        for offset, label, col in ((-.18, "Front 01", TEAL), (.18, "Back 01", GOLD)):
            sub = picked[(picked.part == part) & (picked["clip"] == label)].set_index("method").loc[names]
            ax.bar(idx+offset, sub.depth, width=.34, label=label, color=col)
        ax.set_title(part.capitalize()+" depth RMSE in cm", loc="left", fontsize=10, color=NAVY, weight="bold")
        ax.set_xticks(idx, short)
        ax.legend(frameon=False, ncol=2, fontsize=8)
    page.figure(fig, "Eleven-frame gaps, about 0.18 seconds of hidden footage. Shorter bars are better.")
    page.p("The best ankle depth window was half a period on Front and two periods on Back. "
           "Linear hip X was competitive on both. On Front, 184 ankle targets were comparable, "
           "and on Back there were 68. Natural gaps are harder because weak tracking, partial "
           "visibility and unusual poses cause the missing observations.")
    page.table(picked, title="Eleven-frame hip and ankle results, including X, depth and recovery counts")
    page.table(m, title="All block lengths and landmarks in cm")
    page.table(pd.concat(paired), title="Matched masked results around candidate reversals and elsewhere")


def method_appendix(page):
    page.section("Methods, equations and reproduction", "Methods")
    page.p("The following appendix is a snapshot of docs/dense-motion-methods.md in this repository. "
           "All numerical settings are experimental. The standard speed, kick and fallback definitions are unchanged.")
    code = False
    lines = []
    def paragraph():
        if lines:
            if code:
                page.parts.append("<pre>"+escape("\n".join(lines))+"</pre>")
            else:
                text = " ".join(lines).replace(chr(96), "")
                text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
                page.p(text)
            lines.clear()
    for line in Path("docs/dense-motion-methods.md").read_text().splitlines():
        if line.startswith(chr(96)*3):
            paragraph()
            code = not code
        elif code:
            lines.append(line)
        elif line.startswith("# "):
            continue
        elif line.startswith("##"):
            paragraph()
            page.h(line.lstrip("# "))
        elif not line.strip():
            paragraph()
        else:
            if line.startswith(("- ","1. ","2. ","3. ")):
                paragraph()
            lines.append(line)
    paragraph()


def search_page(page, root):
    folder = root/"pooled"
    selection = read_json(folder/"selection.json")
    page.section("Optimization and stopping", "Search")
    page.p("The Bayesian optimizer proposed eight settings for each outer trial. Its inner grid tested "
           "20 cutoff pairs and 32 trajectory choices per swim. The score weights normalized position "
           "and interval speed equally. It has no explicit frame-count term. Missing predictions cost "
           "twice the training baseline’s supported error. The coverage variant re-ranks the same trials "
           "with a two-thirds minimum on each swim and a penalty for the time to the nearest observation.")
    page.p("Both the Bayesian and space-filling searches start with the same nine settings. The older "
           "optimizer keeps its own seven starts and its own target. Its internal score has a different "
           "scale. All three winners were replayed on the same six-landmark loss. The space-filling "
           "and two-parameter comparisons receive exactly as many outer trials as the corresponding "
           "Bayesian search. They need not consume equal processor time.")
    records, wins, histories = [], [], []
    for path in [folder, *sorted(root.glob("train-*"))]:
        cfg = read_json(path/"selection.json")
        train = " + ".join(CLIPS[n] for n in cfg["training"])
        history = pd.read_csv(path/"ledger.csv")
        joint = history[history.search.eq("ei_mcmc")]
        histories.append((train,history))
        records.append(dict(training=train, outer=cfg["budget"], inner=cfg["budget"]*640,
                            best=joint.best.iat[-1], step=int(joint.loc[joint.score.idxmin(),"step"]),
                            earlier=100*joint.relative_gain_20.iat[-21], later=100*joint.relative_gain_20.iat[-1],
                            stop=cfg["stop"]))
        from .motion_audit import parameters
        for k, arm in cfg["arms"].items():
            wins.append(dict(training=train, arm=TITLES[k], **parameters(arm)))
    page.table(pd.DataFrame(records), dict(training="Training", outer="Trials / arm", inner="Cells / swim",
               best="Best loss", step="First best", earlier="Prior 20 %", later="Last 20 %",stop="Stop"), digits=5)
    page.p("The stop requires at least 60 proposals and two non-overlapping 20-trial blocks with "
           "less than 1% improvement each. Reaching it is a practical plateau signal. It cannot "
           "prove that the lowest possible loss was found.")
    fig, axes = panels(len(histories), 2.15)
    for ax, (train, hist) in zip(axes,histories):
        for method, label, color in (("ei_mcmc","Bayesian", TEAL), ("maximin","Space filling", GOLD)):
            h = hist[hist.search == method]
            ax.plot(h.step,h.best,color=color,lw=2,drawstyle="steps-post",label=label)
        ax.set_title("Training on "+train, loc="left", fontsize=10, color=NAVY, weight="bold")
        ax.set_ylabel("Best loss")
        ax.legend(frameon=False, fontsize=8, ncol=2)
    axes[-1].set_xlabel("Completed outer trials")
    page.figure(fig,"Best training loss to date. Each fold has its own training-only normalization.")
    page.h("Selected settings")
    page.table(pd.DataFrame(wins), dict(training="Training",arm="Arm",track="Track",scale="Scale",
               forward="Forward",down="Down",warm="Warm",contrast="Contrast",presence="p",
               visibility="v",x="X",y="Depth",noise="Noise",anatomy="Link"), digits=4)
    page.p("For the stable family, shift is the fraction of the extra half-width allocated to that side. "
           "For single-pass crops, shift is a fraction of crop width. Noise and link only matter if the "
           "selected path says weighted. Lomb without a number uses one period on each side of the gap. "
           "The other two suffixes denote half and two periods.", "small")
    page.h("Sensitivity of the selected answer")
    t = pd.read_csv(folder/"sensitivity.csv")
    page.table(t[(t.multiple == 2) & (t.penalty_per_second.isin([0,2]))],
               dict(constraint="Coverage rule",penalty_per_second="λ / τ",admissible="Valid cells",
                    step="Trial",presence="p",visibility="v",x="X",y="Depth",min_coverage="Min pair fraction",
                    error="Error",loss="With penalty"), digits=4)
    page.p("Only the ratio λ/τ changes the linear penalty. The three coverage policies are no gate, "
           "two thirds on both swims, and two thirds plus a maximum half-second spacing including "
           "boundaries. All 36 scenarios below use the same Bayesian proposal history. A new search "
           "guided by a different objective could visit other settings.")
    page.table(t, title="All cost multipliers, gap weights, feasibility rules and winning cells", digits=5)
    page.table(pd.read_csv(folder/"thresholds.csv"), title="Best result at every presence and visibility pair", digits=5)
    page.table(pd.read_csv(folder/"axes.csv"), title="Best result with each ordered X and depth reconstruction", digits=5)
    for train, hist in histories:
        page.table(hist, title="Every outer trial and its best inner settings, training on "+train,digits=5)


def deliver(root, checks):
    # The narrative and frame references are specific to the reviewed recordings.
    if root.name != "e0f6b7e1813816cd" or checks.name != "2607009e81e97706":
        raise ValueError("This narrative describes the December two-swim study. Use motion_tables for new studies.")
    summary = combine(root)
    pooled = pd.read_csv(root/"pooled/training/scores.csv")
    held = pd.read_csv(root/"held.csv")
    page = Page()
    b = summary.loc["stable"]
    j = summary.loc["joint"]
    improvement = 100*(1-j.error/b.error)
    train = pooled.groupby("arm").error.mean()
    direction = lambda gain: "lower" if gain > 0 else "higher"
    gain = 100*(1-train.joint/train.stable)
    page.p(f"The joint Bayesian settings gave {abs(gain):.1f}% {direction(gain)} average loss when "
           f"selected and scored on both swims. Repeating the entire selection with each swim withheld "
           f"gave {abs(improvement):.1f}% {direction(improvement)} average loss relative to the current "
           "stable pipeline on those same held swims.", "lead")
    changes = held.pivot(index="clip", columns="arm", values="error")
    for k, label in CLIPS.items():
        a = changes.loc[k]
        method = TITLES[a.idxmin()]
        train_name = next(v for n,v in CLIPS.items() if n != k)
        page.p(f"On {label}, after training on {train_name}, the stable loss was {a.stable:.4f} "
               f"and the Bayesian loss was {a.joint:.4f}. {method} had the lowest available loss "
               f"({a.min():.4f}).")
    page.p("Treat this as a transfer check between two previously studied swims. There is one example "
           "of each orientation and no independent new swimmer. Keep the stable default while checking "
           "availability, label noise and performance on new footage. No production setting changed.", "callout")
    page.h("Recommendation")
    page.p("Keep the current stable extractor for ordinary runs. The two-parameter control had the "
           "lowest mean held loss by a small margin over stable, but it lost coverage and the best "
           "method changed between swims. The new joint method did not beat stable on either held swim. "
           "Its apparently strong pooled performance is a poor guide to its transfer.")
    page.p("The clearest result in favor of reconstruction is narrower. When we hid short, otherwise "
           "well-tracked blocks, harmonic fits helped recover vertical ankle motion. A real tracking "
           "failure is different. If the crop follows another swimmer or an ankle is misplaced by "
           "half a metre, a smoother may produce a plausible path through the wrong points.")
    page.section("How to read the results", "Results")
    page.p("Lower is better for loss and RMSE. Position is two-dimensional distance in physical units. "
           "X and depth are its components. Speed is average horizontal hip speed between labeled "
           "endpoints, with support required throughout. All RMSE columns below use available estimates. "
           "The loss also charges for missing estimates. Pairs counts only observed hip and ankle "
           "together on a clean track. A method can have low error on easy frames and miss difficult ones.")
    page.h("One swim withheld at a time")
    page.p("Each row applies choices learned from the other swim. These are the primary transfer results. "
           "The coverage rule constrains training, so a held-out swim can still fall below its threshold.")
    scores(page, held)
    table = summary.reset_index()
    table["arm"] = table.arm.map(TITLES)
    page.table(table, dict(arm="Method", swims="Folds",error="Mean loss",coverage="Pair fraction",
               position_supported_rmse="Position m",speed_supported_rmse="Speed m/s",regular_speed="Regular m/s"))
    page.p("Each fold receives equal weight. A fold with no feasible coverage choice has no row for that "
           "method. Compare the fold counts before interpreting the means.", "small")
    page.h("Why the speed results disagree")
    page.p("Across the two held swims, mean interval-speed RMSE fell from 0.911 to 0.793 m/s, yet "
           "the mean on the regular sample rose from 0.229 to 0.327 m/s. The regular sample reduces "
           "the influence of one-frame click differences. It also changes which intervals are supported. "
           "On Back’s 27 shared regular intervals, error fell from 0.216 to 0.176 m/s. But the "
           "15 additional regular intervals had 0.583 m/s error, enough to worsen the available-target "
           "average. Front’s shared regular intervals worsened from 0.233 to 0.248 m/s. There is no "
           "consistent case for improved instantaneous speed.")
    page.h("Where to look in the held-out videos")
    page.p("Start with Front frames 43–50 and 78. The new fit supplied many extra ankle positions "
           "at the start, and the miss at frame 44 reached 85.9 cm. Check Back frames 510 and 516, "
           "where the hip was about 51 and 56 cm off. On the shared Back positions the new fit was "
           "also less accurate. The support-change tables below separate these mechanisms.")
    for path in sorted(root.glob("train-*")):
        train_names = read_json(path/"selection.json")["training"]
        name = next(n for n in CLIPS if n not in train_names)
        page.h(CLIPS[name]+" held out")
        paired_positions(page,path/"held",name)
        paths(page,path/"held",name)
        subset_tables(page,path/"held",[name])
        training = pd.read_csv(path/"training/scores.csv")
        page.table(training, title="Within-fold training replay and complete component counts")
    page.h("Development on both swims")
    page.p("Both swims were used for this selection. These figures describe fit on familiar footage. "
           "Use the table above to judge transfer. The normalization scales differ across folds.")
    scores(page, pooled)
    subset_tables(page,root/"pooled"/"training",list(CLIPS))
    for name in CLIPS:
        page.h(CLIPS[name]+" development")
        paired_positions(page,root/"pooled"/"training",name)
        paths(page,root/"pooled"/"training",name)
    page.h("Where the pooled gain came from")
    page.p("Front accounted for the improvement. On 1,311 jointly supported positions, error fell "
           "from 7.31 to 5.77 cm. On 215 shared speed intervals, it fell from 0.867 to 0.797 m/s. "
           "On Back, the same comparison over 612 positions went from 5.69 to 5.87 cm. Speed error "
           "on 99 shared intervals fell from 0.925 to 0.911 m/s, while observed pair coverage "
           "fell from 277 to 157 frames. The aggregate loss hides this imbalance.")
    page.p("The pooled winner combines eligible-only grouping, a 2.12% wider stable square and "
           "a warmer color mix. The shift controls translate to about 0.54% of original crop width "
           "forward and 0.84% upward, before rounding and edge limits. It uses a square-root "
           "confidence curve and no segment penalty. The crop and color choices were optimized together, "
           "so this comparison cannot allocate a specific fraction of the gain to color.")
    page.p("The two-thirds rule with a linear penalty selected the same outer proposal. It relaxed "
           "visibility from 0.90 to 0.70 and selected direct positions. Back coverage rose to 337/476 "
           "and Front to 389/428. Even without a hard minimum, the same penalty selected the same "
           "solution in this history. Adding a half-second maximum spacing did not change that choice. "
           "This is evidence about these two clips and the tested settings only.")
    page.h("Frames worth reviewing")
    page.p("Inspect Front 40–53 for partial visibility, 61–68 for lower-leg jumps, and 79–80 for "
           "an apparent cross-swimmer pose. The stable ankle miss at frame 79 was 95.0 cm. The "
           "pooled fit’s worst supported ankle miss was 61.4 cm at frame 68. On Back, look at "
           "341–342 and 504–522. At frame 516 the pooled fit’s hip was 34.6 cm from the label. "
           "The videos show the selected settings with the original frame numbers.")
    page.h("What the regression tests caught")
    page.p("The review renderer converts calibrated positions back to pixels. Its first inverse formula "
           "applied an extra depth scaling when the surface rope was at a different distance than the swimmer. "
           "In a synthetic test a 1 m depth returned as 0.931 m. The corrected inverse adds back only "
           "the camera-depth offset before undoing the local scale. Both filmed swims use zero rope "
           "offset. This was a rendering issue. No stored measurements or optimizer scores changed.")
    page.p("A second test used labels on both sides but only reliable left-side measurements. It "
           "incorrectly expected four gap estimates. The production side is fixed per swim. The test "
           "now requires the two supported left-side estimates and verifies that the right-side points "
           "stay unavailable. A kick cannot borrow the opposite ankle to fill missing evidence.")
    from .motion_targets import replay as all_targets
    all_scores = all_targets(root)
    page.h("Do the older labels change the comparison?")
    page.p("The selection used the frozen set of reviewed six-point frames. Earlier hand labeling also "
           "supplied a nose and hip on 17 additional Front and 23 additional Back frames. A second "
           "replay includes all 2,647 compatible positions. No toe claim is transferred to the ankle. "
           "An extra hip splits a speed interval, giving 252 intervals on Front and 214 on Back. "
           "This check holds settings, scales and predictions fixed. The full rows appear in all-targets.csv.")
    extra = all_scores.loc[all_scores.scope == "held"].groupby("arm").all_loss.mean()
    page.p(f"Across held swims the mean with all compatible labels was {extra['stable']:.4f} for stable "
           f"and {extra['joint']:.4f} for the joint model. Adding the older labels left the conclusion "
           "unchanged in each fold.")
    page.table(all_scores, title="All compatible labels, including gaps and unsupported targets")
    search_page(page,root)
    diagnostic_page(page,checks)
    page.section("Evidence files and review videos", "Files")
    page.p("The report is self-contained. The project’s study directory contains the videos and exact "
           "numerical inputs and outputs. The ZIP contains the tabular and JSON results, excluding "
           "video and large raw network arrays. See the methods appendix for file descriptions.")
    for path in [root/"pooled", *sorted(root.glob("train-*"))]:
        scope = "training" if path.name == "pooled" else "held"
        for movie in sorted((path/scope).glob("*/*/review.mp4")):
            link = str(movie.relative_to(root))
            page.parts.append('<div><a href="'+escape(link)+'">'+escape(link)+'</a></div>')
    page.h("Other tracking reviews")
    for method, title in (("sigma_02", "Back 02 uncertainty-based seeds"), ("adaptive", "Back 02 adaptive area")):
        movie = ROOT/"reliability"/"josh_back_02"/method/"review.mp4"
        if movie.exists():
            page.parts.append(f'<div><a href="../../../reliability/josh_back_02/{method}/review.mp4">{title}</a></div>')
    page.h("Study identifiers")
    page.p(f"Search {root.name}. Diagnostic run {checks.name}. "
           "The saved inputs, training groups, model settings and code hashes identify the recordings "
           "and scoring implementations. Review files may also be inspected directly in the project.")
    method_appendix(page)
    page.save(root/"swim-study.html")
    archive(root, checks)
    portable_reviews(root)
    return root/"swim-study.html"


def portable_reviews(root):
    """Bundle the HTML and silent videos at portable relative paths."""
    html = (root/"swim-study.html").read_text()
    links = re.findall(r'href="([^"]+\.mp4)"', html)
    if len(links) != len(set(links)):
        raise ValueError("Duplicate review paths")
    with atomic_target(root/"swim-study-with-videos.zip") as tmp:
        with ZipFile(tmp, "w") as archive:
            for link in links:
                source = root/link
                dest = ("videos/" + link if not link.startswith("../") else
                        "videos/back_02/" + source.parent.name + "/review.mp4")
                html = html.replace('href="'+link+'"', 'href="'+dest+'"')
                archive.write(source, dest)
            archive.writestr("swim-study.html", html, compress_type=ZIP_DEFLATED)


def archive(root, checks):
    locations = [(root,"study"), (checks,"diagnostics"), (WORK/"overlap","overlap"),
                 (WORK/"snapshots","labels"), (Path("data/motion-labels/ankle"), "confirmed-ankles")]
    with atomic_target(root/"swim-results.zip") as tmp:
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5) as archive:
            for folder, dest in locations:
                for f in sorted(folder.rglob("*")):
                    if f.suffix in (".csv",".json") and ".pending-" not in str(f):
                        archive.write(f, dest+"/"+str(f.relative_to(folder)))
            for f in sorted((ROOT/"reliability").glob("josh*/*")):
                if f.name in ("association.csv","proposals.json","frames.csv","track-inputs.json","replay.csv"):
                    archive.write(f, "tracking/"+f.parent.name+"/"+f.name)
            archive.write("docs/dense-motion-methods.md", "methods.md")
            html = (root/"swim-study.html").read_text()
            html = re.sub(r'<a href="([^"]+\.mp4)">([^<]*)</a>', r'\2 (local video)', html)
            archive.writestr("study/swim-study.html", html)
            archive.write("data/motion-labels/README.md", "confirmed-ankles/README.md")
            for name in read_json(root/"recipe.json")["sources"]:
                for f in (Path("out")/name).glob("motion-foot_index.*"):
                    archive.write(f, "sampling/"+name+"/"+f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("checks",type=Path)
    args = p.parse_args()
    print(deliver(args.study,args.checks))
