"""Figure: LCM-test mAP@0.5 per epoch for the CodaMal and YOLOv5m runs, with the epoch chosen on HCM validation
(test-independent) and the epoch chosen on the LCM test set. Data: per_epoch/*.csv (YOLOv5 logger, verified against
re-scoring, max difference 0.11) and epoch_selection.json."""
import csv, json, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
D = sys.argv[1]
sel = json.load(open(f"{D}/epoch_selection.json"))
BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#b5b5b5", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True, constrained_layout=True)
MV, MT = {}, {}
panels = [("CodaMal (batch 16)", [f"codamal_ep_s{s}_bs16" for s in range(5)]), ("YOLOv5m, CodaMal recipe", [f"base_ep_s{s}" for s in (1, 2, 3, 4)])]
for ax, (title, runs) in zip(axes, panels):
    for r in runs:
        rows = list(csv.DictReader(open(f"{D}/per_epoch/{r}.csv")))
        ep = [int(x["epoch"]) for x in rows]; te = [100 * float(x["test_mAP50"]) for x in rows]
        ax.plot(ep, te, color=GREY, lw=1.0, zorder=1)
        (ev, _), (et, _) = sel[r]["val_selected"], sel[r]["test_selected"]
        by_ep = dict(zip(ep, te)); vv, vt = by_ep[ev], by_ep[et]  # unrounded values from the per-epoch log
        MV.setdefault(title, []).append(vv); MT.setdefault(title, []).append(vt)
        ax.plot([ev, et], [vv, vt], color=INK2, lw=0.8, ls=":", zorder=2)
        ax.scatter([ev], [vv], s=34, color=BLUE, edgecolor="white", linewidth=1.2, zorder=4)
        ax.scatter([et], [vt], s=46, marker="^", color=ORANGE, edgecolor="white", linewidth=1.2, zorder=4)
    mv = st.mean(MV[title]); mt = st.mean(MT[title])
    ax.set_title(f"{title}: {len(runs)} seeds\nmean {mv:.1f} (HCM val) vs {mt:.1f} (LCM test), +{mt - mv:.1f}", fontsize=8, color=INK, loc="left")
    ax.set_xlim(20, 60); ax.set_ylim(30, 56); ax.set_xlabel("Epoch")
    ax.grid(axis="y", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
axes[0].set_ylabel("LCM test mAP@0.5")
h = [Line2D([], [], color=GREY, lw=1.0, label="LCM test score at each epoch (one line per seed)"),
     Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=6, label="epoch chosen on HCM validation (test-independent)"),
     Line2D([], [], marker="^", ls="", color=ORANGE, mec="white", ms=7, label="epoch chosen on the LCM test set")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=7)
for ext in ("pdf", "png"):
    fig.savefig(f"figures/fig_selection.{ext}", dpi=300, bbox_inches="tight")
print("ok")
