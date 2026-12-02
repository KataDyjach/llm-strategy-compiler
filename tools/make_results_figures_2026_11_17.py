"""Two figures for the results of stage two, written into the dissertation folder (PDF for LaTeX, PNG for viewing).
  fig_stage2_outcomes: the first submission of every task in every round at both levels, on the strategy's sample
                       (reproduces the reference, differs, stopped with an error); the state is shown by colour and by a mark.
  fig_stage2_performance: the four Sharpe ratios when the 25 characteristics are replaced by the level A output, by round, with the
                       reference value as a line.
Colours: categorical slots 1 and 2 of the palette of the chart guidance (#2a78d6, #eb6834), checked with its validator."""
import glob, json, re, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT.parent / "Claude outputs" / "dissertation" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
B = ROOT / "data/_build/answer_20261117"
d = json.loads((ROOT / "results/stage2/frozen2_pilot_20261112/outcomes.json").read_text())
R = {(r["row"], r["source"][-1].upper(), r["round"]): r for r in (json.loads(Path(f).read_text()) for f in glob.glob(str(ROOT / "data/_build/answer_20261116/recount/round*_row*.json")))}
names = {t: p["name"] for t, p in json.loads((B / "reading_synthesis.json").read_text())["per_task"].items()}
if len(d) != 560 or len(R) != 500: sys.exit("STOPPED: inputs incomplete")
def state(e):
    t = str(e["task"]); x = e["condition"][-1].upper()
    if e["outcome"] == "crashed": return "stopped"
    if t.startswith("L"): return "reproduces" if e["outcome"] == "equivalent" else "differs"
    return "reproduces" if R[(int(t), x, e["run"])].get("pass_sample") else "differs"
ST = {(str(e["task"]), e["condition"][-1].upper(), e["run"]): state(e) for e in d}
tasks = sorted({k[0] for k in ST}, key=lambda t: (t.startswith("L"), int(t.lstrip("L"))))
INK, MUTED, GRID, BLUE, ORANGE, SURF = "#0b0b0b", "#898781", "#e1e0d9", "#2a78d6", "#eb6834", "#ffffff"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})
def cell(ax, x, y, s):
    g = 0.08
    if s == "reproduces": ax.add_patch(Rectangle((x + g, y + g), 1 - 2 * g, 1 - 2 * g, facecolor=BLUE, edgecolor="none"))
    elif s == "differs":
        ax.add_patch(Rectangle((x + g, y + g), 1 - 2 * g, 1 - 2 * g, facecolor=SURF, edgecolor=ORANGE, linewidth=0.9, hatch="////"))
    else:
        ax.add_patch(Rectangle((x + g, y + g), 1 - 2 * g, 1 - 2 * g, facecolor="#f0efec", edgecolor="#c3c2b7", linewidth=0.6))
        ax.plot([x + 0.3, x + 0.7], [y + 0.3, y + 0.7], color=INK, lw=0.9); ax.plot([x + 0.3, x + 0.7], [y + 0.7, y + 0.3], color=INK, lw=0.9)
plt.rcParams["hatch.color"] = ORANGE; plt.rcParams["hatch.linewidth"] = 0.7
fig, axes = plt.subplots(1, 2, figsize=(6.3, 6.6), sharey=True, gridspec_kw={"wspace": 0.06, "left": 0.34, "right": 0.98, "top": 0.90, "bottom": 0.07})
for ax, lvl in zip(axes, "AB"):
    for i, t in enumerate(tasks):
        for k in range(1, 11): cell(ax, k - 1, len(tasks) - 1 - i, ST[(t, lvl, k)])
    ax.set_xlim(0, 10); ax.set_ylim(0, len(tasks)); ax.set_aspect("equal")
    ax.set_xticks([k - 0.5 for k in range(1, 11)]); ax.set_xticklabels(range(1, 11)); ax.xaxis.tick_top(); ax.tick_params(length=0)
    ax.set_xlabel("Round", labelpad=4, fontsize=7.5, color=MUTED); ax.xaxis.set_label_position("top"); ax.set_title(f"Level {lvl}", fontsize=9.5, pad=24)
    for s in ax.spines.values(): s.set_visible(False)
axes[0].set_yticks([len(tasks) - 1 - i + 0.5 for i in range(len(tasks))]); axes[0].set_yticklabels([{"L2": "Panel task", "L3": "Estimation task", "L4": "Portfolio task"}.get(t) or f"{t}  {names[t]}".replace(" x ", " \u00d7 ") for t in tasks])   # 18 Nov: the terms of chapter 4
h = [Rectangle((0, 0), 1, 1, facecolor=BLUE, edgecolor="none"), Rectangle((0, 0), 1, 1, facecolor=SURF, edgecolor=ORANGE, hatch="////", linewidth=0.9), Rectangle((0, 0), 1, 1, facecolor="#f0efec", edgecolor="#c3c2b7", linewidth=0.6)]
fig.legend(h, ["reproduces the reference", "runs with a different output", "no valid output"], loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.66, 0.005), handlelength=1.2, columnspacing=1.4)
for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_stage2_outcomes.{ext}", dpi=220)
plt.close(fig)
# ---- performance by round, characteristics replaced by the level A output
P = {}
for f in glob.glob(str(ROOT / "results/stage2/substitution/oracle_1_L1_a_all_r*_2026*/summary.json")):
    P[int(re.search(r"_r(\d+)_2026", f).group(1))] = json.loads(Path(f).read_text())["statistics"]
if len(P) != 10: sys.exit("STOPPED: performance runs incomplete")
KEYS = (("spread_gross_sharpe", "Spread portfolio, gross"), ("spread_net_sharpe", "Spread portfolio, net"), ("tangency_gross_sharpe", "Tangency portfolio, gross"), ("tangency_net_sharpe", "Tangency portfolio, net"))
fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.4), gridspec_kw={"hspace": 0.5, "wspace": 0.28, "left": 0.09, "right": 0.98, "top": 0.92, "bottom": 0.11})
for ax, (key, title) in zip(axes.ravel(), KEYS):
    ks = sorted(P); y = [P[k][key]["substituted"] for k in ks]; ref = P[ks[0]][key]["oracle"]
    lo, hi = min(y + [ref]), max(y + [ref]); pad = 0.12 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad); ax.set_xlim(0.4, 10.6)
    ax.axhline(ref, color=INK, lw=1.0, zorder=1); ax.text(10.55, ref, f"reference {ref:.2f}", ha="right", va="bottom", fontsize=7, color="#52514e")
    ax.plot(ks, y, linestyle="none", marker="o", markersize=5.5, markerfacecolor=BLUE, markeredgecolor=SURF, markeredgewidth=0.8, zorder=3)
    ax.set_title(title, fontsize=8.5, loc="left", pad=5); ax.set_xticks(ks); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=7.5, colors="#52514e")
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
for ax in axes[1]: ax.set_xlabel("Round", fontsize=8)
for ax in axes[:, 0]: ax.set_ylabel("Annualised Sharpe ratio", fontsize=8)
for ext in ("pdf", "png"): fig.savefig(OUT / f"fig_stage2_performance.{ext}", dpi=220)
print("written", sorted(p.name for p in OUT.iterdir()))
