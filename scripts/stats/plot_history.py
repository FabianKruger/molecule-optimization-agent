"""Scratch figure: is the complete explanation history necessary?

Compares the complete-history agent against each truncated-history setting on
Sim-QED, where the omitted steps are removed from the prompt entirely. Every
setting is run on the same 20 reference molecules with 3 replicates each, so
each comparison is paired across molecules, with Holm correction over the four
comparisons.

Writes data/results/stats/history-modes.pdf and .png.
"""

from __future__ import annotations

import re
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from scipy.stats import ttest_rel

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data/results/stats"
sys.path.insert(0, str(Path(__file__).resolve().parent))

from medchem_stats import _auc, _score_points  # noqa: E402

BASE = REPO / "data/results/similarity_qed_pubchem"
CONTROL = "full"
VARIANTS = {
    "full": "claude-opus-4.5_full_xai",
    "last2": "claude-opus-4.5_truncated_last2_xai_None",
    "last10": "claude-opus-4.5_truncated_last10_xai_None",
    "bw1": "claude-opus-4.5_truncated_best_worst1_xai_None",
    "bw5": "claude-opus-4.5_truncated_best_worst5_xai_None",
}
SHORT = {"full": "complete\nhistory", "last2": "last-2", "last10": "last-10",
         "bw1": "best/worst-1", "bw5": "best/worst-5"}

INK, INK_2, MUTED, AXIS, MARK = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#52514e"
LINE = "#d7d6d0"
P_FLOOR = 1e-4

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK_2,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "grid.color": AXIS, "grid.linewidth": 0.5, "text.color": INK,
    "pdf.fonttype": 42,
})


def cell_means(directory: str) -> dict[int, float]:
    """One value per reference molecule, averaging its replicates."""
    by_molecule: dict[int, list[float]] = {}
    for path in sorted((BASE / directory).glob("*.json")):
        match = re.search(r"mol(\d+)", path.name)
        if match is None:
            raise SystemExit(f"no reference index in {path.name}")
        by_molecule.setdefault(int(match.group(1)), []).append(
            _auc(_score_points(path), 0.0))
    return {k: statistics.mean(v) for k, v in by_molecule.items()}


values = {key: cell_means(directory) for key, directory in VARIANTS.items()}
molecules = sorted(values[CONTROL])
replicates = {k: len(list((BASE / d).glob("*.json"))) // len(molecules)
              for k, d in VARIANTS.items()}

raw, effect = [], {}
for key in VARIANTS:
    if key == CONTROL:
        continue
    a = [values[CONTROL][m] for m in molecules]
    b = [values[key][m] for m in molecules]
    raw.append((key, float(ttest_rel(a, b).pvalue)))
    effect[key] = statistics.mean(b) - statistics.mean(a)

ordered = sorted(raw, key=lambda kv: kv[1])
adjusted, running = {}, 0.0
for i, (key, p) in enumerate(ordered):
    running = max(running, min(1.0, (len(ordered) - i) * p))
    adjusted[key] = running

print(f"{'setting':16s} {'reps':>5s} {'AUC':>7s} {'vs complete':>12s} {'p (Holm)':>10s}")
for key in VARIANTS:
    mean = statistics.mean(values[key].values())
    name = SHORT[key].replace("\n", " ")
    if key == CONTROL:
        print(f"  {name:16s} {replicates[key]:5d} {mean:7.3f} {'(control)':>12s}")
    else:
        print(f"  {name:16s} {replicates[key]:5d} {mean:7.3f} "
              f"{effect[key]:+12.3f} {adjusted[key]:10.4f}")


def label(p: float) -> str:
    if p < P_FLOOR:
        return "$p<10^{-4}$"
    return f"$p={p:.3f}$" if p < 0.1 else f"$p={p:.2f}$"


order = list(VARIANTS)
fig, ax = plt.subplots(figsize=(5.6, 4.3))
blended = blended_transform_factory(ax.transData, ax.transAxes)

# One line per reference molecule, so the pairing the test uses is visible.
for molecule in molecules:
    ax.plot(range(len(order)), [values[k][molecule] for k in order],
            color=LINE, lw=0.45, zorder=1)

for i, key in enumerate(order):
    vals = [values[key][m] for m in molecules]
    ax.scatter([i] * len(vals), vals, s=8, color=MARK, alpha=0.6, zorder=3,
               edgecolors="white", linewidths=0.4)
    ax.plot([i - 0.3, i + 0.3], [statistics.mean(vals)] * 2, color=INK, lw=1.5,
            zorder=4)

# One bracket per comparison, all anchored at the control.
for level, key in enumerate(k for k in order if k != CONTROL):
    p = adjusted[key]
    xa, xb = order.index(CONTROL) + 0.08, order.index(key) - 0.08
    y = 0.63 + level * 0.082
    ax.plot([xa, xa, xb, xb], [y, y + 0.014, y + 0.014, y], lw=0.7, color=MUTED,
            transform=blended, clip_on=False, solid_capstyle="butt")
    ax.text((xa + xb) / 2, y + 0.023, "n.s." if p > 0.05 else label(p),
            ha="center", va="bottom", fontsize=6.2, transform=blended,
            color=INK if p <= 0.05 else MUTED)

ax.plot([-0.32, 0.32], [-0.175, -0.175], color=AXIS, lw=0.8, transform=blended,
        clip_on=False)
ax.text(0, -0.205, "all steps kept", ha="center", va="top", fontsize=6.2,
        color=MUTED, transform=blended, clip_on=False)
ax.plot([0.68, len(order) - 0.68], [-0.175, -0.175], color=AXIS, lw=0.8,
        transform=blended, clip_on=False)
ax.text((len(order)) / 2, -0.205,
        "truncated history: the omitted steps are removed from the prompt",
        ha="center", va="top", fontsize=6.2, color=MUTED, transform=blended,
        clip_on=False)

ax.set_xticks(range(len(order)), [SHORT[k] for k in order], fontsize=6.8)
ax.set_xlim(-0.6, len(order) - 0.4)
ax.set_ylim(0.555, 1.09)
ax.set_yticks([0.6, 0.7, 0.8, 0.9])
ax.set_ylabel("AUC (Sim–QED)")
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.grid(True, axis="y", linestyle="-", linewidth=0.5, alpha=0.7)
ax.set_axisbelow(True)

fig.subplots_adjust(left=0.105, right=0.99, top=0.97, bottom=0.27)
for extension in ("pdf", "png"):
    fig.savefig(OUT / f"history-modes.{extension}", dpi=300, facecolor="white")
print(f"\nwrote {OUT / 'history-modes.pdf'} and .png")
