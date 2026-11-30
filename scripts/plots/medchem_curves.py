"""Best-so-far optimisation curves for the two medicinal chemistry tasks.

Writes the four curve figures and the shared legend strip used in the paper:

    pixi run -e baselines python scripts/plots/medchem_curves.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data/results"
OUT = RESULTS / "plots"

BUDGET = 50
QED_THRESHOLD, NOVELTY_THRESHOLD = 0.6, 0.5
PIC50_FLOOR = 0.0

SEISMO = {
    "Full explanations": "claude-opus-4.5_full_xai",
    "Partial explanations": "claude-opus-4.5_partial_xai",
    "No explanations": "claude-opus-4.5_no_xai",
    "No description": "claude-opus-4.5_no_description",
}
ZERO_SHOT = {"Zero-shot (description)": "task", "Zero-shot (no description)": "generic"}
BASELINES = {"REINVENT": "reinvent", "GraphGA": "graph_ga", "GP-BO": "gpbo"}

COLORS = {
    "Full explanations": "#2E86AB",
    "Partial explanations": "#00a69d",
    "No explanations": "#ffcc00",
    "No description": "#f58220",
    # A warm family spanning maroon, brown and salmon, so the baselines group
    # visually but still separate: the previous greens sat at a normal-vision
    # delta E of 5.8
    "REINVENT": "#67000D",
    "GraphGA": "#A6611A",
    "GP-BO": "#FC8D59",
    "Zero-shot (description)": "#6854B3",
    "Zero-shot (no description)": "#7D1E99",
}

plt.rcParams.update({
    "font.family": "serif",
    "pdf.fonttype": 42,
})


# ---------------------------------------------------------------------------
#  Loading
# ---------------------------------------------------------------------------
def _trace(path: Path) -> list[dict]:
    d = json.loads(path.read_text(encoding="utf-8"))
    return d["trace"] if isinstance(d, dict) and "trace" in d else d


def _pic50_points(path: Path) -> list[tuple[int, float]]:
    """(call, pIC50) for one run. A molecule failing QED or novelty scores 0."""
    points = []
    for entry in _trace(path):
        scores = entry.get("scores")
        if scores is not None:                      # SEISMO and zero-shot traces
            ic50_nm = float(scores["IC50"])
            qed = float(scores["QED"])
            novelty = float(scores.get("Novelty", 1.0))
            pic50 = 9.0 - np.log10(ic50_nm)
        else:                                       # baseline_grid traces
            qed, novelty = float(entry["qed"]), float(entry["novelty"])
            pic50 = float(entry["pic50"])
        valid = qed >= QED_THRESHOLD and novelty >= NOVELTY_THRESHOLD
        points.append((int(entry["iteration"]), pic50 if valid else PIC50_FLOOR))
    return points


def _score_points(path: Path) -> list[tuple[int, float]]:
    """(call, combined score) for one Sim-QED run."""
    return [(int(e["iteration"]), float(e["score"])) for e in _trace(path)]


def _best_so_far(points: list[tuple[int, float]]) -> np.ndarray:
    """Best value seen by each oracle call, as a step curve over 0..BUDGET."""
    curve = np.full(BUDGET + 1, PIC50_FLOOR, dtype=float)
    best = PIC50_FLOOR
    by_call = {}
    for call, value in sorted(points):
        if call > BUDGET:
            break
        best = max(best, value)
        by_call[call] = best
    for call in range(1, BUDGET + 1):
        if call in by_call:
            best = by_call[call]
        curve[call] = best
    return curve


def ic50_curves() -> dict[str, list[np.ndarray]]:
    """One curve per run: 10 per SEISMO variant, 5 per zero-shot arm and baseline."""
    out: dict[str, list[np.ndarray]] = {}
    for label, folder in SEISMO.items():
        out[label] = [_best_so_far(_pic50_points(p))
                      for p in sorted((RESULTS / "ic50mpro_qed" / folder).glob("*.json"))]
    for label, arm in ZERO_SHOT.items():
        directory = RESULTS / "zero_shot/ic50mpro_qed_novel" / arm
        out[label] = [_best_so_far(_pic50_points(p))
                      for p in sorted(directory.glob("zero_shot_batch_*.json"))]
    for label, method in BASELINES.items():
        directory = RESULTS / "baseline_grid/ic50" / method / "default"
        out[label] = [_best_so_far(_pic50_points(p)) for p in sorted(directory.glob("*.json"))]
    return out


def _by_reference(paths, reader, pattern: str) -> list[np.ndarray]:
    """One curve per reference molecule, averaging its replicates."""
    grouped: dict[str, list[np.ndarray]] = {}
    for path in paths:
        match = re.search(pattern, path.name)
        if match is None:
            raise SystemExit(f"no reference index in {path.name}")
        grouped.setdefault(match.group(1), []).append(_best_so_far(reader(path)))
    return [np.mean(curves, axis=0) for _, curves in sorted(grouped.items())]


def sim_qed_curves() -> dict[str, list[np.ndarray]]:
    """One curve per reference molecule, so the band is the spread over references."""
    out: dict[str, list[np.ndarray]] = {}
    base = RESULTS / "similarity_qed_pubchem"
    for label, folder in SEISMO.items():
        directory = base / folder
        if not directory.is_dir():                  # partial/no-description carry a suffix
            directory = next(base.glob(f"{folder}_*"))
        out[label] = _by_reference(sorted(directory.glob("*.json")), _score_points, r"mol(\d+)")
    for label, arm in ZERO_SHOT.items():
        directory = RESULTS / "zero_shot/similarity_qed_pubchem" / arm
        out[label] = _by_reference(sorted(directory.glob("zero_shot_batch_*.json")),
                                   _score_points, r"target(\d+)")
    for label, method in BASELINES.items():
        directory = RESULTS / "baseline_grid/sim_qed_pubchem" / method / "default"
        out[label] = _by_reference(sorted(directory.glob("*.json")), _score_points, r"mol(\d+)")
    return out


# ---------------------------------------------------------------------------
#  Plotting
# ---------------------------------------------------------------------------
def plot(curves, order, path, *, ylabel, ylim, legend, label_size=10, tick_size=9, lw=1.8,
         colors=None, legend_title="Model"):
    colors = COLORS if colors is None else colors
    fig, ax = plt.subplots(figsize=(3.3, 2.7), dpi=150)
    calls = np.arange(BUDGET + 1)
    for label in order:
        runs = np.vstack(curves[label])
        mean = runs.mean(axis=0)
        sd = runs.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros_like(mean)
        ax.plot(calls, mean, color=colors[label], lw=lw, label=label)
        ax.fill_between(calls, mean - sd, mean + sd, color=colors[label], alpha=0.1, lw=0)

    ax.set_xlabel("Oracle Calls", fontsize=label_size)
    ax.set_ylabel(ylabel, fontsize=label_size - 2 if len(ylabel) > 20 else label_size)
    ax.set_xlim(0, BUDGET)
    ax.set_ylim(*ylim)
    ax.tick_params(labelsize=tick_size)
    ax.grid(True, alpha=0.3, linestyle="--", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend:
        leg = ax.legend(title=legend_title, frameon=True, fancybox=False, framealpha=0.9,
                        edgecolor="black", loc="lower right", fontsize=7,
                        title_fontsize=8, handlelength=1.8, handletextpad=0.5,
                        borderpad=0.35)
        leg.get_frame().set_linewidth(0.5)
    fig.tight_layout()
    fig.savefig(path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)


def shared_legend(path, order, lw=2.5):
    handles = [Line2D([0], [0], color=COLORS[k], lw=lw, label=k) for k in order]
    fig, ax = plt.subplots(figsize=(6.5, 0.4))
    ax.set_axis_off()
    leg = ax.legend(handles=handles, loc="center", ncol=len(order), frameon=True,
                    fancybox=False, framealpha=0.95, edgecolor="black",
                    handlelength=1.5, handletextpad=0.5, columnspacing=1.2, fontsize=9)
    leg.get_frame().set_linewidth(0.5)
    fig.savefig(path, format="pdf", bbox_inches="tight", dpi=300, pad_inches=0.05)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    xai = list(SEISMO)
    zs_order = xai + list(ZERO_SHOT)
    base_order = ["Full explanations", *BASELINES]

    ic50, sim = ic50_curves(), sim_qed_curves()
    for name, curves in (("IC50-QED-Novel", ic50), ("Sim-QED", sim)):
        print(f"{name}:")
        for label in zs_order + list(BASELINES):
            print(f"   {label:26s} {len(curves[label]):3d} curves")

    # Slightly below zero so a curve pinned at the pIC50 floor stays visible.
    plot(ic50, zs_order, OUT / "xai_vs_no_xai_ic50mpro_extended_pic50_zeroshot.pdf",
         ylabel="Best pIC50", ylim=(-0.25, None), legend=False)
    plot(ic50, base_order, OUT / "xai_vs_no_xai_ic50mpro_extended_pic50_baselines.pdf",
         ylabel="Best pIC50", ylim=(-0.25, None), legend=True)
    plot(sim, zs_order, OUT / "xai_vs_no_xai_random_molecules_extended_zeroshot.pdf",
         ylabel="Best Score [(Similarity + QED) / 2]", ylim=(0, 0.85), legend=False)
    plot(sim, base_order, OUT / "xai_vs_no_xai_random_molecules_extended_baselines.pdf",
         ylabel="Best Score [(Similarity + QED) / 2]", ylim=(0, 0.85), legend=True)
    shared_legend(OUT / "xai_vs_no_xai_zeroshot_legend.pdf", zs_order)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
