"""Best-so-far curves for the Boltz-2 oracle on target MGYP001550541752.

    pixi run -e baselines python scripts/plots/boltz2_curves.py

Colours are imported from medchem_curves so the two figure sets cannot drift
apart: a baseline or a zero-shot arm keeps one colour across the whole paper.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from medchem_curves import COLORS as MEDCHEM  # noqa: E402
from medchem_curves import OUT, plot

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "data/results"

BUDGET = 50
TRACES = RESULTS / "boltz2_hard"
BASELINE_CSV = RESULTS / "baselines_boltz-2/baseline_molecules_boltz2_pred.csv"
ZERO_SHOT_CSV = RESULTS / "zero_shot/boltz-2/combined_boltz2_zero-shot_molecules_results.csv"
TARGET = "mgyp"
SCORE = "affinity_probability_binary"

VARIANTS = {
    "Full explanation": "with_explanation",
    "No explanation": "no_explanation",
    "No sequence": "no_sequence",
}
ZERO_SHOT = {"Zero-shot (description)": "task", "Zero-shot (no description)": "generic"}
BASELINES = ["REINVENT", "GraphGA", "GP-BO"]

COLORS = {
    "Full explanation": MEDCHEM["Full explanations"],
    "No explanation": MEDCHEM["No explanations"],
    # The sequence-free condition has no counterpart in the other tasks, so it
    # takes the one hue the rest of the palette leaves free.
    "No sequence": "#1B7837",
    "Zero-shot (description)": MEDCHEM["Zero-shot (description)"],
    "Zero-shot (no description)": MEDCHEM["Zero-shot (no description)"],
    **{m: MEDCHEM[m] for m in BASELINES},
}


def _best_so_far(points: list[tuple[int, float]]) -> np.ndarray:
    """Best score by each oracle call. A missing call carries the previous best."""
    curve = np.zeros(BUDGET + 1)
    best = 0.0
    by_call = {}
    for call, value in sorted(points):
        if call > BUDGET:
            break
        if not np.isnan(value):
            best = max(best, value)
        by_call[call] = best
    for call in range(1, BUDGET + 1):
        if call in by_call:
            best = by_call[call]
        curve[call] = best
    return curve


def curves() -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {}
    for label, folder in VARIANTS.items():
        runs = []
        for path in sorted((TRACES / folder).glob("*.json")):
            trace = json.loads(path.read_text())["trace"]
            key = "original_score" if trace and "original_score" in trace[0] else "score"
            runs.append(_best_so_far([(int(e["iteration"]), float(e[key])) for e in trace]))
        out[label] = runs

    baselines = pd.read_csv(BASELINE_CSV)
    for method in BASELINES:
        rows = baselines[baselines["model"] == method]
        out[method] = [_best_so_far(list(zip(g["iteration"], g[SCORE])))
                       for _, g in rows.groupby("replicate")]

    zero_shot = pd.read_csv(ZERO_SHOT_CSV)
    zero_shot = zero_shot[zero_shot["target"] == TARGET]
    for label, style in ZERO_SHOT.items():
        rows = zero_shot[zero_shot["prompt_style"] == style]
        out[label] = [_best_so_far(list(zip(g["iteration"], g[SCORE])))
                      for _, g in rows.groupby("run")]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = curves()
    for label, runs in data.items():
        print(f"   {label:28s} {len(runs):2d} runs")

    plot(data, [*VARIANTS, *ZERO_SHOT], OUT / "xai_vs_zeroshot_boltz2_mgyp.pdf",
         ylabel="Best Binding Probability", ylim=(0, None), legend=True,
         colors=COLORS, legend_title=None)
    plot(data, ["Full explanation", *BASELINES], OUT / "xai_vs_baselines_boltz2_mgyp.pdf",
         ylabel="Best Binding Probability", ylim=(0, None), legend=True,
         colors=COLORS, legend_title=None)
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
