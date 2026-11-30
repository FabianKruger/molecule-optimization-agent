"""Chemical-space figures for the IC50-QED-Novel full-explanation runs.

Two figure sets over the same runs: the UMAP trajectory figures and the
basin dynamics panels. Both need a local ChEMBL SQLite database for the
background molecules.

    pixi run -e baselines python scripts/plots/chemspace.py --chembl-db <path>

Ten replicates exist. Showing all ten would be unreadable, so the first N_RUNS
are plotted. Replicate order is the order the runs were produced, independent of
how they turned out, and the count is recorded in the CSV.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import umap as umap_module  # noqa: E402
import xgboost as xgb  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from rdkit import Chem, DataStructs  # noqa: E402
from rdkit.Chem import QED, MACCSkeys, rdFingerprintGenerator  # noqa: E402
from rdkit.DataStructs import ConvertToNumpyArray  # noqa: E402
from rdkit.ML.Cluster import Butina  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

warnings.filterwarnings("ignore")

# ── what to plot ──────────────────────────────────────────────────────────────
# How many of the available replicates to show, taken in replicate order.
N_RUNS = 3

ROOT = Path(__file__).resolve().parents[2]
FULL_XAI_DIR = ROOT / "data/results/ic50mpro_qed/claude-opus-4.5_full_xai"
XGB_MODEL = ROOT / "data/xgboost/xgb_maccs_best.json"
OUT = ROOT / "data/results/plots"
OUT_CSV = OUT / "exploration_dynamics.csv"
OUT_RECORDS = OUT / "dynamics_records_by_basin.png"

RANDOM_STATE = 42

# trajectory figures
N_BACKGROUND = 50_000
UMAP_METRIC = "jaccard"      # Jaccard on binary ECFP4 == Tanimoto
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.1

# basin figures
QED_THRESHOLD = 0.6
INVALID_PENALTY_IC50 = 1_000_000_000.0
SIM_PRIMARY = 0.65

ECFP_RADIUS = 2
ECFP_NBITS = 2048
_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=ECFP_RADIUS, fpSize=ECFP_NBITS)

# Basins are clustered per run, so ids are not comparable across panels. Each
# panel gets its own colour family to discourage cross-panel colour matching.
PANEL_CMAPS = ["tab20", "tab20b", "tab20c", "Set3", "Paired",
               "Accent", "Dark2", "Set1", "Set2", "Pastel1"]


def rep_name(filename: str) -> str:
    m = re.search(r"rep\d+", filename)
    return m.group(0) if m else filename


def select_runs(n: int) -> list[Path]:
    """The first n replicates, in replicate order."""
    paths = sorted(FULL_XAI_DIR.glob("*.json"),
                   key=lambda p: int(re.search(r"rep(\d+)", p.name).group(1)))
    if not paths:
        raise SystemExit(f"no runs under {FULL_XAI_DIR}")
    return paths if n <= 0 else paths[:n]


def _panels(n: int, w: float, h: float):
    """One row up to three panels, wrapping into a grid beyond that."""
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    flat = [ax for row in axes for ax in row]
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def parse_trajectory(path: Path) -> pd.DataFrame:
    with open(path) as f:
        data = json.load(f)
    rows = [
        {
            "iteration": e["iteration"],
            "smiles":    e["smiles"],
            "ic50_nM":   e["scores"]["IC50"],
            "qed":       e["scores"]["QED"],
        }
        for e in data["trace"]
    ]
    df = pd.DataFrame(rows).sort_values("iteration").reset_index(drop=True)
    df["pic50"] = 9.0 - np.log10(df["ic50_nM"].clip(lower=1e-3))
    print(
        f"[trajectory] {len(df)} molecules, "
        f"iterations {df.iteration.min()}–{df.iteration.max()}, "
        f"IC50 {df.ic50_nM.min():.1f}–{df.ic50_nM.max():.0f} nM"
    )
    return df

def load_model(path: Path) -> xgb.XGBRegressor:
    # Mirror IC50MproOracle._load_xgb_model: set _estimator_type before loading
    model = xgb.XGBRegressor()
    model._estimator_type = "regressor"
    model.load_model(str(path))
    return model

def predict_pic50_batch(smiles_list: list[str], model: xgb.XGBRegressor) -> np.ndarray:
    """Returns pIC50 array (NaN for invalid SMILES)."""
    fps = []
    idx = []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = np.array(
            list(MACCSkeys.GenMACCSKeys(mol).ToBitString()), dtype=np.float32
        )
        fps.append(fp)
        idx.append(i)
    out = np.full(len(smiles_list), np.nan, dtype=np.float32)
    if fps:
        preds = model.predict(np.vstack(fps))
        for k, i in enumerate(idx):
            out[i] = preds[k]
    return out  # pIC50; higher = more potent

def load_chembl(db_path: Path, model: xgb.XGBRegressor, n: int = N_BACKGROUND) -> pd.DataFrame:
    # Reproducible random sample: fetch eligible molregnos (ints only – fast),
    # numpy-sample with fixed seed, then retrieve SMILES via a temp-table JOIN
    # instead of a massive IN (...) clause (which is the slow part).
    # Oversample 2× to absorb invalid SMILES / failed IC50 predictions.
    conn = sqlite3.connect(db_path)
    print("[chembl] fetching eligible molregnos…")
    all_ids = pd.read_sql(
        "SELECT molregno FROM compound_structures WHERE canonical_smiles IS NOT NULL",
        conn,
    )["molregno"].values
    rng = np.random.default_rng(RANDOM_STATE)
    chosen = rng.choice(all_ids, size=min(n * 2, len(all_ids)), replace=False)
    print(f"[chembl] sampled {len(chosen):,} candidates from {len(all_ids):,} eligible")

    conn.execute("CREATE TEMP TABLE _sample (molregno INTEGER PRIMARY KEY)")
    conn.executemany("INSERT INTO _sample VALUES (?)", ((int(i),) for i in chosen))
    raw = pd.read_sql(
        """
        SELECT cs.canonical_smiles
        FROM   compound_structures cs
        JOIN   _sample s ON cs.molregno = s.molregno
        """,
        conn,
    )
    conn.close()
    print(f"[chembl] {len(raw)} candidates – computing QED + predicting IC50…")

    smiles, qed_vals = [], []
    for smi in raw["canonical_smiles"]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            smiles.append(smi)
            qed_vals.append(QED.qed(mol))
        if len(smiles) >= n:
            break

    pic50_vals = predict_pic50_batch(smiles, model)

    df = pd.DataFrame({"smiles": smiles, "qed": qed_vals, "pic50": pic50_vals})
    df = df.dropna(subset=["pic50"]).reset_index(drop=True)
    print(f"[chembl] {len(df)} valid background molecules")
    return df

def to_fps(smiles_list: list[str]) -> tuple[np.ndarray, list[int]]:
    fps, valid = [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        arr = np.zeros(ECFP_NBITS, dtype=np.uint8)
        ConvertToNumpyArray(_morgan.GetFingerprint(mol), arr)
        fps.append(arr)
        valid.append(i)
    return np.vstack(fps), valid  # binary bits (uint8) for Jaccard/Tanimoto

def embed(
    bg_fps: np.ndarray, *traj_fps_list: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    
    all_fps = np.vstack([bg_fps, *traj_fps_list])
    offsets = np.cumsum([len(bg_fps), *(len(f) for f in traj_fps_list)])
    print(f"[UMAP] co-embedding {len(all_fps)} molecules "
          f"({len(bg_fps)} background + {len(all_fps) - len(bg_fps)} trajectory, "
          f"{all_fps.shape[1]} bits, metric={UMAP_METRIC})…")
    reducer = umap_module.UMAP(
        n_components=2,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        random_state=RANDOM_STATE,
        verbose=False,
    )
    emb = reducer.fit_transform(all_fps)
    print("[UMAP] done.")

    bg_2d = emb[: offsets[0]]
    trajs_2d = [emb[offsets[i]: offsets[i + 1]] for i in range(len(traj_fps_list))]
    return bg_2d, trajs_2d

def draw_panel(
    ax:          plt.Axes,
    bg_2d:       np.ndarray,
    bg_values:   np.ndarray,
    traj_values: np.ndarray,   # same score as bg, for coloring trajectory dots
    cmap:        str,
    traj_2d:     np.ndarray,
    traj_df:     pd.DataFrame,
    vmin:        float | None = None,
    vmax:        float | None = None,
) -> ScalarMappable:
    ax.set_facecolor("#0d0d1a")

    # ── background scatter colored by score ───────────────────────────────────
    ax.scatter(
        bg_2d[:, 0], bg_2d[:, 1],
        c=bg_values, cmap=cmap, vmin=vmin, vmax=vmax,
        s=3, alpha=0.6, linewidths=0,
        zorder=1, rasterized=True,
    )

    # ── trajectory arrows colored by iteration ────────────────────────────────
    iters = traj_df["iteration"].values
    iter_norm = mcolors.Normalize(vmin=iters.min(), vmax=iters.max())

    for i in range(len(traj_2d) - 1):
        x0, y0 = traj_2d[i]
        x1, y1 = traj_2d[i + 1]
        col = plt.cm.cool(iter_norm((iters[i] + iters[i + 1]) / 2))
        ax.annotate(
            "",
            xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>", color=col, lw=1.5, mutation_scale=10
            ),
            zorder=3,
        )

    # ── trajectory dots colored by score (same scale as background) ───────────
    ax.scatter(
        traj_2d[:, 0], traj_2d[:, 1],
        c=traj_values, cmap=cmap, vmin=vmin, vmax=vmax,
        s=35, edgecolors="white", linewidths=0.5, zorder=4,
    )

    # ── start / end markers ─────────────────────────────────────────────────────
    ax.scatter(*traj_2d[0],  s=60, marker="*", color="lime",   ec="white", lw=0.8,
               zorder=5, label=f"Start (iter {iters[0]})")
    ax.scatter(*traj_2d[-1], s=45, marker="D", color="tomato", ec="white", lw=0.8,
               zorder=5, label=f"End (iter {iters[-1]})")


    bx0, bx1 = np.nanpercentile(bg_2d[:, 0], [1, 99])
    by0, by1 = np.nanpercentile(bg_2d[:, 1], [1, 99])
    xmin = min(bx0, np.nanmin(traj_2d[:, 0]))
    xmax = max(bx1, np.nanmax(traj_2d[:, 0]))
    ymin = min(by0, np.nanmin(traj_2d[:, 1]))
    ymax = max(by1, np.nanmax(traj_2d[:, 1]))
    mx, my = 0.04 * (xmax - xmin), 0.04 * (ymax - ymin)
    ax.set_xlim(xmin - mx, xmax + mx)
    ax.set_ylim(ymin - my, ymax + my)
    ax.set_xlabel("UMAP 1", fontsize=11, color="white")
    ax.set_ylabel("UMAP 2", fontsize=11, color="white")
    ax.tick_params(colors="#888888")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    leg = ax.legend(loc="upper right", fontsize=8, framealpha=0.45,
                    facecolor="#111122", edgecolor="#444466")
    for t in leg.get_texts():
        t.set_color("white")

    return ScalarMappable(norm=mcolors.Normalize(vmin=vmin, vmax=vmax), cmap=cmap)

def plot(
    bg_2d:   np.ndarray,
    bg_df:   pd.DataFrame,
    traj_2d: np.ndarray,
    traj_df: pd.DataFrame,
    out:     Path,
    title:   str | None = None,
) -> None:
    iters = traj_df["iteration"].values
    traj_norm = mcolors.Normalize(vmin=iters.min(), vmax=iters.max())

    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    fig.patch.set_facecolor("#0d0d1a")

    # ── left: pIC50 ───────────────────────────────────────────────────────────
    p5, p95 = np.nanpercentile(bg_df["pic50"].values, [5, 95])
    sm_ic50 = draw_panel(
        axes[0], bg_2d, bg_df["pic50"].values, traj_df["pic50"].values,
        cmap="Reds_r", traj_2d=traj_2d, traj_df=traj_df,
        vmin=p5, vmax=p95,
    )
    axes[0].set_title(
        "IC50 landscape  (pIC50 = −log₁₀[IC50 / 1 M])\nhigher = more potent",
        fontsize=11, color="white", pad=8,
    )
    cb_ic50 = fig.colorbar(sm_ic50, ax=axes[0], shrink=0.75, pad=0.02)
    cb_ic50.set_label("pIC50  (background)", fontsize=10, color="white")
    cb_ic50.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cb_ic50.ax.yaxis.get_ticklabels(), color="#aaaaaa")

    # ── right: QED ───────────────────────────────────────────────────────────
    sm_qed = draw_panel(
        axes[1], bg_2d, bg_df["qed"].values, traj_df["qed"].values,
        cmap="YlGn_r", traj_2d=traj_2d, traj_df=traj_df,
        vmin=0.0, vmax=1.0,
    )
    axes[1].set_title(
        "QED landscape  (drug-likeness)\nhigher = more drug-like",
        fontsize=11, color="white", pad=8,
    )
    cb_qed = fig.colorbar(sm_qed, ax=axes[1], shrink=0.75, pad=0.02)
    cb_qed.set_label("QED  (background)", fontsize=10, color="white")
    cb_qed.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cb_qed.ax.yaxis.get_ticklabels(), color="#aaaaaa")

    # ── shared trajectory colorbar ────────────────────────────────────────────
    cax = fig.add_axes([0.92, 0.15, 0.012, 0.55])
    cb_traj = fig.colorbar(
        ScalarMappable(norm=traj_norm, cmap="cool"), cax=cax
    )
    cb_traj.set_label("Optimization iteration", fontsize=10, color="white", labelpad=10)
    cb_traj.ax.yaxis.set_tick_params(color="#aaaaaa")
    plt.setp(cb_traj.ax.yaxis.get_ticklabels(), color="#aaaaaa")

    default_title = (
        "Optimization trajectory in chemical space  ·  IC50 Mpro + QED  ·  claude-opus-4.5\n"
        f"Background: {len(bg_2d):,} ChEMBL molecules  ·  "
        f"Trajectory: {len(traj_2d)} molecules  ·  ECFP4 → UMAP (Jaccard / Tanimoto)"
    )
    fig.suptitle(title or default_title, fontsize=11, color="white", y=1.01)

    fig.tight_layout(rect=[0, 0, 0.91, 1.0])
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[plot] saved → {out}")
    plt.show()

def load_run(path: Path) -> dict:
    """Iteration-ordered valid molecules with fingerprints and pIC50 scores."""
    with open(path) as f:
        data = json.load(f)
    trace = sorted(data["trace"], key=lambda e: e["iteration"])
    fps, pic50, pic50_raw, valid_mask, smiles = [], [], [], [], []
    for e in trace:
        mol = Chem.MolFromSmiles(e["smiles"])
        if mol is None:
            continue
        scores = e["scores"]
        qed = float(scores.get("QED", 0.0))
        novelty = float(scores.get("Novelty", 1.0))  # binary: 1.0 novel / 0.0 not
        valid = (qed >= QED_THRESHOLD) and (novelty > 0)
        raw = 9.0 - np.log10(max(float(scores["IC50"]), 1e-3))  # actual predicted pIC50
        fps.append(_morgan.GetFingerprint(mol))   # walk is structural: keep all parseable mols
        pic50.append(raw if valid else 0.0)       # gated quality: invalid → pIC50 0
        pic50_raw.append(raw)                     # ungated, for display only
        valid_mask.append(valid)
        smiles.append(e["smiles"])
    return {
        "fps": fps,
        "pic50": np.asarray(pic50),
        "pic50_raw": np.asarray(pic50_raw),
        "valid": np.asarray(valid_mask),
        "smiles": smiles,
        "n": len(fps),
    }

def butina_labels(fps: list, sim_thresh: float) -> np.ndarray:
    """Basin id per molecule via Butina clustering at the given Tanimoto cut-off."""
    n = len(fps)
    if n == 0:
        return np.array([], dtype=int)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(dists, n, 1.0 - sim_thresh, isDistData=True)
    labels = np.empty(n, dtype=int)
    for cid, members in enumerate(clusters):
        for m in members:
            labels[m] = cid
    return labels

def rle(labels: np.ndarray) -> list[tuple[int, int]]:
    segs: list[list[int]] = []
    for l in labels:
        if segs and segs[-1][0] == l:
            segs[-1][1] += 1
        else:
            segs.append([int(l), 1])
    return [(l, c) for l, c in segs]

def segmentation_metrics(labels: np.ndarray) -> dict:
    if len(labels) == 0:
        return {}
    segs = rle(labels)
    dwells = np.array([c for _, c in segs])
    n_basins = len(set(labels.tolist()))
    n_segments = len(segs)
    return {
        "n_basins": n_basins,
        "n_switches": n_segments - 1,
        "mean_dwell": float(dwells.mean()),
        "max_dwell": int(dwells.max()),
        "n_revisits": n_segments - n_basins,  # extra segments beyond one-per-basin
    }

def effort_quality(labels: np.ndarray, pic50: np.ndarray) -> tuple[float, pd.DataFrame]:
    rows = []
    for cid in sorted(set(labels.tolist())):
        mask = labels == cid
        rows.append({"basin": cid, "effort": int(mask.sum()),
                     "best_pic50": float(pic50[mask].max())})
    df = pd.DataFrame(rows)
    if df["effort"].nunique() < 2 or len(df) < 3:
        return np.nan, df
    rho, _ = spearmanr(df["effort"], df["best_pic50"])
    return float(rho), df

def record_basins(labels: np.ndarray, pic50: np.ndarray) -> dict:
    """Best-so-far record events and which basins produced them.

    Starts at the penalty floor (pIC50 0), so an invalid molecule (gated to 0)
    never counts as a record — only molecules that beat the best *valid* score do.
    """
    running = 0.0
    rec_iter, rec_val, rec_basin = [], [], []
    for i, v in enumerate(pic50):
        if v > running:
            running = v
            rec_iter.append(i)
            rec_val.append(float(v))
            rec_basin.append(int(labels[i]))
    return {
        "n_records": len(rec_iter),
        "n_record_basins": len(set(rec_basin)),
        "rec_iter": rec_iter, "rec_val": rec_val, "rec_basin": rec_basin,
    }

def analyse_run(run: dict) -> dict:
    data = load_run(run["path"])
    fps, pic50 = data["fps"], data["pic50"]
    labels = butina_labels(fps, SIM_PRIMARY)
    seg = segmentation_metrics(labels)
    rho, _ = effort_quality(labels, pic50)
    rec = record_basins(labels, pic50)
    return {
        "variant": run["variant"], "rep": rep_name(run["path"].name),
        "file": run["path"].name, "n_valid": data["n"],
        "n_basins": seg.get("n_basins"),
        "mean_dwell": seg.get("mean_dwell"),
        "n_switches": seg.get("n_switches"),
        "n_revisits": seg.get("n_revisits"),
        "spearman_effort_quality": rho,
        "n_record_basins": rec["n_record_basins"],
        "n_records": rec["n_records"],
        # detail for plotting (underscore keys are dropped before the CSV is written)
        "_labels": labels,
        "_pic50": pic50,               # gated (best-so-far / records)
        "_pic50_raw": data["pic50_raw"],  # ungated (display)
        "_valid": data["valid"],
    }

def _compact_labels(labels: np.ndarray) -> np.ndarray:
    """Relabel basins 0..k-1 by order of first appearance.

    Cluster ids from Butina are arbitrary; remapping to appearance order makes the
    colour assignment stable and meaningful (first basin visited → first colour)
    instead of keyed to an opaque cluster index.
    """
    order: dict[int, int] = {}
    out = np.empty(len(labels), dtype=int)
    for i, l in enumerate(labels.tolist()):
        if l not in order:
            order[l] = len(order)
        out[i] = order[l]
    return out

def plot_records(results: list[dict], out: Path) -> None:
    fig, axes = _panels(len(results), 5.0, 4.2)
    for panel_i, (ax, r) in enumerate(zip(axes, results)):
        pic50 = r["_pic50"]
        pic50_raw, valid = r["_pic50_raw"], r["_valid"]
        x = np.arange(1, len(pic50) + 1)

        # basin ids are per-run → each panel gets its own colour family so the
        # eye does not match colours across panels.
        labels = _compact_labels(r["_labels"])
        cmap = PANEL_CMAPS[panel_i % len(PANEL_CMAPS)]
        norm = mcolors.Normalize(vmin=0, vmax=max(labels.max(), 1))

        # best-so-far / records use the GATED score (best valid IC50)
        best_so_far = np.maximum.accumulate(pic50)
        ax.plot(x, best_so_far, color="black", lw=1.2, zorder=1, label="best-so-far")

        # molecules plotted at their RAW pIC50; colour = basin, shape = validity
        ax.scatter(x[valid], pic50_raw[valid], c=labels[valid], cmap=cmap, norm=norm,
                   s=22, alpha=0.85, zorder=2)
        if (~valid).any():
            ax.scatter(x[~valid], pic50_raw[~valid], c=labels[~valid], cmap=cmap, norm=norm,
                       marker="x", s=40, linewidths=1.5, zorder=2,
                       label="invalid (QED<0.6 / non-novel)")

        rec = record_basins(labels, pic50)
        ax.scatter([i + 1 for i in rec["rec_iter"]], rec["rec_val"],
                   c=rec["rec_basin"], cmap=cmap, norm=norm,
                   marker="*", s=150, edgecolors="red", linewidths=0.6,
                   zorder=3, label="high-score")
        ax.set_xlabel("iteration")
        ax.set_title(r["rep"].replace("rep", "repetition "), fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("pIC50")
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[fig] records-by-basin → {out}")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chembl-db", type=Path, required=True,
                        help="ChEMBL SQLite database, for the background molecules")
    parser.add_argument("--n-runs", type=int, default=N_RUNS,
                        help=f"replicates to plot (default {N_RUNS}); 0 plots all")
    args = parser.parse_args()
    if not args.chembl_db.is_file():
        raise SystemExit(f"no ChEMBL database at {args.chembl_db}")

    OUT.mkdir(parents=True, exist_ok=True)
    run_paths = select_runs(args.n_runs)
    reps = [rep_name(p.name) for p in run_paths]
    total = len(list(FULL_XAI_DIR.glob("*.json")))
    print(f"[runs] plotting {len(run_paths)} of {total} replicates: {', '.join(reps)}\n")

    # ── basin dynamics ────────────────────────────────────────────────────────
    results = [analyse_run({"variant": FULL_XAI_DIR.name, "path": p}) for p in run_paths]
    frame = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")}
                          for r in results])
    frame.insert(0, "selected_of", total)
    frame.to_csv(OUT_CSV, index=False)
    print(f"[csv] per-run dynamics → {OUT_CSV}\n")
    for _, row in frame.iterrows():
        print(f"{row['rep']}: {row['n_basins']:.0f} basins, "
              f"mean dwell {row['mean_dwell']:.2f}, "
              f"effort-quality rho {row['spearman_effort_quality']:.2f}, "
              f"{row['n_record_basins']:.0f} record basins")
    plot_records(results, OUT_RECORDS)

    # ── trajectories in chemical space ────────────────────────────────────────
    traj_dfs = [parse_trajectory(p) for p in run_paths]
    model = load_model(XGB_MODEL)
    bg_df = load_chembl(args.chembl_db, model, n=N_BACKGROUND)

    print("[fps] background…")
    bg_fps, bg_ok = to_fps(bg_df["smiles"].tolist())
    bg_df = bg_df.iloc[bg_ok].reset_index(drop=True)

    traj_fps_list, clean_dfs = [], []
    for rep, df in zip(reps, traj_dfs):
        print(f"[fps] trajectory {rep}…")
        fps, ok = to_fps(df["smiles"].tolist())
        traj_fps_list.append(fps)
        clean_dfs.append(df.iloc[ok].reset_index(drop=True))

    # All selected trajectories share one background embedding.
    bg_2d, trajs_2d = embed(bg_fps, *traj_fps_list)

    base = (f"Background: {len(bg_2d):,} ChEMBL molecules  ·  "
            f"ECFP4 → UMAP (Jaccard / Tanimoto)")
    for rep, df, traj_2d in zip(reps, clean_dfs, trajs_2d):
        plot(bg_2d, bg_df, traj_2d, df, OUT / f"molecule_trajectory_{rep}.png",
             title=(f"Optimization trajectory in chemical space  ·  "
                    f"IC50 Mpro + QED  ·  full_xai {rep}\n{base}"))


if __name__ == "__main__":
    main()
