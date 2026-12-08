#!/usr/bin/env python3
"""Generate the 4 publication-grade light-mode (#F8F7F4) figures (.png + .svg).

Reads `results/metrics.json` and writes into `results/figures/`:
  1. fig1_crosslingual_transfer.{png,svg}: Cross-lingual transfer (non_cognate_strict vs cognate)
  2. fig2_centroid_diagnosis.{png,svg}:    Exp 2 centroid vs rotation progression (V1 -> V2 -> V3 -> V4)
  3. fig3_dark_memories_rescue.{png,svg}:  Exp 3 dark memory rescue rates (es, ru, zh)
  4. fig4_subspace_geometry.{png,svg}:     Top-256 principal angles & centroid displacement
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_cross_lingual import wilson_ci

# Light-mode editorial palette
BG_CANVAS = "#F8F7F4"
BG_AXES = "#FFFFFF"
GRID_COLOR = "#E4E1DA"
INK_DARK = "#1E242B"
INK_MUTED = "#5A626A"

C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_AMBER = "#D97706"
C_CORAL = "#DC2626"
C_SLATE = "#64748B"
C_PURPLE = "#7C3AED"


def _apply_editorial_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_CANVAS,
            "axes.facecolor": BG_AXES,
            "axes.edgecolor": "#D5D1C8",
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK_DARK,
            "axes.titlecolor": INK_DARK,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.color": INK_DARK,
            "ytick.color": INK_DARK,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": BG_AXES,
            "legend.edgecolor": "#E0DDD5",
            "legend.fontsize": 9.0,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, facecolor=BG_CANVAS, bbox_inches="tight")
    fig.savefig(svg_path, facecolor=BG_CANVAS, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def _agg_counts(pairs: Dict[str, Any], path_fn) -> Tuple[int, int]:
    c_tot, n_tot = 0, 0
    for pdata in pairs.values():
        d = path_fn(pdata)
        if isinstance(d, dict):
            c_tot += int(d.get("correct", d.get("rescued", 0)))
            n_tot += int(d.get("n", d.get("total", 0)))
    return c_tot, n_tot


def _subject_bootstrap_rate(
    pairs: Dict[str, Any],
    path_fn,
    lang: str,
    n_boot: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute pooled accuracy and 95% subject-clustered bootstrap CI (0-100 scale)."""
    by_subj: Dict[str, List[int]] = {}
    for pid, pdata in pairs.items():
        if lang == "zh" and pid.endswith("__to__mistral-small-24b"):
            continue
        d = path_fn(pdata)
        if not isinstance(d, dict):
            continue
        obf = d.get("outcomes_by_fact", {})
        for fid, y in obf.items():
            subj = fid.split("__")[-1]
            by_subj.setdefault(subj, []).append(int(y))
    if not by_subj:
        return 0.0, 0.0, 0.0
    subjs = list(by_subj.keys())
    counts = np.array([len(by_subj[s]) for s in subjs], dtype=float)
    sums = np.array([sum(by_subj[s]) for s in subjs], dtype=float)
    pt = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(subjs), size=(n_boot, len(subjs)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return pt * 100.0, float(lo) * 100.0, float(hi) * 100.0


def make_fig1_crosslingual_transfer(metrics: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    """Fig 1: Cross-lingual transfer map across languages (pure V1), non_cognate_strict vs cognate_or_overlap."""
    pairs = metrics.get("pairs", {})
    pair_names = list(pairs.keys())
    langs = ["en", "es", "ru", "zh"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), constrained_layout=True)

    # Panel A: Heatmap of en -> L (V1 raw EN) accuracy (or en -> en for en) across pairs x languages
    ax0 = axes[0]
    mat = np.zeros((len(pair_names), len(langs)))
    for i, pid in enumerate(pair_names):
        pdata = pairs[pid]
        mat[i, 0] = float(pdata.get("exp0", {}).get("cross_model", {}).get("accuracy", 0.0)) * 100.0
        for j, lang in enumerate(langs[1:], start=1):
            acc = (
                pdata.get("exp2", {})
                .get(lang, {})
                .get("variants", {})
                .get("V1", {})
                .get("all", {})
                .get("accuracy", 0.0)
            )
            mat[i, j] = float(acc) * 100.0

    im = ax0.imshow(mat, cmap="YlGnBu", vmin=0, vmax=max(65.0, float(mat.max()) + 5.0), aspect="auto")
    ax0.set_xticks(range(len(langs)))
    ax0.set_xticklabels(["EN→EN", "EN→ES", "EN→RU", "EN→ZH"])
    ax0.set_yticks(range(len(pair_names)))
    ax0.set_yticklabels([p.replace("__to__", " → ") for p in pair_names])
    ax0.set_title("A. Zero-Shot V1 Transfer Accuracy (%) by Pair")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_color = "#FFFFFF" if val > 35 else INK_DARK
            ax0.text(j, i, f"{val:.1f}%", ha="center", va="center", color=txt_color, fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04, label="Accuracy (%)")

    # Panel B: Stratified V1 non_cognate_strict vs cognate_or_overlap vs matched Haar control
    ax1 = axes[1]
    target_langs = ["es", "ru", "zh"]
    x = np.arange(len(target_langs))
    width = 0.25

    groups = [
        ("non_cognate_strict", "V1 Non-cognate (strict)", C_BLUE),
        ("cognate_or_overlap", "V1 Cognate / overlap", C_TEAL),
        ("haar_random", "Haar control (matched non-cog)", C_SLATE),
    ]
    for offset_idx, (gkey, label, color) in enumerate(groups):
        means, err_lo, err_hi = [], [], []
        for lang in target_langs:
            if gkey == "haar_random":
                p, lo, hi = _subject_bootstrap_rate(
                    pairs,
                    lambda pd, l=lang: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("haar_random", {}).get("non_cognate_strict", {}),
                    lang=lang,
                )
            else:
                p, lo, hi = _subject_bootstrap_rate(
                    pairs,
                    lambda pd, l=lang, g=gkey: pd.get("exp2", {}).get(l, {}).get("variants", {}).get("V1", {}).get(g, {}),
                    lang=lang,
                )
            means.append(p)
            err_lo.append(max(0.0, p - lo))
            err_hi.append(max(0.0, hi - p))

        pos = x + (offset_idx - 1) * width
        ax1.bar(
            pos,
            means,
            width=width * 0.92,
            color=color,
            label=label,
            yerr=[err_lo, err_hi],
            capsize=3.5,
            error_kw={"ecolor": INK_DARK, "elinewidth": 1.0},
            zorder=3,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Spanish (ES)", "Russian (RU)", "Chinese (ZH, 4 pairs)"])
    ax1.set_ylabel("Factual Accuracy (%) ± Subject-Bootstrap 95% CI")
    ax1.set_title("B. V1 Non-Cognate Strict vs. Cognate & Matched Control")
    ax1.set_ylim(0, 88)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.2)

    return _save_fig(fig, out_dir, "fig1_crosslingual_transfer")


def make_fig2_centroid_diagnosis(metrics: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    """Fig 2: Centroid shift vs rotation diagnosis (V1 -> V2 -> V3 -> V4) across ES, RU, ZH."""
    pairs = metrics.get("pairs", {})
    target_langs = ["es", "ru", "zh"]
    variants = [
        ("V1", "V1: Raw EN $R_{en}$", C_CORAL),
        ("V2", "V2: + Target Centroid $\\mu_{B,L}$", C_AMBER),
        ("V3", "V3: + Target Scale $s_L$", C_TEAL),
        ("V4", "V4: Native $R_{en\\to L}$", C_BLUE),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 4.6), constrained_layout=True)
    x = np.arange(len(target_langs))
    width = 0.19

    for idx, (vkey, label, color) in enumerate(variants):
        means, err_lo, err_hi = [], [], []
        for lang in target_langs:
            p, lo, hi = _subject_bootstrap_rate(
                pairs,
                lambda pd, l=lang, v=vkey: pd.get("exp2", {}).get(l, {}).get("variants", {}).get(v, {}).get("all", {}),
                lang=lang,
            )
            means.append(p)
            err_lo.append(max(0.0, p - lo))
            err_hi.append(max(0.0, hi - p))

        pos = x + (idx - 1.5) * width
        bars = ax.bar(
            pos,
            means,
            width=width * 0.90,
            color=color,
            label=label,
            yerr=[err_lo, err_hi],
            capsize=3.0,
            error_kw={"ecolor": INK_DARK, "elinewidth": 1.0},
            zorder=3,
        )
        for b, m, eh in zip(bars, means, err_hi):
            ax.text(
                b.get_x() + b.get_width() / 2.0,
                m + eh + 1.2,
                f"{m:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=INK_DARK,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["Spanish (EN→ES)", "Russian (EN→RU)", "Chinese (EN→ZH, 4 pairs)"])
    ax.set_ylabel("Factual Accuracy (%) ± Subject-Bootstrap 95% CI")
    ax.set_title("Geometric Diagnosis: Centroid Shift vs. Native Cross-Lingual Rotation")
    ax.set_ylim(0, 88)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2)

    return _save_fig(fig, out_dir, "fig2_centroid_diagnosis")


def make_fig3_dark_memories_rescue(metrics: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    """Fig 3: Cross-lingual dark memory rescue rates across ES, RU, ZH."""
    pairs = metrics.get("pairs", {})
    target_langs = ["es", "ru", "zh"]

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5), constrained_layout=True)

    # Panel A: Rescue rate on dark memories (V1, V2, V3 vs Haar random)
    ax0 = axes[0]
    x = np.arange(len(target_langs))
    width = 0.20
    methods = [
        ("V1", "V1 (Raw EN)", C_AMBER),
        ("V2", "V2 (+ Centroid)", C_BLUE),
        ("V3", "V3 (+ Scale)", C_TEAL),
        ("haar_random", "Haar Random", C_SLATE),
    ]
    for idx, (mkey, label, color) in enumerate(methods):
        means, err_lo, err_hi = [], [], []
        for lang in target_langs:
            c, n = _agg_counts(
                pairs,
                lambda pd, l=lang, m=mkey: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get("dark_memories", {}).get(m, {}),
            )
            p = c / max(n, 1)
            lo, hi = wilson_ci(c, n)
            means.append(p * 100.0)
            err_lo.append(max(0.0, (p - lo) * 100.0))
            err_hi.append(max(0.0, (hi - p) * 100.0))
        pos = x + (idx - 1.5) * width
        ax0.bar(
            pos,
            means,
            width=width * 0.90,
            color=color,
            label=label,
            yerr=[err_lo, err_hi],
            capsize=3.0,
            error_kw={"ecolor": INK_DARK, "elinewidth": 1.0},
            zorder=3,
        )

    ax0.set_xticks(x)
    ax0.set_xticklabels(["Spanish (ES)", "Russian (RU)", "Chinese (ZH)"])
    ax0.set_ylabel("Dark Memory Rescue Rate (%) ± Wilson 95% CI")
    ax0.set_title("A. Dark Memory Rescue by Mapping Variant")
    ax0.grid(axis="y", zorder=0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(loc="upper right")

    # Panel B: Trapped in EN vs Universal Dark Memory (using V2)
    ax1 = axes[1]
    width_b = 0.32
    cats = [
        ("trapped_in_en", "Trapped in EN (B knows in EN)", C_PURPLE),
        ("universal_dark_memory", "Universal Dark Memory (B fails EN)", C_CORAL),
    ]
    for idx, (ckey, label, color) in enumerate(cats):
        means, err_lo, err_hi = [], [], []
        for lang in target_langs:
            c, n = _agg_counts(
                pairs,
                lambda pd, l=lang, ck=ckey: pd.get("exp3", {}).get(l, {}).get("buckets", {}).get(ck, {}).get("V2", {}),
            )
            p = c / max(n, 1)
            lo, hi = wilson_ci(c, n)
            means.append(p * 100.0)
            err_lo.append(max(0.0, (p - lo) * 100.0))
            err_hi.append(max(0.0, (hi - p) * 100.0))
        pos = x + (idx - 0.5) * width_b
        ax1.bar(
            pos,
            means,
            width=width_b * 0.90,
            color=color,
            label=label,
            yerr=[err_lo, err_hi],
            capsize=3.5,
            error_kw={"ecolor": INK_DARK, "elinewidth": 1.0},
            zorder=3,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Spanish (ES)", "Russian (RU)", "Chinese (ZH)"])
    ax1.set_ylabel("V2 Rescue Rate (%) ± Wilson 95% CI")
    ax1.set_title("B. Rescue Rate: Trapped-in-EN vs. Universal Dark Memories")
    ax1.set_ylim(0, 38)
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right")

    return _save_fig(fig, out_dir, "fig3_dark_memories_rescue")


def make_fig4_subspace_geometry(metrics: Dict[str, Any], out_dir: Path) -> Tuple[Path, Path]:
    """Fig 4: Top-256 principal angle cosines and centroid displacement across ES, RU, ZH."""
    pairs = metrics.get("pairs", {})
    target_langs = ["es", "ru", "zh"]
    lang_colors = {"es": C_BLUE, "ru": C_TEAL, "zh": C_AMBER}
    lang_labels = {"es": "EN vs. ES", "ru": "EN vs. RU", "zh": "EN vs. ZH"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    # Panel A: Principal angle cosine spectrum (averaged across recipients)
    ax0 = axes[0]
    for lang in target_langs:
        curves: List[np.ndarray] = []
        for pdata in pairs.values():
            cos_list = (
                pdata.get("exp2", {})
                .get(lang, {})
                .get("geometry", {})
                .get("principal_angles_top256", {})
                .get("cosines", [])
            )
            if cos_list:
                curves.append(np.asarray(cos_list, dtype=float))
        if curves:
            min_k = min(len(c) for c in curves)
            arr = np.stack([c[:min_k] for c in curves], axis=0)
            mean_c = arr.mean(axis=0)
            std_c = arr.std(axis=0)
            ks = np.arange(1, min_k + 1)
            ax0.plot(ks, mean_c, color=lang_colors[lang], linewidth=2.0, label=lang_labels[lang])
            ax0.fill_between(ks, np.clip(mean_c - std_c, 0, 1), np.clip(mean_c + std_c, 0, 1), color=lang_colors[lang], alpha=0.14)

    ax0.set_xlabel("Principal Component Rank $k$ (Top-256 Subspace)")
    ax0.set_ylabel("Principal Angle Cosine $\\cos(\\theta_k)$")
    ax0.set_ylim(0.0, 1.05)
    ax0.set_title("A. Subspace Alignment in Recipient $B$ (Top-256 SVD)")
    ax0.grid(True, zorder=0)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)
    ax0.legend(loc="lower left")

    # Panel B: Centroid L2 relative displacement & cosine distance
    ax1 = axes[1]
    x = np.arange(len(target_langs))
    rel_l2_means, cos_dist_means = [], []
    for lang in target_langs:
        l2s, cds = [], []
        for pdata in pairs.values():
            cs = pdata.get("exp2", {}).get(lang, {}).get("geometry", {}).get("centroid_shift", {})
            if cs:
                l2s.append(float(cs.get("relative_l2", 0.0)))
                cds.append(float(cs.get("cosine_distance", 0.0)))
        rel_l2_means.append(float(np.mean(l2s)) if l2s else 0.0)
        cos_dist_means.append(float(np.mean(cds)) if cds else 0.0)

    width = 0.34
    ax1.bar(x - width / 2, rel_l2_means, width=width * 0.9, color=C_PURPLE, label="Relative L2 $\\|\\mu_{B,L} - \\mu_{B,en}\\| / \\|\\mu_{B,en}\\|$", zorder=3)
    ax1.bar(x + width / 2, cos_dist_means, width=width * 0.9, color=C_CORAL, label="Cosine Distance $1 - \\cos(\\mu_{B,L}, \\mu_{B,en})$", zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Spanish (ES)", "Russian (RU)", "Chinese (ZH)"])
    ax1.set_ylabel("Displacement Magnitude")
    ax1.set_title("B. Recipient Centroid Shift Relative to English")
    ax1.grid(axis="y", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left")

    return _save_fig(fig, out_dir, "fig4_subspace_geometry")


def generate_all_figures(metrics_path: Path, out_dir: Path) -> List[Path]:
    _apply_editorial_style()
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    outputs: List[Path] = []
    for fn in (
        make_fig1_crosslingual_transfer,
        make_fig2_centroid_diagnosis,
        make_fig3_dark_memories_rescue,
        make_fig4_subspace_geometry,
    ):
        png, svg = fn(metrics, out_dir)
        outputs.extend([png, svg])
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate 4 publication figures for Plato's Key cross-lingual.")
    parser.add_argument("--metrics", type=Path, default=REPO_ROOT / "results" / "metrics.json")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results" / "figures")
    args = parser.parse_args(argv)

    paths = generate_all_figures(args.metrics, args.out_dir)
    for p in paths:
        print(f"Generated: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
