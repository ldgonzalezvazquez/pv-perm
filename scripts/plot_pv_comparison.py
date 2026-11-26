#!/usr/bin/env python3
"""
Plot two 1D signals along a shared coordinate axis, with peak shading
and an optional permutation-summary table.

Generic: any pair of numeric columns (not limited to genomic recombination).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def minmax(x: np.ndarray) -> np.ndarray:
    m = np.nanmin(x)
    M = np.nanmax(x)
    if not np.isfinite(m) or not np.isfinite(M) or M <= m:
        return np.zeros_like(x, dtype=float)
    return (x - m) / (M - m)


def expand_peak_mask(mask: np.ndarray, window_size: int) -> np.ndarray:
    if window_size <= 1:
        return mask.astype(bool, copy=True)
    rolled = (
        pd.Series(mask.astype(float))
        .rolling(window=window_size, center=True, min_periods=1)
        .max()
        .to_numpy()
    )
    return rolled > 0.0


def merge_close_peaks(mask: np.ndarray, max_gap: int) -> np.ndarray:
    if max_gap <= 0:
        return mask.astype(bool, copy=True)
    out = mask.astype(np.int8, copy=True)
    n = len(out)
    i = 0
    while i < n:
        if out[i] != 0:
            i += 1
            continue
        j = i
        while j + 1 < n and out[j + 1] == 0:
            j += 1
        gap_len = j - i + 1
        left = i - 1 >= 0 and out[i - 1] == 1
        right = j + 1 < n and out[j + 1] == 1
        if left and right and gap_len < max_gap:
            out[i : j + 1] = 1
        i = j + 1
    return out.astype(bool)


def peak_segments(x: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    segs: list[tuple[float, float]] = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        segs.append((float(x[i]), float(x[j])))
        i = j + 1
    return segs


def shade(ax, segs, color: str, alpha: float = 0.18) -> None:
    for a, b in segs:
        ax.axvspan(a, b, color=color, alpha=alpha, lw=0, zorder=1)


def parse_perm_txt(path: Path | None) -> dict[str, str]:
    if path is None or not path.exists():
        return {}
    out: dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ":" not in ln:
            continue
        k, v = ln.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot peak/valley comparison of two 1D signals")
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--output-png", required=True)
    ap.add_argument("--position-col", default="position")
    ap.add_argument("--target-col", required=True, help="Response / target signal")
    ap.add_argument("--predictor-col", required=True, help="Predictor / comparison signal")
    ap.add_argument("--target-label", default=None)
    ap.add_argument("--predictor-label", default=None)
    ap.add_argument("--peak-mode", choices=["percentile", "threshold"], default="percentile")
    ap.add_argument("--peak-percentile", type=float, default=95.0)
    ap.add_argument("--peak-threshold", type=float, default=None)
    ap.add_argument("--predictor-peak-mode", choices=["percentile", "threshold", "same"], default="same")
    ap.add_argument("--predictor-peak-percentile", type=float, default=None)
    ap.add_argument("--predictor-peak-threshold", type=float, default=None)
    ap.add_argument("--window-size", type=int, default=1)
    ap.add_argument("--merge-gap", type=int, default=100)
    ap.add_argument("--perm-txt", default=None, help="Optional permutation summary .txt")
    ap.add_argument("--title", default="Peak / valley signal comparison")
    ap.add_argument("--dpi", type=int, default=160)
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    needed = [args.position_col, args.target_col, args.predictor_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df = df[needed].dropna().sort_values(args.position_col)
    x = pd.to_numeric(df[args.position_col], errors="coerce").to_numpy(dtype=float)
    y_t = pd.to_numeric(df[args.target_col], errors="coerce").to_numpy(dtype=float)
    y_p = pd.to_numeric(df[args.predictor_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(y_t) & np.isfinite(y_p)
    x, y_t, y_p = x[valid], y_t[valid], y_p[valid]

    def thr_and_mask(values: np.ndarray, mode: str, percentile: float, threshold: float | None):
        if mode == "percentile":
            thr = float(np.nanpercentile(values, percentile))
        else:
            if threshold is None:
                raise ValueError("peak-threshold required when peak-mode=threshold")
            thr = float(threshold)
        mask = expand_peak_mask(values >= thr, args.window_size)
        mask = merge_close_peaks(mask, args.merge_gap)
        return thr, mask

    thr_t, mask_t = thr_and_mask(y_t, args.peak_mode, args.peak_percentile, args.peak_threshold)

    p_mode = args.peak_mode if args.predictor_peak_mode == "same" else args.predictor_peak_mode
    p_pct = args.peak_percentile if args.predictor_peak_percentile is None else args.predictor_peak_percentile
    p_thr = args.peak_threshold if args.predictor_peak_threshold is None else args.predictor_peak_threshold
    thr_p, mask_p = thr_and_mask(y_p, p_mode, p_pct, p_thr)

    t_lab = args.target_label or args.target_col
    p_lab = args.predictor_label or args.predictor_col

    fig_h = 4.8 if args.perm_txt else 3.6
    fig, ax = plt.subplots(figsize=(11.5, fig_h))
    shade(ax, peak_segments(x, mask_p), "#1f77b4", 0.16)
    shade(ax, peak_segments(x, mask_t), "#d62728", 0.16)
    ax.plot(x, minmax(y_p), color="#1f77b4", lw=1.3, label=f"{p_lab} (thr={thr_p:.3g})")
    ax.plot(x, minmax(y_t), color="#d62728", lw=1.3, label=f"{t_lab} (thr={thr_t:.3g})")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(float(x[0]), float(x[-1]))
    ax.set_ylabel("min–max scaled")
    ax.set_xlabel(args.position_col)
    ax.set_title(args.title)
    ax.legend(
        handles=[
            Line2D([0], [0], color="#1f77b4", lw=1.5, label=p_lab),
            Line2D([0], [0], color="#d62728", lw=1.5, label=t_lab),
        ],
        loc="upper right",
        frameon=False,
    )

    perm = parse_perm_txt(Path(args.perm_txt) if args.perm_txt else None)
    if perm:
        p_emp = perm.get("empirical_p_upper_tail", "NA")
        corr = perm.get("correlation_found", "NA")
        nperm = perm.get("n_permutations", "NA")
        w = perm.get("window_size", str(args.window_size))
        thr_used = perm.get("peak_threshold_used", f"{thr_p:.3g}")
        # compact footer table
        txt = (
            f"Permutation  |  p_empirical={p_emp}  |  correlation={corr}  |  "
            f"n_perm={nperm}  |  window={w}  |  peak_thr={thr_used}"
        )
        fig.text(0.5, 0.02, txt, ha="center", va="bottom", fontsize=9, family="monospace")
        fig.subplots_adjust(bottom=0.18)
    else:
        fig.tight_layout()

    out = Path(args.output_png)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")


if __name__ == "__main__":
    main()
