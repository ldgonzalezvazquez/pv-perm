#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_peak_mask(values: np.ndarray, mode: str, threshold: float | None, percentile: float) -> tuple[np.ndarray, float]:
    if mode == "threshold":
        if threshold is None:
            raise ValueError("When peak-mode=threshold, --peak-threshold is required.")
        thr = float(threshold)
    else:
        thr = float(np.nanpercentile(values, percentile))
    return values >= thr, thr


def peak_segments(pos: np.ndarray, mask: np.ndarray) -> list[list[int]]:
    segs: list[list[int]] = []
    i = 0
    n = len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        segs.append([int(pos[i]), int(pos[j])])
        i = j + 1
    return segs


def merge_close_segments(segs: list[list[int]], merge_gap_nt: int) -> list[list[int]]:
    if not segs:
        return []
    out = [segs[0][:]]
    for a, b in segs[1:]:
        # Requested criterion: start(next) - end(prev) < merge_gap_nt
        if a - out[-1][1] < merge_gap_nt:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Compute median peak length for one signal line.")
    p.add_argument("--input-csv", required=True)
    p.add_argument("--output-txt", required=True)
    p.add_argument("--position-col", default="position_1based")
    p.add_argument("--signal-col", required=True)
    p.add_argument("--peak-mode", choices=["threshold", "percentile"], default="threshold")
    p.add_argument("--peak-threshold", type=float, default=None)
    p.add_argument("--peak-percentile", type=float, default=95.0)
    p.add_argument("--merge-gap-nt", type=int, default=100)
    args = p.parse_args()

    df = pd.read_csv(args.input_csv, usecols=[args.position_col, args.signal_col]).dropna()
    df = df.sort_values(args.position_col)
    pos = pd.to_numeric(df[args.position_col], errors="coerce").to_numpy(dtype=float)
    values = pd.to_numeric(df[args.signal_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(pos) & np.isfinite(values)
    pos = pos[valid].astype(int)
    values = values[valid]
    if len(pos) == 0:
        raise ValueError("No valid numeric rows after filtering.")

    base_mask, thr_used = build_peak_mask(values, args.peak_mode, args.peak_threshold, args.peak_percentile)
    raw_segs = peak_segments(pos, base_mask)
    merged_segs = merge_close_segments(raw_segs, args.merge_gap_nt)
    lengths = np.asarray([b - a + 1 for a, b in merged_segs], dtype=float)
    median_len = float(np.median(lengths)) if len(lengths) else float("nan")

    out_lines = [
        "Peak median summary",
        "",
        f"input_csv: {args.input_csv}",
        f"position_col: {args.position_col}",
        f"signal_col: {args.signal_col}",
        f"peak_mode: {args.peak_mode}",
        f"peak_threshold_used: {thr_used:.10g}",
        f"merge_gap_nt: {args.merge_gap_nt}",
        "",
        f"n_points: {len(values)}",
        f"n_peak_points: {int(np.sum(base_mask))}",
        f"n_segments_raw: {len(raw_segs)}",
        f"n_segments_merged: {len(merged_segs)}",
        f"median_peak_length_nt: {median_len:.10g}",
    ]

    out_path = Path(args.output_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"[OK] {out_path}")


if __name__ == "__main__":
    main()
