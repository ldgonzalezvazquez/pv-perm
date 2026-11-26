#!/usr/bin/env python3
"""
REVISADO A DÍA 22/04/2026 - LUIS DANIEL GONZÁLEZ VÁZQUEZ
Permutation test for P/V peak-valley masks against FGT ratio.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def rolling_summary(values: pd.Series, window_size: int, stat: str) -> pd.Series:
    """Compute rolling summary (max/mean/median) for a signal."""
    if window_size <= 1:
        return values
    roller = values.rolling(window=window_size, center=True, min_periods=1)
    if stat == "max":
        return roller.max()
    if stat == "mean":
        return roller.mean()
    if stat == "median":
        return roller.median()
    raise ValueError(f"window-stat no soportado: {stat}")


def smooth_binary_mask(mask: np.ndarray, window_size: int, stat: str) -> np.ndarray:
    """
    Apply windowing to an already-defined binary P/V mask.
    This step is post-threshold and only expands/smooths P/V regions.
    """
    if window_size <= 1:
        return mask.astype(np.int8, copy=True)
    s = pd.Series(mask.astype(float, copy=False))
    score = rolling_summary(s, window_size, stat)
    if stat == "max":
        out = (score > 0.0).astype(np.int8).to_numpy()
    else:
        out = (score >= 0.5).astype(np.int8).to_numpy()
    return out


def merge_close_peaks(mask: np.ndarray, max_gap_nt: int) -> np.ndarray:
    """
    Merge nearby peak blocks by filling internal valley gaps shorter than max_gap_nt.
    Example: P...P with gap < max_gap_nt becomes one merged peak block.
    """
    if max_gap_nt <= 0:
        return mask.astype(np.int8, copy=True)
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
        left_peak = i - 1 >= 0 and out[i - 1] == 1
        right_peak = j + 1 < n and out[j + 1] == 1
        if left_peak and right_peak and gap_len < max_gap_nt:
            out[i : j + 1] = 1
        i = j + 1
    return out


def extract_runs(mask: np.ndarray) -> tuple[list[int], int]:
    """Extract consecutive run lengths and start state from a binary mask."""
    lengths: list[int] = []
    current = int(mask[0])
    run_len = 1
    for x in mask[1:]:
        xi = int(x)
        if xi == current:
            run_len += 1
        else:
            lengths.append(run_len)
            current = xi
            run_len = 1
    lengths.append(run_len)
    return lengths, int(mask[0])


def rebuild_mask(lengths: np.ndarray, start_state: int, n: int) -> np.ndarray:
    """Rebuild alternating binary mask from run lengths and start state."""
    out = np.zeros(n, dtype=np.int8)
    cursor = 0
    state = start_state
    for run_len in lengths:
        end = min(n, cursor + int(run_len))
        out[cursor:end] = state
        cursor = end
        state = 1 - state
        if cursor >= n:
            break
    return out


def build_peak_mask(
    predictor: pd.Series,
    predictor_type: str,
    window_size: int,
    window_stat: str,
    peak_mode: str,
    peak_percentile: float,
    peak_threshold: float | None,
    trs_max_mismatches: int,
    trs_motif_length: int,
    merge_gap_nt: int,
) -> tuple[np.ndarray, float]:
    """Build binary peak/valley mask and return threshold used."""
    if predictor_type == "trs":
        threshold = 1.0 - (trs_max_mismatches / float(trs_motif_length))
        base_mask = (predictor >= threshold).astype(np.int8).to_numpy()
        mask = smooth_binary_mask(base_mask, window_size, window_stat)
        mask = merge_close_peaks(mask, merge_gap_nt)
        return mask, float(threshold)

    raw = predictor.to_numpy(dtype=float)
    if peak_mode == "percentile":
        threshold = float(np.nanpercentile(raw, peak_percentile))
    else:
        if peak_threshold is None:
            raise ValueError("peak-threshold es obligatorio cuando peak-mode=threshold")
        threshold = float(peak_threshold)
    base_mask = (predictor >= threshold).astype(np.int8).to_numpy()
    mask = smooth_binary_mask(base_mask, window_size, window_stat)
    mask = merge_close_peaks(mask, merge_gap_nt)
    return mask, float(threshold)


def main() -> None:
    p = argparse.ArgumentParser(description="Permutation test P/V vs FGT-ratio")
    p.add_argument("--input-csv", required=True, help="CSV con posiciones, FGT y predictor")
    p.add_argument("--output-txt", required=True, help="Salida resumen (.txt)")
    p.add_argument("--position-col", default="position_1based")
    p.add_argument("--fgt-col", default="FGT_ratio")
    p.add_argument("--predictor-col", required=True)
    p.add_argument("--predictor-type", choices=["signal", "trs"], default="signal")
    p.add_argument("--window-size", type=int, default=1, help="Ventana nt para clasificar P/V")
    p.add_argument("--window-stat", choices=["max", "mean", "median"], default="max")
    p.add_argument("--peak-mode", choices=["percentile", "threshold"], default="percentile")
    p.add_argument("--peak-percentile", type=float, default=95.0)
    p.add_argument("--peak-threshold", type=float, default=None)
    p.add_argument("--trs-max-mismatches", type=int, default=1)
    p.add_argument("--trs-motif-length", type=int, default=6)
    p.add_argument("--merge-gap-nt", type=int, default=100, help="Fusionar picos separados por gap < N nt")
    p.add_argument("--n-permutations", type=int, default=10000)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument(
        "--permute-start",
        choices=["observed", "random"],
        default="random",
        help="observed: mantiene inicio real; random: cada permutacion puede iniciar en P o V",
    )
    p.add_argument(
        "--null-out-csv",
        default=None,
        help="Opcional: guardar estadisticos nulos (si se usa, preferir dirty_files/)",
    )
    args = p.parse_args()

    df = pd.read_csv(args.input_csv).sort_values(args.position_col).copy()
    needed = [args.position_col, args.fgt_col, args.predictor_col]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")

    df = df[needed].dropna().copy()
    if len(df) == 0:
        raise ValueError("No hay filas validas tras dropna()")

    fgt = pd.to_numeric(df[args.fgt_col], errors="coerce")
    pred = pd.to_numeric(df[args.predictor_col], errors="coerce")
    valid = (~fgt.isna()) & (~pred.isna())
    df = df.loc[valid].copy()
    fgt = fgt.loc[valid]
    pred = pred.loc[valid]
    if len(df) == 0:
        raise ValueError("No hay datos numericos validos")

    peak_mask, peak_threshold_used = build_peak_mask(
        predictor=pred,
        predictor_type=args.predictor_type,
        window_size=args.window_size,
        window_stat=args.window_stat,
        peak_mode=args.peak_mode,
        peak_percentile=args.peak_percentile,
        peak_threshold=args.peak_threshold,
        trs_max_mismatches=args.trs_max_mismatches,
        trs_motif_length=args.trs_motif_length,
        merge_gap_nt=args.merge_gap_nt,
    )

    if peak_mask.min() == peak_mask.max():
        out_path = Path(args.output_txt)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_lines = [
            "Permutation test summary (P/V blocks vs FGT)",
            "",
            f"input_csv: {args.input_csv}",
            f"predictor_col: {args.predictor_col}",
            f"predictor_type: {args.predictor_type}",
            f"fgt_col: {args.fgt_col}",
            f"n_points: {len(peak_mask)}",
            f"peak_threshold_used: {peak_threshold_used:.8g}",
            "",
            "correlation_found: NOT_EVALUABLE",
            "decision: NOT_EVALUABLE_SINGLE_CLASS_PV",
            "note: La clasificacion P/V produjo una sola clase; ajusta umbrales/parametros.",
        ]
        out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"[OK] Output (not evaluable): {out_path}")
        return

    lengths, observed_start = extract_runs(peak_mask)
    lengths_arr = np.asarray(lengths, dtype=int)
    n = len(peak_mask)
    fgt_arr = fgt.to_numpy(dtype=float)
    n_runs = len(lengths_arr)
    run_states_observed = np.asarray(
        [observed_start if i % 2 == 0 else 1 - observed_start for i in range(n_runs)],
        dtype=np.int8,
    )
    peak_lengths = lengths_arr[run_states_observed == 1]
    valley_lengths = lengths_arr[run_states_observed == 0]

    observed_stat = float(np.sum(fgt_arr * peak_mask))
    rng = np.random.default_rng(args.seed)
    null_stats = np.zeros(args.n_permutations, dtype=float)
    #AQUUIIII
    if args.permute_start == "random":
        n0 = args.n_permutations // 2
        n1 = args.n_permutations - n0
        start_states = np.asarray(([0] * n0) + ([1] * n1), dtype=np.int8)
        start_states = rng.permutation(start_states)
    else:
        start_states = np.asarray([observed_start] * args.n_permutations, dtype=np.int8)

    for i in range(args.n_permutations):
        shuffled_peak = rng.permutation(peak_lengths)
        shuffled_valley = rng.permutation(valley_lengths)

        perm_lengths = np.empty(n_runs, dtype=int)
        perm_lengths[run_states_observed == 1] = shuffled_peak
        perm_lengths[run_states_observed == 0] = shuffled_valley

        # Base reconstruction always uses observed run-state template.
        perm_mask = rebuild_mask(perm_lengths, observed_start, n)

        # If requested start differs, rotate by first run length so the
        # sequence starts at next run (opposite class) without mixing P/V classes.
        requested_start = int(start_states[i])
        if requested_start != observed_start:
            shift = int(perm_lengths[0])
            perm_mask = np.roll(perm_mask, -shift)

        null_stats[i] = float(np.sum(fgt_arr * perm_mask))

    ge_count = int(np.sum(null_stats >= observed_stat))
    p_empirical = (ge_count + 1.0) / (args.n_permutations + 1.0)
    correlated = p_empirical < args.alpha

    out_lines = [
        "Permutation test summary (P/V blocks vs FGT)",
        "",
        f"input_csv: {args.input_csv}",
        f"predictor_col: {args.predictor_col}",
        f"predictor_type: {args.predictor_type}",
        f"fgt_col: {args.fgt_col}",
        f"n_points: {n}",
        f"n_runs: {len(lengths)}",
        f"start_state_observed: {'P' if observed_start == 1 else 'V'}",
        f"permute_start: {args.permute_start}",
        f"window_size: {args.window_size}",
        f"window_stat: {args.window_stat}",
        f"peak_mode: {args.peak_mode}",
        f"peak_percentile: {args.peak_percentile}",
        f"peak_threshold_used: {peak_threshold_used:.8g}",
        f"trs_max_mismatches: {args.trs_max_mismatches}",
        f"trs_motif_length: {args.trs_motif_length}",
        f"merge_gap_nt: {args.merge_gap_nt}",
        f"n_permutations: {args.n_permutations}",
        f"alpha: {args.alpha}",
        f"seed: {args.seed}",
        "",
        f"observed_stat_sum(FGT*P): {observed_stat:.10g}",
        f"null_mean: {float(np.mean(null_stats)):.10g}",
        f"null_std: {float(np.std(null_stats, ddof=1)):.10g}",
        f"empirical_p_upper_tail: {p_empirical:.10g}",
        "",
        f"correlation_found: {'YES' if correlated else 'NO'}",
        f"decision_alpha_{args.alpha}: {'REJECT_H0' if correlated else 'DO_NOT_REJECT_H0'}",
    ]

    out_path = Path(args.output_txt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"[OK] Output: {out_path}")

    if args.null_out_csv:
        null_path = Path(args.null_out_csv)
        null_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"null_stat": null_stats}).to_csv(null_path, index=False)
        print(f"[OK] Null distribution: {null_path}")


if __name__ == "__main__":
    main()
