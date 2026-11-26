# pv-perm

**Peak–valley permutation tests** for comparing any two 1D signals along a shared coordinate axis.

Use it whenever you ask: *do high regions of signal B tend to coincide with high values of signal A more than expected by chance, after preserving the block structure of peaks and valleys?*

Originally developed for genomic recombination tracks, but the method is domain-agnostic (climate, sensors, imaging profiles, finance, etc.).

## Install

```bash
git clone https://github.com/ldgonzalezvazquez/pv-perm.git
cd pv-perm
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires **Python ≥ 3.10**.

## Input format

A CSV with at least:

| column | meaning |
|---|---|
| `position` | ordered coordinate (site, time, index, …) |
| `signal_A` | target / response values |
| `signal_B` | predictor / comparison values |

Column names are free; pass them with CLI flags. Rows with missing values are dropped.

## Method (short)

1. **Define peaks** on the predictor (and, for plots, optionally on the target) by a fixed threshold or a percentile of the raw series.
2. **Merge close peaks** if the gap between consecutive peak blocks is shorter than `--merge-gap-nt` (default 100 coordinate units).
3. Optionally set **window size** to the median merged peak length (`peak_median_from_threshold.py`), then expand the binary peak/valley (P/V) mask with that window.
4. **Observed statistic**: \(\sum_i A_i \cdot M_i\), where \(M\) is the binary peak mask of B.
5. **Null model**: keep the multiset of peak lengths and valley lengths; shuffle them separately; rebuild an alternating P/V mask (start state fixed or randomized). Repeat \(N\) times (default 10 000).
6. **Empirical p-value** (upper tail): \((\#\{null \ge observed\} + 1) / (N + 1)\).

This preserves local block structure better than permuting individual positions.

> Note: in `permutation_pv_test.py` the target column flag is still named `--fgt-col` for historical reasons. Pass any target series there.

## Quick start

```bash
# 1) Suggested window = median peak length of the predictor
python3 scripts/peak_median_from_threshold.py \
  --input-csv examples/sample_signals.csv \
  --output-txt examples/out/B_median.txt \
  --position-col position \
  --signal-col signal_B \
  --peak-mode percentile \
  --peak-percentile 95 \
  --merge-gap-nt 50

# 2) Permutation test (A = target, B = predictor)
python3 scripts/permutation_pv_test.py \
  --input-csv examples/sample_signals.csv \
  --output-txt examples/out/A_vs_B.txt \
  --position-col position \
  --fgt-col signal_A \
  --predictor-col signal_B \
  --peak-mode percentile \
  --peak-percentile 95 \
  --window-size 50 \
  --merge-gap-nt 50 \
  --n-permutations 5000 \
  --seed 7

# 3) Figure
python3 scripts/plot_pv_comparison.py \
  --input-csv examples/sample_signals.csv \
  --output-png examples/out/A_vs_B.png \
  --position-col position \
  --target-col signal_A \
  --predictor-col signal_B \
  --peak-mode percentile \
  --peak-percentile 95 \
  --window-size 50 \
  --merge-gap 50 \
  --perm-txt examples/out/A_vs_B.txt
```

Or run the bundled example:

```bash
bash examples/run_example.sh
```

## Scripts

| script | role |
|---|---|
| `scripts/peak_median_from_threshold.py` | median peak length after thresholding + merge |
| `scripts/permutation_pv_test.py` | block P/V permutation test |
| `scripts/plot_pv_comparison.py` | overlay plot + optional p-value footer |

### Useful flags (`permutation_pv_test.py`)

- `--peak-mode {percentile,threshold}` / `--peak-percentile` / `--peak-threshold`
- `--window-size`, `--window-stat {max,mean,median}`
- `--merge-gap-nt`
- `--n-permutations`, `--alpha`, `--seed`
- `--permute-start {random,observed}`
- `--predictor-type {signal,trs}` (`trs` = special binary-like threshold helper)

Swap columns to reverse the comparison direction. Run once per pair; there is no hard limit on how many pairs you test.

## Outputs

- `*.txt` summary: observed statistic, null mean/sd, empirical p-value, reject / do-not-reject at `--alpha`.
- Optional `--null-out-csv` for the null distribution.
- `plot_pv_comparison.py` writes a PNG with min–max scaled traces and shaded peaks.

## Citation / provenance

Core analysis scripts are the same peak–valley permutation tools used in the SRARec / FGT-ratio comparison workflow (Luis Daniel González Vázquez). Plotting helper added for portable reuse.

## License

MIT
