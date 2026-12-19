"""Standalone verification script for the Google Willow 2024 5-Zone Unsupervised QEC archive.

Verifies bit-for-bit integrity between CSV summary tables and bit-packed `.outcomes.npz`
per-shot logical outcome archives across all 84 configurations (4,200,000 real hardware shots).
Optionally computes exact paired two-sided McNemar p-values when Google's published outcome
archive (`google_shipped.outcomes.npz`) is supplied via `--google-outcomes`.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "results"

PATCHES = {
    3: ["q10_7", "q2_7", "q4_5", "q4_9", "q6_11", "q6_3", "q6_7", "q8_5", "q8_9"],
    5: ["q4_7", "q6_5", "q6_9", "q8_7"],
    7: ["q6_7"],
}


def logical_error_per_cycle(ler: float, rounds: int) -> float:
    return 0.5 * (1.0 - (1.0 - 2.0 * ler) ** (1.0 / rounds))


def verify_pair(csv_path: Path, npz_path: Path, g_npz=None) -> tuple[int, float]:
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    z = np.load(npz_path)
    d = int(rows[0]["distance"])
    n_shots = int(rows[0]["shots"])
    expected = 2 * len(PATCHES[d]) * 3
    assert len(rows) == expected and len(z.files) == expected

    ours, grls = [], []
    tw = tl = 0
    for row in rows:
        b, p, r, dec = row["basis"], row["orientation"], int(row["rounds"]), row["decoder"]
        key = f"d{d}|{b}|{p}|r{r}|{dec}|n{n_shots}"
        out = np.unpackbits(z[key])[:n_shots].astype(bool)
        assert int(out.sum()) == int(row["n_errors"])
        perc = logical_error_per_cycle(float(out.mean()), r)
        assert abs(perc - float(row["ler_per_cycle"])) < 1e-12
        ours.append(perc * 1e3)

        if g_npz is not None:
            o_g = np.unpackbits(g_npz[f"d{d}|{b}|{p}|r{r}|google-harmony-rl|n50000"])[:n_shots].astype(bool)
            grls.append(logical_error_per_cycle(float(o_g.mean()), r) * 1e3)
            tw += int(np.sum((~out) & o_g))
            tl += int(np.sum(out & (~o_g)))

    mean_ours = float(np.mean(ours))
    if g_npz is not None:
        from scipy.stats import binomtest

        pv = binomtest(tw, tw + tl, 0.5).pvalue
        mean_g = float(np.mean(grls))
        rel = (mean_ours - mean_g) / mean_g * 100.0
        print(
            f"[PASS] {csv_path.name:40s} | d={d} ({expected * n_shots:,} shots) | "
            f"Ours={mean_ours:.4f}e-3 vs Google-RL={mean_g:.4f}e-3 ({rel:+.2f}%) | "
            f"{tw:,}W/{tl:,}L (net {tw - tl:+,}) | p={pv:.3e}"
        )
    else:
        print(
            f"[PASS] {csv_path.name:40s} | d={d} ({expected * n_shots:,} shots) | "
            f"Mean LER/cycle={mean_ours:.4f}e-3 (bit-exact CSV <-> NPZ verified)"
        )
    return d, mean_ours


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--google-outcomes", type=Path, default=None, help="Optional path to google_shipped.outcomes.npz")
    args = ap.parse_args()
    g_npz = np.load(args.google_outcomes) if args.google_outcomes and args.google_outcomes.exists() else None

    means = {}
    for csv_path in sorted(DATA_DIR.glob("*.csv")):
        npz_path = csv_path.with_suffix(".outcomes.npz")
        if npz_path.exists():
            d, m = verify_pair(csv_path, npz_path, g_npz)
            means[csv_path.name] = m

    if "d3_tesseract_5zone_online_50k.csv" in means and "d7_tesseract_5zone_univ_50k.csv" in means:
        lam_37 = np.sqrt(means["d3_tesseract_5zone_online_50k.csv"] / means["d7_tesseract_5zone_univ_50k.csv"])
        lam_57 = means["d5_tesseract_5zone_univ_50k.csv"] / means["d7_tesseract_5zone_univ_50k.csv"]
        print(f"[INFO] Headline Lambda(3->7) = {lam_37:.3f} | Lambda(5->7) = {lam_57:.3f}")


if __name__ == "__main__":
    main()
