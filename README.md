# Zero-RL Unsupervised Five-Zone Calibration for Hypergraph Surface-Code Decoding on Google Willow (2024)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25427797.svg)](https://doi.org/10.5281/zenodo.25427797)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)

**Preprint PDF:** [`Willow2024_FiveZone_Unsupervised_QEC_Novic_2026.pdf`](Willow2024_FiveZone_Unsupervised_QEC_Novic_2026.pdf)  
**Official Zenodo Record:** https://doi.org/10.5281/zenodo.25427797  
**Companion Paper (Google Willow 2026 / AlphaQubit 2):** [willow2026-boltzmann-qec](https://github.com/dumitrunovic-svg/willow2026-boltzmann-qec) ([DOI: 10.5281/zenodo.25427799](https://doi.org/10.5281/zenodo.25427799))

---

## Overview

We evaluate an unsupervised, zero-reinforcement-learning (zero-RL) statistical noise-calibration pipeline across the **entire published Google Willow 2024 surface-code memory dataset** (*Nature* 2025; **4,200,000 real quantum hardware shots** across all 84 official `(basis, patch, rounds)` configurations × 50,000 shots), using an unmodified off-the-shelf hypergraph A* decoder (`TesseractDecoder`, `beam_climbing=True`, `det_beam=20`).

The calibrator combines:
1. **Exact Five-Zone Spatiotemporal Topology Classification** (`BULK_T`, `BULK_S`, `BULK_D`, `BOUNDARY`, `HYPER`) derived purely from Stim detector coordinates `(x, y, t)`.
2. **Concrete-DEM Superset Moment Inversion** estimating empirical error probabilities directly from unlabeled syndrome frequencies (zero logical observable labels).
3. **11-Run Disjoint Unlabeled Pooling** under strict zero-leakage cross-run evaluation (Protocol A), plus an online unlabeled single-run mode (Protocol B) that resolves non-stationary TLS drift.
4. **Four Universal Frozen Shrinkage Constants** applied identically across every distance, patch, basis, and round depth:
   `alpha_1d = 0.60`, `alpha_edge = 0.85`, `alpha_hyper = 0.88`, `delta_miss = -0.50`.

---

## Verified Headline Results (4,200,000 Real Willow 2024 Shots)

| Distance | Configs | Shots | Protocol | Google Harmony RL (LER/cyc ×10⁻³) | Five-Zone + Tesseract (LER/cyc ×10⁻³) | Relative Gain | Paired W / L (Net) | Exact McNemar `p` | Configs Won |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`d = 7`** | 6 | 300,000 | A (Cross-run, 0-RL) | `1.6188` | **`1.5329`** | **`-5.30%`** | `1,636 / 1,068` (`+568`) | **`1.39 × 10⁻¹⁴`** | **5 / 6** |
| **`d = 5`** | 24 | 1,200,000 | A (Cross-run, 0-RL) | `3.4964` | **`3.4217`** | **`-2.14%`** | `10,590 / 8,468` (`+2,122`) | **`7.99 × 10⁻²⁸`** | **16 / 24** |
| **`d = 3`** | 54 | 2,700,000 | B (Online unlabeled, 0-RL) | `7.1468` | **`7.1084`** | **`-0.54%`** | `36,287 / 33,166` (`+3,121`) | **`2.88 × 10⁻¹⁶`** | **30 / 54** |
| `d = 3` (ref) | 54 | 2,700,000 | A (Cross-run, 0-RL) | `7.1468` | `7.2747` | `+1.79%` | `35,660 / 41,250` (`-5,590`) | `1.13 × 10⁻⁹⁰` | 21 / 54 |

- **Logical Error Suppression Factor `Λ(3 → 7)`:** increases from **`2.101`** (Google Harmony RL) to **`2.163`** (`Λ(5 → 7): 2.160 → 2.232`).
- **Peak Single-Configuration Reduction (`d = 7`, `Z`, `r = 30`):** **`-11.30%`** (`1.5637 × 10⁻³` vs. `1.7629 × 10⁻³`, `p = 2.6 × 10⁻¹²`).

---

## Repository Contents

- `Willow2024_FiveZone_Unsupervised_QEC_Novic_2026.pdf` — Complete technical paper with full derivations, figures, and verification tables.
- `willow_5zone_calibrator.py` — Clean standalone Python implementation of the five-zone moment-inversion calibrator and frozen 4-parameter shrinkage law.
- `verify_release.py` — Standalone verification script checking bit-for-bit consistency between CSV tables and bit-packed `.outcomes.npz` archives across all 4.2M shots.
- `willow2024_verified_summary.json` — Machine-readable summary of all headline metrics and `d = 7` per-configuration tables.
- `results/` — Per-configuration CSV summaries and bit-packed `.outcomes.npz` logical error outcomes for all 84 Willow 2024 configurations.

## Quick Verification

```bash
python3 verify_release.py
```

If you also have Google's published Willow 2024 outcome archive (`google_shipped.outcomes.npz`), run paired McNemar verification directly:

```bash
python3 verify_release.py --google-outcomes /path/to/google_shipped.outcomes.npz
```

## Citation

```bibtex
@misc{novic2026willow2024,
  author       = {Novic, Dumitru},
  title        = {Zero-RL Unsupervised Five-Zone Calibration for Hypergraph Surface-Code Decoding on Google Willow (4.2 Million Real Hardware Shots)},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25427797},
  url          = {https://doi.org/10.5281/zenodo.25427797}
}
```
