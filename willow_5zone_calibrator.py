"""Standalone 5-Zone Concrete-Topology Multi-Run Unsupervised DEM Calibrator for Surface Codes.

Constructs calibrated Detector Error Models (DEMs) from unlabeled syndrome detection events
using exact 5-zone spatiotemporal topology (`t0`, `t1_ex`, `bulk`, `tE1_ex`, `tEnd`),
concrete-DEM superset moment inversion (Takou et al., 2026), and a 4-parameter universal
log-probability shrinkage law toward the SI1000 baseline prior.

Properties:
  - Unsupervised: uses ONLY unlabeled syndrome detection events (zero logical observables).
  - Zero RL prior dependency: never accesses `dem_rl`.
  - Universal across code distances d in {3, 5, 7}: identical 4 frozen shrinkage constants.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Iterable

import numpy as np
import stim

# Frozen universal 4-parameter shrinkage constants (delta = 0, beta = 0, temperature = 1.0)
ALPHA_1D: float = 0.60
ALPHA_EDGE: float = 0.85
ALPHA_HYPEREDGE: float = 0.88
MISSING_LOG_SHIFT: float = -0.50

BULK_CLASSES: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0),  # 1-detector boundary / termination mechanism
    (2, 0, 0),  # 2-detector space edge
    (2, 0, 1),  # 2-detector time/spacetime edge
    (2, 1, 0),  # decomposed 2-detector space pair
    (2, 1, 1),  # decomposed 2-detector spacetime pair
    (3, 1, 0),  # 3-body space hyperedge
    (3, 1, 1),  # 3-body spacetime hyperedge
    (4, 1, 0),  # 4-body space hyperedge
    (4, 1, 1),  # 4-body spacetime hyperedge
)
BULK_IDX = {k: i for i, k in enumerate(BULK_CLASSES)}


def classify_dem_5zone(dem: stim.DetectorErrorModel):
    """Classify every error mechanism in `dem` into one of five exact spatiotemporal zones."""
    coords = dem.get_detector_coordinates()
    max_t = int(round(max(c[2] for c in coords.values())))

    bulk_sigs: set[tuple] = set()
    ev_list = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        ds = tuple(sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id()))
        if not ds:
            continue
        ts = [int(round(coords[d][2])) for d in ds]
        tmin, tmax = min(ts), max(ts)
        sig = tuple(
            sorted((round(coords[d][0], 1), round(coords[d][1], 1), round(coords[d][2] - tmin, 1)) for d in ds)
        )
        ev_list.append((ds, tmin, tmax, sig))
        if tmin == 2 and tmax <= max_t - 2:
            bulk_sigs.add(sig)

    zones = {}
    for ds, tmin, tmax, sig in ev_list:
        if tmin == 0:
            z = "t0"
        elif tmax == max_t:
            z = "tEnd"
        elif tmin == 1 and sig not in bulk_sigs:
            z = "t1_ex"
        elif tmin == max_t - 1 and sig not in bulk_sigs:
            z = "tE1_ex"
        else:
            z = "bulk"
        zones[ds] = (sig, z, tmin, tmax)
    return coords, max_t, bulk_sigs, zones


def _sub_layer_key(ds: tuple[int, ...], coords: dict, max_t: int):
    ts = [int(round(coords[d][2])) for d in ds]
    tmin, tmax = min(ts), max(ts)
    if tmin == 0:
        lz = "t0"
    elif tmax == max_t:
        lz = "tEnd"
    elif tmin == 1:
        lz = "t1"
    elif tmax == max_t - 1:
        lz = "tE1"
    else:
        lz = "bulk"
    sig = tuple(
        sorted((round(coords[d][0], 1), round(coords[d][1], 1), round(coords[d][2] - tmin, 1)) for d in ds)
    )
    return (sig, lz)


def pool_5zone_moments(
    runs: Iterable[tuple[stim.DetectorErrorModel, np.ndarray, bool]],
) -> dict[tuple, float]:
    """Pool unsupervised spin moments across one or more unlabeled runs.

    Parameters
    ----------
    runs : iterable of (dem_si1000, detectors_uint8, boundary_only)
        Each entry provides the baseline DEM topology, unlabeled detection array `(N, M)`,
        and a boolean flag indicating whether to pool only boundary layers (`t in {0,1,T-1,T}`).

    Returns
    -------
    p_map : dict mapping `(signature, zone)` -> estimated physical error probability.
    """
    mom_sum: dict[tuple, float] = defaultdict(float)
    mom_cnt: dict[tuple, int] = defaultdict(int)
    ref_coords = ref_max_t = ref_zones = None

    for dem, dets, bnd_only in runs:
        coords, max_t, _, zones = classify_dem_5zone(dem)
        if ref_coords is None:
            ref_coords, ref_max_t, ref_zones = coords, max_t, zones

        dets_u8 = np.ascontiguousarray(dets, dtype=np.uint8)
        n_shots = dets_u8.shape[0]
        rates = dets_u8.mean(axis=0, dtype=np.float64)

        needed: set[tuple[int, ...]] = set()
        for ds, (_, _, tmin, tmax) in zones.items():
            if bnd_only and tmin >= 2 and tmax <= max_t - 2:
                continue
            for sz in range(1, len(ds) + 1):
                for comb in combinations(ds, sz):
                    needed.add(comb)

        by_sz = {1: [], 2: [], 3: [], 4: []}
        for c in needed:
            by_sz[len(c)].append(c)

        for (d0,) in by_sz[1]:
            sk = _sub_layer_key((d0,), coords, max_t)
            if bnd_only and sk[1] == "bulk":
                continue
            mom_sum[sk] += (1.0 - 2.0 * float(rates[d0])) * n_shots
            mom_cnt[sk] += n_shots

        for sz in (2, 3, 4):
            combs = by_sz[sz]
            if bnd_only:
                combs = [c for c in combs if _sub_layer_key(c, coords, max_t)[1] != "bulk"]
            if not combs:
                continue
            idx = np.asarray(combs, dtype=np.int32)
            for s in range(0, len(combs), 256):
                sub = idx[s : s + 256]
                acc = dets_u8[:, sub[:, 0]].copy()
                for k in range(1, sz):
                    np.bitwise_xor(acc, dets_u8[:, sub[:, k]], out=acc)
                means = 1.0 - 2.0 * acc.mean(axis=0, dtype=np.float64)
                for j, mv in enumerate(means.tolist()):
                    sk = _sub_layer_key(combs[s + j], coords, max_t)
                    mom_sum[sk] += mv * n_shots
                    mom_cnt[sk] += n_shots

    moments = {k: mom_sum[k] / mom_cnt[k] for k in mom_sum}

    reps = {}
    for ds, (sig, z, tmin, _) in ref_zones.items():
        if z == "bulk":
            if tmin == 3:
                reps[(sig, z)] = ds
        else:
            reps[(sig, z)] = ds

    det_to_evs = defaultdict(list)
    for ds in ref_zones:
        for d in ds:
            det_to_evs[d].append(ds)

    by_sz_rep = {1: [], 2: [], 3: [], 4: []}
    for key, ds in reps.items():
        by_sz_rep[len(ds)].append((key, ds))

    q_map: dict[tuple, float] = {}
    p_map: dict[tuple, float] = {}
    for sz in (4, 3, 2, 1):
        for key, ds in by_sz_rep[sz]:
            r_e = 1.0
            valid = True
            for r in range(1, sz + 1):
                for comb in combinations(ds, r):
                    sk = _sub_layer_key(comb, ref_coords, ref_max_t)
                    m = moments.get(sk, 1.0)
                    if m <= 1e-12:
                        valid = False
                        break
                    r_e *= m if (r % 2 == 1) else (1.0 / m)
                if not valid:
                    break
            if (not valid) or r_e <= 0.0:
                p_map[key] = 0.0
                q_map[key] = 1.0
                continue

            cands = set(det_to_evs[ds[0]])
            for d in ds[1:]:
                cands &= set(det_to_evs[d])
            correction = 1.0
            for sup_ds in cands:
                if len(sup_ds) > sz:
                    sup_sig, sup_z, _, _ = ref_zones[sup_ds]
                    correction /= q_map.get((sup_sig, sup_z), 1.0)

            q_e = (r_e ** (1.0 / (2 ** (sz - 1)))) * correction
            p_e = (1.0 - q_e) / 2.0
            if not (0.0 <= p_e <= 0.49):
                p_e = 0.0
                q_e = 1.0
            p_map[key] = float(p_e)
            q_map[key] = float(q_e)

    return p_map


def build_calibrated_dem(
    dem_si: stim.DetectorErrorModel,
    syn_map: dict[tuple, float],
    alpha_1d: float = ALPHA_1D,
    alpha_edge: float = ALPHA_EDGE,
    alpha_hyperedge: float = ALPHA_HYPEREDGE,
    missing_log_shift: float = MISSING_LOG_SHIFT,
) -> stim.DetectorErrorModel:
    """Apply the universal 4-parameter log-probability shrinkage prior to `dem_si`."""
    _, _, _, zones = classify_dem_5zone(dem_si)
    alphas = (
        alpha_1d,
        alpha_edge,
        alpha_edge,
        alpha_hyperedge,
        alpha_hyperedge,
        alpha_hyperedge,
        alpha_hyperedge,
        alpha_hyperedge,
        alpha_hyperedge,
    )

    out = stim.DetectorErrorModel()
    for inst in dem_si.flattened():
        if inst.type != "error":
            out.append(inst)
            continue
        targs = inst.targets_copy()
        ds = tuple(sorted(t.val for t in targs if t.is_relative_detector_id()))
        n_sep = sum(1 for t in targs if t.is_separator())
        sig, z, tmin, tmax = zones[ds]
        dt = int(round(tmax - tmin))
        bkey = (min(len(ds), 4), min(n_sep, 1), min(dt, 1))
        bidx = BULK_IDX.get(bkey, len(BULK_CLASSES) - 1)

        p_si = float(inst.args_copy()[0])
        lp_si = float(np.log(np.clip(p_si, 1e-9, 0.49)))

        ps = syn_map.get((sig, z), 0.0)
        if ps > 1e-7:
            a = alphas[bidx]
            lp = a * float(np.log(np.clip(ps, 1e-9, 0.49))) + (1.0 - a) * lp_si
        elif z != "bulk" and syn_map.get((sig, "bulk"), 0.0) > 1e-7:
            a = alphas[bidx]
            lp = a * float(np.log(np.clip(syn_map[(sig, "bulk")], 1e-9, 0.49))) + (1.0 - a) * lp_si
        else:
            lp = lp_si + missing_log_shift

        prob = float(np.clip(np.exp(np.clip(lp, -18.0, -0.71)), 1e-8, 0.49))
        out.append("error", prob, targs)
    return out
