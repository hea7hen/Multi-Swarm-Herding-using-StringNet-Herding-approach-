"""
workers.py — Background multiprocessing workers for expensive optimisations.

_mp_gather_worker : computes xi_g, barrier goals, and MIQP assignment.
_mp_split_worker  : runs DBSCAN, C2GAP assignment, and per-cluster seek geometry.
"""

import numpy as np


def _mp_gather_worker(r_ac_snap, rdj_snap, rpa_pos, q):
    """
    Background worker: solve the gathering problem (Algorithm 1, TRO 2021).
    All positions are 2D (x, y) arrays.
    """
    try:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from physics import compute_xi_g, make_barrier_goals, miqp_assign, perp2d
        from config  import Nd, FORMATION_SPACING

        xi_g, e_hat = compute_xi_g(r_ac_snap, rdj_snap, rpa_pos)

        if xi_g is None:
            diff     = rpa_pos - r_ac_snap
            Gamma    = np.linalg.norm(diff)
            e_hat    = diff / (Gamma + 1e-9)
            gamma_fb = max(Gamma * 0.55, 15.0)
            xi_g     = r_ac_snap + gamma_fb * e_hat
            print("[gather_worker] Infeasible — using fallback xi_g")

        goals = make_barrier_goals(xi_g, e_hat, Nd, FORMATION_SPACING)
        a_map = miqp_assign(rdj_snap, goals)
        n_perp = perp2d(e_hat)

        q.put({
            "xi_g":           xi_g,
            "d_path":         e_hat,
            "goals":          goals,
            "a_map":          a_map,
            "barrier_n_perp": n_perp,
        })

    except Exception:
        import traceback
        q.put({"error": traceback.format_exc()})


def _mp_split_worker(rdj_snap, rai_snap, vai_snap, rpa_pos, safe_areas, q):
    """
    Background worker: detect attacker clusters and assign defenders.
    All positions are 2D (x, y) arrays.
    """
    try:
        import sys, os
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from sklearn.cluster import DBSCAN
        from physics import (
            make_barrier_goals, miqp_assign,
            c2gap_assign, closest_safe_area,
        )
        from config import (
            Nd, FORMATION_SPACING, DBSCAN_EPS, DBSCAN_MIN_PTS,
            desired_seek_dist,
        )

        # ── Step 1: DBSCAN clustering ─────────────────────────────────────────
        clustering = DBSCAN(
            eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_PTS
        ).fit(rai_snap)
        labels = clustering.labels_

        clusters = []
        for lbl in np.unique(labels):
            if lbl == -1:
                continue
            idx = np.where(labels == lbl)[0].tolist()
            if len(idx) >= 1:
                clusters.append(idx)

        # Absorb noise into nearest cluster
        noise_idx = np.where(labels == -1)[0].tolist()
        for ni in noise_idx:
            if not clusters:
                clusters.append([ni])
                continue
            best_k, best_d = 0, 1e9
            for k, c in enumerate(clusters):
                d = np.linalg.norm(rai_snap[ni] - np.mean(rai_snap[c], axis=0))
                if d < best_d:
                    best_d = d; best_k = k
            clusters[best_k].append(ni)

        if not clusters:
            clusters = [list(range(len(rai_snap)))]

        n_clusters = len(clusters)
        centers    = [np.mean(rai_snap[c], axis=0) for c in clusters]
        sizes      = [len(c) for c in clusters]

        # ── Step 2: C2GAP defender assignment ────────────────────────────────
        def_groups = c2gap_assign(rdj_snap, centers, sizes, Nd)

        # ── Step 3: Per-group seek geometry ──────────────────────────────────
        groups = []
        for k, (atk_idx, def_idx) in enumerate(zip(clusters, def_groups)):
            r_ac_k  = np.mean(rai_snap[atk_idx], axis=0)
            to_pa   = rpa_pos - r_ac_k
            dist_pa = np.linalg.norm(to_pa)
            e_hat_k = to_pa / (dist_pa + 1e-9)

            xi_seek    = r_ac_k + desired_seek_dist * e_hat_k
            n_def      = len(def_idx)
            seek_goals = make_barrier_goals(xi_seek, e_hat_k, n_def, FORMATION_SPACING)
            a_map_k    = miqp_assign(rdj_snap[def_idx], seek_goals)

            sa_id, sa_pos = closest_safe_area(r_ac_k, safe_areas)

            groups.append({
                "attackers":  atk_idx,
                "defenders":  def_idx,
                "seek_goals": seek_goals,
                "a_map":      a_map_k,
                "d_path":     e_hat_k,
                "sa_id":      sa_id,
                "sa_pos":     sa_pos,
                "phase":      "seek",
                "encircle_r": None,
            })

        q.put({"groups": groups, "n_clusters": n_clusters})

    except Exception:
        import traceback
        q.put({"error": traceback.format_exc()})
