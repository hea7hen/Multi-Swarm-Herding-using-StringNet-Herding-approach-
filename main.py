"""
main.py — StringNet Multi-Swarm Herding (Chipade & Panagou, arXiv:2007.04407)
All agent state is 2D: positions shape (N, 2), velocities shape (N, 2).

Phase map
---------
  0  IDLE       — attackers approach; gather triggered when any enters rho_da
  1  GATHER     — defenders race to open-line barrier at xi_g
  2  SEEKING    — single barrier tracks swarm toward PA
  3  MULTI-SEEK — per-cluster barriers track each sub-swarm
  4  SEMI       — open semicircle arc forms around each cluster
  5  POLY       — arc closes to a full circle
  6  HERD       — closed circle drives each swarm to nearest safe area
"""

import multiprocessing as mp
import queue as _qmod
import json
import sys, os

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

import numpy as np
import matplotlib.pyplot as plt

from config import (
    Na, Nd,
    rho_pa, rho_sa, rho_da, rho_zd,
    C_D, u_max_goal, u_max_atk, u_max_inter, dt,
    v_bar_a, v_bar_d,
    FORMATION_SPACING, GATHER_TOL,
    R_evasion, REPULSE_GAIN, LATERAL_SPLIT_GAIN, EVADE_THRESHOLD,
    desired_seek_dist,
    SPLIT_DISTANCE, SPLIT_FRAMES_REQUIRED,
    ENCIRCLE_RADIUS, HERD_SPEED_FRAC, HERD_TOL,
    R_hard_def, HARD_DEF_GAIN,
    SAFE_AREAS, rpa,
)
from physics import (
    sat, sig_alpha, damped_step, goal_ctrl, wrap_angle,
    compute_u_p, compute_u_p_atk, compute_cohesion_atk,
    make_barrier_goals, miqp_assign, open_chain_neighbors, closed_cycle_neighbors,
    compute_semicircle_slots, compute_polygon_slots, compute_arc_slots,
    enclosing_control, herding_defender_control,
    closest_safe_area, compute_xi_g, enc_radius_for,
    SEMI_END_TOL, ENC_CONV_TOL, block_attackers_by_barrier,
    perp2d,
)
from workers import _mp_gather_worker, _mp_split_worker
from visualization import build_figure, all_artists, lbl_offsets

import os as _os
_RUN_SEED = int.from_bytes(_os.urandom(4), 'little')
np.random.seed(_RUN_SEED)
print(f"[SEED] Run seed = {_RUN_SEED}  (set np.random.seed({_RUN_SEED}) to replay)")

ASSIGN_INTERVAL = 8
LABEL_INTERVAL  = 5

# =============================================================================
# INITIAL STATE  (2D positions loaded from JSON)
# =============================================================================

# Random attack angle each run — attackers come from a uniformly random direction
_atk_angle   = np.random.uniform(0, 2 * np.pi)
direction_atk = np.array([np.cos(_atk_angle), np.sin(_atk_angle)])
print(f"[SEED] Attack angle = {np.degrees(_atk_angle):.1f} deg")
spawn_center  = rpa - direction_atk * 25.0              # fallback spawn

_CONFIG_FILE = os.path.join(_DIR, "initial_positions.json")


def _load_initial_positions():
    """Load 2D attacker/defender start positions from JSON config."""
    fallback_rai = (rpa + direction_atk * 135.0
                    + np.random.uniform(-6, 6, (Na, 2)))
    fallback_rdj = (spawn_center
                    + np.random.uniform(-18, 18, (Nd, 2))).astype(float)

    if not os.path.isfile(_CONFIG_FILE):
        print(f"[INFO] Config file not found: {_CONFIG_FILE}")
        print("[INFO] Using random initial positions.")
        return fallback_rai, fallback_rdj, False

    try:
        with open(_CONFIG_FILE, encoding="utf-8") as _f:
            cfg = json.load(_f)

        atk_list = cfg["positions"]["attackers"]
        def_list = cfg["positions"]["defenders"]

        na_use = min(len(atk_list), Na)
        nd_use = min(len(def_list), Nd)

        if na_use < Na:
            print(f"[WARN] Only {na_use}/{Na} attacker positions in config.")
        if nd_use < Nd:
            print(f"[WARN] Only {nd_use}/{Nd} defender positions in config.")

        # Keep only first two coordinates (x, y)
        rai_cfg = np.array([p[:2] for p in atk_list[:na_use]], dtype=float)
        rdj_cfg = np.array([p[:2] for p in def_list[:nd_use]], dtype=float)

        if na_use < Na:
            extra_a = rpa + direction_atk * 135.0 + np.random.uniform(-6, 6, (Na - na_use, 2))
            rai_cfg = np.vstack([rai_cfg, extra_a])
        if nd_use < Nd:
            extra_d = spawn_center + np.random.uniform(-18, 18, (Nd - nd_use, 2))
            rdj_cfg = np.vstack([rdj_cfg, extra_d]).astype(float)

        print(f"[INFO] Loaded {os.path.basename(_CONFIG_FILE)}: "
              f"{na_use}/{Na} attacker, {nd_use}/{Nd} defender positions.")
        return rai_cfg, rdj_cfg, True

    except Exception as _e:
        print(f"[WARN] Could not parse config ({_e}). Using random positions.")
        return fallback_rai, fallback_rdj, False


rai, rdj, _config_loaded = _load_initial_positions()
vai = np.zeros((Na, 2))
vdj = np.zeros((Nd, 2))

# =============================================================================
# SIMULATION STATE
# =============================================================================
subphase           = 0
split_counter      = 0
_running           = True
_defenders_alerted = False

_xi_g_frozen   = None
_r_ac_frozen   = None
_goals_frozen  = None
_a_map_frozen  = None
_sorted_order  = None
_chain_nbrs    = None
_d_path_frozen = None

_gather_proc    = None
_gather_running = False
_gather_q       = None
_split_proc     = None
_split_running  = False
_split_q        = None
_split_started  = False

groups = []

_ao_cache = np.zeros((Na, 2))
_do_cache = np.zeros((Nd, 2))

PHASE_STR = {
    0: 'IDLE — swarm approaching PA',
    1: 'GATHER — forming StringNet barrier',
    2: 'SEEKING — single StringNet tracks swarm',
    3: 'MULTI-SEEK — subgroups pursuing clusters',
    4: 'ENCIRCLE — semicircle arc forming',
    5: 'ENCIRCLE — closing polygon',
    6: 'HERD — driving swarms to safe areas',
}
GROUP_COLORS = ['limegreen', 'darkorange', 'magenta', 'cyan', 'yellow', 'pink']


# =============================================================================
# ATTACKER STEP (evasion + approach)
# =============================================================================

def step_attackers(e_hat_live, phase):
    global rai, vai
    r_ac   = np.mean(rai, axis=0)
    n_perp = perp2d(e_hat_live)   # 2D perpendicular to attacker→PA direction

    for i in range(Na):
        to_pa   = rpa - rai[i]
        dist_pa = np.linalg.norm(to_pa)
        pa_dir  = to_pa / (dist_pa + 1e-9)

        u_inter = np.zeros(2)
        u_coh   = np.zeros(2)
        for k in range(Na):
            if k == i: continue
            u_inter += compute_u_p_atk(rai[i], rai[k], vai[i], vai[k])
            u_coh   += compute_cohesion_atk(rai[i], rai[k])

        # Phase 6: move with herd center but keep inter-agent dynamics
        if phase == 6:
            herd_v = np.zeros(2)
            for g in groups:
                if i in g["attackers"]:
                    herd_v = g.get("herd_vel", np.zeros(2))
                    break
            # Track herd velocity + full inter-attacker repulsion/cohesion
            u_match = 2.5 * (herd_v - vai[i])
            u_ai = sat(u_match + u_inter + u_coh, u_max_atk)
            rai[i], vai[i] = damped_step(rai[i], vai[i], u_ai, u_max_atk)
            continue

        # Phases 4/5: try to escape via gaps in the encirclement
        if phase in (4, 5):
            angles = []
            for j in range(Nd):
                diff = rdj[j] - rai[i]
                d    = np.linalg.norm(diff)
                if 0 < d < R_evasion * 1.2:
                    angles.append(np.arctan2(diff[1], diff[0]))

            if len(angles) >= 2:
                angles.sort()
                best_gap = -1; best_mid = 0.0
                n = len(angles)
                for k in range(n):
                    gap = wrap_angle(angles[(k+1) % n] - angles[k])
                    if gap < 0: gap += 2 * np.pi
                    if gap > best_gap:
                        best_gap = gap
                        best_mid = angles[k] + gap / 2.0
                if best_gap > np.radians(40):
                    esc  = np.array([np.cos(best_mid), np.sin(best_mid)])
                    u_ai = sat(v_bar_a * esc - vai[i] + u_inter + u_coh, u_max_atk)
                    rai[i], vai[i] = damped_step(rai[i], vai[i], u_ai, u_max_atk)
                    continue

            # Fallback: flee from nearest defender
            best_d = np.inf; flee = np.zeros(2)
            for j in range(Nd):
                diff = rai[i] - rdj[j]; d = np.linalg.norm(diff)
                if d < best_d: best_d = d; flee = diff
            flee /= np.linalg.norm(flee) + 1e-9
            u_ai = sat(v_bar_a * flee - vai[i] + u_inter + u_coh, u_max_atk)
            rai[i], vai[i] = damped_step(rai[i], vai[i], u_ai, u_max_atk)
            continue

        # Phases 0–3: seek PA, evade defenders
        r_ev  = 85.0 if phase == 2 else R_evasion
        decay = 18.0 if phase == 2 else 9.0

        pressure = 0.0
        u_rep    = np.zeros(2)
        for j in range(Nd):
            diff = rai[i] - rdj[j]
            d    = np.linalg.norm(diff)
            if d < r_ev:
                n_d       = diff / (d + 1e-9)
                g         = REPULSE_GAIN * np.exp(-d / decay)
                u_rep    += g * n_d
                pressure += g

        if pressure > EVADE_THRESHOLD:
            # Lateral split: push attacker radially outward from swarm CoM
            rel        = rai[i] - r_ac
            radial_dir = rel / (np.linalg.norm(rel) + 1e-9)
            u_split    = radial_dir * LATERAL_SPLIT_GAIN
        else:
            u_split = np.zeros(2)

        u_goal = goal_ctrl(rai[i], vai[i], rai[i] + 15.0 * pa_dir)
        if pressure > EVADE_THRESHOLD:
            u_goal *= 0.10
        u_ai = sat(u_goal + u_coh + u_inter + u_rep + u_split, u_max_atk)
        rai[i], vai[i] = damped_step(rai[i], vai[i], u_ai, u_max_atk)

    block_attackers_by_barrier(rai, vai, rdj, phase, groups,
                               _sorted_order, _a_map_frozen, _chain_nbrs)


def detect_split():
    global split_counter
    max_sep = max(
        np.linalg.norm(rai[i] - rai[j])
        for i in range(Na) for j in range(i+1, Na)
    )
    if max_sep > SPLIT_DISTANCE:
        split_counter += 1
    else:
        split_counter = max(0, split_counter - 1)
    return max_sep, split_counter >= SPLIT_FRAMES_REQUIRED


# =============================================================================
# DEFENDER STEP — goal tracking + open-chain repulsion
# =============================================================================

def step_defenders_to_goals(def_indices, goal_list, a_map_local, nbrs,
                            all_def_in_group=None):
    """
    Move each defender in def_indices toward its assigned goal.

    all_def_in_group — if provided, full-group hard-core repulsion is applied
    against every other defender in the same group (not just chain neighbours).
    This prevents freeze when defenders are initially packed together after a split.
    Chain-neighbour smooth potential still runs for formation shaping.
    """
    for local_j, global_j in enumerate(def_indices):
        tgt = goal_list[a_map_local[local_j]]
        u_g = goal_ctrl(rdj[global_j], vdj[global_j], tgt)
        u_i = np.zeros(2)
        # Chain-neighbour smooth potential (formation structure)
        for nk in nbrs.get(local_j, []):
            gj2   = def_indices[nk]
            u_i  += compute_u_p(rdj[global_j], rdj[gj2],
                                vdj[global_j], vdj[gj2])
        # Full within-group hard-core: unblocks defenders that are all piled up
        if all_def_in_group is not None:
            for gj2 in all_def_in_group:
                if gj2 == global_j:
                    continue
                diff = rdj[global_j] - rdj[gj2]
                d    = np.linalg.norm(diff)
                if 1e-9 < d < R_hard_def * 2.0:
                    push = HARD_DEF_GAIN * (R_hard_def * 2.0 - d) / (R_hard_def * 2.0)
                    u_i += push * (diff / d)
        rdj[global_j], vdj[global_j] = damped_step(
            rdj[global_j], vdj[global_j],
            u_g + u_i, u_max_goal + u_max_inter,
        )


# =============================================================================
# VISUALISATION SETUP
# =============================================================================

fig, ax, arts, sa_patches, pause_btn = build_figure()
is_paused = False


def toggle_pause(event):
    global is_paused
    is_paused = not is_paused
    pause_btn.label.set_text('Resume' if is_paused else 'Pause')


pause_btn.on_clicked(toggle_pause)
plt.suptitle(
    "StringNet Multi-Swarm Herding  —  Chipade & Panagou arXiv:2007.04407",
    fontsize=9, y=0.999,
)
plt.tight_layout(rect=[0, 0.06, 1, 0.975])


# =============================================================================
# MAIN UPDATE LOOP
# =============================================================================

def update(frame):
    global rai, vai, rdj, vdj
    global subphase, split_counter, _running
    global _xi_g_frozen, _r_ac_frozen, _goals_frozen, _a_map_frozen
    global _sorted_order, _chain_nbrs, _d_path_frozen
    global _gather_proc, _gather_running, _gather_q
    global _split_proc, _split_running, _split_q, _split_started
    global groups
    global _ao_cache, _do_cache
    global _defenders_alerted

    if is_paused:
        return all_artists(arts)

    r_ac       = np.mean(rai, axis=0)
    to_pa      = rpa - r_ac
    nn         = np.linalg.norm(to_pa)
    e_hat_live = to_pa / nn if nn > 1e-9 else np.array([0., -1.])

    # =========================================================================
    # PHASE 0 — IDLE
    # =========================================================================
    if subphase == 0:
        step_attackers(e_hat_live, 0)

        dist_any = np.min(np.linalg.norm(rai - rpa, axis=1))

        if not _defenders_alerted and dist_any <= rho_zd:
            _defenders_alerted = True
            print(f"[Ph0] Frame {frame}: ALERT — attacker entered sensing zone "
                  f"dist={dist_any:.1f}m <= rho_zd={rho_zd:.1f}m. Defenders STANDBY.")

        if dist_any <= rho_da and _xi_g_frozen is None:
            _r_ac_frozen = r_ac.copy()
            print(f"[Ph0] Frame {frame}: gather triggered  dist_any={dist_any:.1f}m")

            xi_g, e_hat = compute_xi_g(_r_ac_frozen, rdj.copy(), rpa.copy())
            if xi_g is None:
                diff = rpa - _r_ac_frozen
                Gamma = np.linalg.norm(diff)
                e_hat = diff / (Gamma + 1e-9)
                gamma_fb = max(Gamma * 0.55, 15.0)
                xi_g = _r_ac_frozen + gamma_fb * e_hat
                print("[Ph0] Infeasible — using fallback xi_g")

            _xi_g_frozen   = xi_g
            _d_path_frozen = e_hat
            _goals_frozen  = make_barrier_goals(xi_g, e_hat, Nd, FORMATION_SPACING)
            _a_map_frozen  = miqp_assign(rdj.copy(), _goals_frozen)
            _sorted_order  = np.argsort(_a_map_frozen)
            _chain_nbrs    = open_chain_neighbors(_a_map_frozen, Nd)
            subphase = 1
            print(f"[Ph0->1] Frame {frame}: xi_g={_xi_g_frozen}  e_hat={_d_path_frozen}")

    # =========================================================================
    # PHASE 1 — GATHER
    # =========================================================================
    elif subphase == 1:
        step_attackers(e_hat_live, 1)

        # BUG 4: track how many frames we have been in Phase 1
        update._ph1_frames = getattr(update, '_ph1_frames', 0) + 1

        for j in range(Nd):
            tgt = _goals_frozen[_a_map_frozen[j]]
            u_g = goal_ctrl(rdj[j], vdj[j], tgt)
            u_i = np.zeros(2)
            for nk in _chain_nbrs[j]:
                u_i += compute_u_p(rdj[j], rdj[nk], vdj[j], vdj[nk])
            rdj[j], vdj[j] = damped_step(
                rdj[j], vdj[j], u_g + u_i, u_max_goal + u_max_inter
            )

        gather_err = max(
            np.linalg.norm(rdj[j] - _goals_frozen[_a_map_frozen[j]])
            for j in range(Nd)
        )
        gather_timeout = update._ph1_frames > 500   # ~110s safety valve
        if gather_err < GATHER_TOL or gather_timeout:
            if gather_timeout:
                print(f"[Ph1->2] Frame {frame}: TIMEOUT after {update._ph1_frames} frames "
                      f"— force-advancing (err={gather_err:.2f}m)")
            else:
                print(f"[Ph1->2] Frame {frame}: barrier established  err={gather_err:.2f}m")
            update._ph1_frames = 0
            subphase = 2

    # =========================================================================
    # PHASE 2 — SEEKING (single StringNet)
    # =========================================================================
    elif subphase == 2:
        step_attackers(e_hat_live, 2)
        max_sep, split_detected = detect_split()

        _split_this_frame = False
        if split_detected and not _split_running:
            # Launch the worker in a BACKGROUND process so it never blocks the
            # animation loop (the previous synchronous call caused the freeze).
            _split_q       = mp.Queue()
            _split_proc    = mp.Process(
                target=_mp_split_worker,
                args=(rdj.copy(), rai.copy(), vai.copy(), rpa.copy(), SAFE_AREAS, _split_q),
                daemon=True,
            )
            _split_proc.start()
            _split_running = True
            print(f"[Ph2] Frame {frame}: split detected — worker launched (async)")

        if _split_running:
            try:
                result = _split_q.get_nowait()   # non-blocking poll
            except Exception:
                result = None                    # worker not done yet — keep running Ph2

            if result is not None:
                _split_running = False
                _split_proc    = None
            if result is not None and "error" not in result:
                groups = result["groups"]

                # FIX (Bug 4 / Bug 1 guard): enforce minimum defenders per group.
                # c2gap_assign now returns balanced quotas, but if a group still
                # ended up with fewer than 4 defenders due to rounding, steal from
                # the largest group so every group can form a meaningful ring.
                MIN_DEF_PER_GROUP = 4
                def _rebalance_groups(groups_list, rdj_all):
                    """Steal defenders from the largest group to fix under-sized ones."""
                    changed = True
                    while changed:
                        changed = False
                        sizes = [len(g["defenders"]) for g in groups_list]
                        min_idx = int(np.argmin(sizes))
                        max_idx = int(np.argmax(sizes))
                        if sizes[min_idx] < MIN_DEF_PER_GROUP and sizes[max_idx] > MIN_DEF_PER_GROUP:
                            # Move the defender from max group closest to min group's cluster center
                            min_g   = groups_list[min_idx]
                            max_g   = groups_list[max_idx]
                            min_ctr = np.mean(rdj_all[min_g["defenders"]], axis=0) if min_g["defenders"] else rdj_all[max_g["defenders"][0]]
                            best_j, best_d = None, 1e9
                            for j in max_g["defenders"]:
                                d = np.linalg.norm(rdj_all[j] - min_ctr)
                                if d < best_d:
                                    best_d = d; best_j = j
                            if best_j is not None:
                                max_g["defenders"].remove(best_j)
                                min_g["defenders"].append(best_j)
                                changed = True
                    return groups_list

                groups = _rebalance_groups(groups, rdj)
                print(f"[Ph2->3] Group sizes after rebalance: {[len(g['defenders']) for g in groups]}")

                # Give each group seek goals so defenders SEPARATE before encircling.
                # Route through Phase 3 (MULTI-SEEK) — Phase 4 comes after each
                # sub-group is actually close to its own attacker cluster.
                for g in groups:
                    atk_idx = g["attackers"]
                    def_idx = g["defenders"]
                    if not atk_idx or not def_idx:
                        continue
                    r_ac_g  = np.mean(rai[atk_idx], axis=0)
                    n_def   = len(def_idx)
                    to_pa_g = rpa - r_ac_g
                    dp_g    = to_pa_g / (np.linalg.norm(to_pa_g) + 1e-9)
                    enc_r   = enc_radius_for(n_def)
                    xi_seek = r_ac_g + enc_r * dp_g
                    seek_goals = make_barrier_goals(xi_seek, dp_g, n_def, FORMATION_SPACING)
                    a_map_k    = miqp_assign(rdj[def_idx], seek_goals)
                    g["d_path"]     = dp_g
                    g["enc_r"]      = enc_r
                    g["seek_goals"] = seek_goals
                    g["a_map"]      = a_map_k
                    g["phase"]      = "seek"
                    sa_id, sa_pos = closest_safe_area(r_ac_g, SAFE_AREAS)
                    g["sa_id"]  = sa_id
                    g["sa_pos"] = sa_pos
                update._ph3_frames = 0
                subphase = 3
                _split_this_frame = True
                print(f"[Ph2->3] Frame {frame}: split — {result['n_clusters']} clusters → MULTI-SEEK")
            elif result is not None:
                print("[Ph2] Split detection error:", result.get("error", "unknown"))
                _split_running = False

        # Only run Phase 2 defender step if we did NOT just transition to Phase 3+
        if not _split_this_frame:
            # Paper Section III-B: formation tracks the LIVE attacker CoM, not the
            # frozen gather point.  Seek centre is placed ENCIRCLE_RADIUS ahead of
            # CoM (toward PA) so defenders close in progressively.
            seek_centre    = r_ac + ENCIRCLE_RADIUS * e_hat_live
            _d_path_frozen = e_hat_live.copy()
            seek_goals     = make_barrier_goals(seek_centre, _d_path_frozen, Nd, FORMATION_SPACING)
            _goals_frozen[:] = seek_goals
            # Re-solve assignment at interval — slot positions changed but a defender
            # should only need a different slot if it has clearly been lapped by the swarm.
            if frame % ASSIGN_INTERVAL == 0:
                _a_map_frozen[:] = miqp_assign(rdj.copy(), seek_goals)
                _chain_nbrs = open_chain_neighbors(_a_map_frozen, Nd)

            for j in range(Nd):
                tgt = seek_goals[_a_map_frozen[j]]
                u_g = goal_ctrl(rdj[j], vdj[j], tgt)
                u_i = np.zeros(2)
                for nk in _chain_nbrs[j]:
                    u_i += compute_u_p(rdj[j], rdj[nk], vdj[j], vdj[nk])
                rdj[j], vdj[j] = damped_step(
                    rdj[j], vdj[j], u_g + u_i, u_max_goal + u_max_inter
                )

    # =========================================================================
    # PHASE 3 — MULTI-SEEK
    # =========================================================================
    elif subphase == 3:
        step_attackers(e_hat_live, 3)

        # Track how many frames we've been in phase 3
        _ph3_frames = getattr(update, '_ph3_frames', 0) + 1
        update._ph3_frames = _ph3_frames

        all_close = True
        for g in groups:
            atk_idx = g["attackers"]
            def_idx = g["defenders"]
            if not atk_idx or not def_idx:
                continue
            r_ac_g  = np.mean(rai[atk_idx], axis=0)
            to_pa_g = rpa - r_ac_g
            dp_g    = to_pa_g / (np.linalg.norm(to_pa_g) + 1e-9)
            n_def   = len(def_idx)

            # FIX: intercept cluster directly — seek goal is just ENCIRCLE_RADIUS
            # behind the cluster (on the PA side), so defenders arrive ready to
            # wrap around rather than chasing a far-ahead abstract point.
            enc_r   = g.get("enc_r") or enc_radius_for(n_def)   # use stored or compute
            xi_seek = r_ac_g + enc_r * dp_g   # intercept point just behind cluster
            seek_goals = make_barrier_goals(xi_seek, dp_g, n_def, FORMATION_SPACING)

            if frame % ASSIGN_INTERVAL == 0 or g.get("a_map") is None:
                g["a_map"] = miqp_assign(rdj[def_idx], seek_goals)

            a_map_g = g["a_map"]
            nbrs_g  = open_chain_neighbors(a_map_g, n_def)
            g["seek_goals"] = seek_goals
            g["d_path"]     = dp_g

            step_defenders_to_goals(def_idx, seek_goals, a_map_g, nbrs_g,
                                    all_def_in_group=list(def_idx))

            form_centre = np.mean(rdj[def_idx], axis=0)
            seek_err = np.linalg.norm(form_centre - r_ac_g)
            # Transition when formation centre is within enc_r*1.8 of cluster OR timeout
            if seek_err > enc_r * 1.8 and _ph3_frames < 300:
                all_close = False

        if all_close:
            update._ph3_frames = 0   # reset for next time
            # Collect all cluster centers for ring-separation radius capping
            all_centers = [np.mean(rai[g["attackers"]], axis=0)
                           for g in groups if g.get("attackers")]

            # ── DIVERGING SAFE-AREA ASSIGNMENT ─────────────────────────────────
            # When multiple groups herd to the SAME nearest SA their paths converge
            # and the rings collide.  Instead, solve a bipartite matching that
            # assigns each group to a UNIQUE SA so all herd directions diverge.
            # Cost = distance from group's attacker CoM to each SA.
            # If there are more groups than SAs, extras fall back to closest-free SA.
            sa_ids   = list(SAFE_AREAS.keys())
            n_groups = len(groups)
            n_sa     = len(sa_ids)

            # Build cost matrix [group × SA]
            _sa_cost = np.zeros((n_groups, n_sa))
            for gi, g in enumerate(groups):
                if not g.get("attackers"):
                    continue
                r_ac_g = np.mean(rai[g["attackers"]], axis=0)
                for si, sid in enumerate(sa_ids):
                    _sa_cost[gi, si] = np.linalg.norm(r_ac_g - SAFE_AREAS[sid])

            # Hungarian matching over min(n_groups, n_sa) rows/cols
            try:
                from scipy.optimize import linear_sum_assignment
                _rows, _cols = linear_sum_assignment(_sa_cost[:min(n_groups, n_sa),
                                                               :min(n_groups, n_sa)])
                _sa_assignment = {r: sa_ids[c] for r, c in zip(_rows, _cols)}
            except Exception:
                _sa_assignment = {}

            # Fill any unmatched groups with nearest unoccupied SA (or any SA)
            _used = set(_sa_assignment.values())
            for gi in range(n_groups):
                if gi not in _sa_assignment:
                    free = [sid for sid in sa_ids if sid not in _used]
                    if not free:
                        free = sa_ids   # all taken — allow sharing as last resort
                    r_ac_g = (np.mean(rai[groups[gi]["attackers"]], axis=0)
                              if groups[gi].get("attackers") else np.zeros(2))
                    best_sid = min(free, key=lambda sid: np.linalg.norm(r_ac_g - SAFE_AREAS[sid]))
                    _sa_assignment[gi] = best_sid
                    _used.add(best_sid)

            print(f"[Ph3->4] SA assignment: " +
                  ", ".join(f"G{gi}→SA-{_sa_assignment[gi]}" for gi in range(n_groups)))
            # ───────────────────────────────────────────────────────────────────

            for gi, g in enumerate(groups):
                atk_idx = g["attackers"]
                def_idx = g["defenders"]
                if not atk_idx or not def_idx:
                    continue
                r_ac_g    = np.mean(rai[atk_idx], axis=0)
                n_def     = len(def_idx)
                dp_g      = g["d_path"]
                other_c   = [c for j, c in enumerate(all_centers) if j != gi]
                enc_r     = enc_radius_for(n_def, other_centers=other_c, own_center=r_ac_g)
                enc_center = r_ac_g.copy()
                for oc in other_c:
                    diff = enc_center - oc
                    dist = np.linalg.norm(diff)
                    safe_d = 2 * enc_r + 8.0
                    if 1e-9 < dist < safe_d:
                        enc_center += (safe_d - dist) / 2.0 * (diff / dist)
                enc_slots = compute_semicircle_slots(enc_center, dp_g, enc_r, n_def)
                enc_a_map = miqp_assign(rdj[def_idx], enc_slots)
                enc_chain = open_chain_neighbors(enc_a_map, n_def)
                slot_to_local = np.empty(n_def, dtype=int)
                for lj in range(n_def): slot_to_local[enc_a_map[lj]] = lj
                g["enc_dir"]        = dp_g
                g["enc_r"]          = enc_r
                g["enc_a_map"]      = enc_a_map
                g["enc_chain_nbrs"] = enc_chain
                g["enc_slots"]      = enc_slots
                g["enc_center"]     = enc_center
                g["enc_end_first"]  = int(slot_to_local[0])
                g["enc_end_last"]   = int(slot_to_local[n_def - 1])
                g["semi_done"]      = False
                g["phase"]          = "semi"
                # Use diverging SA assignment instead of each group's nearest SA
                sa_id = _sa_assignment.get(gi)
                if sa_id is None:
                    sa_id, _ = closest_safe_area(r_ac_g, SAFE_AREAS)
                g["sa_id"]  = sa_id
                g["sa_pos"] = SAFE_AREAS[sa_id]
            subphase = 4
            print(f"[Ph3->4] Frame {frame}: transitioning to ENCIRCLE (semicircle)")

    # =========================================================================
    # PHASE 4 — SEMI (open semicircle arc)
    # =========================================================================
    elif subphase == 4:
        step_attackers(e_hat_live, 4)

        all_semi_done = True
        for g in groups:
            if g.get("phase") != "semi":
                continue
            atk_idx = g["attackers"]
            def_idx = g["defenders"]
            if not atk_idx or not def_idx:
                continue

            r_ac_g   = np.mean(rai[atk_idx], axis=0)
            v_ac_g   = np.mean(vai[atk_idx], axis=0)
            n_def    = len(def_idx)
            enc_dir  = g["enc_dir"]
            enc_a_map = g["enc_a_map"]

            other_centers_live = []
            for og in groups:
                if og is g or not og.get("attackers"): continue
                oc = og.get("herd_center")
                if oc is None:
                    oc = og.get("enc_center")
                if oc is None:
                    oc = np.mean(rai[og["attackers"]], axis=0)
                other_centers_live.append(oc)

            enc_r = enc_radius_for(n_def, other_centers=other_centers_live, own_center=r_ac_g)
            g["enc_r"] = enc_r

            enc_center = r_ac_g.copy()
            for oc in other_centers_live:
                diff = enc_center - oc
                dist = np.linalg.norm(diff)
                safe_d = 2 * enc_r + 8.0
                if 1e-9 < dist < safe_d:
                    enc_center += (safe_d - dist) / 2.0 * (diff / dist)
            g["enc_center"] = enc_center

            enc_slots = compute_semicircle_slots(enc_center, enc_dir, enc_r, n_def)
            g["enc_slots"] = enc_slots

            enc_chain = g["enc_chain_nbrs"]
            all_gr = [rdj[def_idx[lj]] for lj in range(n_def)]
            all_gv = [vdj[def_idx[lj]] for lj in range(n_def)]

            # Collect positions of defenders from other groups for cross-group repulsion
            cross_r = [rdj[oj] for og in groups if og is not g
                       for oj in og.get("defenders", [])]

            for local_j, global_j in enumerate(def_idx):
                sl    = enc_a_map[local_j]
                xi_e  = enc_slots[sl]
                nbr_r = [rdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                nbr_v = [vdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                other_r = [all_gr[lj] for lj in range(n_def) if lj != local_j]
                other_v = [all_gv[lj] for lj in range(n_def) if lj != local_j]
                u = enclosing_control(rdj[global_j], vdj[global_j],
                                      xi_e, v_ac_g, enc_center, v_ac_g, nbr_r, nbr_v,
                                      other_r, other_v, enc_r=enc_r,
                                      other_groups_r=cross_r)
                rdj[global_j], vdj[global_j] = damped_step(
                    rdj[global_j], vdj[global_j], u, u_max_goal + u_max_inter)

            # Increment per-group semi frame counter (timeout safety)
            g["semi_frames"] = g.get("semi_frames", 0) + 1

            # Check: all defenders within SEMI_END_TOL of their assigned slots
            max_slot_err = max(
                np.linalg.norm(rdj[def_idx[lj]] - enc_slots[enc_a_map[lj]])
                for lj in range(n_def)
            )
            semi_timeout = g["semi_frames"] > 600   # ~132s safety valve

            if max_slot_err < SEMI_END_TOL or semi_timeout:
                if semi_timeout:
                    print(f"  [Ph4] Group semi→poly (TIMEOUT after {g['semi_frames']} frames)")
                poly_slots = compute_polygon_slots(enc_center, enc_dir, enc_r, n_def)
                poly_chain = closed_cycle_neighbors(enc_a_map, n_def)
                g["enc_slots"]      = poly_slots
                g["enc_chain_nbrs"] = poly_chain
                g["semi_done"]      = True
                g["phase"]          = "poly"
                print(f"  [Ph4] Group semi→poly  err={max_slot_err:.1f}m")
            else:
                all_semi_done = False

        # Advance when ALL groups are past the semi stage
        all_past_semi = all(
            g.get("phase") in ("poly", "herd", "done")
            for g in groups
        )
        if all_past_semi:
            subphase = 5
            print(f"[Ph4->5] Frame {frame}: all semicircles done → closing polygons")

    # =========================================================================
    # PHASE 5 — POLY (closing the polygon)
    #
    # FIX (Bug 1 + Bug 2): Each group transitions to "herd" independently.
    # subphase advances to 6 only when ALL groups are "herd" or "done".
    # FIX (Bug 3): Attackers whose group is still closing are pulled back
    # toward their group's ring center, preventing them from drifting away
    # through the open gap while theta < 2π.
    # =========================================================================
    elif subphase == 5:
        # --- Attacker step with per-group containment -------------------------
        # For groups still closing (theta < 2π), override attacker evasion with
        # a strong pull toward the ring center so they can't escape the gap.
        r_ac_tmp   = np.mean(rai, axis=0)
        to_pa_tmp  = rpa - r_ac_tmp
        nn_tmp     = np.linalg.norm(to_pa_tmp)
        e_hat_tmp  = to_pa_tmp / nn_tmp if nn_tmp > 1e-9 else np.array([0., -1.])

        # Build per-attacker "ring center" for groups still in poly stage
        atk_ring_center = {}
        for g in groups:
            if g.get("phase") == "poly":
                for i in g["attackers"]:
                    atk_ring_center[i] = np.mean(rai[g["attackers"]], axis=0)

        # Step attackers: contained ones track ring center, others use Ph5 evasion
        for i in range(Na):
            if i in atk_ring_center:
                # Pull back toward group CoM — prevents escape through open gap
                ring_c  = atk_ring_center[i]
                to_ring = ring_c - rai[i]
                dist_r  = np.linalg.norm(to_ring)
                u_pull  = 3.5 * to_ring / (dist_r + 1e-9) * min(dist_r, v_bar_a)
                u_inter = np.zeros(2)
                u_coh   = np.zeros(2)
                for k in range(Na):
                    if k == i: continue
                    u_inter += compute_u_p_atk(rai[i], rai[k], vai[i], vai[k])
                    u_coh   += compute_cohesion_atk(rai[i], rai[k])
                u_ai = sat(u_pull + u_inter + u_coh, u_max_atk)
                rai[i], vai[i] = damped_step(rai[i], vai[i], u_ai, u_max_atk)
            else:
                # Group already in "herd" — track herd center
                herd_v = np.zeros(2)
                for g in groups:
                    if i in g["attackers"]:
                        herd_v = g.get("herd_vel", np.zeros(2))
                        break
                u_inter = np.zeros(2)
                u_coh   = np.zeros(2)
                for k in range(Na):
                    if k == i: continue
                    u_inter += compute_u_p_atk(rai[i], rai[k], vai[i], vai[k])
                    u_coh   += compute_cohesion_atk(rai[i], rai[k])
                u_match = 2.5 * (herd_v - vai[i])
                u_ai = sat(u_match + u_inter + u_coh, u_max_atk)
                rai[i], vai[i] = damped_step(rai[i], vai[i], u_ai, u_max_atk)

        block_attackers_by_barrier(rai, vai, rdj, 5, groups,
                                   _sorted_order, _a_map_frozen, _chain_nbrs)

        # --- Per-group polygon closing ----------------------------------------
        for g in groups:
            if g.get("phase") not in ("poly", "semi"):
                # Group is already "herd" or "done" — run its herd step here
                if g.get("phase") == "herd":
                    atk_idx = g["attackers"]
                    def_idx = g["defenders"]
                    sa_pos  = g["sa_pos"]
                    if not atk_idx or not def_idx:
                        continue
                    herd_ctr = g.get("herd_center", np.mean(rai[atk_idx], axis=0))
                    herd_vel = g.get("herd_vel", np.zeros(2))
                    n_def    = len(def_idx)
                    enc_dir  = g["enc_dir"]

                    # FIX (Bug 4): done = attacker CoM inside SA, not defenders inside SA.
                    # "all_def_in_sa" fires too early when enc_r is large (defenders
                    # on the ring perimeter are still rho_sa away even when the herd
                    # center is past the SA boundary).  Use attacker CoM instead.
                    r_ac_g_herd = np.mean(rai[atk_idx], axis=0) if atk_idx else herd_ctr
                    enc_r_g     = g.get("enc_r", enc_radius_for(n_def))
                    atk_in_sa   = np.linalg.norm(r_ac_g_herd - sa_pos) < rho_sa - enc_r_g * 0.5
                    # Also accept if defenders are already deep in SA (safety fallback)
                    all_def_in_sa = all(np.linalg.norm(rdj[j] - sa_pos) < rho_sa for j in def_idx)
                    if atk_in_sa or all_def_in_sa:
                        g["phase"] = "done"
                        for i in atk_idx:
                            vai[i] *= 0.85
                        continue

                    # Inter-ring repulsion for the herd center
                    u_herd_rep = np.zeros(2)
                    for og in groups:
                        if og is g: continue
                        o_ctr = og.get("herd_center")
                        if o_ctr is None and og.get("attackers"):
                            o_ctr = np.mean(rai[og["attackers"]], axis=0)
                        if o_ctr is not None:
                            diff = herd_ctr - o_ctr
                            dist = np.linalg.norm(diff)
                            safe_d = g.get("enc_r", 20.0) + og.get("enc_r", 20.0) + 12.0
                            if 1e-9 < dist < safe_d:
                                u_herd_rep += 8.0 * (safe_d - dist) * (diff / dist)

                    u_herd_ctr = sat(-0.9 * (herd_ctr - sa_pos) + u_herd_rep, v_bar_d * HERD_SPEED_FRAC)
                    herd_vel   = herd_vel + dt * (
                        u_herd_ctr - C_D * np.linalg.norm(herd_vel) * herd_vel
                    )
                    herd_ctr   = herd_ctr + dt * herd_vel
                    g["herd_center"] = herd_ctr
                    g["herd_vel"]    = herd_vel

                    # Update enc_dir toward SA so polygon stays correctly oriented
                    to_sa_ph5 = sa_pos - herd_ctr
                    to_sa_dist_ph5 = np.linalg.norm(to_sa_ph5)
                    if to_sa_dist_ph5 > 1e-3:
                        enc_dir = to_sa_ph5 / to_sa_dist_ph5
                        g["enc_dir"] = enc_dir

                    enc_r_h = enc_radius_for(n_def)
                    g["enc_r"] = enc_r_h
                    enc_slots = compute_polygon_slots(herd_ctr, enc_dir, enc_r_h, n_def)
                    g["enc_slots"] = enc_slots
                    enc_a_map = g["enc_a_map"]
                    enc_chain = g["enc_chain_nbrs"]
                    all_gr_ph5 = [rdj[def_idx[lj]] for lj in range(n_def)]
                    all_gv_ph5 = [vdj[def_idx[lj]] for lj in range(n_def)]
                    _other_def_r = [rdj[oj] for og in groups if og is not g
                                    for oj in og.get("defenders", [])]
                    for local_j, global_j in enumerate(def_idx):
                        sl    = enc_a_map[local_j]
                        xi_h  = enc_slots[sl]
                        nbr_r = [rdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                        nbr_v = [vdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                        other_gr = [all_gr_ph5[lj] for lj in range(n_def) if lj != local_j]
                        other_gv = [all_gv_ph5[lj] for lj in range(n_def) if lj != local_j]
                        u = herding_defender_control(
                            rdj[global_j], vdj[global_j],
                            xi_h, herd_vel, nbr_r, nbr_v,
                            all_group_r=other_gr, all_group_v=other_gv,
                            other_groups_r=_other_def_r,
                        )
                        rdj[global_j], vdj[global_j] = damped_step(
                            rdj[global_j], vdj[global_j], u, u_max_goal + u_max_inter
                        )
                continue

            atk_idx = g["attackers"]
            def_idx = g["defenders"]
            if not atk_idx or not def_idx:
                continue

            r_ac_g  = np.mean(rai[atk_idx], axis=0)
            v_ac_g  = np.mean(vai[atk_idx], axis=0)
            n_def   = len(def_idx)
            enc_dir = g["enc_dir"]

            other_centers_live = []
            for og in groups:
                if og is g or not og.get("attackers"): continue
                oc = og.get("herd_center")
                if oc is None:
                    oc = og.get("enc_center")
                if oc is None:
                    oc = np.mean(rai[og["attackers"]], axis=0)
                other_centers_live.append(oc)

            enc_r = enc_radius_for(n_def, other_centers=other_centers_live, own_center=r_ac_g)
            g["enc_r"] = enc_r

            enc_center = r_ac_g.copy()
            for oc in other_centers_live:
                diff = enc_center - oc
                dist = np.linalg.norm(diff)
                safe_d = 2 * enc_r + 8.0
                if 1e-9 < dist < safe_d:
                    enc_center += (safe_d - dist) / 2.0 * (diff / dist)
            g["enc_center"] = enc_center

            if g.get("enc_a_map") is None:
                g["enc_a_map"] = miqp_assign(
                    rdj[def_idx],
                    compute_arc_slots(enc_center, enc_dir, enc_r, n_def, np.pi)
                )
            enc_a_map = g["enc_a_map"]

            if "theta" not in g:
                g["theta"] = np.pi

            THETA_RATE = 1.1
            g["theta"] = min(2.0 * np.pi, g["theta"] + THETA_RATE * dt)

            enc_slots = compute_arc_slots(enc_center, enc_dir, enc_r, n_def, g["theta"])
            g["enc_slots"] = enc_slots

            is_closed = (g["theta"] >= 2.0 * np.pi - 1e-3)
            if is_closed:
                enc_chain = closed_cycle_neighbors(enc_a_map, n_def)
            else:
                enc_chain = open_chain_neighbors(enc_a_map, n_def)
            g["enc_chain_nbrs"] = enc_chain

            all_gr = [rdj[def_idx[lj]] for lj in range(n_def)]
            all_gv = [vdj[def_idx[lj]] for lj in range(n_def)]

            # Cross-group repulsion for Ph5
            cross_r = [rdj[oj] for og in groups if og is not g
                       for oj in og.get("defenders", [])]

            for local_j, global_j in enumerate(def_idx):
                sl    = enc_a_map[local_j]
                xi_e  = enc_slots[sl]
                nbr_r = [rdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                nbr_v = [vdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                other_r = [all_gr[lj] for lj in range(n_def) if lj != local_j]
                other_v = [all_gv[lj] for lj in range(n_def) if lj != local_j]
                u = enclosing_control(rdj[global_j], vdj[global_j],
                                      xi_e, v_ac_g, enc_center, v_ac_g, nbr_r, nbr_v,
                                      other_r, other_v, enc_r=enc_r,
                                      other_groups_r=cross_r)
                rdj[global_j], vdj[global_j] = damped_step(
                    rdj[global_j], vdj[global_j], u, u_max_goal + u_max_inter)

            g["poly_frames"] = g.get("poly_frames", 0) + 1
            poly_timeout = g["poly_frames"] > 800

            enc_err = max(
                np.linalg.norm(rdj[def_idx[lj]] - enc_slots[enc_a_map[lj]])
                for lj in range(n_def)
            )

            # Per-group transition to "herd" as soon as THIS group is enclosed
            group_enclosed = (
                g["theta"] >= 2.0 * np.pi - 1e-3 and enc_err <= ENC_CONV_TOL
            ) or poly_timeout
            if group_enclosed:
                if poly_timeout:
                    print(f"  [Ph5] Group poly TIMEOUT after {g['poly_frames']} frames — forcing herd")
                sa_id, sa_pos = closest_safe_area(r_ac_g, SAFE_AREAS)
                g["sa_id"]       = sa_id
                g["sa_pos"]      = sa_pos
                g["herd_center"] = enc_center.copy()
                g["herd_vel"]    = np.zeros(2)
                g["phase"]       = "herd"
                print(f"  [Ph5] Group enclosed → herd  sa={sa_id}  err={enc_err:.1f}m")

        # Advance to Ph6 only when ALL groups are herding or done
        all_herding = all(g.get("phase") in ("herd", "done") for g in groups)
        if all_herding:
            subphase = 6
            print(f"[Ph5->6] Frame {frame}: all clusters enclosed — HERDING")

    # =========================================================================
    # PHASE 6 — HERD
    # =========================================================================
    elif subphase == 6:
        step_attackers(e_hat_live, 6)

        all_arrived = True
        for g in groups:
            if g.get("phase") == "done":
                continue  # already arrived

            atk_idx = g["attackers"]
            def_idx = g["defenders"]
            sa_pos  = g.get("sa_pos")
            if not atk_idx or not def_idx or sa_pos is None:
                continue

            herd_ctr = g.get("herd_center", np.mean(rai[atk_idx], axis=0))
            herd_vel = g.get("herd_vel",    np.zeros(2))
            n_def    = len(def_idx)
            enc_dir  = g["enc_dir"]

            # FIX (Bug 4): use attacker CoM in SA as primary done criterion
            r_ac_g_herd6 = np.mean(rai[atk_idx], axis=0) if atk_idx else herd_ctr
            enc_r_g6     = g.get("enc_r", enc_radius_for(n_def))
            atk_in_sa6   = np.linalg.norm(r_ac_g_herd6 - sa_pos) < rho_sa - enc_r_g6 * 0.5
            all_def_in_sa = all(np.linalg.norm(rdj[j] - sa_pos) < rho_sa for j in def_idx)
            if atk_in_sa6 or all_def_in_sa:
                g["phase"] = "done"
                for i in atk_idx:
                    vai[i] *= 0.85
                print(f"  [Ph6] Group arrived at SA-{g.get('sa_id')}")
                continue

            all_arrived = False

            # Inter-ring repulsion for the herd center
            u_herd_rep = np.zeros(2)
            for og in groups:
                if og is g: continue
                o_ctr = og.get("herd_center")
                if o_ctr is None and og.get("attackers"):
                    o_ctr = np.mean(rai[og["attackers"]], axis=0)
                if o_ctr is not None:
                    diff = herd_ctr - o_ctr
                    dist = np.linalg.norm(diff)
                    safe_d = g.get("enc_r", 20.0) + og.get("enc_r", 20.0) + 12.0
                    if 1e-9 < dist < safe_d:
                        u_herd_rep += 8.0 * (safe_d - dist) * (diff / dist)

            u_herd_ctr = sat(-0.9 * (herd_ctr - sa_pos) + u_herd_rep, v_bar_d * HERD_SPEED_FRAC)
            herd_vel   = herd_vel + dt * (u_herd_ctr - C_D * np.linalg.norm(herd_vel) * herd_vel)
            herd_ctr   = herd_ctr + dt * herd_vel
            g["herd_center"] = herd_ctr
            g["herd_vel"]    = herd_vel

            # FIX: update enc_dir toward SA each frame so the polygon stays
            # correctly oriented as herd_ctr moves — prevents elongated formation.
            to_sa_herd = sa_pos - herd_ctr
            to_sa_dist = np.linalg.norm(to_sa_herd)
            if to_sa_dist > 1e-3:
                enc_dir = to_sa_herd / to_sa_dist
                g["enc_dir"] = enc_dir

            # FIX: use a fixed enc_r (no cluster-separation cap during herding)
            # The cap was shrinking enc_r when two rings were close, causing
            # defenders to crowd each other on a tiny ring.
            enc_r_herd = enc_radius_for(n_def)
            g["enc_r"] = enc_r_herd

            enc_slots = compute_polygon_slots(herd_ctr, enc_dir, enc_r_herd, n_def)
            if g.get("enc_a_map") is None:
                g["enc_a_map"]      = miqp_assign(rdj[def_idx], enc_slots)
                g["enc_chain_nbrs"] = closed_cycle_neighbors(g["enc_a_map"], n_def)

            g["enc_slots"] = enc_slots
            enc_a_map = g["enc_a_map"]
            enc_chain = g["enc_chain_nbrs"]

            # All-group and other-group positions for collision avoidance
            all_gr_h = [rdj[def_idx[lj]] for lj in range(n_def)]
            all_gv_h = [vdj[def_idx[lj]] for lj in range(n_def)]
            _other_def_r6 = [rdj[oj] for og in groups if og is not g
                             and og.get("phase") != "done"
                             for oj in og.get("defenders", [])]

            for local_j, global_j in enumerate(def_idx):
                sl    = enc_a_map[local_j]
                xi_h  = enc_slots[sl]
                nbr_r = [rdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                nbr_v = [vdj[def_idx[nk]] for nk in enc_chain.get(local_j, [])]
                other_gr = [all_gr_h[lj] for lj in range(n_def) if lj != local_j]
                other_gv = [all_gv_h[lj] for lj in range(n_def) if lj != local_j]
                u = herding_defender_control(rdj[global_j], vdj[global_j],
                                             xi_h, herd_vel, nbr_r, nbr_v,
                                             all_group_r=other_gr, all_group_v=other_gv,
                                             other_groups_r=_other_def_r6)
                rdj[global_j], vdj[global_j] = damped_step(
                    rdj[global_j], vdj[global_j], u, u_max_goal + u_max_inter)

        if all_arrived:
            print(f"[Ph6] Frame {frame}: ALL SWARMS HERDED — complete")
            _running = False

    # =========================================================================
    # VISUALISATION — 2D scatter / line updates
    # =========================================================================

    r_ac = np.mean(rai, axis=0)

    arts['att_sc'].set_offsets(rai)
    arts['rac_sc'].set_offsets(r_ac.reshape(1, 2))

    _def_fc = ['#666666'] * Nd if (subphase == 0 and not _defenders_alerted) else ['royalblue'] * Nd
    arts['def_sc'].set_facecolors(_def_fc)
    arts['def_sc'].set_offsets(rdj)

    if _xi_g_frozen is not None:
        arts['rac_frz_sc'].set_offsets(_r_ac_frozen.reshape(1, 2))
        arts['xig_sc'].set_offsets(_xi_g_frozen.reshape(1, 2))
        arts['path_line'].set_data([r_ac[0], rpa[0]], [r_ac[1], rpa[1]])
    else:
        arts['rac_frz_sc'].set_offsets(np.empty((0, 2)))
        arts['xig_sc'].set_offsets(np.empty((0, 2)))
        arts['path_line'].set_data([], [])

    if subphase in (1, 2) and _goals_frozen is not None:
        arts['goal_sc'].set_offsets(_goals_frozen)

        # Barrier preview segments (goal positions)
        prev_segs = []
        if _chain_nbrs is not None:
            for j1, neighbors in _chain_nbrs.items():
                for j2 in neighbors:
                    if j1 < j2:
                        g1 = _goals_frozen[_a_map_frozen[j1]]
                        g2 = _goals_frozen[_a_map_frozen[j2]]
                        prev_segs.append([g1, g2])
        arts['form_prev'].set_segments(prev_segs)

        # Active barrier segments (current defender positions)
        bar_segs = []
        if _chain_nbrs is not None:
            for j1, neighbors in _chain_nbrs.items():
                for j2 in neighbors:
                    if j1 < j2:
                        bar_segs.append([rdj[j1], rdj[j2]])
        arts['barrier_line'].set_segments(bar_segs)

        for j in range(Nd):
            sp = _goals_frozen[_a_map_frozen[j]]
            arts['assign_lines'][j].set_data([rdj[j, 0], sp[0]], [rdj[j, 1], sp[1]])

    elif subphase in (3, 4, 5, 6) and groups:
        arts['goal_sc'].set_offsets(np.empty((0, 2)))
        arts['form_prev'].set_segments([])
        arts['barrier_line'].set_segments([])
        for ln in arts['assign_lines']:
            ln.set_data([], [])

        for gi, g in enumerate(groups):
            if gi >= len(arts['group_lines']): break
            def_idx = g["defenders"]
            if not def_idx:
                arts['group_lines'][gi].set_segments([])
                continue
            n_def = len(def_idx)
            color = GROUP_COLORS[gi % len(GROUP_COLORS)]
            arts['group_lines'][gi].set_color(color)

            if subphase == 3:
                a_map_g    = g.get("a_map")
                seek_goals = g.get("seek_goals")
                if a_map_g is None or seek_goals is None:
                    arts['group_lines'][gi].set_segments([])
                    continue
                nbrs_g = open_chain_neighbors(a_map_g, n_def)
                segs   = []
                for local_j1, neighbors in nbrs_g.items():
                    for local_j2 in neighbors:
                        if local_j1 < local_j2:
                            segs.append([rdj[def_idx[local_j1]], rdj[def_idx[local_j2]]])
                arts['group_lines'][gi].set_segments(segs)
            else:
                enc_chain = g.get("enc_chain_nbrs")
                if enc_chain is None:
                    arts['group_lines'][gi].set_segments([])
                    continue
                segs = []
                for local_j1, neighbors in enc_chain.items():
                    for local_j2 in neighbors:
                        if local_j1 < local_j2:
                            segs.append([rdj[def_idx[local_j1]], rdj[def_idx[local_j2]]])
                arts['group_lines'][gi].set_segments(segs)

        for gi in range(len(groups), len(arts['group_lines'])):
            arts['group_lines'][gi].set_segments([])

    else:
        arts['goal_sc'].set_offsets(np.empty((0, 2)))
        arts['form_prev'].set_segments([])
        arts['barrier_line'].set_segments([])
        for ln in arts['assign_lines']:
            ln.set_data([], [])
        for lc in arts['group_lines']:
            lc.set_segments([])

    # Labels — refresh every LABEL_INTERVAL frames
    if frame % LABEL_INTERVAL == 0:
        _ao_cache[:] = lbl_offsets(rai, 2.5)
        _do_cache[:] = lbl_offsets(rdj, 2.0)

    for i, lbl in enumerate(arts['atk_labels']):
        lbl.set_position((rai[i, 0] + _ao_cache[i, 0],
                          rai[i, 1] + _ao_cache[i, 1]))
        lbl.set_visible(True)
    for j, lbl in enumerate(arts['def_labels']):
        lbl.set_position((rdj[j, 0] + _do_cache[j, 0],
                          rdj[j, 1] + _do_cache[j, 1]))
        lbl.set_visible(True)

    arts['phase_text'].set_text(PHASE_STR.get(subphase, str(subphase)))

    extra = ""
    if subphase == 1 and _goals_frozen is not None:
        ge    = max(np.linalg.norm(rdj[j] - _goals_frozen[_a_map_frozen[j]])
                    for j in range(Nd))
        extra = f"\nGather err={ge:.2f}m  tol={GATHER_TOL}m"
    elif subphase == 2:
        ms, _ = detect_split()
        extra = f"\nmax_sep={ms:.1f}m  ctr={split_counter}/{SPLIT_FRAMES_REQUIRED}"
    elif subphase in (3, 4, 5, 6):
        phases_str = ", ".join(g.get("phase", "?") for g in groups)
        extra = f"\n{len(groups)} subgroups  Ph={subphase} [{phases_str}]"

    arts['info_text'].set_text(
        f"Frame:{frame}  Ph={subphase}  Na={Na}  Nd={Nd}\n"
        f"ACoM=({r_ac[0]:.1f},{r_ac[1]:.1f})  "
        f"dist_PA={np.linalg.norm(r_ac - rpa):.1f}m"
        f"{extra}"
    )

    return all_artists(arts)


# =============================================================================
# ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    plt.ion()
    plt.show()

    frame_idx = 0
    while plt.fignum_exists(fig.number) and frame_idx < 6000 and _running:
        update(frame_idx)
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        plt.pause(0.001)
        frame_idx += 1

    print("[DONE] Simulation ended.")
    plt.ioff()
    plt.show()