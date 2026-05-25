"""
physics.py — Controllers and geometry for StringNet Multi-Swarm Herding
Chipade & Panagou, arXiv:2007.04407  (TRO 2021)

All agent positions/velocities are 2D (x, y) numpy arrays.
"""

import numpy as np
from config import (
    C_D, dt, u_max_goal, u_max_inter,
    K_v, alpha_gain, rho_slow, v_term_min,
    zeta_ij, mu_ij, R_ij_under, R_bar_ij,
    W_R_lo, W_R_hi, R_hard_def, HARD_DEF_GAIN,
    zeta_atk, R_under_atk, R_bar_atk, R_hard_atk, HARD_REPULSE_GAIN,
    attacker_cohesion, R_des_atk,
    v_bar_a, v_bar_d,
    rho_pa, FORMATION_SPACING, GATHER_TOL, delta_T_g_d,
)


# =============================================================================
# MATH HELPERS
# =============================================================================

def unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else np.zeros_like(v)


def perp2d(v):
    """Return a unit vector perpendicular (CCW 90°) to 2D vector v."""
    v = unit(v)
    return np.array([-v[1], v[0]])


def sat(u, umax):
    """Saturation function (paper eq. 6)."""
    n = np.linalg.norm(u)
    if n <= umax:
        return u
    return u * umax / (n + 1e-9)


def sig_alpha(z, alpha):
    """sig^alpha function used in finite-time controllers."""
    n = np.linalg.norm(z)
    if n < 1e-9:
        return np.zeros_like(z)
    return z / (n ** (1.0 - alpha))


def damped_step(r, v, u, umax):
    """Integrate one dt step under damped double-integrator (paper eq. 1b/1c).

    Paper guarantee: ||v_dj|| < v_bar_d = sqrt(u_bar_d / C_D).
    We enforce this with a hard post-integration clip so no control law can
    accidentally drive speed above the physical terminal limit.
    The clip speed is derived from umax so it works correctly for both
    defenders (umax=u_max_goal) and attackers (umax=u_max_atk).
    """
    u_sat = sat(u, umax)
    v_new = v + dt * (u_sat - C_D * np.linalg.norm(v) * v)
    # Hard speed cap: v_terminal = sqrt(umax / C_D)  (paper eq. 1c consequence)
    v_bar = np.sqrt(umax / C_D)
    speed = np.linalg.norm(v_new)
    if speed > v_bar:
        v_new = v_new * (v_bar / speed)
    r_new = r + dt * v_new
    return r_new, v_new


# =============================================================================
# GOAL-TRACKING CONTROLLER (paper eq. 17–18)
# =============================================================================

def goal_ctrl(r, v, rg):
    """Finite-time convergent controller to drive defender to goal rg."""
    pe     = rg - r
    dist   = np.linalg.norm(pe)
    v_des_mag = v_term_min + (v_bar_d - v_term_min) * min(dist / rho_slow, 1.0)
    v_des  = v_des_mag * (pe / (dist + 1e-9))
    u      = K_v * sig_alpha(v_des - v, alpha_gain)
    if dist < 1.5:
        u += -1.5 * v
    return sat(u, u_max_goal)


# =============================================================================
# DEFENDER–DEFENDER POTENTIAL  (paper Definition 1, eq. 8)
# =============================================================================

def _sigma_blend(R, R_under, R_bar):
    span  = R_bar - R_under
    blend = 0.20 * span
    lo_end = R_under + blend
    hi_beg = R_bar   - blend
    if R <= R_under or R >= R_bar:
        return 0.0
    if R < lo_end:
        t = (R - R_under) / blend
        return 0.5 * (1.0 - np.cos(np.pi * t))
    if R > hi_beg:
        t = (R_bar - R) / blend
        return 0.5 * (1.0 - np.cos(np.pi * t))
    return 1.0


def _dW_dR(R):
    mid = 0.5 * (W_R_lo + W_R_hi)
    if R <= W_R_lo or R >= W_R_hi:
        return 0.0
    if R < mid:
        return -2.0 * (R - mid) / ((mid - W_R_lo) ** 2 + 1e-12)
    else:
        return  2.0 * (R - mid) / ((W_R_hi - mid) ** 2 + 1e-12)


def compute_u_p(ri, rj, vi, vj):
    """Inter-defender potential-based collision-avoidance control (paper eq. 8)."""
    rij = ri - rj
    R   = np.linalg.norm(rij)
    if R < 1e-9:
        return np.zeros_like(ri)
    r_hat = rij / R

    if R < R_hard_def:
        return (HARD_DEF_GAIN * (R_hard_def - R) / R_hard_def) * r_hat

    v_close = np.dot(vi - vj, -r_hat)
    if v_close > 0.5 and R < R_bar_ij * 1.5:
        u_brake = 2.0 * v_close * r_hat
    else:
        u_brake = np.zeros_like(ri)

    sigma = _sigma_blend(R, R_ij_under, R_bar_ij)
    if sigma < 1e-9:
        return u_brake

    damp     = -zeta_ij * (vi - vj)
    gradient = -mu_ij * r_hat * _dW_dR(R)
    return sigma * (damp + gradient) + u_brake


# =============================================================================
# ATTACKER INTER-AGENT POTENTIAL
# =============================================================================

def _dW_dR_atk(R):
    """Potential gradient for attacker-attacker interaction."""
    from config import R_des_atk
    mid = R_des_atk
    W_lo = R_under_atk
    W_hi = R_bar_atk
    if R <= W_lo or R >= W_hi:
        return 0.0
    if R < mid:
        # Repulsive: push apart when too close
        return -2.0 * (R - mid) / ((mid - W_lo) ** 2 + 1e-12)
    else:
        # Attractive: pull together when too far
        return  2.0 * (R - mid) / ((W_hi - mid) ** 2 + 1e-12)


def compute_u_p_atk(ri, rj, vi, vj):
    """Attacker-to-attacker repulsion/damping with proper gradient — mirrors defender potential."""
    from config import mu_ij as mu_atk
    rij = ri - rj
    R   = np.linalg.norm(rij)
    if R < 1e-9:
        return np.zeros_like(ri)
    r_hat = rij / R

    # Hard-core: instant strong repulsion at very close range
    if R < R_hard_atk:
        return (HARD_REPULSE_GAIN * (R_hard_atk - R) / R_hard_atk) * r_hat

    sigma = _sigma_blend(R, R_under_atk, R_bar_atk)
    if sigma < 1e-9:
        return np.zeros_like(ri)

    # Closing velocity brake (approaching fast → slow down)
    v_close = np.dot(vi - vj, -r_hat)
    u_brake = 2.0 * v_close * r_hat if (v_close > 0.3 and R < R_bar_atk) else np.zeros_like(ri)

    damp     = -zeta_atk * (vi - vj)
    gradient = -mu_atk * 0.25 * r_hat * _dW_dR_atk(R)   # scaled down vs defenders
    return sigma * (damp + gradient) + u_brake


def compute_cohesion_atk(ri, rj):
    """Weak spring: repel when closer than R_des_atk, attract when further — keeps swarm together."""
    rij = ri - rj
    R   = np.linalg.norm(rij)
    if R < 1e-9:
        return np.zeros_like(ri)
    # Spring force: positive = attract (towards rj), negative = repel (away from rj)
    spring = attacker_cohesion * (R - R_des_atk)
    return -spring * (rij / R)   # points toward rj when R > R_des_atk


# =============================================================================
# GATHERING GEOMETRY  (paper Section III-A)
# =============================================================================

def make_barrier_goals(center, e_hat, n_agents, spacing):
    """
    Build a 1D line formation of n_agents slots centred at `center`,
    perpendicular to e_hat (the attacker→PA unit vector).
    """
    perp = perp2d(e_hat)
    return np.array([
        center + (k - (n_agents - 1) / 2.0) * spacing * perp
        for k in range(n_agents)
    ])


def _estimate_gather_time(rdj_pos, goals, a_map, max_steps=3000):
    """Conservative defender establishment-time estimate."""
    max_dist = max(
        np.linalg.norm(rdj_pos[j] - goals[a_map[j]])
        for j in range(len(rdj_pos))
    )
    return max_dist / (v_bar_d * 0.55 + 1e-9)


def compute_xi_g(r_ac, rdj_pos, rpa_pos):
    """
    Algorithm 1 (TRO 2021): find gathering centre xi_g on the attackers'
    shortest path to PA so that defenders arrive before attackers.

    e_hat = (rpa_pos - r_ac) / |...|   →  attacker CoM → PA direction
    xi_g  = r_ac + gamma* * e_hat      →  placed BETWEEN attackers and PA

    Returns (xi_g, e_hat) or falls back if timing infeasible.
    """
    diff  = rpa_pos - r_ac
    Gamma = np.linalg.norm(diff)
    if Gamma < 1e-9:
        return r_ac.copy(), np.array([1., 0.])

    e_hat = diff / Gamma

    g_lo = 0.35 * Gamma
    MIN_DIST_FROM_PA = rho_pa + 3.0 * FORMATION_SPACING
    g_hi = Gamma - MIN_DIST_FROM_PA

    if g_hi <= g_lo:
        gamma_star = max(g_lo, Gamma * 0.5)
        xi_g = r_ac + gamma_star * e_hat
        return xi_g, e_hat

    def Tlead(gamma):
        p      = r_ac + gamma * e_hat
        gp     = make_barrier_goals(p, e_hat, len(rdj_pos), FORMATION_SPACING)
        ap     = miqp_assign(rdj_pos, gp)
        T_def  = _estimate_gather_time(rdj_pos, gp, ap)
        T_atk  = (gamma - 2.0) / v_bar_a
        return T_atk - T_def

    tl_hi = Tlead(g_hi)
    tl_lo = Tlead(g_lo)

    if tl_hi >= delta_T_g_d:
        gamma_star = g_hi
    elif tl_lo < delta_T_g_d:
        gamma_star = g_hi
        print(f"[compute_xi_g] WARNING: feasibility tight — using g_hi={g_hi:.1f}m")
    else:
        lo, hi = g_lo, g_hi
        for _ in range(40):
            gm = (lo + hi) / 2.0
            if Tlead(gm) >= delta_T_g_d:
                lo = gm
            else:
                hi = gm
        gamma_star = lo

    xi_g = r_ac + gamma_star * e_hat

    min_safe = rho_pa + 2.0
    dist_to_pa = np.linalg.norm(xi_g - rpa_pos)
    if dist_to_pa < min_safe:
        d = (xi_g - rpa_pos) / (dist_to_pa + 1e-9)
        xi_g = rpa_pos + min_safe * d

    T_atk_est = gamma_star / v_bar_a
    gp_diag   = make_barrier_goals(xi_g, e_hat, len(rdj_pos), FORMATION_SPACING)
    ap_diag   = miqp_assign(rdj_pos, gp_diag)
    T_def_est = _estimate_gather_time(rdj_pos, gp_diag, ap_diag)
    lead      = T_atk_est - T_def_est
    print(f"[compute_xi_g] gamma*={gamma_star:.1f}m  "
          f"dist(xi_g,PA)={np.linalg.norm(xi_g - rpa_pos):.1f}m  "
          f"dist(xi_g,CoM)={np.linalg.norm(xi_g - r_ac):.1f}m  "
          f"T_atk={T_atk_est:.1f}s  T_def={T_def_est:.1f}s  "
          f"lead={lead:.1f}s ({'OK' if lead >= delta_T_g_d else 'TIGHT'})")
    return xi_g, e_hat


# =============================================================================
# ASSIGNMENT  (paper Section IV-B)
# =============================================================================

def greedy_assign(rdj_pos, goals_pos):
    """Greedy nearest-unused-goal assignment (fallback)."""
    unused = list(range(len(goals_pos)))
    amap   = np.zeros(len(rdj_pos), dtype=int)
    for j in range(len(rdj_pos)):
        best, bestd = None, 1e9
        for g in unused:
            d = np.linalg.norm(rdj_pos[j] - goals_pos[g])
            if d < bestd:
                bestd = d; best = g
        amap[j] = best
        unused.remove(best)
    return amap


def miqp_assign(rdj_pos, goals_pos):
    """Optimal (sum-of-distances) assignment via Hungarian algorithm."""
    try:
        from scipy.optimize import linear_sum_assignment
        n_def  = len(rdj_pos)
        n_goal = len(goals_pos)
        cost   = np.array([
            [np.linalg.norm(rdj_pos[j] - goals_pos[g])
             for g in range(n_goal)]
            for j in range(n_def)
        ])
        row_ind, col_ind = linear_sum_assignment(cost)
        amap = np.zeros(n_def, dtype=int)
        for r, c in zip(row_ind, col_ind):
            amap[r] = c
        return amap
    except Exception:
        return greedy_assign(rdj_pos, goals_pos)


def c2gap_assign(rdj_pos, cluster_centers, cluster_sizes, Nd_total):
    """
    C2GAP: distribute Nd_total defenders among clusters proportional to size,
    minimising total distance.  Paper Section IV-B.

    FIX (Bug 1): The original code passed raw attacker cluster sizes (e.g. [5, 4])
    as quota, but Nd_total=12 > sum(cluster_sizes)=9, so only 9 defenders were
    ever assigned and 3 were dumped into the nearest cluster by the unassigned loop,
    producing a 9+3 split instead of 6+6.

    Correct approach (paper eq. 5c): quota[k] = Rd(|Ack|) = |Ack| when Nd==Na,
    but when Nd > Na we scale proportionally so sum(quotas) == Nd_total.
    We also enforce a per-cluster FLOOR of max(4, ceiling(Nd_total/n_clusters))
    so no group gets fewer defenders than needed to form a meaningful ring.
    """
    try:
        from scipy.optimize import linear_sum_assignment
        n_clusters = len(cluster_centers)
        total_atk  = max(sum(cluster_sizes), 1)

        # --- Compute proportional quotas that sum exactly to Nd_total ----------
        MIN_PER_GROUP = max(4, -(-Nd_total // n_clusters))  # ceiling division
        raw_quotas = [max(MIN_PER_GROUP, round(sz / total_atk * Nd_total))
                      for sz in cluster_sizes]
        # Adjust so sum == Nd_total (give/take from largest group)
        diff = Nd_total - sum(raw_quotas)
        if diff != 0:
            biggest = int(np.argmax(raw_quotas))
            raw_quotas[biggest] += diff
            # Ensure floor still holds after adjustment
            if raw_quotas[biggest] < MIN_PER_GROUP:
                raw_quotas[biggest] = MIN_PER_GROUP
        quota = raw_quotas[:]

        cost = np.array([
            [np.linalg.norm(rdj_pos[j] - cluster_centers[k])
             for k in range(n_clusters)]
            for j in range(Nd_total)
        ])
        groups   = [[] for _ in range(n_clusters)]
        assigned = [False] * Nd_total

        # Greedy assignment in cost order, respecting per-cluster quotas
        all_pairs = sorted(
            [(j, k, cost[j, k]) for j in range(Nd_total) for k in range(n_clusters)],
            key=lambda x: x[2]
        )
        for j, k, _ in all_pairs:
            if not assigned[j] and quota[k] > 0:
                groups[k].append(j)
                assigned[j] = True
                quota[k] -= 1

        # Safety: assign any remaining defenders to nearest cluster
        unassigned = [j for j in range(Nd_total) if not assigned[j]]
        for j in unassigned:
            best_k = int(np.argmin([cost[j, k] for k in range(n_clusters)]))
            groups[best_k].append(j)

        print(f"[c2gap_assign] cluster_sizes={cluster_sizes}  "
              f"Nd={Nd_total}  quotas={raw_quotas}  "
              f"actual={[len(g) for g in groups]}")
        return groups

    except Exception as e:
        print(f"[c2gap_assign] fallback due to: {e}")
        n_clusters = len(cluster_centers)
        groups  = [[] for _ in range(n_clusters)]
        total   = max(sum(cluster_sizes), 1)
        MIN_PER_GROUP = max(4, -(-Nd_total // n_clusters))
        start   = 0
        order   = np.argsort(
            rdj_pos @ (cluster_centers[0] - rdj_pos.mean(axis=0))
        )
        for k, sz in enumerate(cluster_sizes):
            n_def = max(MIN_PER_GROUP, round(sz / total * Nd_total))
            n_def = min(n_def, Nd_total - start)
            groups[k] = order[start:start + n_def].tolist()
            start += n_def
        if start < Nd_total:
            groups[-1] += order[start:].tolist()
        return groups


# =============================================================================
# NEIGHBOR GRAPHS
# =============================================================================

def open_chain_neighbors(a_map, n_def, slots=None):
    """
    Open-StringNet: each defender connects to its immediate left/right
    neighbours sorted by slot index (line formation).
    """
    order = sorted(range(n_def), key=lambda j: a_map[j])
    neighbors = {}
    for pos, j in enumerate(order):
        left  = order[pos - 1] if pos > 0       else None
        right = order[pos + 1] if pos < n_def-1 else None
        neighbors[j] = [n for n in [left, right] if n is not None]
    return neighbors


def closed_cycle_neighbors(a_map, n_def, slots=None):
    """
    Closed-StringNet: each defender connects to two adjacent neighbours
    in a ring sorted by slot index (circular formation).
    """
    order = sorted(range(n_def), key=lambda j: a_map[j])
    neighbors = {}
    for pos, j in enumerate(order):
        left  = order[(pos - 1) % n_def]
        right = order[(pos + 1) % n_def]
        neighbors[j] = [left, right]
    return neighbors


# =============================================================================
# ENCIRCLEMENT GEOMETRY  (paper Section III-C)
# =============================================================================

def _circle_arc_slots(center, e_hat, radius, n_def, arc_angle):
    """
    Place n_def slots on a 2D circular arc of `arc_angle` radians,
    centred on the e_hat direction from `center`.

    arc_angle = π  → semicircle (open, PA-facing side)
    arc_angle = 2π → full circle (closed encirclement)
    """
    base = np.arctan2(e_hat[1], e_hat[0])
    if n_def == 1:
        return np.array([center + radius * np.array([np.cos(base), np.sin(base)])])
    half = arc_angle / 2.0
    slots = []
    for i in range(n_def):
        t = i / (n_def - 1)
        angle = base - half + t * arc_angle
        slots.append(center + radius * np.array([np.cos(angle), np.sin(angle)]))
    return np.array(slots)


def compute_semicircle_slots(center, e_hat, radius, n_def):
    """Open semicircle arc on the e_hat (PA-facing) side of the cluster."""
    return _circle_arc_slots(center, e_hat, radius, n_def, np.pi)


def compute_arc_slots(center, e_hat, radius, n_def, theta):
    """
    Closing arc where theta sweeps from π (semicircle) to 2π (full circle).
    Used in Phase 5 to progressively close the encirclement.
    """
    return _circle_arc_slots(center, e_hat, radius, n_def, theta)


def compute_polygon_slots(center, e_hat, radius, n_def):
    """Full closed-circle formation (closed StringNet)."""
    return _circle_arc_slots(center, e_hat, radius, n_def, 2.0 * np.pi)


def make_encircle_goals(center, n_agents, radius):
    """Regular polygon formation around center (legacy helper)."""
    goals = []
    for k in range(n_agents):
        angle = 2.0 * np.pi * k / n_agents
        goals.append(center + radius * np.array([np.cos(angle), np.sin(angle)]))
    return np.array(goals)


# =============================================================================
# SAFE-AREA SELECTION  (paper Section III-D)
# =============================================================================

def closest_safe_area(pos, safe_areas):
    """Return (id, position) of the safe area nearest to `pos`."""
    best_id, best_dist = None, 1e9
    for sid, spos in safe_areas.items():
        d = np.linalg.norm(pos - spos)
        if d < best_dist:
            best_dist = d; best_id = sid
    return best_id, safe_areas[best_id]


# =============================================================================
# ENCLOSING & HERDING CONTROL LAWS
# =============================================================================

SEMI_END_TOL  = 8.0
ENC_CONV_TOL  = 8.0
ENCIRCLE_RADIUS = 20.0   # must match config.py


def wrap_angle(angle):
    """Wrap angle to [-π, π]."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def enc_radius_for(n_def, min_spacing=None, other_centers=None, own_center=None):
    """
    Minimum encircle radius so defenders never overlap on the arc, and so
    the ring doesn't physically intersect rings from other groups.

    Phase 4 uses a semicircle (pi arc) with n_def slots.
    Slot spacing on semicircle = pi*r / (n_def - 1)
    Require spacing >= FORMATION_SPACING  ->  r >= FORMATION_SPACING*(n_def-1) / pi

    Phase 5/6 use a full circle: spacing = 2pi*r / n_def
    The semicircle constraint is tighter for n_def > 2, so we use that.
    Always enforce a floor of ENCIRCLE_RADIUS (20m).

    If other_centers and own_center are provided, also ensure the ring radius
    stays small enough that it doesn't reach halfway to the nearest other ring.

    FIX (Bug 3 guard): for very small groups (n_def < 4) the arc-gap on a full
    circle is 2pi*r/n_def which at r=20m and n_def=3 is ~42m — attackers trivially
    escape.  The primary fix is c2gap_assign enforcing MIN_PER_GROUP=4, but we
    also use the full-circle spacing constraint for tiny groups so the radius
    stays small and gaps remain tight.
    """
    if min_spacing is None:
        from config import FORMATION_SPACING as min_spacing
    if n_def <= 1:
        return ENCIRCLE_RADIUS

    if n_def >= 4:
        # Semicircle constraint is tighter -> use it
        r_base = min_spacing * (n_def - 1) / np.pi
    else:
        # For tiny groups use full-circle constraint so radius is smaller,
        # minimising inter-defender arc gaps
        r_base = min_spacing * n_def / (2.0 * np.pi)

    r = max(ENCIRCLE_RADIUS, r_base)

    # If cluster centers are known, cap radius so rings can't overlap.
    if other_centers is not None and own_center is not None and len(other_centers) > 0:
        min_dist = min(np.linalg.norm(own_center - oc) for oc in other_centers)
        r_cap = max(ENCIRCLE_RADIUS, min_dist / 2.0 - 4.0)
        r = min(r, r_cap)

    return r


def enclosing_control(r, v, r_slot, v_slot, r_com, v_com, nbr_r, nbr_v,
                      all_group_r=None, all_group_v=None, enc_r=None,
                      other_groups_r=None):
    """
    Control law for enclosing phase.

    nbr_r/nbr_v      — open/closed chain neighbours (structural StringNet edges).
    all_group_r/v    — ALL defenders in this encirclement group (overlap prevention).
    enc_r            — actual encirclement radius for this group.
    other_groups_r   — list of position arrays for defenders in OTHER groups.
                       Used to prevent inter-group ring overlap.
    """
    if enc_r is None:
        enc_r = ENCIRCLE_RADIUS

    pe   = r_slot - r
    dist = np.linalg.norm(pe)

    # v_track: proportional to slot error, capped at v_bar_d.
    # Use a higher gain when far from slot so goal tracking wins over repulsion.
    track_gain = 3.0 if dist > 5.0 else 2.0
    v_track_mag = min(dist * track_gain, v_bar_d)
    v_track = v_track_mag * (pe / (dist + 1e-9))

    v_des_raw = v_slot + v_track
    v_des_spd = np.linalg.norm(v_des_raw)
    if v_des_spd > v_bar_d:
        v_des_raw = v_des_raw * (v_bar_d / v_des_spd)
    v_des = v_des_raw

    u_track = K_v * sig_alpha(v_des - v, alpha_gain)

    # Chain-neighbour smooth potential — scale down when near slot to prevent
    # the repulsion field from locking the formation in place (freeze-burst).
    # When dist > 8m the defender is still converging → full potential weight.
    # When dist < 4m it is nearly settled → reduce to 30% so goal wins.
    near_slot_scale = np.clip(dist / 8.0, 0.30, 1.0)
    u_avoid = np.zeros_like(r)
    for nr, nv in zip(nbr_r, nbr_v):
        u_avoid += near_slot_scale * compute_u_p(r, nr, v, nv)

    # Full-group hard-core repulsion at very close range (intra-group)
    if all_group_r is not None:
        for gr, gv in zip(all_group_r, all_group_v):
            diff = r - gr
            d    = np.linalg.norm(diff)
            if 1e-9 < d < R_hard_def * 1.8:
                push = HARD_DEF_GAIN * (R_hard_def * 1.8 - d) / (R_hard_def * 1.8)
                u_avoid += push * (diff / d)

    # Cross-group repulsion: push away from defenders in OTHER groups so
    # the two rings don't collapse onto each other (inter-group overlap fix).
    if other_groups_r is not None:
        CROSS_GROUP_DIST = R_hard_def * 3.5   # ~14m — keeps rings separated
        CROSS_GROUP_GAIN = HARD_DEF_GAIN * 1.2
        for gr in other_groups_r:
            diff = r - gr
            d    = np.linalg.norm(diff)
            if 1e-9 < d < CROSS_GROUP_DIST:
                push = CROSS_GROUP_GAIN * (CROSS_GROUP_DIST - d) / CROSS_GROUP_DIST
                u_avoid += push * (diff / d)

    # Radial push from ACoM — keeps defenders from drifting inside the ring
    diff_com = r - r_com
    dist_com = np.linalg.norm(diff_com)
    u_rep_atk = np.zeros_like(r)
    if dist_com < enc_r * 0.85:
        push_gain = 6.0
        u_rep_atk = push_gain * (enc_r * 0.85 - dist_com) * (diff_com / (dist_com + 1e-9))

    u = u_track + u_avoid + u_rep_atk
    return sat(u, u_max_goal)


def herding_defender_control(r, v, r_slot, v_slot, nbr_r, nbr_v,
                             all_group_r=None, all_group_v=None,
                             other_groups_r=None):
    """Control law for herding phase.

    all_group_r/v   — ALL defenders in this herding group (intra-group hard-core).
    other_groups_r  — defenders from OTHER herding groups (inter-ring repulsion).
    """
    pe   = r_slot - r
    dist = np.linalg.norm(pe)

    v_track_mag = min(dist * 2.0, v_bar_d)
    v_track = v_track_mag * (pe / (dist + 1e-9))

    # Cap combined desired velocity at v_bar_d
    v_des_raw = v_slot + v_track
    v_des_spd = np.linalg.norm(v_des_raw)
    if v_des_spd > v_bar_d:
        v_des_raw = v_des_raw * (v_bar_d / v_des_spd)
    v_des = v_des_raw

    u_track = K_v * sig_alpha(v_des - v, alpha_gain)

    # Chain-neighbour smooth potential (formation structure)
    u_avoid = np.zeros_like(r)
    for nr, nv in zip(nbr_r, nbr_v):
        u_avoid += compute_u_p(r, nr, v, nv)

    # Full intra-group hard-core: prevents ring defenders from piling up
    if all_group_r is not None:
        for gr, gv in zip(all_group_r, all_group_v):
            diff = r - gr
            d    = np.linalg.norm(diff)
            if 1e-9 < d < R_hard_def * 2.0:
                push = HARD_DEF_GAIN * 1.5 * (R_hard_def * 2.0 - d) / (R_hard_def * 2.0)
                u_avoid += push * (diff / d)

    # Inter-ring repulsion: keep herding rings from colliding with each other
    if other_groups_r is not None:
        CROSS_HERD_DIST = R_hard_def * 4.5   # ~18m
        CROSS_HERD_GAIN = HARD_DEF_GAIN * 2.0
        for gr in other_groups_r:
            diff = r - gr
            d    = np.linalg.norm(diff)
            if 1e-9 < d < CROSS_HERD_DIST:
                push = CROSS_HERD_GAIN * (CROSS_HERD_DIST - d) / CROSS_HERD_DIST
                u_avoid += push * (diff / d)

    u = u_track + u_avoid
    return sat(u, u_max_goal)


def block_attackers_by_barrier(rai, vai, rdj, subphase, groups,
                                sorted_order, a_map_frozen, chain_nbrs=None):
    """
    Prevent attackers from crossing defender barrier segments (2D).
    Reflects attacker velocity and corrects position if inside barrier thickness.
    """
    segments = []

    if subphase in (1, 2):
        if chain_nbrs is not None:
            for j1, neighbors in chain_nbrs.items():
                for j2 in neighbors:
                    if j1 < j2:
                        segments.append((rdj[j1], rdj[j2]))

    elif subphase == 3:
        for g in groups:
            def_idx    = g.get("defenders")
            a_map      = g.get("a_map")
            seek_goals = g.get("seek_goals")
            if def_idx is not None and a_map is not None and seek_goals is not None:
                n_def  = len(def_idx)
                nbrs_g = open_chain_neighbors(a_map, n_def)
                for local_j1, neighbors in nbrs_g.items():
                    for local_j2 in neighbors:
                        if local_j1 < local_j2:
                            segments.append((rdj[def_idx[local_j1]], rdj[def_idx[local_j2]]))

    elif subphase in (4, 5, 6):
        for g in groups:
            def_idx   = g.get("defenders")
            enc_chain = g.get("enc_chain_nbrs")
            if def_idx is not None and enc_chain is not None:
                for local_j1, neighbors in enc_chain.items():
                    for local_j2 in neighbors:
                        if local_j1 < local_j2:
                            segments.append((rdj[def_idx[local_j1]], rdj[def_idx[local_j2]]))

    BARRIER_THICKNESS = 2.5
    for i in range(len(rai)):
        p_curr = rai[i]
        v_curr = vai[i]

        for pA, pB in segments:
            AB = pB - pA
            len_AB_sq = np.dot(AB, AB)
            if len_AB_sq < 1e-9:
                continue
            t       = np.dot(p_curr - pA, AB) / len_AB_sq
            t_clamp = np.clip(t, 0.0, 1.0)
            p_proj  = pA + t_clamp * AB
            diff    = p_curr - p_proj
            dist    = np.linalg.norm(diff)
            if dist < BARRIER_THICKNESS:
                n_hat        = diff / (dist + 1e-9)
                p_curr       = p_proj + BARRIER_THICKNESS * n_hat
                v_normal_mag = np.dot(v_curr, n_hat)
                if v_normal_mag < 0:
                    v_curr = v_curr - 1.2 * v_normal_mag * n_hat

        rai[i] = p_curr
        vai[i] = v_curr