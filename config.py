"""
config.py — Simulation parameters for StringNet Multi-Swarm Herding
Chipade & Panagou, arXiv:2007.04407  (TRO 2021)
"""
import numpy as np

# ── Agent counts ──────────────────────────────────────────────────────────────
Na = 9    # attackers
Nd = 12   # defenders (must satisfy Nd >= Na per paper)

# ── Environment geometry ──────────────────────────────────────────────────────
rho_pa = 10.0   # protected-area radius (m)
rho_sa = 30.0   # safe-area radius (m)
rho_zd = 115.0  # defender sensing zone radius (m)
rho_da = 110.0  # gather-trigger radius (m)  [rho_d^a in paper]

# ── Dynamics (damped double integrator, paper eq. 1a-1c) ─────────────────────
C_D         = 0.15          # quadratic drag coefficient
u_max_goal  = 12.0          # defender max acceleration  [ū_d]
u_max_atk   = 2.5           # attacker max acceleration  [ū_a]   must be < ū_d
u_max_inter = 0.30          # inter-agent repulsion saturation limit
dt          = 0.22          # simulation time-step (s)

# Physical terminal speeds  v̄ = sqrt(ū / C_D)
v_bar_a = np.sqrt(u_max_atk  / C_D)   # ~4.08 m/s
v_bar_d = np.sqrt(u_max_goal / C_D)   # ~8.94 m/s

# ── Gathering parameters ──────────────────────────────────────────────────────
FORMATION_SPACING = 7.0     # lateral spacing between consecutive defenders (m)
GATHER_TOL        = 6.0     # relaxed: max slot-error to declare gathering complete (m)
delta_T_g_d       = 3.0     # minimum lead-time required for feasibility (s)

# ── Goal-tracking controller (paper eq. 17–18) ───────────────────────────────
K_v        = 2.2
alpha_gain = 0.65
rho_slow   = 4.0
v_term_min = 0.05

# ── Defender–defender potential (paper eq. 8, Definition 1) ──────────────────
zeta_ij    = 0.30
mu_ij      = 3.0
R_des      = FORMATION_SPACING
R_ij_under = R_des * 0.5
R_bar_ij   = R_des * 2.5
W_R_lo     = R_des * 0.25
W_R_hi     = R_des * 3.0
R_hard_def    = FORMATION_SPACING * 0.65
HARD_DEF_GAIN = 35.0

# ── Attacker parameters ───────────────────────────────────────────────────────
attacker_cohesion = 0.006      # stronger spring so swarm stays together before splitting
Kv_atk            = 2.0
alpha_atk         = 0.65
zeta_atk          = 0.12      # more damping to stop oscillations between attackers
R_des_atk         = 5.0       # slightly wider desired separation
R_under_atk       = R_des_atk * 0.35
R_bar_atk         = R_des_atk * 2.2
R_hard_atk        = 2.8       # larger hard-core to prevent overlap
HARD_REPULSE_GAIN = 14.0      # stronger hard-core push
V_MIN_ATK         = 0.35

# ── Attacker evasion ──────────────────────────────────────────────────────────
R_evasion          = 34.0
REPULSE_GAIN       = 8.0
LATERAL_SPLIT_GAIN = 6.0
EVADE_THRESHOLD    = 0.12

# ── Seeking parameters ────────────────────────────────────────────────────────
desired_seek_dist = 20.0

# ── Split-detection parameters ────────────────────────────────────────────────
SPLIT_DISTANCE        = 32.0
SPLIT_FRAMES_REQUIRED = 25

# ── DBSCAN clustering (paper Section IV-A) ────────────────────────────────────
DBSCAN_EPS      = 10.0
DBSCAN_MIN_PTS  = 2

# ── Encircle / herd parameters ────────────────────────────────────────────────
ENCIRCLE_RADIUS = 20.0      # slightly larger to avoid over-crowding
ENCIRCLE_TOL    = 8.0       # relaxed: easier to declare encirclement done
HERD_SPEED_FRAC = 0.6
HERD_TOL        = 5.0

# ── Environment — all positions are 2D (x, y) ────────────────────────────────
SAFE_AREAS = {
    1: np.array([ 30.0,  155.0]),
    2: np.array([-130.0,  30.0]),
    3: np.array([ 155.0,  30.0]),
}
SA_COLORS = {1: 'green', 2: 'royalblue', 3: 'darkorange'}
SA_LABELS = {1: 'SA-1', 2: 'SA-2', 3: 'SA-3'}

rpa = np.array([0.0, 0.0])   # protected-area centre (2D)

# ── Sanity check (paper assumption: ū_a < ū_d) ───────────────────────────────
assert u_max_atk < u_max_goal, (
    f"Paper violation: u_max_atk={u_max_atk} must be < u_max_goal={u_max_goal}"
)