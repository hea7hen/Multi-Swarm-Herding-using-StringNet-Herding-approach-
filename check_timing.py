"""
Quick headless timing test — runs compute_xi_g with the 2D defender positions
and checks the lead time.  Does NOT open a matplotlib window.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import rpa, Na, Nd, rho_da, rho_zd, v_bar_a, v_bar_d, delta_T_g_d, FORMATION_SPACING
from physics import compute_xi_g, make_barrier_goals, miqp_assign, _estimate_gather_time

# Approximate attacker CoM at trigger time (2D)
r_ac_trigger = np.array([79.2, 79.2])

# Defenders from initial_positions.json (2D)
defenders = np.array([
    [-20.0, -20.0],
    [-25.0, -15.0],
    [-15.0, -25.0],
    [-30.0, -22.0],
    [-22.0, -30.0],
    [-18.0, -12.0],
    [-12.0, -18.0],
    [-28.0, -16.0],
    [-16.0, -28.0],
    [-24.0, -26.0],
    [-26.0, -24.0],
    [-20.0, -32.0],
])

rpa_pos = np.array(rpa, dtype=float)   # 2D from config

print("=" * 60)
print("TIMING CHECK — compute_xi_g with 2D defender positions")
print("=" * 60)
print(f"Attacker CoM at trigger: {r_ac_trigger}  "
      f"dist={np.linalg.norm(r_ac_trigger - rpa_pos):.1f}m from PA")
print(f"Trigger radius (rho_da): {rho_da}m")
print(f"v_bar_a={v_bar_a:.2f} m/s  v_bar_d={v_bar_d:.2f} m/s")
print(f"delta_T_g_d requirement: {delta_T_g_d}s")
print()

xi_g, e_hat = compute_xi_g(r_ac_trigger, defenders, rpa_pos)

print()
print("Barrier goals (slot positions):")
goals = make_barrier_goals(xi_g, e_hat, len(defenders), FORMATION_SPACING)
amap  = miqp_assign(defenders, goals)
T_def = _estimate_gather_time(defenders, goals, amap)
Gamma = np.linalg.norm(xi_g - r_ac_trigger)
T_atk = Gamma / v_bar_a
print(f"  xi_g={xi_g}  dist from PA={np.linalg.norm(xi_g - rpa_pos):.1f}m")
print(f"  T_atk (attackers reach xi_g): {T_atk:.1f}s = {T_atk/0.22:.0f} frames")
print(f"  T_def (defenders form barrier): {T_def:.1f}s = {T_def/0.22:.0f} frames")
print(f"  Lead time: {T_atk - T_def:.1f}s  (required >= {delta_T_g_d}s)")
if T_atk > T_def:
    print("  [OK] DEFENDERS ARRIVE FIRST")
else:
    print("  [FAIL] ATTACKERS ARRIVE FIRST — check positions!")