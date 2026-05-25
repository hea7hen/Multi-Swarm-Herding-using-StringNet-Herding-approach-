# Research Paper Context: Multi-Swarm Herding

**Title:** Multi-Swarm Herding: Protecting against Adversarial Swarms  
**Authors:** Vishnu S. Chipade, Dimitra Panagou  
**Affiliation:** Department of Aerospace Engineering, University of Michigan, Ann Arbor  
**arXiv:** 2007.04407v1 [cs.MA] — July 8, 2020  
**Funding:** NSF Center for Unmanned Aircraft Systems (C-UAS), Award No. 1738714

---

## Problem Domain

Defending a safety-critical area (e.g., airport, government facility, military base) from adversarial drone swarms using non-interception "herding" strategies.

**Core Scenario:**
- `Na` attackers try to reach a protected area `P`
- `Nd ≥ Na` defenders try to herd attackers to safe areas `S = {S1, ..., SNs}`
- Attackers may **split into smaller sub-swarms** to evade defenders
- Defenders must dynamically re-cluster and reassign to respond

---

## Key Contributions

1. **DBSCAN-based swarm identification** — detects when attackers split and identifies new spatial clusters
2. **C2GAP formulation** — Connectivity-Constrained Generalized Assignment Problem (MIQCP) for optimal defender-to-swarm assignment
3. **Hierarchical assignment heuristic** — scalable approximation that runs ~15x faster than MIQCP with near-optimal cost (< 8% error)
4. **Multi-Swarm StringNet Herding** — extends prior StringNet work to handle dynamic splitting events

---

## System Model

### Environment
- 2D workspace `W ⊆ ℝ²`
- Protected area: `P = {r ∈ ℝ² | ‖r − rp‖ ≤ ρp}` (circle)
- Safe areas: `Sm = {r ∈ ℝ² | ‖r − rsm‖ ≤ ρsm}` for `m ∈ {1, ..., Ns}`

### Agent Dynamics (Double Integrator with Quadratic Drag)
```
ṙai = vai,    v̇ai = uai − CD‖vai‖vai    (attackers)
ṙdj = vdj,    v̇dj = udj − CD‖vdj‖vdj   (defenders)
‖uai‖ ≤ ū_a,  ‖udj‖ ≤ ū_d
```
- Defenders faster than attackers: `ū_a < ū_d`
- Max speeds: `v̄a = √(ū_a/Cd)`, `v̄d = √(ū_d/Cd)`

### Sensing
- Each defender senses attacker positions/velocities within circular zone `Zs_d`
- Each attacker senses defenders within zone `Zs_ai`

---

## Algorithm Pipeline

### Phase 1 — Gathering
- Defenders converge to an **open line formation** `F^g_d` on the attackers' expected shortest path to `P`
- Formation orientation faces the attackers' center of mass (ACoM)
- **Optimal defender-goal assignment** solved via MIQP with bisection method
- Desired position formula:  
  `ξ^g_l = r_dfg + R̂_l · ô(θ_dfg + π/2)`  
  where `θ_dfg = θ*_acm + π`

### Phase 2 — Seeking
- Assigned defender subgroup `D_ck` maintains Open-StringNet line formation
- Moves toward attacker swarm `A_ck` using finite-time convergent bounded control
- Incorporates inter-formation collision avoidance

### Phase 3 — Enclosing
Sequential formation transitions:
1. **Semi-circular Open-StringNet** `F^eop_dck`
2. **Circular Closed-StringNet** `F^ecl_dck`

Desired positions on enclosing circle (radius `ρ_snk > ρ̄_ack + bd`):
```
ξ^eop_ck,l = r_âck + ρ_snk · ô(θl)
θl = θ^e*_dfk + π/2 + π(l−1)/(|D_ck|−1)
```

### Phase 4 — Herding
- Closed StringNet moves as a rigid circular formation `F^h_dck`
- Herds swarm to nearest safe area: `ς(k) = argmin_m ‖r_dfhk − rsm‖`

---

## Swarm Identification: DBSCAN

**Algorithm:** Density Based Spatial Clustering of Applications with Noise (DBSCAN)

**Weighted distance metric:**
```
d(xai, xai') = √((xai − xai')ᵀ M (xai − xai'))
xai = [rᵀai, vᵀai]ᵀ
M = diag([1, 1, φ, φ])    (φ < 1, position weighted more than velocity)
```

**Parameter selection:**
```
ε_nb = ρ̄_ac · (m_pts − 1) / (Na − 1)
m_pts = 3    (detect clusters of ≥ 3 agents)
ρ̄_ac = (R̄s/2) · cot(π/Nd)    (max inscribed circle radius in largest StringNet)
```

**Trigger condition:** Run DBSCAN on swarm `A_ck` when its radius exceeds:
```
ρ̄_ack = (R̄s/2) · cot(π/Nd) · (|A_ck| − 1) / (Na − 1)
```

---

## Defender Assignment: C2GAP

**Connectivity-Constrained Generalized Assignment Problem (MIQCP)**

### Optimization (MIQCP)
```
Minimize J = Σ_k Σ_j ‖r_âck − rdj‖ · δjk

Subject to:
  Σ_k δjk = 1                              ∀j  (each defender → 1 swarm)
  Σ_j δjk = Rd(|A_ck|)                     ∀k  (capacity per swarm)
  Σ_j δjk · δ(j+1)k ≥ Rd(|A_ck|) − 1     ∀k  (connectivity: Open-StringNet)
  Σ_k Σ_j δjk = Rd(Na)                         (all defenders assigned)
  δjk ∈ {0,1}
```
- `Rd(|A_ck|) = |A_ck|` (equal defender-attacker ratio per swarm)
- Solved with **Gurobi** MIP solver

### Hierarchical Heuristic (Algorithm 1)
```
assignHierarchical(A, D):
  if A.Nac > N̲_ac:
    [Al, Dl, Ar, Dr] = splitEqual(A, D)   # split by angular position
    βl = assignHierarchical(Al, Dl)
    βr = assignHierarchical(Ar, Dr)
    return {βl, βr}
  else:
    return assignMIQCP(A, D)
```

**splitEqual logic:** Split clusters by angle `ψk` of `r_âck − rdc` relative to `r_âck − rdc`; roughly half the attackers go left, half right; defenders split accordingly.

**Performance (from Fig. 2–3):**
- At Nac = 15, Na = 40: hierarchical ~2.375s vs MIQCP ~12s (×15 speedup)
- Cost error < 8% vs optimal MIQCP across all tested configurations

---

## Graph Structures

### Closed-StringNet `G^s_cl(I'_d)`
- **Cycle graph** over defender subset
- Edges = impenetrable string barriers between adjacent defenders
- Used during herding phase

### Open-StringNet `G^s_op(I'_d)`
- **Path graph** over defender subset
- Used during gathering, seeking, and enclosing phases
- String established when: `‖rdj − rdj'‖ ≤ Rs < R̄s` and `‖vdj − vdj'‖ ≤ ε`

---

## Simulation Setup

- **18 defenders, 18 attackers**
- Attackers split progressively: 13+5 → then further split to 3 swarms
- Timeline:
  - `t = 71.91s` — gathering complete; 2 swarms identified (`Ac1`, `Ac2`)
  - `t = 120.11s` — `Ac2` splits; 3 swarms (`Ac1`, `Ac2`, `Ac3`)
  - `t = 169.15s` — all 3 swarms enclosed in Closed-StringNets
  - `t = 527.27s` — all 3 swarms herded to respective safe areas

---

## Related Work / References

| Topic | Method | Reference |
|---|---|---|
| Herding | n-wavefront algorithm | [5][6] |
| Herding | Potential-field formation | [7] |
| Herding | Biologically-inspired wall/encirclement | [8] |
| Herding | RRT cage of potentials | [9] |
| Herding | Sequential switching | [10] |
| Clustering | K-means (partition) | [12] |
| Clustering | BIRCH (hierarchy) | [13] |
| Clustering | **DBSCAN** (density) — **used here** | [14] |
| Clustering | STREAM (stream) | [15] |
| Clustering | CLICK (graph) | [16] |
| Clustering | OPTICS (variable density) | [23] |
| Assignment | GAP survey | [18] |
| Flocking | Multi-agent flocking controllers | [19] |
| Swarm split | Formation splitting/merging | [20][21] |
| StringNet prior work | Obstacle environments | [3][4] |
| MIP Solver | Gurobi | [24] |

---

## Key Terminology

| Term | Definition |
|---|---|
| StringNet | Closed net of impenetrable string barriers formed by defenders |
| ACoM | Attackers' Center of Mass |
| C2GAP | Connectivity-Constrained Generalized Assignment Problem |
| MIQCP | Mixed Integer Quadratically Constrained Program |
| MIQP | Mixed Integer Quadratic Program |
| ρ̄_ac | Max radius of largest inscribed circle in Closed-StringNet |
| R̄s | Maximum string barrier length |
| bd | Tracking error bound for defenders |
| φ | Velocity weight in DBSCAN distance metric (< 1) |

---

## Limitations & Future Work

- Singular swarms (< 3 agents) not handled — noted as future work
- DBSCAN uses fixed `ε_nb`/`m_pts`; OPTICS handles variable density but is slower
- Hierarchical heuristic may not yield globally optimal assignment
- Paper assumes `Nd ≥ Na` at all times