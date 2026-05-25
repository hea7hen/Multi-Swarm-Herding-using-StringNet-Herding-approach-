import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.widgets import Button

from config import (
    Na, Nd,
    rho_pa, rho_sa, rho_zd, rho_da,
    SAFE_AREAS, SA_COLORS, SA_LABELS, rpa,
)


def build_figure():

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Protected area
    pa = plt.Circle(rpa, rho_pa, color='gold', alpha=0.4)
    ax.add_patch(pa)

    # Sensing zone
    zd = plt.Circle(rpa, rho_zd, fill=False, linestyle='--',
                    color='gray', linewidth=1.5)
    ax.add_patch(zd)

    # Gather trigger zone
    da = plt.Circle(rpa, rho_da, fill=False, linestyle=':',
                    color='orange', linewidth=2)
    ax.add_patch(da)

    # Safe areas
    sa_patches = {}
    for sid, spos in SAFE_AREAS.items():
        circ = plt.Circle(spos, rho_sa, color=SA_COLORS[sid], alpha=0.35)
        ax.add_patch(circ)
        ax.text(spos[0], spos[1], SA_LABELS[sid],
                ha='center', va='center', fontsize=9,
                fontweight='bold', color=SA_COLORS[sid])
        sa_patches[sid] = circ

    ax.text(rpa[0], rpa[1], "PA",
            ha='center', va='center', fontsize=10,
            fontweight='bold', color='darkgoldenrod')

    ax.set_xlim(-180, 220)
    ax.set_ylim(-120, 220)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # ── Dynamic artists ───────────────────────────────────────────────────────
    arts = {}

    arts['att_sc'] = ax.scatter([], [], color='red', s=65,
                                label='Attackers', zorder=5)
    arts['def_sc'] = ax.scatter([], [], color='royalblue', s=65,
                                label='Defenders', zorder=5)
    arts['rac_sc'] = ax.scatter([], [], color='black', s=140,
                                marker='*', zorder=7)
    arts['rac_frz_sc'] = ax.scatter([], [], color='gray', s=100,
                                    marker='*', alpha=0.6, zorder=6)
    arts['xig_sc'] = ax.scatter([], [], color='purple', s=180,
                                marker='D', zorder=7)
    arts['goal_sc'] = ax.scatter([], [], color='darkcyan', s=100,
                                 marker='x', linewidths=2, zorder=6)

    # LineCollections for multi-segment lines
    arts['barrier_line'] = LineCollection([], color='royalblue', linewidth=2.8)
    ax.add_collection(arts['barrier_line'])

    arts['form_prev'] = LineCollection([], linestyle='--', color='darkcyan',
                                       linewidth=1.3)
    ax.add_collection(arts['form_prev'])

    arts['group_lines'] = []
    for _ in range(6):
        lc = LineCollection([], linewidth=2)
        ax.add_collection(lc)
        arts['group_lines'].append(lc)

    # Single-segment lines (Line2D)
    arts['path_line'],  = ax.plot([], [], ':k', linewidth=1.5)

    arts['assign_lines'] = [
        ax.plot([], [], '-', color='orange', lw=0.8, alpha=0.5)[0]
        for _ in range(Nd)
    ]

    # Agent labels
    arts['atk_labels'] = [
        ax.text(0, 0, f'A{i+1}', fontsize=7, color='darkred', visible=False)
        for i in range(Na)
    ]
    arts['def_labels'] = [
        ax.text(0, 0, f'D{j+1}', fontsize=7, color='navy', visible=False)
        for j in range(Nd)
    ]

    # Info text
    arts['phase_text'] = ax.text(
        0.02, 0.02, '', transform=ax.transAxes,
        fontsize=9, verticalalignment='bottom',
        fontweight='bold', color='darkslategray'
    )
    arts['info_text'] = ax.text(
        0.02, 0.98, '', transform=ax.transAxes,
        fontsize=8, verticalalignment='top', family='monospace'
    )

    # Pause button
    pause_ax  = plt.axes([0.84, 0.01, 0.12, 0.05])
    pause_btn = Button(pause_ax, 'Pause')

    ax.legend(loc='upper right')

    return fig, ax, arts, sa_patches, pause_btn


def lbl_offsets(pts, offset=1.5):
    """Return constant offset array (same shape as pts) for agent labels."""
    return np.full_like(pts, offset)


def all_artists(arts):
    out = []
    for v in arts.values():
        if isinstance(v, list):
            out.extend(v)
        else:
            out.append(v)
    return out