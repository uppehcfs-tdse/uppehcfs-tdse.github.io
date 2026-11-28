#!/usr/bin/env python3
"""
@file    make_mode_tiles.py
@brief   Mode tiles of the landing image, drawn in the style of the manuscript figures (EH_modes.png, OAM_modes.png):
         polar maps of one field component (blue-white-red, -1 to 1), Bessel zero in a grey label, radial profile along
         theta = 0 (black), field lines (cyan streamlines), and for the OAM modes the amplitude |O_x| with the phase in a polar
         inset (jet, 0 to 2 pi). The fields, Bessel zeros, labels and streamlines come from FiberModes.Modes of ImperiumX
         (the same code as Modes.plot_spatialcan_modes and Modes.plot_spatialOAM_modes).
         One line per Bessel order, each ending with its OAM mode:
           EH11 -> OAM01, EH12 -> OAM02 (OAM: x component)
           EH21, EH21^{pi/2}, TE01, TM01 -> OAM11
           EH31, EH31^{pi/2}, HE31, HE31^{pi/2} -> OAM21
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_mode_tiles.py <ImperiumX/src> [out_dir]      (default out_dir: tiles/, read by make_background.py)
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

sys.path.insert(0, os.path.abspath(sys.argv[1]))
out = sys.argv[2] if len(sys.argv) > 2 else "tiles"
os.makedirs(out, exist_ok=True)
from Meshgrid import Mesh
from FiberModes import Modes

grid = Mesh(radius=125e-6, Tmax=200e-15, flength=3.0, Nz_max=201, nr=80, ntheta=80, dt=200e-15 / 2 ** 11, lambda0=800e-9)
CMAP_MODES = LinearSegmentedColormap.from_list("centered_white", ["darkblue", "blue", "white", "red", "darkred"])
CMAP_OAM = LinearSegmentedColormap.from_list("centered_white_oam", ["blue", "white", "red"])
FS, FIG, DPI = 13, (2.0, 2.4), 300                                     # compact tiles: text large relative to the map

def basis(**kw):
    a = dict(nOAM=None, nEH=None, nHE=None, nTE=None, nTM=None, nLP=None, ncl=1.45, n_sq=1., grid=grid, pol="X", GS_on=True)
    a.update(kw); return Modes(**a)

def polar_axes(title, u, bold=False):
    fig = plt.figure(figsize=FIG, dpi=DPI); fig.patch.set_alpha(0)
    ax = fig.add_axes([.07, .03, .74, .66], projection="polar"); ax.patch.set_alpha(0)
    ax.set_xticks(np.linspace(0, 2 * np.pi, 8, endpoint=False), [""] * 8); ax.set_yticklabels([])
    ax.grid(True, alpha=.3, linestyle="--"); ax.set_aspect("equal")
    fig.text(.44, .94, title, fontsize=FS + 1, ha="center", va="center", fontweight="bold" if bold else "normal")
    fig.text(.44, .80, f"u = {u:.4f}", ha="center", fontsize=FS - 3, color="white", fontweight="bold",
             bbox=dict(boxstyle="round", facecolor="black", alpha=.5), va="center")
    return fig, ax

def radial_slice(ax, F):
    """Profile along theta = 0 (r > 0) and theta = pi (r < 0), black, over the map (as in the manuscript)."""
    r = grid.R2[:, 0] * 1e6; s = ax.inset_axes([0, 0, 1, 1], transform=ax.transAxes, zorder=10)
    pos, neg = F[:, 0], F[:, grid.ntheta // 2][::-1]
    if np.abs(pos.max()) <= 1e-16: neg = 0 * neg
    s.plot(np.concatenate((-r[::-1], r)), np.concatenate((neg, pos)), color="black", lw=2)
    s.set_xlim(-r[-1], r[-1]); s.set_ylim(-1.05, 1.05); s.set_xticks([]); s.set_yticks([]); s.patch.set_alpha(0)
    for k, sp in s.spines.items(): sp.set_visible(k == "bottom"); sp.set_color("black"); sp.set_linewidth(2)

def save(fig, name):
    fig.savefig(f"{out}/{name}.png", transparent=True); plt.close(fig); print("tile", name)

def mode_tile(M, i, comp, name):
    """One component (comp 'x' or 'y') of mode i of basis M, normalized as in Modes.plot_spatialcan_modes."""
    F = (M.Ax if comp == "x" else M.Ay)[i].copy(); F /= np.max(F) + 1e-20
    pk = np.max(np.abs(F)); F = F / pk if pk > 1e-4 else 0 * F
    fig, ax = polar_axes(M.Labels2[i] + (r" $\cdot\,\,\mathbf{\hat{e}_x}$" if comp == "x" else r" $\cdot\,\,\mathbf{\hat{e}_y}$"), M.ulm[i])
    ax.contourf(grid.THETA2gl, grid.R2gl * 1e6, grid.close_theta(F), levels=np.linspace(-1, 1, 201), cmap=CMAP_MODES,
                norm=Normalize(-1, 1), extend="both")
    if np.max(np.abs(F)) > 1e-6:
        M._add_streamlines(ax, grid, F, 0 * F) if comp == "x" else M._add_streamlines(ax, grid, 0 * F, F)
    radial_slice(ax, F); save(fig, name)

def oam_tile(M, l, m, firsts, name):
    """x component of the OAM mode (l, m), built from the degenerate pairs of basis M starting at the indices
    ``firsts`` (combinations of Modes.plot_spatialOAM_modes): amplitude |O_x| and phase arg(O_x)."""
    Lb = M.Labels2; Ox = np.zeros_like(M.Ax[0], dtype=complex)
    for k in firsts:
        Ox += (-1j * M.Ax[k] + M.Ax[k + 1]) if "TE" in Lb[k] else (M.Ax[k] - 1j * M.Ax[k + 1])
    I = np.abs(Ox); I /= I.max() + 1e-20                       # amplitude |O_x|
    ph = np.mod(np.angle(Ox) + 2 * np.pi, 2 * np.pi)
    fig, ax = polar_axes(rf"$|$OAM$_{{{l},{m}}}$" + r" $\cdot\,\,\mathbf{\hat{e}_x}|$", M.ulm[firsts[0]], bold=True)
    ax.contourf(grid.THETA2gl, grid.R2gl * 1e6, grid.close_theta(I), 100, cmap=CMAP_OAM)
    radial_slice(ax, I)
    ip = ax.inset_axes([.74, .74, .4, .4], transform=ax.transAxes, projection="polar", zorder=11)
    phc = np.concatenate([ph, (ph[:, -1] + np.angle(np.exp(1j * (ph[:, 0] - ph[:, -1]))))[:, None]], axis=1)
    ip.pcolormesh(grid.THETA2gl, grid.R2gl * 1e6, phc, cmap="jet", vmin=0, vmax=2 * np.pi, shading="gouraud")
    ip.set_xticks([]); ip.set_yticks([])
    for sp in ip.spines.values(): sp.set_edgecolor("white"); sp.set_linewidth(1)
    save(fig, name)

# line 1: J0 (EH1m -> OAM0m), line 2: J1 (EH2m, TE0m, TM0m -> OAM11), line 3: J2 (EH3m, HE3m -> OAM21)
B0 = basis(nEH=2, Topologicalcharge2fix=0)
mode_tile(B0, 0, "x", "l0_0"); oam_tile(B0, 0, 1, [0], "l0_oam")
mode_tile(B0, 2, "x", "l0_2"); oam_tile(B0, 0, 2, [2], "l0_oam2")
for l in (1, 2):
    O = basis(nOAM=1, Topologicalcharge2fix=l)
    for i in range(4):
        mode_tile(O, i, "y" if "frac" in O.Labels2[i] else "x", f"l{l}_{i}")
    oam_tile(O, l, 1, [0, 2], f"l{l}_oam")
