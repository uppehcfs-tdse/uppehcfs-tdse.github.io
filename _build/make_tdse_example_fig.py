#!/usr/bin/env python3
"""
@file    make_tdse_example_fig.py
@brief   TDSE example of the website and of NewTDSE/Readme_userOnly.md (manuscript Fig. 4.I.7 and the DVR / Numerov comparison):
         argon (soft-core), Gaussian pulse at 800 nm (omega0 = 0.057 a.u., 4 cycles FWHM, 38-cycle window), E0 = 0.005 a.u.,
         dt = 1.0227 a.u. Runs: FE-DVR Lanczos in Dirichlet boxes x_max = 1500, 1000, 400 a.u.; FE-DVR with exterior complex
         scaling (theta = 0.3 rad) for (x_max, x_ECS) = (800, 300), (1500, 1200), (1000, 950) a.u.; Numerov split-step
         Crank-Nicolson, x_max = 1500 a.u.
         Figures: (1) |psi(x, t_end)|^2 with a zoom on the core; (2) dipole <x>(t) and the spectrum of d2<x>/dt2 (length form: on
         these coarse FE-DVR grids, elements of 2.5 a.u., the acceleration form <-dV/dx - E> is ~40 % too small).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_tdse_example_fig.py <folder with the runs> [out_dir]
"""
import sys, io
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

D = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img"
RUNS = [("xmax1500_noECS", r"FE-DVR, $x_{max}$ = 1500 a.u.", "#1f77b4", "-", 1.6),
        ("xmax1000_noECS", r"FE-DVR, $x_{max}$ = 1000 a.u.", "#ff7f0e", "--", 1.2),
        ("xmax400_noECS", r"FE-DVR, $x_{max}$ = 400 a.u.", "#2ca02c", "-.", 1.2),
        ("xmax800_ecs300", r"FE-DVR + ECS, $x_{max}$ = 800, $x_{ECS}$ = 300, θ = 0.3", "#d62728", ":", 1.6),
        ("xmax1500_ecs1200", r"FE-DVR + ECS, $x_{max}$ = 1500, $x_{ECS}$ = 1200, θ = 0.3", "#9467bd", "-", 1.1),
        ("xmax1000_ecs950", r"FE-DVR + ECS, $x_{max}$ = 1000, $x_{ECS}$ = 950, θ = 0.3", "#8c564b", "--", 1.1),
        ("numerov_xmax1500", r"Numerov, $x_{max}$ = 1500 a.u.", "black", (0, (1, 2)), 1.4)]
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "legend.fontsize": 9.5, "font.family": "serif"})

def load(name):
    with h5py.File(f"{D}/{name}.h5") as f:
        i, o = f["TDSE_inputs"], f["TDSE_outputs"]
        x = np.asarray(i["x/re"]) if isinstance(i["x"], h5py.Group) else np.asarray(i["x"])
        p = np.asarray(o["psi_mod"]) if "psi_mod" in o else np.asarray(o["psi"])
        return x, p, np.asarray(i["tgrid"]), np.asarray(o["Position"]), float(i["omega"][()])

def save(fig, name):
    buf = io.BytesIO(); fig.savefig(buf, dpi=115, facecolor="white"); plt.close(fig)
    Image.open(buf).convert("RGB").save(f"{out}/{name}", "WEBP", quality=90, method=6); print("written", f"{out}/{name}")

# (1) final wave function
fig, ax = plt.subplots(figsize=(13, 6.2))
ins = ax.inset_axes([.06, .53, .27, .4])
for name, lab, col, ls, lw in RUNS:
    x, p, *_ = load(name)
    ax.semilogy(x, np.clip(p, 1e-44, None), color=col, ls=ls, lw=lw, label=lab)
    c = np.abs(x) <= 40; ins.semilogy(x[c], np.clip(p[c], 1e-30, None), color=col, ls=ls, lw=lw)
ax.set(xlabel="Position x (a.u.)", ylabel=r"$|\psi(x, t_{end})|^2$", ylim=(1e-44, 3), xlim=(-1550, 1550))
ins.set_title("core |x| ≤ 40 a.u.", fontsize=10); ins.tick_params(labelsize=8)
ax.legend(loc="upper right", ncol=1, frameon=True); ax.grid(alpha=.3)
ax.set_title("argon · Gaussian pulse at 800 nm · E₀ = 0.005 a.u. · final state", fontsize=13)
save(fig, "tdse_psi_end.webp")

# (2) dipole acceleration and spectrum
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
for name, lab, col, ls, lw in [r for r in RUNS if r[0] in ("xmax1500_noECS", "xmax400_noECS", "xmax800_ecs300", "numerov_xmax1500")]:
    x, p, t, X, w0 = load(name)
    a1.plot(t, X, color=col, ls=ls, lw=lw, label=lab)
    dt = t[1] - t[0]; A = np.gradient(np.gradient(X, dt), dt)          # length form d2<x>/dt2
    sp = np.abs(np.fft.rfft(A * np.hanning(len(A)))) ** 2; H = 2 * np.pi * np.fft.rfftfreq(len(A), dt) / w0
    k = (H > .2) & (H < 12); a2.semilogy(H[k], sp[k] / sp[k].max(), color=col, ls=ls, lw=lw, label=lab)
a1.set(xlabel="time (a.u.)", ylabel=r"dipole $\langle x\rangle$ (a.u.)", title="dipole"); a1.grid(alpha=.3)
a2.set(xlabel="harmonic order ω/ω₀", ylabel="spectrum (arb. u.)", title=r"dipole spectrum, $|\widetilde{d^2\langle x\rangle/dt^2}|^2$"); a2.grid(alpha=.3)
a2.legend(loc="upper right")
save(fig, "tdse_dipoles.webp")
