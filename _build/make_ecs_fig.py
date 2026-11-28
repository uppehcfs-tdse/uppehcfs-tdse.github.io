#!/usr/bin/env python3
"""
@file    make_ecs_fig.py
@brief   NewTDSE, argon (soft-core), Gaussian pulse (FWHM 13.4 fs, window 134 fs) at 800 nm, 1e12 W/cm^2, FE-DVR (Lanczos): runs without and with exterior
         complex scaling (ECS). Panels: dipole <x>(t); dipole spectrum |FFT of the acceleration <-dV/dx - E>|^2 versus harmonic
         order; |psi_0|^2 and |psi(t_end)|^2 (log scale), ECS region shaded.
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_ecs_fig.py <tdse without ECS .h5> <tdse with ECS .h5> [out.webp] [title]
"""
import sys, io
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

runs = [(sys.argv[1], "without ECS", "#2563eb"), (sys.argv[2], "with ECS", "#dc2626")]
out = sys.argv[3] if len(sys.argv) > 3 else "../assets/img/tdse_ecs_1e12.webp"
TITLE = sys.argv[4] if len(sys.argv) > 4 else "NewTDSE · argon (soft-core) · 10¹² W/cm² at 800 nm · FE-DVR"
plt.rcParams.update({"axes.labelsize": 13, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11, "font.family": "serif"})
fig, ax = plt.subplots(2, 2, figsize=(13, 8))
for path, name, col in runs:
    with h5py.File(path) as f:
        i, o = f["TDSE_inputs"], f["TDSE_outputs"]
        t = np.asarray(i["tgrid"]); w0 = float(i["omega"][()]); x = np.asarray(i["x/re"]); xe = float(i["x_ecs"][()])
        th = float(i["theta_ecs"][()]) if "theta_ecs" in i else 0.0
        d = np.asarray(o["Position"]); acc = np.asarray(o["Sourceterm"])
        p0 = np.asarray(i["psi_gs_mod"]); p1 = np.asarray(o["psi"]); nrm = float(o["norm_psi"][()])
    lab = f"{name}" + (f" (x_ecs = {xe:g}, θ = {th:g})" if name == "with ECS" else "")
    ax[0, 0].plot(t * 0.02418884, d, color=col, lw=1, label=lab)                      # fs
    sp = np.abs(np.fft.rfft(acc * np.hanning(len(acc)))) ** 2; oh = 2 * np.pi * np.fft.rfftfreq(len(acc), t[1] - t[0]) / w0
    k = (oh > .2) & (oh < 15); ax[0, 1].semilogy(oh[k], sp[k] / sp[k].max(), color=col, lw=1, label=lab)
    ax[1, 0].semilogy(x, np.clip(p0, 1e-20, None), color=col, lw=1.2, label=lab)
    ax[1, 1].semilogy(x, np.clip(p1, 1e-20, None), color=col, lw=1.2, label=f"{lab}, norm {nrm:.6f}")
    if name == "with ECS":
        for a in (ax[1, 0], ax[1, 1]):
            a.axvspan(xe, x.max(), color=col, alpha=.08); a.axvspan(x.min(), -xe, color=col, alpha=.08)
ax[0, 0].set(xlabel="time (fs)", ylabel="dipole ⟨x⟩ (a.u.)", title="dipole")
ax[0, 1].set(xlabel="harmonic order ω/ω₀", ylabel="spectrum (arb. u.)", title="dipole spectrum (acceleration form)")
ax[1, 0].set(xlabel="x (a.u.)", ylabel="|ψ₀|²", title="ground state |ψ₀(x)|²", ylim=(1e-20, 1))
ax[1, 1].set(xlabel="x (a.u.)", ylabel="|ψ(x, t_end)|²", title="final state |ψ(x, t_end)|²", ylim=(1e-20, 1))
for a in ax.ravel(): a.legend(frameon=False)
fig.suptitle(TITLE, fontsize=14)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, dpi=120, facecolor="white"); plt.close(fig)
Image.open(buf).convert("RGB").save(out, "WEBP", quality=90, method=6); print("written", out)
