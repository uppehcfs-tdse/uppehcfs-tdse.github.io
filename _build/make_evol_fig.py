#!/usr/bin/env python3
"""
@file    make_evol_fig.py
@brief   Temporal and spectral evolution of the five-mode helium run, spatially integrated (sum of the modes), drawn as
         Fig. 2.21 (c, d) of the manuscript: (c) I(z, t) linear, (d) S(z, lambda) 30 dB, RdBu_r, L_fis dotted (z = 1.82 m).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_evol_fig.py <data_*.h5 of the five-mode run> [out.webp]
"""
import sys, io
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img/evolution_t_lambda.webp"
LFIS, c0 = 1.82, 299792458.0
with h5py.File(sys.argv[1]) as f:
    U = np.asarray(f["UPPE_outputs/Uzmt"]); z = np.asarray(f["UPPE_outputs/z"])
    dt = float(f["UPPE_inputs/dt"][()]); lam0 = float(f["UPPE_inputs/lambda0"][()])
nt = U.shape[-1]; t = (np.arange(nt) - nt // 2) * dt * 1e15
It = (np.abs(U) ** 2).sum(1); It /= It.max()
S = (np.abs(np.fft.fftshift(np.fft.fft(U, axis=-1), axes=-1)) ** 2).sum(1)
om = 2 * np.pi * (c0 / lam0 + np.fft.fftshift(np.fft.fftfreq(nt, dt))); lam = np.linspace(100e-9, 1200e-9, 1100)
Sl = np.array([np.interp(2 * np.pi * c0 / lam, om, r, left=0, right=0) for r in S]) / lam ** 2
SdB = np.clip(10 * np.log10(Sl / Sl.max() + 1e-30), -30, 0)
plt.rcParams.update({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "font.family": "serif"})
fig, (ac, ad) = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
ac.pcolormesh(t, z, It, cmap="RdBu_r", shading="gouraud", rasterized=True); ac.set_xlim(-10, 10)
ad.pcolormesh(lam * 1e9, z, SdB, cmap="RdBu_r", vmin=-30, vmax=0, shading="gouraud", rasterized=True); ad.set_xlim(100, 1200)
for a, lab, xl, xt in ((ac, "(c)", "Time (fs)", -2), (ad, "(d)", "Wavelength (nm)", 700)):
    a.axhline(LFIS, color="#7CFC00", ls=":", lw=1.6); a.text(xt, LFIS + .06, r"$L_{fis}$", color="#1e1b4b", fontsize=14)
    a.text(.03, .62, lab, transform=a.transAxes, color="white", fontsize=15, fontweight="bold"); a.set_xlabel(xl)
ac.set_ylabel("Prop. axis z (m)"); ac.set_ylim(0, 3)
fig.tight_layout(w_pad=1)
buf = io.BytesIO(); fig.savefig(buf, dpi=130); plt.close(fig)
Image.open(buf).convert("RGB").save(out, "WEBP", quality=90, method=6); print("written", out)
