#!/usr/bin/env python3
"""
@file    make_ehrenfest_fig.py
@brief   Ehrenfest check (manuscript Fig. 4.I.12, plot_ehrenfest_check.py): <-dV/dx - E>, d<p>/dt, d2<x>/dt2 in time and frequency,
same processing (linear detrend, np.gradient, FFT, harmonics 0-20), for one or several TDSE runs; prints agreement metrics.
Usage: python3 make_ehrenfest_fig.py out.(png|webp) label1=file1.h5[:sx,sp] [label2=...]
         sx, sp: sign applied to the stored Position and Momentum (NewTDSE stores Momentum = -<p>, the electron current).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.
"""
import sys
import h5py
import numpy as np
import scipy as sp
from scipy.signal import detrend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]; runs = []
for a in sys.argv[2:]:                              # label=file.h5[:sx,sp]  sign corrections of Position and Momentum
    lab, rest = a.split("=", 1); path, _, sg = rest.partition(":"); sx, sp_ = (float(v) for v in sg.split(",")) if sg else (1.0, 1.0)
    runs.append((lab, path, sx, sp_))
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10, "font.family": "serif"})
fig, axs = plt.subplots(len(runs), 2, figsize=(15, 5.2 * len(runs)), squeeze=False)

def forms(path, sx, sp_):
    with h5py.File(path) as f:
        S = f["TDSE_outputs/Sourceterm"][:]; X = sx * f["TDSE_outputs/Position"][:]; P = sp_ * f["TDSE_outputs/Momentum"][:]
        t = f["TDSE_inputs/tgrid"][:]; w0 = float(f["TDSE_inputs/omega"][()])
    # adaptive (swc) runs store non-uniform grids: resample on the finest step
    dtu = np.min(np.diff(t)); tu = np.arange(t[0], t[-1], dtu)
    if np.ptp(np.diff(t)) > 1e-9 * dtu:
        S, X, P = (np.interp(tu, t, y) for y in (S, X, P)); t = tu
    S, X, P = detrend(S), detrend(X), detrend(P); dt = abs(t[1] - t[0])
    dP = np.gradient(P, dt); d2X = np.gradient(np.gradient(X, dt), dt)
    w = 2 * np.pi * sp.fft.fftshift(sp.fft.fftfreq(len(t), d=dt)); H = w / w0; nrm = dt / np.sqrt(2 * np.pi)
    F = lambda y: np.abs(nrm * sp.fft.fftshift(sp.fft.fft(y)))
    return t, S, dP, d2X, H, F(S), F(dP), F(d2X)

for r, (lab, path, sx, sp_) in enumerate(runs):
    t, S, dP, d2X, H, FS, FP, FX = forms(path, sx, sp_)
    a1, a2 = axs[r]
    a1.plot(t, S, "b", lw=1.6, label=r"$\langle-\nabla V-E\rangle(t)$"); a1.plot(t, dP, "r", lw=1.2, label=r"$\frac{d}{dt}\langle p\rangle(t)$")
    a1.plot(t, d2X, "g", lw=1.2, ls="--", label=r"$\frac{d^2}{dt^2}\langle x\rangle(t)$")
    a1.set(xlabel="Time (a.u.)", ylabel="expectation values", title=f"{lab} · time domain"); a1.grid(alpha=.3); a1.legend()
    m = (H >= 0) & (H <= 20)
    a2.semilogy(H[m], FS[m], "b", lw=1.6, label=r"$\langle-\nabla V-E\rangle(\omega)$"); a2.semilogy(H[m], FP[m], "r", lw=1.2, label=r"$\frac{d}{dt}\langle p\rangle(\omega)$")
    a2.semilogy(H[m], FX[m], "g", lw=1.2, ls="--", label=r"$\frac{d^2}{dt^2}\langle x\rangle(\omega)$")
    a2.set(xlim=(0, 20), ylim=(1e-6, 3e-1), xlabel="Harmonic order", title=f"{lab} · frequency domain"); a2.grid(alpha=.3); a2.legend()
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    band = lambda lo, hi: (H >= lo) & (H <= hi)
    print(f"{lab}: N = {len(t)}, dt = {t[1]-t[0]:.4g} a.u. | time-domain relative L2 gap to <-dV-E>: d<p>/dt {rel(dP, S):.2e}, "
          f"d2<x>/dt2 {rel(d2X, S):.2e} | spectral gap (H 1-20): d<p>/dt {rel(FP[band(1,20)], FS[band(1,20)]):.2e}, "
          f"d2<x>/dt2 {rel(FX[band(1,20)], FS[band(1,20)]):.2e} | peak |S| {np.abs(S).max():.4e}")
fig.tight_layout()
if out.endswith(".webp"):
    import io; from PIL import Image
    buf = io.BytesIO(); fig.savefig(buf, dpi=110, facecolor="white"); Image.open(buf).convert("RGB").save(out, "WEBP", quality=90, method=6)
else:
    fig.savefig(out, dpi=110, facecolor="white")
print("written", out)
