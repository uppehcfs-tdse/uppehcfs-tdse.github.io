#!/usr/bin/env python3
"""
@file    make_rates_fig.py
@brief   Ionisation rates of the "Physical model" page (He, Ar, Ne, Kr at 800 nm, layout of Fig. 1.12 of the manuscript) with the
         sum over m = -l..l exactly as in ImperiumX/src/Ionization_toolkits.py, PPT_function: l = 1 for every gas but He,
         and each term m divided by the running counter den = 1, 2, 3 (W = W_-1/1 + W_0/2 + W_+1/3), phi_m = Dawson for all m.
         PPT: ImperiumX PPT_function (with this sum). ADK: tunnel limit of the m = 0 PPT term (same coefficients), no sum
         over m. ADK-type: Tong-Lin rate (C_l, alpha of the manuscript), m = 0, cycle-averaged, no sum over m.
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_rates_fig.py <ImperiumX/src> [out.webp]
"""
import sys, os, io, math, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from scipy.special import gamma as Gf

sys.path.insert(0, os.path.abspath(sys.argv[1])); out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img/rates_ppt_adk_tl.webp"
import Ionization_toolkits as T, GasMaterial_info as G
TONG_LIN = {"He": (3.13, 7.0), "Ne": (2.10, 9.0), "Ar": (2.44, 9.0), "Kr": (2.49, 9.0)}     # manuscript table

def terms(gas):                                  # ADK and ADK-type: single term m = 0 (no sum over m), l = 1 except He
    l = 0 if gas == "He" else 1
    return l, [(0, 1.0)]

def flm(l, m): return (2 * l + 1) * math.factorial(l + abs(m)) / (2 ** abs(m) * math.factorial(abs(m)) * math.factorial(l - abs(m)))

def adk(gas, I):
    Ip = G.Ion_potential(gas, 1, "au"); k = math.sqrt(2 * Ip); ns = 1 / k; F = np.sqrt(I * 2 / T.eps0 / T.c0) / T.au_Efield
    C2 = 2 ** (2 * ns) / (ns * Gf(2 * ns)); l, tm = terms(gas); W = 0.0
    for m, w in tm:
        W = W + w * math.sqrt(6 / math.pi) * C2 * flm(l, m) / math.factorial(abs(m)) * Ip * (2 * k ** 3 / F) ** (2 * ns - abs(m) - 1.5)
    return W * np.exp(-2 * k ** 3 / (3 * F)) / T.au_time

def tong_lin(gas, I):
    C, a = TONG_LIN[gas]; Ip = G.Ion_potential(gas, 1, "au"); k = math.sqrt(2 * Ip); ns = 1 / k
    F = np.sqrt(I * 2 / T.eps0 / T.c0) / T.au_Efield; l, tm = terms(gas); W = 0.0
    for m, w in tm:
        W = W + w * C ** 2 / 2 ** abs(m) / math.factorial(abs(m)) * (2 * l + 1) * math.factorial(l + abs(m)) / (2 * math.factorial(l - abs(m))) \
              / k ** (2 * ns - 1) * (2 * k ** 3 / F) ** (2 * ns - abs(m) - 1)
    return W * np.exp(-2 / 3 * k ** 3 / F) * np.exp(-a / Ip * F / k ** 3) * np.sqrt(3 * F / (math.pi * k ** 3)) / T.au_time

plt.rcParams.update({"font.size": 12.5, "axes.labelsize": 15.5, "axes.titlesize": 15.5,
                     "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 13})
I = np.linspace(1.03e15, 1.03e19, 1001); x = I * 1e-4 * 1e-15
fig, axes = plt.subplots(2, 2, figsize=(12, 26 / 3))
for ax, gas, letter in zip(axes.ravel(), ["He", "Ar", "Ne", "Kr"], "abcd"):
    with contextlib.redirect_stdout(io.StringIO()):
        ppt = T.PPT_function(gas, 800e-9, I, "all", threshold=1e-4)[0][:, 1] * 1e-15
    a_ = adk(gas, I) * 1e-15; tl = tong_lin(gas, I) * 1e-15
    print(f"{gas}: PPT {ppt[-1]:.4g}, ADK {a_[-1]:.4g}, ADK-type {tl[-1]:.4g} fs^-1 | ADK/PPT at 0.3, 0.6, 1.0e15:",
          [round(float(np.interp(v, x, a_ / np.where(ppt > 0, ppt, np.nan))), 3) for v in (0.3, 0.6, 1.0)])
    ax.plot(x, ppt, color="blue", lw=3, label="PPT", zorder=3)
    ax.plot(x, a_, color="red", lw=1.6, label="ADK", zorder=3)
    ax.plot(x, tl, color="green", lw=1.6, label="ADK-type (TL)", zorder=3)
    cl = T.Closure_channel(gas, 800e-9, 50) * 1e-4 * 1e-15
    for k, xc in enumerate(cl[(cl > 0) & (cl < x[-1])]):
        ax.axvline(xc, color="black", ls="--", lw=.6, zorder=1, label="Closure chan." if k == 0 else None)
    ax.set_xlim(0, 1.05 * x[-1]); ax.set_ylim(0, 1.05 * max(ppt.max(), a_.max(), tl.max()))
    ax.set_xlabel(r"Intensity [$10^{15}$ W/cm$^2$]"); ax.set_ylabel(r"Ionization rate W [fs$^{-1}$]")
    ax.set_title(f"Ionization rate of {gas} at 800 nm", fontweight="bold")
    ax.legend(loc="upper left", framealpha=.9)
    ax.text(.03, .5, f"({letter})", transform=ax.transAxes, fontsize=21, fontweight="bold", ha="left", va="center", zorder=6)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, dpi=150); plt.close(fig)
Image.open(buf).convert("RGB").save(out, "WEBP", quality=90, method=6); print("written", out)
