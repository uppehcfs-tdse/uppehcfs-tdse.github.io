#!/usr/bin/env python3
"""
@file    make_rates_fig.py
@brief   Ionisation rates of the "Physical model" page, drawn as Fig. 1.12 of the manuscript (He, Ar, Ne, Kr at 800 nm,
         channel closures dashed), with the PPT and ADK rates of Luna ported to Python (luna_ionisation.py: Bergé et al.
         2007 eq. (B14), sum over m, occupancy 2, Stark shift for He, Ne, Ar; ADK of Luna, cycle-averaged) and the ADK-type
         rate of Tong and Lin: tunnel limit of (B14) with the substitution (B16) (Tong-Lin C_l), with the same sum over m and
         occupancy as the PPT rate, times exp(-alpha (Z^2/Ip)(F/kappa^3)).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_rates_fig.py <Manuscript_ConfigsandData/Tools/chapter1_formulation> [out.webp]
       (the manuscript folder gives the channel closures and the Tong-Lin alpha; about two minutes)
"""
import sys, os, io, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import luna_ionisation as L
import user_ppt_adk as U                                # PPT and ADK of the author's class (m = 0), for comparison

tools = os.path.abspath(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img/rates_ppt_adk_tl.webp"
sys.path.insert(0, tools); cwd = os.getcwd(); os.chdir(tools)
import plot_ionization_gases as M                       # GASES, LAMBDA0, TONG_LIN, N_CHANNELS
from Ionization_toolkits import Closure_channel
os.chdir(cwd)

def adk_type_rate(gas, E, occupancy=2):
    """Tong-Lin ADK-type rate (Bergé et al. 2007 eq. (B16) in the tunnel limit of (B14)), summed over m with the occupancy."""
    C_l, alpha = M.TONG_LIN[gas]; _, l, Z = L.quantum_numbers(gas); Ip = L.ionisation_potential(gas) / L.au_energy
    k = math.sqrt(2 * Ip); ns = Z / k; F = np.abs(np.atleast_1d(E)) / L.au_Efield; W = 0.0
    for m in range(-l, l + 1):
        ma = abs(m); flm = (2 * l + 1) * math.factorial(l + ma) / (2 ** ma * math.factorial(ma) * math.factorial(l - ma))
        W = W + occupancy * C_l ** 2 / k ** (2 * ns + 1) * flm / math.factorial(ma) * Ip * (2 * k ** 3 / F) ** (2 * ns - ma - 1)
    W = W * np.sqrt(3 * F / (math.pi * k ** 3)) * np.exp(-2 * k ** 3 / (3 * F)) * np.exp(-alpha * Z ** 2 / Ip * F / k ** 3)
    return W / L.au_time

plt.rcParams.update({"font.size": 12.5, "axes.labelsize": 15.5, "axes.titlesize": 15.5,
                     "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 13})
I = np.linspace(M.I_MIN, M.I_MAX, 301)                 # W/m^2
E = L.field_from_intensity(I); x = I * 1e-4 * 1e-15     # 10^15 W/cm^2
fig, axes = plt.subplots(2, 2, figsize=(12, 26 / 3))
for ax, gas, letter in zip(axes.ravel(), M.GASES, "abcd"):
    ppt = L.ppt_rate(gas, E, lam0=M.LAMBDA0) * 1e-15; adk = L.adk_rate(gas, E) * 1e-15; tl = adk_type_rate(gas, E) * 1e-15
    print(f"{gas}: PPT {ppt[-1]:.4g}, ADK {adk[-1]:.4g}, ADK-type {tl[-1]:.4g} fs^-1 at {x[-1]:.2f}e15 W/cm^2 | ADK/PPT at 0.3, 0.6, 1.0e15:",
          [round(float(np.interp(v, x, adk / ppt)), 3) for v in (0.3, 0.6, 1.0)])
    ax.plot(x, ppt, color="blue", lw=3, label="PPT (Luna)", zorder=3)
    ax.plot(x, adk, color="red", lw=1.6, label="ADK (Luna)", zorder=3)
    ax.plot(x, tl, color="green", lw=1.6, label="ADK-type (TL)", zorder=3)
    R = U.Rates(L.ionisation_potential(gas) / L.au_energy, L.quantum_numbers(gas)[1])
    ax.plot(x, R.PPT(E) * 1e-15, color="#5b8cff", lw=2, ls="--", label="PPT, Bergé (B14), m = 0", zorder=4)
    ax.plot(x, R.ADK(E) * 1e-15, color="#ff8a65", lw=1.6, ls="--", label="ADK, tunnel limit of (B14), m = 0", zorder=4)
    cl = Closure_channel(gas, M.LAMBDA0, M.N_CHANNELS) * 1e-4 * 1e-15
    for k, xc in enumerate(cl[(cl > 0) & (cl < x[-1])]):
        ax.axvline(xc, color="black", ls="--", lw=.6, zorder=1, label="Closure chan." if k == 0 else None)
    ax.set_xlim(0, 1.05 * x[-1]); ax.set_ylim(0, 1.05 * max(ppt.max(), adk.max(), tl.max(), R.PPT(E[-1:])[0] * 1e-15, R.ADK(E[-1:])[0] * 1e-15))
    ax.set_xlabel(r"Intensity [$10^{15}$ W/cm$^2$]"); ax.set_ylabel(r"Ionization rate W [fs$^{-1}$]")
    ax.set_title(f"Ionization rate of {gas} at {M.LAMBDA0 * 1e9:.0f} nm", fontweight="bold")
    ax.legend(loc="upper left", framealpha=.9, fontsize=10)
    ax.text(.03, .4, f"({letter})", transform=ax.transAxes, fontsize=21, fontweight="bold", ha="left", va="center", zorder=6)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, dpi=150); plt.close(fig)
Image.open(buf).convert("RGB").save(out, "WEBP", quality=90, method=6); print("written", out)
