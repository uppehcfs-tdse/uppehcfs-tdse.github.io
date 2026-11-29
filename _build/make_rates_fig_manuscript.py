#!/usr/bin/env python3
"""
@file    make_rates_fig.py
@brief   Ionization rates of the "Physical model" page, drawn as Fig. 1.12 of the manuscript
         (Manuscript_ConfigsandData/Tools/chapter1_formulation/plot_ionization_gases.py, whose rate functions are used):
         He, Ar, Ne and Kr at 800 nm, cycle-averaged PPT (blue), ADK (red) and ADK-type, Tong-Lin corrected (green),
         with the channel closures (dashed). ADK is the gamma -> 0 limit of the PPT rate (same C_{n*l*}, f_lm and m-average); ADK-type follows Berge et al.
         (2007), eq. (B16): Tong-Lin C_l in the tunnel limit, same m-average, times exp(-alpha (Z^2/Ip)(F/kappa^3)).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_rates_fig.py <Manuscript_ConfigsandData/Tools/chapter1_formulation> [out.webp]
       (about one minute: PPT sums on 1001 intensities x 4 gases)
"""
import sys, os, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

tools = os.path.abspath(sys.argv[1])
out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img/rates_ppt_adk_tl.webp"
sys.path.insert(0, tools)
cwd = os.getcwd(); os.chdir(tools)                     # the manuscript script resolves its paths from its folder
import plot_ionization_gases as M
os.chdir(cwd)
from Ionization_toolkits import Closure_channel

from math import factorial
import scipy.special as sps
from GasMaterial_info import Ion_potential
from Ionization_toolkits import au_time

def adk_rate(gas, intensity):
    """Cycle-averaged ADK rate, the gamma -> 0 (tunnelling) limit of the PPT rate of the manuscript script: same
    C^2 = 2^(2n*)/(n* Gamma(2n*)), same f_lm, averaged over m = -l..l (atomic units):
    W = 1/(2l+1) sum_m C^2 f_lm/|m|! Ip (2 kappa^3/F)^(2n* - |m| - 1) sqrt(3F/(pi kappa^3)) exp(-2 kappa^3/(3F))."""
    l = M.ORBITAL_L[gas]; Ip = Ion_potential(gas, 1, "au"); kappa = np.sqrt(2 * Ip); ns = 1 / kappa
    F = M.peak_field_au(np.asarray(intensity, dtype=float)); C2 = 2 ** (2 * ns) / (ns * sps.gamma(2 * ns))
    W = 0.
    for m in range(-l, l + 1):
        f_lm = (2 * l + 1) * factorial(l + abs(m)) / (2 ** abs(m) * factorial(abs(m)) * factorial(l - abs(m)))
        W = W + C2 * f_lm / factorial(abs(m)) * Ip * (2 * kappa ** 3 / F) ** (2 * ns - abs(m) - 1)
    return W / (2 * l + 1) * np.sqrt(3 * F / (np.pi * kappa ** 3)) * np.exp(-2 * kappa ** 3 / (3 * F)) / au_time

def adk_type_rate(gas, intensity):
    """ADK-type (Tong-Lin) rate as in Berge et al., Rep. Prog. Phys. 70, 1633 (2007): tunnel limit of the PPT rate (B14) with
    the substitution (B16) |C_{n*l*}|^2 f(l,m) -> [C_l/(2Ip)^(n*/2+1/4)]^2 f(l,m) (C_l of Tong and Lin), averaged over m as the
    PPT and ADK rates, times the barrier-suppression factor exp(-alpha (Z^2/Ip)(F/kappa^3)) of Tong and Lin (2005), Z = 1:
    W = 1/(2l+1) sum_m C_l^2 f_lm/|m|! / kappa^(2n*+1) Ip (2 kappa^3/F)^(2n*-|m|-1) sqrt(3F/(pi kappa^3)) exp(-2 kappa^3/(3F))
        x exp(-alpha F/(Ip kappa^3))."""
    C_l, alpha = M.TONG_LIN[gas]; l = M.ORBITAL_L[gas]; Ip = Ion_potential(gas, 1, "au"); kappa = np.sqrt(2 * Ip); ns = 1 / kappa
    F = M.peak_field_au(np.asarray(intensity, dtype=float)); W = 0.
    for m in range(-l, l + 1):
        f_lm = (2 * l + 1) * factorial(l + abs(m)) / (2 ** abs(m) * factorial(abs(m)) * factorial(l - abs(m)))
        W = W + C_l ** 2 / kappa ** (2 * ns + 1) * f_lm / factorial(abs(m)) * Ip * (2 * kappa ** 3 / F) ** (2 * ns - abs(m) - 1)
    W = W / (2 * l + 1) * np.sqrt(3 * F / (np.pi * kappa ** 3)) * np.exp(-2 * kappa ** 3 / (3 * F))
    return W * np.exp(-alpha / Ip * F / kappa ** 3) / au_time

plt.rcParams.update({"font.size": 12.5, "axes.labelsize": 15.5, "axes.titlesize": 15.5,
                     "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 13})
intensity = np.linspace(M.I_MIN, M.I_MAX, M.N_I)
x = intensity * 1e-4 * 1e-15                            # 10^15 W/cm^2
fig, axes = plt.subplots(2, 2, figsize=(12, 26 / 3))
for ax, gas, letter in zip(axes.ravel(), M.GASES, "abcd"):
    ppt = M.ppt_rate(gas, intensity) * 1e-15           # fs^-1
    intensity = np.asarray(intensity); adk = adk_rate(gas, intensity) * 1e-15
    C_tl, alpha_tl = M.TONG_LIN[gas]; Ip_ = Ion_potential(gas, 1, "au"); F_ = M.peak_field_au(intensity)
    tl = adk_type_rate(gas, intensity) * 1e-15                   # ADK-type (TL): Berge 2007 eq. (B16) + Tong-Lin factor
    print(f"{gas}: PPT {ppt[-1]:.4g}, ADK {adk[-1]:.4g}, ADK-type {tl[-1]:.4g} fs^-1 at {x[-1]:.2f}e15 W/cm^2")
    ax.plot(x, ppt, color="blue", lw=3, label="PPT", zorder=3)
    ax.plot(x, adk, color="red", lw=1.6, label="ADK", zorder=3)
    ax.plot(x, tl, color="green", lw=1.6, label="ADK-type (TL)", zorder=3)
    cl = Closure_channel(gas, M.LAMBDA0, M.N_CHANNELS) * 1e-4 * 1e-15
    for k, xc in enumerate(cl[(cl > 0) & (cl < x[-1])]):
        ax.axvline(xc, color="black", ls="--", lw=.6, zorder=1, label="Closure chan." if k == 0 else None)
    ax.set_xlim(0, 1.05 * x[-1]); ax.set_ylim(0, 1.05 * max(ppt.max(), adk.max(), tl.max()))
    ax.set_xlabel(r"Intensity [$10^{15}$ W/cm$^2$]"); ax.set_ylabel(r"Ionization rate W [fs$^{-1}$]")
    ax.set_title(f"Ionization rate of {gas} at {M.LAMBDA0 * 1e9:.0f} nm", fontweight="bold")
    ax.legend(loc="upper left", framealpha=.9)
    ax.text(.03, .5, f"({letter})", transform=ax.transAxes, fontsize=21, fontweight="bold", ha="left", va="center", zorder=6)
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, dpi=150); plt.close(fig)
Image.open(buf).convert("RGB").save(out, "WEBP", quality=90, method=6); print("written", out)
