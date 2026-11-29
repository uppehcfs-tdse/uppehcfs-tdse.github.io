#!/usr/bin/env python3
"""
@file    make_rates_fig.py
@brief   Ionisation rates of the "Physical model" page, drawn as Fig. 1.12 of the manuscript (He, Ar, Ne, Kr at 800 nm, channel
         closures dashed), with the rates of the code of the manuscript runs (Calicode, Ionization_toolkits.py):
         - PPT: Calicode PPT_function (s-state, l = 0 for every gas, m = 0, one electron, C_{n*l*}^2 with l* = n* - 1);
         - ADK: cycle-averaged tunnel limit of that PPT, same coefficient:
           W = sqrt(6/pi) C^2 Ip (2 E0/F)^(2n* - 3/2) exp(-2 E0/(3F)), E0 = (2 Ip)^(3/2);
         - ADK-type (Tong-Lin): Calicode IR_TL (cycle-averaged), with the same l = 0 for every gas; Kr added with
           C_l = 2.49, alpha = 9 (manuscript table), not tabulated in Calicode.
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_rates_fig.py <Manuscript_ConfigsandData/Tools> [out.webp]     (calicode_src and chapter1_formulation inside)
"""
import sys, os, io, math, contextlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

tools = os.path.abspath(sys.argv[1]); out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img/rates_ppt_adk_tl.webp"
sys.path.insert(0, os.path.join(tools, "chapter3_oam", "calicode_src"))
import Ionization_toolkits as T, GasMaterial_info as G           # Calicode
from scipy.special import gamma as Gf

def tl_info(gas):                               # Calicode table, l = 0 for every gas (as its PPT), Kr from the manuscript
    Z, m, _ = G.Gas_Zml(gas); k = math.sqrt(2 * G.Ion_potential(gas, 1, "atomic"))
    C, a = {"He": (3.13, 6.0), "Ne": (2.1, 9.0), "Ar": (2.44, 9.0), "Kr": (2.49, 9.0), "Xe": (2.57, 9.0)}[gas]
    return Z, 0, 0, C, k, a
T.TLADK_info = tl_info

def adk(gas, I):                                # tunnel limit of the Calicode PPT (s-state), cycle-averaged, 1/s
    Ip = G.Ion_potential(gas, 1, "au"); k = math.sqrt(2 * Ip); ns = 1 / k
    F = np.sqrt(I * 2 / T.eps0 / T.c0) / T.au_Efield; C2 = 2 ** (2 * ns) / (ns * Gf(2 * ns))
    return math.sqrt(6 / math.pi) * C2 * Ip * (2 * k ** 3 / F) ** (2 * ns - 1.5) * np.exp(-2 * k ** 3 / (3 * F)) / T.au_time

plt.rcParams.update({"font.size": 12.5, "axes.labelsize": 15.5, "axes.titlesize": 15.5,
                     "xtick.labelsize": 12.5, "ytick.labelsize": 12.5, "legend.fontsize": 13})
I = np.linspace(1.03e15, 1.03e19, 1001); x = I * 1e-4 * 1e-15          # W/m^2, 10^15 W/cm^2
fig, axes = plt.subplots(2, 2, figsize=(12, 26 / 3))
for ax, gas, letter in zip(axes.ravel(), ["He", "Ar", "Ne", "Kr"], "abcd"):
    with contextlib.redirect_stdout(io.StringIO()):
        ppt = T.PPT_function(gas, 800e-9, I, "all")[0][:, 1] * 1e-15
    a_ = adk(gas, I) * 1e-15; tl = T.IR_TL(I, gas) * 1e-15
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
