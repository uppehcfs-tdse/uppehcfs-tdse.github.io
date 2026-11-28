#!/usr/bin/env python3
"""
@file    make_transm_fig.py
@brief   Transmission of each mode and nonlinear phases per unit length of the five-mode helium run (400 uJ, 10 fs, 800 nm,
         250 um diameter, 3 m, 0.4 bar), drawn as Fig. 2.22 of the manuscript
         (Manuscript_ConfigsandData/Tools/chapter2_adhoc_models/plot_Ion1TransmNLPhases.py):
         (a) transmission of each mode and their sum, energy on the right axis, zoom on the higher-order modes;
         (b) nonlinear phase per unit length of the Kerr effect and of the ionization (absolute value).
         Dashed line: soliton fission (z = 1.82 m). runUPPE stores IntB_Kerr and IntB_Ion in rad/mm (swc_method.cpp).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_transm_fig.py <data_*.h5 of the five-mode run> [out.webp]
"""
import sys, io
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
from PIL import Image

src = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img/transm_nlphases.webp"
LFIS = 1.82
with h5py.File(src) as f:
    o, gi = f["UPPE_outputs"], f["UPPE_inputs"]
    z = np.asarray(o["z"]); Emode = np.asarray(o["Emode"]); E_in = float(gi["energy"][()])
    PK, PI = np.asarray(o["IntB_Kerr"]), np.abs(np.asarray(o["IntB_Ion"]))      # rad/mm
active = np.where(Emode.max(axis=0) > 1e-6 * Emode.max())[0]                       # x-polarized EH1m
labels = [rf"$EH_{{1,{k + 1}}}$" for k in range(len(active))]
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
plt.rcParams.update({"axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12.5, "font.family": "serif"})
fig, (axa, axb) = plt.subplots(1, 2, figsize=(15, 6.2))
axa.plot(z, 100 * Emode.sum(1) / E_in, color="black", lw=2, label="Sum")
for i, m in enumerate(active):
    axa.plot(z, 100 * Emode[:, m] / E_in, color=colors[i], lw=1.5, label=labels[i])
axa.set_xlim(-.03, z[-1]); axa.set_ylim(0, 105); axa.set_xlabel("z (m)"); axa.set_ylabel("Transmission (%)")
axa.axvline(LFIS, color="green", ls="--", lw=1)
a2 = axa.twinx(); a2.set_ylim(0, 1.05 * E_in * 1e6); a2.set_ylabel(r"Energy ($\mu$J)", color="darkblue"); a2.tick_params(axis="y", labelcolor="darkblue")
axa.legend(loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=3, frameon=True)
axa.text(.93, .93, "(a)", transform=axa.transAxes, fontsize=14, fontweight="bold", va="top")
ins = axa.inset_axes([.1, .08, .42, .35])
for i, m in enumerate(active[1:], start=1):
    ins.plot(z, 100 * Emode[:, m] / E_in, color=colors[i])
ins.set_xlim(-.03, z[-1]); ins.set_ylim(0, 1.1 * 100 * Emode[:, active[1:]].max() / E_in); ins.tick_params(labelsize=9)
mark_inset(axa, ins, loc1=2, loc2=1, fc="none", ec="0.5")
axb.plot(z, PK, color="blue", lw=2, label="Kerr"); axb.plot(z, PI, color="red", lw=2, label="Ionization")
axb.set_xlim(-.03, z[-1]); axb.set_ylim(0, 1.05 * max(PK.max(), PI.max()))
axb.set_xlabel("z (m)"); axb.set_ylabel("Nonlinear Phase (rad/mm)"); axb.axvline(LFIS, color="green", ls="--", lw=1)
axb.legend(loc="upper center", bbox_to_anchor=(.5, 1.13), ncol=2, frameon=True)
axb.text(.93, .93, "(b)", transform=axb.transAxes, fontsize=14, fontweight="bold", va="top")
fig.tight_layout()
buf = io.BytesIO(); fig.savefig(buf, dpi=130); plt.close(fig)
Image.open(buf).convert("RGB").save(out, "WEBP", quality=90, method=6)
print("written", out, f"| transmission {100 * Emode[-1].sum() / E_in:.1f} %, max Kerr {PK.max():.4g}, max ion {PI.max():.4g} rad/mm")
