#!/usr/bin/env python3
"""
@file    make_physics_fig.py
@brief   Figure of the "Physical model" page (the mode and rate figures are those of the manuscript, assets/img/manuscript),
         in the style of the manuscript figures and the fonts of the website: group-velocity dispersion beta_2, attenuation alpha and beta_ret (with the resonant dispersive-wave
             wavelength) of EH11, EH21, EH31 in 0.4 bar of helium, a = 125 um, from the Interface kernel
             (fiber_preview.json, ImperiumX functions).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_physics_fig.py [fiber_preview.json] [out_dir]
       writes out_dir/physics_dispersion.webp (default out_dir: ../assets/img).
"""
import sys, json, re, io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from scipy.special import jv, jn_zeros
from PIL import Image

fib = sys.argv[1] if len(sys.argv) > 1 else "fiber_preview.json"
out = sys.argv[2] if len(sys.argv) > 2 else "../assets/img"
TEXT, MUTED = "#1b1b1b", "#555555"
MODE_COLORS = ["#0000FF", "#008000", "#FF0000"]                      # manuscript colors of the modes
plt.rcParams.update({"font.family": ["Noto Sans", "DejaVu Sans"], "axes.unicode_minus": False,
                     "mathtext.fontset": "dejavusans", "text.color": TEXT, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED})
BWR = LinearSegmentedColormap.from_list("bwr_fig", [(0, "#0000c8"), (.5, "#ffffff"), (1, "#d00000")])
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")

def save(fig, name):
    buf = io.BytesIO(); fig.savefig(buf, dpi=150, facecolor="white", bbox_inches="tight", pad_inches=.15)   # white: readable in light and dark mode; plt.close(fig)
    Image.open(buf).save(f"{out}/{name}", "WEBP", quality=90, method=6); print("written", f"{out}/{name}")

def clean(a):
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.patch.set_alpha(0)

# ---------------------------------------------------------------- (2) beta_2, alpha, beta_ret
FP = json.load(open(fib))
def series(start): return FP[next(k for k in FP if k.startswith(start))]["series"]
names = ["EH$_{11}$", "EH$_{21}$", "EH$_{31}$"]
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
a = axs[0]
for k, s in enumerate(series("Group-velocity dispersion")):
    xx, yy = np.asarray(s["x"]), np.asarray(s["y"]); m = (xx > 200) & (xx < 1300); a.plot(xx[m], yy[m], color=MODE_COLORS[k], lw=1.8, label=names[k])
a.axhline(0, color=MUTED, lw=.8, ls="--"); a.set_ylim(-60, 5); a.set_ylabel("β₂ (fs²/m)"); a.set_title("group-velocity dispersion", fontsize=12)
a.legend(frameon=False, fontsize=10, labelcolor="linecolor", loc="lower left")
a = axs[1]
for k, s in enumerate(series("Attenuation constant")):
    xx, yy = np.asarray(s["x"]), np.asarray(s["y"]); m = (xx > 200) & (xx < 1300); a.semilogy(xx[m], yy[m], color=MODE_COLORS[k], lw=1.8)
a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "10" + str(int(round(np.log10(v)))).translate(SUP) if v > 0 else ""))
a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a.set_ylabel("α (1/m)"); a.set_title("attenuation", fontsize=12)
a = axs[2]; lim = 0
for k, s in enumerate(series("β_ret")):
    xx, yy = np.asarray(s["x"]), np.asarray(s["y"]); m = (xx > 60) & (xx < 1300); xx, yy = xx[m], yy[m]
    rdw = re.search(r"= (\d+) nm", s["name"])
    a.plot(xx, yy, color=MODE_COLORS[k], lw=1.8, label=f"{names[k]}: λ$_{{RDW}}$ = {rdw.group(1)} nm" if rdw else names[k])
    lim = max(lim, np.percentile(np.abs(yy[(xx > 150) & (xx < 1200)]), 70))
    zc = [xx[i] for i in np.where(np.diff(np.sign(yy)) != 0)[0] if xx[i] < 600]
    if zc: a.plot([zc[-1]], [0], "o", color=MODE_COLORS[k], ms=6, mec="white", mew=.9)
a.axhline(0, color=MUTED, lw=.8, ls="--"); a.set_ylim(-lim, lim); a.set_ylabel("β$_{ret}$ (rad/m)")
a.set_title("β$_{ret}$ · phase matching of the dispersive wave", fontsize=12); a.legend(frameon=False, fontsize=9.5, labelcolor="linecolor", loc="lower right")
for a in axs: clean(a); a.set_xlabel("wavelength (nm)")
fig.tight_layout(w_pad=2.5)
save(fig, "physics_dispersion.webp")
