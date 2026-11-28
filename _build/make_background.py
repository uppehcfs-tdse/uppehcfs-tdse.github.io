#!/usr/bin/env python3
"""
@file    make_background.py
@brief   Landing image of the website, drawn in the style of the manuscript figures, with a transparent background so
         that the warm backdrop of the page (same as the author's website) shows through:
         - a helium-filled hollow-core capillary of 3 m, vertical beside the spectrum (same z axis), a higher-order soliton breathing inside
           (N = 3, as Fig. 2.1 "soliton maps", RdBu_r), helium atoms;
         - spectrum S(z, lambda) of the soliton run (sech pulse, no third harmonic, EH11, nr 8, ntheta 2, nt 2048) (RdBu_r, 30 dB) with
           the resonant dispersive wave;
         - capillary modes EH, EH^{pi/2}, TE, TM, HE, HE^{pi/2}, one line per Bessel order, each ending with its OAM mode
           (OAM01, OAM11, OAM21), field and orientation arrows as "EH_modes", "TETM_modes", "HE_modes";
         - an OAM beam (helical wavefront, as "lg_vortex_beams");
         - the coupling of "MPI_TDSE": one TDSE per point of the fiber section, dipole response and harmonic spectrum.
         No equations in the labels; the two approaches (ad hoc, ab initio) are highlighted.
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO and Fabrice CATOIRE, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_background.py <data_*.h5 of runUPPE or ImperiumX> <NewTDSE tdse_*.h5> [out.webp] [tiles dir]
       tiles: mode tiles of make_mode_tiles.py (default tiles/).
"""
import sys, json
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, Circle, FancyArrowPatch
from scipy.special import jv, jn_zeros
from PIL import Image

imx, tdse = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "../assets/img/hero.webp"
W, H, DPI = 2560, 1440, 100
TEXT, MUTED, OLIVE, GOLD = "#1b1b1b", "#555555", "#2563eb", "#0ea5e9"     # palette of the website (monochrome + blue)
GOLD_UI, OLIVE_UI = "#0ea5e9", "#4f46e5"                                  # ad hoc: sky, ab initio: indigo (accents of the website)
MODE_COLORS = ["#0000FF", "#008000", "#FF0000"]                           # manuscript colors of the modes
plt.rcParams["font.family"] = ["Noto Sans", "DejaVu Sans"]                 # fonts of the author's website (Noto Sans, Ubuntu)
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

def cmap(stops, name):
    return LinearSegmentedColormap.from_list(name, list(stops))
RDBU = cmap([(0, "#053061"), (.1, "#2166ac"), (.2, "#4393c3"), (.3, "#92c5de"), (.4, "#d1e5f0"), (.5, "#f7f7f7"),
             (.6, "#fddbc7"), (.7, "#f4a582"), (.8, "#d6604d"), (.9, "#b2182b"), (1, "#67001f")], "RdBu_r")
BWR = cmap([(0, "#0000c8"), (.5, "#ffffff"), (1, "#d00000")], "bwr_fig")

# ---------------------------------------------------------------- data and models
with h5py.File(imx) as f:
    U = np.asarray(f["UPPE_outputs/Uzmt"]); dt = float(f["UPPE_inputs/dt"][()]); lam0 = float(f["UPPE_inputs/lambda0"][()])
c0 = 299792458.0
S = (np.abs(np.fft.fftshift(np.fft.fft(U, axis=-1), axes=-1)) ** 2).sum(axis=1)
om = 2 * np.pi * (c0 / lam0 + np.fft.fftshift(np.fft.fftfreq(S.shape[1], dt)))      # omega = omega0 + domega
lam = np.linspace(80e-9, 1300e-9, 1000)
S_l = np.array([np.interp(2 * np.pi * c0 / lam, om, row, left=0, right=0) for row in S]) / lam ** 2   # per wavelength
S_dB = np.clip(10 * np.log10(S_l / S_l.max() + 1e-30), -30, 0)

def soliton_map(N=3, nt=1024, nz=600, zmax=2.0):                # NLSE, u0 = N sech(t)
    t = np.linspace(-8, 8, nt, endpoint=False); w = 2 * np.pi * np.fft.fftfreq(nt, t[1] - t[0])
    dz = zmax * np.pi / 2 / nz / 8; u = N / np.cosh(t).astype(complex); rows = []
    lin = np.exp(-0.5j * w ** 2 * dz / 2)
    for k in range(nz * 8):
        u = np.fft.ifft(lin * np.fft.fft(u)); u *= np.exp(1j * np.abs(u) ** 2 * dz); u = np.fft.ifft(lin * np.fft.fft(u))
        if k % 8 == 0: rows.append(np.abs(u) ** 2)
    m = np.array(rows); return m[:, nt // 4: 3 * nt // 4] / m.max()
SOL = soliton_map()

with h5py.File(tdse) as f:
    t = np.asarray(f["TDSE_inputs/tgrid"]); src = np.asarray(f["TDSE_outputs/Sourceterm"]); w0 = float(f["TDSE_inputs/omega"][()])
spec = np.abs(np.fft.rfft(src * np.hanning(len(src)))) ** 2
oh = 2 * np.pi * np.fft.rfftfreq(len(src), t[1] - t[0]) / w0
keep = (oh > 0.3) & (oh < 40); hh, hs = oh[keep], np.log10(spec[keep] / spec[keep].max() + 1e-14)


# ---------------------------------------------------------------- canvas helpers (transparent figure)
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI)
fig.patch.set_alpha(0)
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
def pow10(v, _):                                                    # log ticks as 10⁻² (the website font has no math minus)
    return "10" + str(int(round(np.log10(v)))).translate(SUP) if v > 0 else ""
def ax_at(x, y, w, h, **kw):
    a = fig.add_axes([x, y, w, h], **kw); a.set_axis_off(); a.patch.set_alpha(0); return a
def label(x, y, s, size=15, color=MUTED, ha="center", **kw):
    fig.text(x, y, s, color=color, fontsize=size, ha=ha, va="center", **kw)
def soft_line(a, x, y, color, lw=2.0):
    a.plot(x, y, color=color, lw=lw * 3.2, alpha=.12, solid_capstyle="round"); a.plot(x, y, color=color, lw=lw, alpha=.95)
def feather(ny, nx, fy=.08, fx=.07):
    gy = np.clip(np.minimum(np.arange(ny), ny - 1 - np.arange(ny)) / (fy * ny), 0, 1)
    gx = np.clip(np.minimum(np.arange(nx), nx - 1 - np.arange(nx)) / (fx * nx), 0, 1)
    return np.outer(gy, gx)
r1 = np.linspace(-1, 1, 321); X, Y = np.meshgrid(r1, -r1); RR = np.hypot(X, Y); TH = np.arctan2(Y, X)
def disk(a, img, cm, vmin, vmax):
    a.imshow(np.where(RR <= 1, img, np.nan), cmap=cm, vmin=vmin, vmax=vmax, interpolation="bilinear", extent=[-1, 1, -1, 1])
    a.add_patch(Circle((0, 0), 1, fill=False, ec=MUTED, lw=1.2, alpha=.8)); a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05)
def mini(x, y, w, h, title):
    a = fig.add_axes([x, y, w, h]); a.patch.set_alpha(0)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    for s in ("left", "bottom"): a.spines[s].set_color(MUTED); a.spines[s].set_alpha(.6)
    a.tick_params(colors=MUTED, labelsize=9, length=3); a.set_xlabel("wavelength (nm)", color=MUTED, fontsize=9, labelpad=1)
    label(x + w / 2, y + h + .014, title, 12.5, TEXT)
    return a

# ---------------------------------------------------------------- 1. spectrum S(z, lambda) (default Interface result)
rgba = RDBU((S_dB + 30) / 30); rgba[..., 3] = 0.62 * feather(*S_dB.shape)
a = ax_at(0.27, 0.07, 0.46, 0.3)                                      # bottom of the page, below the title and the card
a.imshow(rgba, origin="lower", aspect="auto", interpolation="bicubic")
label(0.5, 0.39, "spectral broadening and dispersive-wave emission of a sech soliton in helium, without third harmonic", 14)

# ---------------------------------------------------------------- 3. hollow-core capillary, vertical, beside the spectrum (same z axis)
# z = 0 at the bottom, z = 3 m at the top, as the spectrum S(z, lambda); a higher-order soliton breathing inside, helium atoms
YB, YT, XC, W0, W1 = 0.07, 0.37, 0.758, 0.02, 0.012                # bottom, top, centre, half-widths (figure fraction)
nz, nw = 700, 200; zs = np.linspace(0, 1, nz); ws = np.linspace(-1, 1, nw); hz = (W0 + (W1 - W0) * zs) / W0
zi = np.clip((zs ** 1.2) * (SOL.shape[0] - 1), 0, SOL.shape[0] - 1).astype(int)
img = np.zeros((nz, nw, 4))
for i in range(nz):
    u = ws / hz[i]; inside = np.abs(u) <= 1
    ti = np.clip(((u + 1) / 2 * (SOL.shape[1] - 1)).astype(int), 0, SOL.shape[1] - 1)
    col = RDBU(np.sqrt(SOL[zi[i], ti])); col[:, 3] = np.where(inside, .95 - .2 * zs[i], 0) * np.clip((1 - np.abs(u)) * 14, 0, 1)
    img[i] = col
a = ax_at(XC - 1.25 * W0, YB, 2.5 * W0, YT - YB); a.set_xlim(-1.25, 1.25); a.set_ylim(0, 1)
a.imshow(img, extent=[-1, 1, 0, 1], origin="lower", aspect="auto", interpolation="bilinear", zorder=1)
for sgn in (1, -1):
    a.plot(sgn * hz, zs, color=TEXT, lw=1.6, alpha=.55, zorder=3)
    a.plot(sgn * hz * 1.14, zs, color=GOLD, lw=1.0, alpha=.45, zorder=3)
a.fill_betweenx(zs, -hz * .9, -hz * .6, color="white", alpha=.18, zorder=2)
for z_, hh_ in ((0.0, hz[0]), (1.0, hz[-1])):
    a.add_patch(Ellipse((0, z_), 2.28 * hh_, .012 * hh_, fill=False, ec=TEXT, lw=1.4, alpha=.55, zorder=4))
rng = np.random.default_rng(3); n = 160
pz = rng.random(n) ** .8; pw = (rng.random(n) * 2 - 1) * (W0 + (W1 - W0) * pz) / W0 * .9; sz = 14 * (1 - .6 * pz)
a.scatter(pw, pz, s=sz * 3, color="#e0f2fe", alpha=.35, lw=0, zorder=5); a.scatter(pw, pz, s=sz * .45, color="#ffffff", alpha=.9, lw=0, zorder=6)
label(XC + W0 + .006, YB + .004, "z = 0", 13, TEXT, ha="left"); label(XC + W1 + .006, YT - .004, "z = 3 m", 13, TEXT, ha="left")
fig.text(XC + 1.6 * W0 + .012, (YB + YT) / 2, "helium-filled hollow-core capillary · 3 m", rotation=90, color=MUTED, fontsize=12.5,
         ha="center", va="center")

# ---------------------------------------------------------------- badges: ad hoc (left) and ab initio (right)
def badge(x, y, text, fc, sub):
    fig.text(x, y, text, color="#ffffff", fontsize=18, fontweight="bold", family="Ubuntu", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.9", fc=fc, ec="none", alpha=.95))
    label(x, y - .04, sub, 12.5, TEXT)
badge(.105, .93, "AD HOC  ·  ImperiumX & runUPPE", GOLD_UI, "Kerr · third harmonic · ionization")
badge(.895, .93, "AB INITIO  ·  UPPE_TDSE", OLIVE_UI, "one TDSE per transverse cell · MPI")

# ---------------------------------------------------------------- 4. capillary modes and their OAM combinations, ad hoc side
# Tiles drawn by make_mode_tiles.py in the style of the manuscript (EH_modes.png, OAM_modes.png), from FiberModes.Modes.
# One line per Bessel order: EH11 -> OAM01, EH12 -> OAM02, ... | EH21, EH21^{pi/2}, TE01, TM01 -> OAM11, ... |
# EH31, EH31^{pi/2}, HE31, HE31^{pi/2} -> OAM21, ...
TILES = sys.argv[4] if len(sys.argv) > 4 else "tiles"
tw = .048; th = tw * W / H * 720 / 600                             # tile 600 x 720 px
def tile(x, y, name):
    im = Image.open(f"{TILES}/{name}.png").convert("RGBA").resize((round(tw * W), round(th * H)), Image.LANCZOS)   # premultiplied: no halo
    a = ax_at(x, y, tw, th); a.imshow(np.asarray(im), interpolation="none")
def arrow(x, y):
    label(x, y + th * .4, "→", 20, OLIVE)
def dots(x, y):
    label(x, y + th * .4, r"$\cdots$", 22, "black", fontweight="bold", ha="left")
lines = [[("l0_0",), "l0_oam", ("l0_2",), "l0_oam2"], [("l1_0", "l1_1", "l1_2", "l1_3"), "l1_oam"],
         [("l2_0", "l2_1", "l2_2", "l2_3"), "l2_oam"]]
for r, line in enumerate(lines):
    y0 = .705 - r * (th + .008); x = .006
    for group, oam in zip(line[::2], line[1::2]):
        for n in group: tile(x, y0, n); x += tw
        arrow(x + .007, y0); x += .014; tile(x, y0, oam); x += tw + .006
    dots(x - .002, y0)
    if r == 1: x_oam = x - .006 - tw                             # OAM column (lines 2 and 3)
label(.006 + tw / 2, y0 - .03, r"$\vdots$", 22, "black", fontweight="bold")   # more Bessel orders below
label(x_oam + tw / 2, y0 - .03, r"$\vdots$", 22, "black", fontweight="bold")
label(.135, .845, "capillary modes → OAM modes, one line per Bessel order", 14)

# ---------------------------------------------------------------- 5. OAM beam (lg_vortex_beams style), ad hoc side
ax3 = fig.add_axes([.035, .27, .1, .12], projection="3d"); ax3.set_axis_off(); ax3.patch.set_alpha(0)
ax3.set_facecolor((0, 0, 0, 0))
rr, pp = np.meshgrid(np.linspace(.35, 1, 18), np.linspace(0, 2 * np.pi, 160))
for turn in range(3):
    ax3.plot_surface(rr * np.cos(pp), pp / (2 * np.pi) + turn, rr * np.sin(pp), facecolors=BWR(.5 + .5 * np.cos(2 * np.pi * rr)),
                     shade=False, rstride=2, cstride=1, linewidth=0, antialiased=True, alpha=.95)
ax3.view_init(elev=14, azim=-62); ax3.set_box_aspect((1, 2.4, 1))
label(.16, .335, "OAM beam ·\nhelical wavefront", 12.5, ha="left")

# ---------------------------------------------------------------- 6. MPI_TDSE style, ab initio side
a = ax_at(.835, .64, .11, .19); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25)
a.add_patch(Circle((0, 0), 1.12, fill=False, ec=TEXT, lw=2.0, alpha=.5))
for rk in (.33, .66, .99):
    a.add_patch(Circle((0, 0), rk, fill=False, ec=MUTED, lw=.8, alpha=.5))
for th in np.arange(8) * np.pi / 4:
    a.plot([0, np.cos(th)], [0, np.sin(th)], color=MUTED, lw=.7, alpha=.45)
    for rk in (.33, .66, .99):
        a.scatter([rk * np.cos(th)], [rk * np.sin(th)], s=110, color="#3b3bd6", alpha=.18, lw=0)
        a.scatter([rk * np.cos(th)], [rk * np.sin(th)], s=24, color="#3b3bd6", alpha=.95, lw=0)
a.scatter([0], [0], s=24, color="#3b3bd6")
label(.89, .625, "each point of the fiber section solves its own TDSE", 12.5)
fig.patches.append(FancyArrowPatch((.89, .605), (.89, .555), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                   color=OLIVE, lw=1.6, alpha=.85))
a = ax_at(.795, .45, .19, .095); sel = slice(len(t) // 6, 5 * len(t) // 6)
soft_line(a, t[sel], src[sel] / np.abs(src[sel]).max(), OLIVE, 1.3)
label(.89, .438, "dipole response of the atoms", 12.5)
a = ax_at(.795, .31, .19, .1); soft_line(a, hh, hs, GOLD, 1.6); a.set_ylim(-9.5, .3)
label(.89, .298, "high-harmonic spectrum (argon)", 12.5)

fig.savefig("/tmp/_hero_raw.png", dpi=DPI, transparent=True); plt.close(fig)

# ---------------------------------------------------------------- the center fades out for the title and the buttons
im = Image.open("/tmp/_hero_raw.png").convert("RGBA").resize((W, H))
arr = np.asarray(im, dtype=float)
yy, xx = np.mgrid[0:H, 0:W]
clear = 1 - .78 * np.exp(-((xx - .54 * W) ** 2 / (.25 * W) ** 2 + (yy - .3 * H) ** 2 / (.2 * H) ** 2))   # behind the title and the card
arr[..., 3] *= clear
Image.fromarray(arr.clip(0, 255).astype(np.uint8)).save(out, "WEBP", quality=88, method=6)
print("written", out)
