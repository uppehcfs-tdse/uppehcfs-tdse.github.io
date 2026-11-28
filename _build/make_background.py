#!/usr/bin/env python3
"""
@file    make_background.py
@brief   Background image of the landing page, drawn in the style of the figures of the manuscript
         (Manuscript_ConfigsandData/Figures) on the dark background of the author's website:
         - a helium-filled hollow-core capillary of 3 m in perspective, with a higher-order soliton breathing inside
           (N = 3, as Fig. 2.1 "soliton maps", RdBu_r) and helium atoms;
         - the default result of the Interface: spectrum S(z, lambda) of the ImperiumX soliton run (RdBu_r, 30 dB),
           with the resonant dispersive wave at ~150 nm;
         - capillary modes EH11, EH12, EH21, EH31 (field profiles, blue-white-red map of "EH_modes");
         - an OAM beam LG_{1,0}: helical wavefront, phase (jet) and intensity (as "lg_vortex_beams");
         - the coupling of "MPI_TDSE": transverse grid points (r_i, theta_j), one TDSE each, returning the dipole
           source term <-grad V - E>(t) and the harmonic spectrum (NewTDSE run, argon, 1e14 W/cm^2).
@author  Amadou DIALLO (PhD, CELIA)
@supervisors Fabrice CATOIRE and Dominique DESCAMPS
@date    2026
@copyright Copyright (c) 2026 Amadou DIALLO, CELIA (CEntre Lasers Intenses et Applications). All rights reserved.

Usage: python3 make_background.py <ImperiumX data_*.h5> <NewTDSE tdse_*.h5> [out.webp]
"""
import sys
import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Ellipse, Circle, FancyArrowPatch
from scipy.special import jv, jn_zeros
from PIL import Image, ImageFilter

imx, tdse = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else "../assets/img/hero.webp"
W, H, DPI = 2560, 1440, 100
BG, GOLD, OLIVE, CREAM, MUTED = "#15140f", "#e3b84b", "#b5c46a", "#f2eee2", "#b7b19c"
plt.rcParams["font.family"] = "DejaVu Sans"

def cmap(stops, name):
    return LinearSegmentedColormap.from_list(name, list(stops))
RDBU = cmap([(0, "#053061"), (.1, "#2166ac"), (.2, "#4393c3"), (.3, "#92c5de"), (.4, "#d1e5f0"), (.5, "#f7f7f7"),
             (.6, "#fddbc7"), (.7, "#f4a582"), (.8, "#d6604d"), (.9, "#b2182b"), (1, "#67001f")], "RdBu_r")
BWR = cmap([(0, "#0000c8"), (.5, "#ffffff"), (1, "#d00000")], "bwr_fig")          # modes and LG intensity of the figures

# ---------------------------------------------------------------- data and models
with h5py.File(imx) as f:                                       # default Interface result: S(z, lambda)
    U = np.asarray(f["UPPE_outputs/Uzmt"]); dt = float(f["UPPE_inputs/dt"][()]); lam0 = float(f["UPPE_inputs/lambda0"][()])
c0 = 299792458.0
S = (np.abs(np.fft.fftshift(np.fft.fft(U, axis=-1), axes=-1)) ** 2).sum(axis=1)
om = 2 * np.pi * (c0 / lam0 + np.fft.fftshift(np.fft.fftfreq(S.shape[1], dt)))      # omega = omega0 + domega
lam = np.linspace(80e-9, 1300e-9, 1000)
S_l = np.array([np.interp(2 * np.pi * c0 / lam, om, row, left=0, right=0) for row in S]) / lam ** 2   # per wavelength
S_dB = np.clip(10 * np.log10(S_l / S_l.max() + 1e-30), -30, 0)

def soliton_map(N=3, nt=1024, nz=600, zmax=2.0):                # NLSE i u_z + u_tt/2 + |u|^2 u = 0, u0 = N sech(t)
    t = np.linspace(-8, 8, nt, endpoint=False); w = 2 * np.pi * np.fft.fftfreq(nt, t[1] - t[0])
    z0 = np.pi / 2; dz = zmax * z0 / nz / 8; u = N / np.cosh(t).astype(complex); rows = []
    lin = np.exp(-0.5j * w ** 2 * dz / 2)
    for k in range(nz * 8):
        u = np.fft.ifft(lin * np.fft.fft(u)); u *= np.exp(1j * np.abs(u) ** 2 * dz); u = np.fft.ifft(lin * np.fft.fft(u))
        if k % 8 == 0: rows.append(np.abs(u) ** 2)
    m = np.array(rows); return m[:, nt // 4: 3 * nt // 4] / m.max()
SOL = soliton_map()

with h5py.File(tdse) as f:                                       # TDSE: dipole source term and harmonic spectrum
    t = np.asarray(f["TDSE_inputs/tgrid"]); src = np.asarray(f["TDSE_outputs/Sourceterm"]); w0 = float(f["TDSE_inputs/omega"][()])
spec = np.abs(np.fft.rfft(src * np.hanning(len(src)))) ** 2
oh = 2 * np.pi * np.fft.rfftfreq(len(src), t[1] - t[0]) / w0
keep = (oh > 0.3) & (oh < 40); hh, hs = oh[keep], np.log10(spec[keep] / spec[keep].max() + 1e-14)

# ---------------------------------------------------------------- canvas helpers
fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
def ax_at(x, y, w, h, **kw):
    a = fig.add_axes([x, y, w, h], **kw); a.set_axis_off(); a.patch.set_alpha(0); return a
def label(x, y, s, size=15, color=MUTED, ha="center", **kw):
    fig.text(x, y, s, color=color, fontsize=size, ha=ha, va="center", alpha=.92, **kw)
def glow_line(a, x, y, color, lw=2.0):
    for k, al in [(9, .045), (6, .08), (3.5, .15)]:
        a.plot(x, y, color=color, lw=lw * k / 2, alpha=al, solid_capstyle="round")
    a.plot(x, y, color=color, lw=lw, alpha=.95)
def feather(ny, nx, fy=.08, fx=.07):
    gy = np.clip(np.minimum(np.arange(ny), ny - 1 - np.arange(ny)) / (fy * ny), 0, 1)
    gx = np.clip(np.minimum(np.arange(nx), nx - 1 - np.arange(nx)) / (fx * nx), 0, 1)
    return np.outer(gy, gx)
r1 = np.linspace(-1, 1, 321); X, Y = np.meshgrid(r1, -r1); RR = np.hypot(X, Y); TH = np.arctan2(Y, X)
def disk(a, img, cm, vmin, vmax, ring=CREAM):
    a.imshow(np.where(RR <= 1, img, np.nan), cmap=cm, vmin=vmin, vmax=vmax, interpolation="bilinear", extent=[-1, 1, -1, 1])
    a.add_patch(Circle((0, 0), 1, fill=False, ec=ring, lw=1.3, alpha=.65)); a.set_xlim(-1.05, 1.05); a.set_ylim(-1.05, 1.05)

# ---------------------------------------------------------------- 1. spectrum S(z, lambda) (default Interface result)
rgba = RDBU((S_dB + 30) / 30); rgba[..., 3] = 0.55 * feather(*S_dB.shape)
a = ax_at(0.22, 0.43, 0.56, 0.53)
a.imshow(rgba, origin="lower", aspect="auto", interpolation="bicubic")
label(0.5, 0.965, "spectral broadening and dispersive-wave emission of a soliton in helium (ImperiumX)", 15)

# ---------------------------------------------------------------- 2. hollow-core capillary with a breathing soliton
X0, X1, YC, H0, H1 = 0.045, 0.955, 0.19, 0.10, 0.03
nx, ny = 1500, 420; xs = np.linspace(0, 1, nx); ys = np.linspace(-1, 1, ny); hx = (H0 + (H1 - H0) * xs) / H0
zi = np.clip((xs ** 1.2) * (SOL.shape[0] - 1), 0, SOL.shape[0] - 1).astype(int)
img = np.zeros((ny, nx, 4))
for j in range(nx):
    u = ys / hx[j]; inside = np.abs(u) <= 1
    ti = np.clip(((u + 1) / 2 * (SOL.shape[1] - 1)).astype(int), 0, SOL.shape[1] - 1)
    col = RDBU(np.sqrt(SOL[zi[j], ti])); col[:, 3] = np.where(inside, .93 - .2 * xs[j], 0) * np.clip((1 - np.abs(u)) * 14, 0, 1)
    img[:, j] = col
a = ax_at(X0, YC - H0, X1 - X0, 2 * H0); a.set_xlim(0, 1); a.set_ylim(-1, 1)
a.imshow(img, extent=[0, 1, -1, 1], aspect="auto", interpolation="bilinear", zorder=1)
for sgn in (1, -1):
    a.plot(xs, sgn * hx, color=CREAM, lw=2.0, alpha=.6, zorder=3)
    a.plot(xs, sgn * hx * 1.14, color=GOLD, lw=1.1, alpha=.35, zorder=3)
a.fill_between(xs, hx * .6, hx * .9, color="white", alpha=.07, zorder=2)
for x, hh_ in ((0.0, hx[0]), (1.0, hx[-1])):
    a.add_patch(Ellipse((x, 0), .018 * hh_, 2.28 * hh_, fill=False, ec=CREAM, lw=1.6, alpha=.6, zorder=4))
rng = np.random.default_rng(3); n = 380
px = rng.random(n) ** .8; py = (rng.random(n) * 2 - 1) * (H0 + (H1 - H0) * px) / H0 * .9; sz = 30 * (1 - .7 * px)
a.scatter(px, py, s=sz * 3.2, color=GOLD, alpha=.10, lw=0, zorder=5); a.scatter(px, py, s=sz * .45, color=CREAM, alpha=.75, lw=0, zorder=6)
label(X0 + .008, YC - H0 - .03, "z = 0", 16, CREAM, ha="left"); label(X1 - .004, YC - H1 - .028, "z = 3 m", 16, CREAM, ha="right")
label(.5, YC - H0 - .03, "helium-filled hollow-core capillary · 3 m · a higher-order soliton breathing inside", 15)

# ---------------------------------------------------------------- badges: ad hoc (left) and ab initio (right)
def badge(x, y, text, fc, sub):
    fig.text(x, y, text, color="#1b1a15", fontsize=19, fontweight="bold", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.55,rounding_size=0.9", fc=fc, ec="none", alpha=.95))
    label(x, y - .042, sub, 13, CREAM)
badge(.105, .93, "AD HOC  ·  ImperiumX & runUPPE", "#e1b94a", "Kerr · third harmonic · ionization · plasma")
badge(.895, .93, "AB INITIO  ·  UPPE_TDSE", "#b5c46a", "one TDSE per transverse cell · MPI")

# ---------------------------------------------------------------- 3. capillary modes (EH_modes style), ad hoc side
modes = [(1, 1, "EH$_{11}$"), (1, 2, "EH$_{12}$"), (2, 1, "EH$_{21}$"), (3, 1, "EH$_{31}$")]
for k, (nn, m, name) in enumerate(modes):
    u = jn_zeros(nn - 1, m)[-1]; E = jv(nn - 1, u * RR) * np.cos((nn - 1) * TH)
    a = ax_at(.035 + (k % 2) * .07, .725 - (k // 2) * .14, .058, .103)
    disk(a, E / np.abs(E[RR <= 1]).max(), BWR, -1, 1)
    label(.064 + (k % 2) * .07, .714 - (k // 2) * .14, name, 13, CREAM)
label(.1, .845, "capillary modes", 14)

# ---------------------------------------------------------------- 4. OAM beam (lg_vortex_beams style), ad hoc side
ax3 = fig.add_axes([.01, .33, .12, .18], projection="3d"); ax3.set_axis_off(); ax3.patch.set_alpha(0)
ax3.set_facecolor((0, 0, 0, 0))
rr, pp = np.meshgrid(np.linspace(.35, 1, 18), np.linspace(0, 2 * np.pi, 160))
for turn in range(3):                                            # helical wavefront
    ax3.plot_surface(rr * np.cos(pp), pp / (2 * np.pi) + turn, rr * np.sin(pp), facecolors=BWR(.5 + .5 * np.cos(2 * np.pi * rr)),
                     shade=False, rstride=2, cstride=1, linewidth=0, antialiased=True, alpha=.95)
ax3.view_init(elev=14, azim=-62); ax3.set_box_aspect((1, 2.4, 1))
lg = (RR / .7) ** 2 * np.exp(-2 * RR ** 2 / .49)
a = ax_at(.135, .43, .045, .08); disk(a, np.mod(TH, 2 * np.pi), "jet", 0, 2 * np.pi)
a = ax_at(.135, .335, .045, .08); disk(a, lg / lg.max(), BWR, 0, 1)
label(.1575, .42, "phase", 12); label(.1575, .325, "intensity", 12)
label(.1, .528, "OAM beam · helical wavefront", 14)

# ---------------------------------------------------------------- 5. MPI_TDSE style, ab initio side
a = ax_at(.835, .64, .11, .19); a.set_xlim(-1.25, 1.25); a.set_ylim(-1.25, 1.25)
a.add_patch(Circle((0, 0), 1.12, fill=False, ec=CREAM, lw=2.2, alpha=.55))
for rk in (.33, .66, .99):
    a.add_patch(Circle((0, 0), rk, fill=False, ec=MUTED, lw=.8, alpha=.5))
for th in np.arange(8) * np.pi / 4:
    a.plot([0, np.cos(th)], [0, np.sin(th)], color=MUTED, lw=.7, alpha=.45)
    for rk in (.33, .66, .99):
        a.scatter([rk * np.cos(th)], [rk * np.sin(th)], s=120, color="#6b6bff", alpha=.25, lw=0)
        a.scatter([rk * np.cos(th)], [rk * np.sin(th)], s=26, color="#8f8fff", alpha=.95, lw=0)
a.scatter([0], [0], s=26, color="#8f8fff")
label(.89, .625, "each point of the fiber section solves its own TDSE", 13)
fig.patches.append(FancyArrowPatch((.89, .605), (.89, .555), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16,
                                   color=OLIVE, lw=1.6, alpha=.85))
a = ax_at(.795, .45, .19, .095); sel = slice(len(t) // 6, 5 * len(t) // 6)
glow_line(a, t[sel], src[sel] / np.abs(src[sel]).max(), OLIVE, 1.5)
label(.89, .438, "dipole response of the atoms", 13)
a = ax_at(.795, .31, .19, .1); glow_line(a, hh, hs, GOLD, 1.7); a.set_ylim(-9.5, .3)
label(.89, .298, "high-harmonic spectrum (argon)", 13)

fig.savefig("/tmp/_hero_raw.png", dpi=DPI, facecolor=BG); plt.close(fig)

# ---------------------------------------------------------------- glow, vignette, darker center for the text
base = Image.open("/tmp/_hero_raw.png").convert("RGB").resize((W, H))
rgb = np.asarray(base, dtype=float) / 255
glow = np.asarray(base.filter(ImageFilter.GaussianBlur(16)), dtype=float) / 255
mix = 1 - (1 - rgb) * (1 - .4 * glow)
yy, xx = np.mgrid[0:H, 0:W]; r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2))
vign = np.clip(1.12 - .35 * r ** 2, .45, 1)[..., None]
center = 1 - .5 * np.exp(-((xx - W / 2) ** 2 / (.27 * W) ** 2 + (yy - .44 * H) ** 2 / (.19 * H) ** 2))[..., None]
Image.fromarray((np.clip(mix * vign * center, 0, 1) * 255).astype(np.uint8)).save(out, "WEBP", quality=84, method=6)
print("written", out)
